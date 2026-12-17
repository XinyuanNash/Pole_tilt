"""点云 / COLMAP 模型的读写工具。

gsclean 原本只处理 3DGS 椭球 PLY(带 f_dc / opacity / scale / rot 等 62 个属性)。
"点云清洗" 需要同样的 mask + 位姿逻辑,但输入是普通点云,输出也要保留点云自己的
属性,所以这里补一层 IO:

  - PLY:      通用点云 PLY(x/y/z [+ r/g/b 或 red/green/blue]),
              切片时保留原始 vertex 的全部属性(和 clean_gs.py 一致)
  - COLMAP:   sparse model(cameras/images/points3D,.txt 与 .bin 双格式),
              删点时要同步把 images 里的 point3D_id 改成 -1,否则模型非法
  - XYZ/XYZRGB: 纯文本点云

坐标约定与 gsclean 保持一致:
  cameras.json 的 `rotation` 是 **c2w 旋转**(camera_to_JSON 里 rot = inv(w2c)[:3,:3]),
  `position` 是相机在世界系下的中心。于是
      p_cam = (p_world - C) @ R_c2w      (行向量写法,等价于列向量的 R_c2w^T (p - C))
  和 clean_gs.py 的 transform_func / clean_gs_bbox.py 的 project_convention='c2w' 一致。
"""
from __future__ import annotations

import collections
import json
import os
import struct

import numpy as np

# ---------------------------------------------------------------------------
# COLMAP 数据结构
# ---------------------------------------------------------------------------
CameraModel = collections.namedtuple(
    "CameraModel", ["model_id", "model_name", "num_params"]
)
Camera = collections.namedtuple("Camera", ["id", "model", "width", "height", "params"])
Image = collections.namedtuple(
    "Image", ["id", "qvec", "tvec", "camera_id", "name", "xys", "point3D_ids"]
)
Point3D = collections.namedtuple(
    "Point3D", ["id", "xyz", "rgb", "error", "image_ids", "point2D_idxs"]
)

CAMERA_MODELS = {
    0: CameraModel(0, "SIMPLE_PINHOLE", 3),
    1: CameraModel(1, "PINHOLE", 4),
    2: CameraModel(2, "SIMPLE_RADIAL", 4),
    3: CameraModel(3, "RADIAL", 5),
    4: CameraModel(4, "OPENCV", 8),
    5: CameraModel(5, "OPENCV_FISHEYE", 8),
    6: CameraModel(6, "FULL_OPENCV", 12),
    7: CameraModel(7, "FOV", 5),
    8: CameraModel(8, "SIMPLE_RADIAL_FISHEYE", 4),
    9: CameraModel(9, "RADIAL_FISHEYE", 5),
    10: CameraModel(10, "THIN_PRISM_FISHEYE", 12),
}
CAMERA_MODEL_IDS = {m.model_name: m.model_id for m in CAMERA_MODELS.values()}


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )


def rotmat2qvec(R):
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = R.flat
    K = (
        np.array(
            [
                [Rxx - Ryy - Rzz, 0, 0, 0],
                [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz],
            ]
        )
        / 3.0
    )
    eigvals, eigvecs = np.linalg.eigh(K)
    qvec = eigvecs[[3, 0, 1, 2], np.argmax(eigvals)]
    if qvec[0] < 0:
        qvec = -qvec
    return qvec


# ---------------------------------------------------------------------------
# 相机内参提取
# ---------------------------------------------------------------------------
def camera_intrinsics(cam):
    """返回 (fx, fy, cx, cy)；畸变参数不参与投影(仅提示用)。"""
    p = list(cam.params)
    name = cam.model.model_name
    if name == "SIMPLE_PINHOLE":
        f, cx, cy = p[0], p[1], p[2]
        return f, f, cx, cy
    if name == "PINHOLE":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return fx, fy, cx, cy
    if name in ("SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        f, cx, cy = p[0], p[1], p[2]
        return f, f, cx, cy
    if name in ("OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"):
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return fx, fy, cx, cy
    if name == "FOV":
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
        return fx, fy, cx, cy
    raise ValueError(f"未支持的相机模型: {name}")


def camera_has_distortion(cam):
    return cam.model.model_name not in ("SIMPLE_PINHOLE", "PINHOLE")


# ---------------------------------------------------------------------------
# PLY
# ---------------------------------------------------------------------------
def read_ply_points(path):
    """读点云 PLY,返回 (xyz[N,3] float64, colors[N,3] uint8 或 None, plydata)。"""
    from plyfile import PlyData

    plydata = PlyData.read(path)
    if "vertex" not in plydata:
        raise ValueError(f"{path} 里没有 vertex 元素")
    v = plydata["vertex"]
    names = set(v.data.dtype.names or ())
    xyz = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float64)
    colors = None
    if {"red", "green", "blue"} <= names:
        colors = np.stack([v["red"], v["green"], v["blue"]], axis=-1).astype(np.uint8)
    elif {"r", "g", "b"} <= names:
        colors = np.stack([v["r"], v["g"], v["b"]], axis=-1).astype(np.uint8)
    return xyz, colors, plydata


def write_ply_points(path, xyz, colors=None):
    """写一个全新的点云 PLY(x/y/z,可选 r/g/b)。"""
    from plyfile import PlyData, PlyElement

    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4")]
    if colors is not None:
        dtype += [("red", "u1"), ("green", "u1"), ("blue", "u1")]
    arr = np.empty(len(xyz), dtype=dtype)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    if colors is not None:
        arr["red"], arr["green"], arr["blue"] = colors[:, 0], colors[:, 1], colors[:, 2]
    el = PlyElement.describe(arr, "vertex")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    PlyData([el], text=False).write(path)


def write_ply_from_template(path, template_plydata, keep_mask):
    """按 keep_mask 切片原始 PLY 的 vertex(保留全部属性),写出新文件。"""
    from plyfile import PlyData, PlyElement

    new_data = template_plydata["vertex"][keep_mask]
    el = PlyElement.describe(new_data, "vertex")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    PlyData([el], text=False).write(path)


# ---------------------------------------------------------------------------
# 纯文本点云
# ---------------------------------------------------------------------------
def read_xyz_points(path):
    """读 .xyz / .xyzrgb(空格或逗号分隔)。"""
    data = np.loadtxt(path, delimiter=None if path.endswith(".xyz") else ",")
    data = np.atleast_2d(data)
    xyz = data[:, :3].astype(np.float64)
    colors = None
    if data.shape[1] >= 6:
        colors = np.clip(data[:, 3:6], 0, 255).astype(np.uint8)
    return xyz, colors


# ---------------------------------------------------------------------------
# COLMAP sparse model
# ---------------------------------------------------------------------------
def _read_next_bytes(fid, num_bytes, fmt, endian="<"):
    data = fid.read(num_bytes)
    return struct.unpack(endian + fmt, data)


def read_colmap_cameras_text(path):
    cameras = {}
    with open(path, "r") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            cameras[int(elems[0])] = Camera(
                id=int(elems[0]),
                model=CAMERA_MODELS[CAMERA_MODEL_IDS[elems[1]]],
                width=int(elems[2]),
                height=int(elems[3]),
                params=np.array(tuple(map(float, elems[4:]))),
            )
    return cameras


def read_colmap_cameras_binary(path):
    cameras = {}
    with open(path, "rb") as fid:
        (num_cameras,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_cameras):
            props = _read_next_bytes(fid, 24, "iiQQ")
            camera_id, model_id, width, height = props
            params = _read_next_bytes(fid, 8 * CAMERA_MODELS[model_id].num_params, "d" * CAMERA_MODELS[model_id].num_params)
            cameras[camera_id] = Camera(
                id=camera_id,
                model=CAMERA_MODELS[model_id],
                width=width,
                height=height,
                params=np.array(params),
            )
    return cameras


def read_colmap_images_text(path):
    images = {}
    with open(path, "r") as fid:
        while True:
            line = fid.readline()
            if not line:
                break
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            image_id = int(elems[0])
            qvec = np.array(tuple(map(float, elems[1:5])))
            tvec = np.array(tuple(map(float, elems[5:8])))
            camera_id = int(elems[8])
            name = elems[9]
            pts = fid.readline().split()
            xys = np.array(
                [tuple(map(float, pts[0::3])), tuple(map(float, pts[1::3]))]
            ).T if pts else np.zeros((0, 2))
            point3D_ids = np.array(tuple(map(int, pts[2::3]))) if pts else np.zeros((0,), dtype=np.int64)
            images[image_id] = Image(image_id, qvec, tvec, camera_id, name, xys, point3D_ids)
    return images


def read_colmap_images_binary(path):
    images = {}
    with open(path, "rb") as fid:
        (num_images,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = props[0]
            qvec = np.array(props[1:5])
            tvec = np.array(props[5:8])
            camera_id = props[8]
            # 文件名可能是中文(多字节 UTF-8):必须先把原始字节读完再整体 decode,
            # 逐字节 decode 会在多字节字符上抛 UnicodeDecodeError
            name_bytes = b""
            while True:
                c = fid.read(1)
                if c == b"\x00" or c == b"":
                    break
                name_bytes += c
            name = name_bytes.decode("utf-8")
            (num_points2D,) = _read_next_bytes(fid, 8, "Q")
            raw = _read_next_bytes(fid, 24 * num_points2D, "ddq" * num_points2D) if num_points2D else ()
            xys = np.array([tuple(raw[0::3]), tuple(raw[1::3])]).T if num_points2D else np.zeros((0, 2))
            point3D_ids = np.array(raw[2::3], dtype=np.int64) if num_points2D else np.zeros((0,), dtype=np.int64)
            images[image_id] = Image(image_id, qvec, tvec, camera_id, name, xys, point3D_ids)
    return images


def read_colmap_points3D_text(path):
    points3D = {}
    with open(path, "r") as fid:
        for line in fid:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            point3D_id = int(elems[0])
            xyz = np.array(tuple(map(float, elems[1:4])))
            rgb = np.array(tuple(map(int, elems[4:7])))
            error = float(elems[7])
            track = np.array(tuple(map(int, elems[8:])), dtype=np.int64).reshape(-1, 2)
            points3D[point3D_id] = Point3D(
                point3D_id, xyz, rgb, error, track[:, 0].tolist() if len(track) else [],
                track[:, 1].tolist() if len(track) else [],
            )
    return points3D


def read_colmap_points3D_binary(path):
    points3D = {}
    with open(path, "rb") as fid:
        (num_points,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            point3D_id = props[0]
            xyz = np.array(props[1:4])
            rgb = np.array(props[4:7])
            error = props[7]
            (track_length,) = _read_next_bytes(fid, 8, "Q")
            track = _read_next_bytes(fid, 8 * track_length, "ii" * track_length) if track_length else ()
            image_ids = list(track[0::2])
            point2D_idxs = list(track[1::2])
            points3D[point3D_id] = Point3D(point3D_id, xyz, rgb, error, image_ids, point2D_idxs)
    return points3D


def read_colmap_model(path):
    """读 sparse model 目录,返回 (cameras, images, points3D) 三个 dict。

    优先读 .bin,没有则读 .txt。
    """
    def pick(stem):
        binp = os.path.join(path, stem + ".bin")
        if os.path.exists(binp):
            return binp, "bin"
        txtp = os.path.join(path, stem + ".txt")
        if os.path.exists(txtp):
            return txtp, "txt"
        raise FileNotFoundError(f"{path} 里找不到 {stem}.bin / {stem}.txt")

    cp, ce = pick("cameras")
    ip, ie = pick("images")
    pp, pe = pick("points3D")
    cameras = read_colmap_cameras_binary(cp) if ce == "bin" else read_colmap_cameras_text(cp)
    images = read_colmap_images_binary(ip) if ie == "bin" else read_colmap_images_text(ip)
    points3D = read_colmap_points3D_binary(pp) if pe == "bin" else read_colmap_points3D_text(pp)
    return cameras, images, points3D


def _write_next_bytes(fid, data, fmt, endian="<"):
    if isinstance(data, (list, tuple, np.ndarray)):
        data = list(data)
    else:
        data = [data]
    fid.write(struct.pack(endian + fmt, *data))


def write_colmodel_text(path, cameras, images, points3D):
    """写 .txt 三件套。images 的 POINTS2D 必须每张图写在同一行(官方格式)。

    注意:官方文本格式用空白分词取文件名,所以**文件名里有空格会被截断**;
    这种模型只能靠 .bin 表达(.bin 是 null 结尾的原始字节,能带空格和中文)。
    """
    os.makedirs(path, exist_ok=True)
    lossy = [im.name for im in images.values() if " " in im.name or not im.name.isascii()]
    if lossy:
        print(
            f"[!] 注意: {len(lossy)} 个文件名含空格或非 ASCII 字符,"
            f"例如 {lossy[0]!r} —— .txt 格式里名字会在空格处被截断,"
            f"以 .bin 为准(.bin 能完整保留)。"
        )
    with open(os.path.join(path, "cameras.txt"), "w") as fid:
        fid.write("# Camera list with one line of data per camera:\n")
        fid.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        for _, cam in cameras.items():
            fid.write(
                " ".join(
                    [str(cam.id), cam.model.model_name, str(cam.width), str(cam.height)]
                    + [repr(float(p)) for p in cam.params]
                ) + "\n"
            )
    with open(os.path.join(path, "images.txt"), "w") as fid:
        fid.write("# Image list with two lines of data per image:\n")
        fid.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fid.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        for _, im in images.items():
            fid.write(
                " ".join(
                    [str(im.id)]
                    + [repr(float(v)) for v in im.qvec]
                    + [repr(float(v)) for v in im.tvec]
                    + [str(im.camera_id), im.name]
                ) + "\n"
            )
            triples = [
                f"{xy[0]:.2f} {xy[1]:.2f} {int(pid)}"
                for xy, pid in zip(im.xys, im.point3D_ids)
            ]
            fid.write(" ".join(triples) + "\n")
    with open(os.path.join(path, "points3D.txt"), "w") as fid:
        fid.write("# 3D point list with one line of data per point:\n")
        fid.write(
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, "
            "TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        )
        for _, pt in points3D.items():
            fid.write(
                " ".join(
                    [str(pt.id)]
                    + [repr(float(v)) for v in pt.xyz]
                    + [str(int(v)) for v in pt.rgb]
                    + [repr(float(pt.error))]
                ) + " "
            )
            fid.write(" ".join(f"{int(a)} {int(b)}" for a, b in zip(pt.image_ids, pt.point2D_idxs)))
            fid.write("\n")


def write_colmodel_binary(path, cameras, images, points3D):
    """写 .bin 三件套。"""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "cameras.bin"), "wb") as fid:
        _write_next_bytes(fid, len(cameras), "Q")
        for _, cam in cameras.items():
            _write_next_bytes(fid, cam.id, "i")
            _write_next_bytes(fid, cam.model.model_id, "i")
            _write_next_bytes(fid, cam.width, "Q")
            _write_next_bytes(fid, cam.height, "Q")
            _write_next_bytes(fid, list(cam.params), "d" * len(cam.params))
    with open(os.path.join(path, "images.bin"), "wb") as fid:
        _write_next_bytes(fid, len(images), "Q")
        for _, im in images.items():
            _write_next_bytes(fid, im.id, "i")
            _write_next_bytes(fid, list(im.qvec), "dddd")
            _write_next_bytes(fid, list(im.tvec), "ddd")
            _write_next_bytes(fid, im.camera_id, "i")
            # 文件名可能是中文(多字节 UTF-8):按原始字节写,别按字符写
            fid.write(im.name.encode("utf-8"))
            fid.write(b"\x00")
            _write_next_bytes(fid, len(im.point3D_ids), "Q")
            for xy, pid in zip(im.xys, im.point3D_ids):
                # COLMAP 二进制格式: double x, double y, int64 point3D_id
                _write_next_bytes(fid, [float(xy[0]), float(xy[1]), int(pid)], "ddq")
    with open(os.path.join(path, "points3D.bin"), "wb") as fid:
        _write_next_bytes(fid, len(points3D), "Q")
        for _, pt in points3D.items():
            _write_next_bytes(fid, pt.id, "Q")
            _write_next_bytes(fid, list(pt.xyz), "ddd")
            _write_next_bytes(fid, [int(v) for v in pt.rgb], "BBB")
            _write_next_bytes(fid, float(pt.error), "d")
            _write_next_bytes(fid, len(pt.image_ids), "Q")
            for iid, idx in zip(pt.image_ids, pt.point2D_idxs):
                _write_next_bytes(fid, int(iid), "i")
                _write_next_bytes(fid, int(idx), "i")


def write_colmap_model(path, cameras, images, points3D, exts=(".bin", ".txt")):
    if ".bin" in exts:
        write_colmodel_binary(path, cameras, images, points3D)
    if ".txt" in exts:
        write_colmodel_text(path, cameras, images, points3D)


# ---------------------------------------------------------------------------
# cameras.json
# ---------------------------------------------------------------------------
def colmap_model_to_cameras_json(model_path, out_path=None):
    """从 COLMAP sparse model 生成 gsclean 用的 cameras.json。

    rotation = R_c2w(= R_w2c^T),position = 相机中心,
    fx/fy/cx/cy 取自 COLMAP 相机模型(比 gsclean 假设的 w/2,h/2 更准)。
    """
    cameras, images, _ = read_colmap_model(model_path)
    entries = []
    for image_id in sorted(images):
        im = images[image_id]
        cam = cameras[im.camera_id]
        R_w2c = qvec2rotmat(im.qvec)
        R_c2w = R_w2c.T
        C = -R_c2w @ im.tvec
        fx, fy, cx, cy = camera_intrinsics(cam)
        entries.append(
            {
                "id": image_id,
                "img_name": im.name,
                "width": int(cam.width),
                "height": int(cam.height),
                "position": C.tolist(),
                "rotation": R_c2w.tolist(),
                "fy": float(fy),
                "fx": float(fx),
                "cx": float(cx),
                "cy": float(cy),
            }
        )
    if out_path:
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(entries, f, indent=2)
    return entries
