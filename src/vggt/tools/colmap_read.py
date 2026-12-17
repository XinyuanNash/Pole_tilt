"""最小 COLMAP sparse model 读取器(给独立 viewer 用)。

只依赖 numpy,不引 gsclean 的 pointcloud_io —— vggt 的 docker 容器里没挂载 3dgs 目录。
格式细节和官方 scripts/python/read_write_model.py 一致。
"""
from __future__ import annotations

import collections
import os
import struct

import numpy as np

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


def qvec2rotmat(qvec):
    w, x, y, z = qvec
    return np.array(
        [
            [1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * z * w, 2 * x * z + 2 * y * w],
            [2 * x * y + 2 * z * w, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * x * w],
            [2 * x * z - 2 * y * w, 2 * y * z + 2 * x * w, 1 - 2 * x * x - 2 * y * y],
        ]
    )


def _pick(path, stem):
    for ext, is_bin in ((".bin", True), (".txt", False)):
        p = os.path.join(path, stem + ext)
        if os.path.exists(p):
            return p, is_bin
    raise FileNotFoundError(f"{path} 里找不到 {stem}.bin / {stem}.txt")


def read_cameras(path):
    p, is_bin = _pick(path, "cameras")
    cams = {}
    if is_bin:
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                cid, mid, w, h = struct.unpack("<iiQQ", f.read(24))
                m = CAMERA_MODELS[mid]
                params = struct.unpack("<" + "d" * m.num_params, f.read(8 * m.num_params))
                cams[cid] = Camera(cid, m, w, h, np.array(params))
    else:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                e = line.split()
                m = next(v for v in CAMERA_MODELS.values() if v.model_name == e[1])
                cams[int(e[0])] = Camera(
                    int(e[0]), m, int(e[2]), int(e[3]), np.array(tuple(map(float, e[4:])))
                )
    return cams


def read_images(path):
    p, is_bin = _pick(path, "images")
    imgs = {}
    if is_bin:
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                props = struct.unpack("<idddddddi", f.read(64))
                # 文件名可能是中文(多字节 UTF-8):先读完原始字节再整体 decode
                name_bytes = b""
                while True:
                    c = f.read(1)
                    if c in (b"\x00", b""):
                        break
                    name_bytes += c
                name = name_bytes.decode("utf-8")
                (npts,) = struct.unpack("<Q", f.read(8))
                raw = struct.unpack("<" + "ddq" * npts, f.read(24 * npts)) if npts else ()
                imgs[props[0]] = Image(
                    props[0],
                    np.array(props[1:5]),
                    np.array(props[5:8]),
                    props[8],
                    name,
                    np.array([tuple(raw[0::3]), tuple(raw[1::3])]).T if npts else np.zeros((0, 2)),
                    np.array(raw[2::3], dtype=np.int64) if npts else np.zeros((0,), dtype=np.int64),
                )
    else:
        with open(p) as f:
            while True:
                line = f.readline()
                if not line:
                    break
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                e = line.split()
                pts = f.readline().split()
                imgs[int(e[0])] = Image(
                    int(e[0]),
                    np.array(tuple(map(float, e[1:5]))),
                    np.array(tuple(map(float, e[5:8]))),
                    int(e[8]),
                    e[9],
                    np.array([tuple(map(float, pts[0::3])), tuple(map(float, pts[1::3]))]).T
                    if pts
                    else np.zeros((0, 2)),
                    np.array(tuple(map(int, pts[2::3])), dtype=np.int64)
                    if pts
                    else np.zeros((0,), dtype=np.int64),
                )
    return imgs


def read_points3D(path):
    p, is_bin = _pick(path, "points3D")
    pts = {}
    if is_bin:
        with open(p, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            for _ in range(n):
                props = struct.unpack("<QdddBBBd", f.read(43))
                (tl,) = struct.unpack("<Q", f.read(8))
                tr = struct.unpack("<" + "ii" * tl, f.read(8 * tl)) if tl else ()
                pts[props[0]] = Point3D(
                    props[0],
                    np.array(props[1:4]),
                    np.array(props[4:7]),
                    props[7],
                    list(tr[0::2]),
                    list(tr[1::2]),
                )
    else:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                e = line.split()
                track = np.array(tuple(map(int, e[8:])), dtype=np.int64).reshape(-1, 2)
                pts[int(e[0])] = Point3D(
                    int(e[0]),
                    np.array(tuple(map(float, e[1:4]))),
                    np.array(tuple(map(int, e[4:7]))),
                    float(e[7]),
                    track[:, 0].tolist() if len(track) else [],
                    track[:, 1].tolist() if len(track) else [],
                )
    return pts


def read_colmap_model(path):
    return read_cameras(path), read_images(path), read_points3D(path)
