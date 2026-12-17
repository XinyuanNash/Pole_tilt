#!/usr/bin/env python3
"""VGGT-Ω 预测结果 → COLMAP sparse model 转换器。

输入: demo 输出的 predictions.npz,含
    extrinsic (S,3,4)      world-to-camera,OpenCV 约定(x 右 y 下 z 前)
    intrinsic (S,3,3)      对应**预处理后**的图像尺寸(如 688x384)
    depth (S,H,W,1) / depth_conf (S,H,W) / images (S,3,H,W)
    world_points_from_depth (S,H,W,3)

输出: 标准 COLMAP 目录
    <out>/sparse/0/{cameras,images,points3D}.{txt,bin}
    <out>/images/            原图(或从 npz 重建的预处理图)
    <out>/points3D.ply       稠密点云(可选,便于直接查看)

几个关键约定:
  - COLMAP 的外参同样是 X_cam = R·X_world + t,和 VGGT 的 extrinsic 语义一致,
    所以 R/t 可以直接搬运,qvec = rotmat2qvec(R)。
  - VGGT 的内参属于预处理后的分辨率。要落到原图分辨率,必须复现 demo 里
    _crop_to_supported_aspect_ratio + _balanced_target_shape 的几何(裁剪框 + 目标尺寸),
    再按仿射关系换算,否则 principal point 会偏几个像素。
  - COLMAP 的 POINTS2D 只写"某个 3D 点在该帧的观测",一个 3D 点在一帧内最多一条观测,
    与 COLMAP 自身产出的模型保持一致(否则 track 与 point3D_ids 会对不上)。
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import shutil
import struct
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# COLMAP 数据结构与读写(与官方 scripts/python/read_write_model.py 保持一致)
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
    0: CameraModel(model_id=0, model_name="SIMPLE_PINHOLE", num_params=3),
    1: CameraModel(model_id=1, model_name="PINHOLE", num_params=4),
    2: CameraModel(model_id=2, model_name="SIMPLE_RADIAL", num_params=4),
    3: CameraModel(model_id=3, model_name="RADIAL", num_params=5),
    4: CameraModel(model_id=4, model_name="OPENCV", num_params=8),
}
CAMERA_MODEL_IDS = {v.model_name: v.model_id for v in CAMERA_MODELS.values()}
PINHOLE = CAMERA_MODELS[1]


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


def _write_next_bytes(fid, data, format_char_sequence, endian_character="<"):
    if isinstance(data, (list, tuple, np.ndarray)):
        data = list(data)
    else:
        data = [data]
    fmt = endian_character + format_char_sequence
    fid.write(struct.pack(fmt, *data))


def write_cameras_text(cameras, path):
    with open(path, "w") as fid:
        fid.write("# Camera list with one line of data per camera:\n")
        fid.write("#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        fid.write(f"# Number of cameras: {len(cameras)}\n")
        for _, cam in cameras.items():
            model = cam.model.model_name
            fid.write(
                " ".join(
                    [str(cam.id), model, str(cam.width), str(cam.height)]
                    + [repr(float(p)) for p in cam.params]
                )
                + "\n"
            )


def write_cameras_binary(cameras, path):
    with open(path, "wb") as fid:
        _write_next_bytes(fid, len(cameras), "Q")
        for _, cam in cameras.items():
            _write_next_bytes(fid, cam.id, "i")
            _write_next_bytes(fid, cam.model.model_id, "i")
            _write_next_bytes(fid, cam.width, "Q")
            _write_next_bytes(fid, cam.height, "Q")
            _write_next_bytes(fid, cam.params, "d" * len(cam.params))


def write_images_text(images, path):
    with open(path, "w") as fid:
        fid.write("# Image list with two lines of data per image:\n")
        fid.write("#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n")
        fid.write("#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        fid.write(f"# Number of images: {len(images)}\n")
        for _, im in images.items():
            fid.write(
                " ".join(
                    [str(im.id)]
                    + [repr(float(v)) for v in im.qvec]
                    + [repr(float(v)) for v in im.tvec]
                    + [str(im.camera_id), im.name]
                )
                + "\n"
            )
            # COLMAP 文本格式要求一张图的所有 POINTS2D 三元组写在同一行
            triples = [
                f"{xy[0]:.2f} {xy[1]:.2f} {int(pid)}"
                for xy, pid in zip(im.xys, im.point3D_ids)
            ]
            fid.write(" ".join(triples) + "\n")


def write_images_binary(images, path):
    with open(path, "wb") as fid:
        _write_next_bytes(fid, len(images), "Q")
        for _, im in images.items():
            _write_next_bytes(fid, im.id, "i")
            _write_next_bytes(fid, im.qvec, "dddd")
            _write_next_bytes(fid, im.tvec, "ddd")
            _write_next_bytes(fid, im.camera_id, "i")
            # 文件名可能是中文(多字节 UTF-8),按原始字节写,别按字符写
            fid.write(im.name.encode("utf-8"))
            fid.write(b"\x00")
            _write_next_bytes(fid, len(im.point3D_ids), "Q")
            for xy, pid in zip(im.xys, im.point3D_ids):
                # COLMAP 二进制格式: double x, double y, int64 point3D_id
                _write_next_bytes(fid, [float(xy[0]), float(xy[1]), int(pid)], "ddq")


def write_points3D_text(points3D, path):
    with open(path, "w") as fid:
        fid.write("# 3D point list with one line of data per point:\n")
        fid.write(
            "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, "
            "TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
        )
        fid.write(f"# Number of points: {len(points3D)}\n")
        for _, pt in points3D.items():
            fid.write(
                " ".join(
                    [str(pt.id)]
                    + [repr(float(v)) for v in pt.xyz]
                    + [str(int(v)) for v in pt.rgb]
                    + [repr(float(pt.error))]
                )
                + " "
            )
            fid.write(
                " ".join(
                    f"{int(iid)} {int(idx)}" for iid, idx in zip(pt.image_ids, pt.point2D_idxs)
                )
            )
            fid.write("\n")


def write_points3D_binary(points3D, path):
    with open(path, "wb") as fid:
        _write_next_bytes(fid, len(points3D), "Q")
        for _, pt in points3D.items():
            _write_next_bytes(fid, pt.id, "Q")
            _write_next_bytes(fid, pt.xyz, "ddd")
            _write_next_bytes(fid, [int(v) for v in pt.rgb], "BBB")
            _write_next_bytes(fid, float(pt.error), "d")
            track_length = len(pt.image_ids)
            _write_next_bytes(fid, track_length, "Q")
            for iid, idx in zip(pt.image_ids, pt.point2D_idxs):
                _write_next_bytes(fid, int(iid), "i")
                _write_next_bytes(fid, int(idx), "i")


# ---------------------------------------------------------------------------
# VGGT 预处理几何(复现 vggt_omega/utils/load_fn.py)
# ---------------------------------------------------------------------------
def vggt_preprocess_geometry(width, height, image_resolution=512, patch_size=16):
    """复现 demo 的裁剪 + balanced 目标尺寸,返回裁剪框与目标尺寸。

    返回 dict: crop_x0, crop_y0, crop_w, crop_h, target_w, target_h
    """
    aspect = height / max(width, 1)
    if aspect < 0.5:
        crop_w = min(width, max(1, int(round(height / 0.5))))
        crop_h = height
        crop_x0 = max((width - crop_w) // 2, 0)
        crop_y0 = 0
    elif aspect > 2.0:
        crop_h = min(height, max(1, int(round(width * 2.0))))
        crop_w = width
        crop_x0 = 0
        crop_y0 = max((height - crop_h) // 2, 0)
    else:
        crop_w, crop_h = width, height
        crop_x0 = crop_y0 = 0

    token_number = (image_resolution // patch_size) ** 2
    w_patches = np.sqrt(token_number / aspect)
    h_patches = token_number / w_patches
    w_patches = max(1, int(np.round(w_patches)))
    h_patches = max(1, int(np.round(h_patches)))
    return {
        "crop_x0": crop_x0,
        "crop_y0": crop_y0,
        "crop_w": crop_w,
        "crop_h": crop_h,
        "target_w": w_patches * patch_size,
        "target_h": h_patches * patch_size,
    }


def scale_intrinsics(K_vggt, geom):
    """把 VGGT 分辨率下的内参换算到原图分辨率。

    VGGT 像素 (u,v) → 原图像素:
        u_o = crop_x0 + (u + 0.5) * crop_w / target_w - 0.5
        v_o = crop_y0 + (v + 0.5) * crop_h / target_h - 0.5
    内参按同一仿射变换缩放。
    """
    ax = geom["crop_w"] / geom["target_w"]
    ay = geom["crop_h"] / geom["target_h"]
    fx, fy = K_vggt[0, 0], K_vggt[1, 1]
    cx, cy = K_vggt[0, 2], K_vggt[1, 2]
    return np.array(
        [
            [fx * ax, 0.0, geom["crop_x0"] + (cx + 0.5) * ax - 0.5],
            [0.0, fy * ay, geom["crop_y0"] + (cy + 0.5) * ay - 0.5],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# 点云融合
# ---------------------------------------------------------------------------
def _voxel_keys(xyz, voxel_size):
    """把坐标打成 int64 体素 key(单 key 可比较,便于 np.unique)。"""
    k = np.floor(xyz / voxel_size).astype(np.int64)
    off = 1 << 20
    return (k[:, 0] + off) * (1 << 42) + (k[:, 1] + off) * (1 << 21) + (k[:, 2] + off)


def build_point_cloud(
    points,
    colors,
    confs,
    frames,
    uos,
    vos,
    K_list,
    E_list,
    voxel_size,
    max_reproj_err,
    min_track_len,
):
    """多帧点云融合 + track 构建 + 重投影误差过滤。

    points/colors/confs/frames: 所有采样观测拼在一起的扁平数组
    uos/vos: 观测在原图分辨率下的像素坐标
    返回 (xyz, rgb, gid, gid2ptid, kept_obs_mask, stats)
    """
    n_obs = len(points)
    keys = _voxel_keys(points, voxel_size)
    uniq, gid = np.unique(keys, return_inverse=True)
    gid = gid.astype(np.int64)
    n_groups = len(uniq)
    print(f"  体素融合: {n_obs} 观测 → {n_groups} 个体素 (voxel={voxel_size:.4f})")

    # 每组代表点: 按 confidence 加权平均
    w = np.maximum(confs, 1e-6)
    gsum = np.zeros((n_groups, 3))
    for d in range(3):
        gsum[:, d] = np.bincount(gid, weights=points[:, d] * w, minlength=n_groups)
    wsum = np.bincount(gid, weights=w, minlength=n_groups)
    xyz = gsum / wsum[:, None]

    gcol = np.zeros((n_groups, 3))
    for d in range(3):
        gcol[:, d] = np.bincount(gid, weights=colors[:, d] * w, minlength=n_groups)
    rgb = np.clip(gcol / wsum[:, None], 0, 255).astype(np.uint8)

    # 每组每帧只保留 confidence 最高的一条观测(和 COLMAP 的 track 约定一致)
    order = np.lexsort((-confs, frames, gid))
    gid_s, frame_s = gid[order], frames[order]
    keep_mask = np.ones(len(order), dtype=bool)
    keep_mask[1:] = (gid_s[1:] != gid_s[:-1]) | (frame_s[1:] != frame_s[:-1])
    obs_idx = order[keep_mask]
    gid_k = gid[obs_idx]
    frame_k = frames[obs_idx]

    # 统计每组的观测帧数
    track_len = np.bincount(gid_k, minlength=n_groups)

    # 重投影误差: 把组代表点投影回各观测帧
    err = np.zeros(n_obs, dtype=np.float64)
    for s in np.unique(frame_k):
        sel = frame_k == s
        gi = gid_k[sel]
        oi = obs_idx[sel]
        R = E_list[s][:3, :3]
        t = E_list[s][:3, 3]
        cam = xyz[gi] @ R.T + t
        z = np.where(np.abs(cam[:, 2]) < 1e-8, 1e-8, cam[:, 2])
        u = K_list[s][0, 0] * cam[:, 0] / z + K_list[s][0, 2]
        v = K_list[s][1, 1] * cam[:, 1] / z + K_list[s][1, 2]
        err[oi] = np.hypot(u - uos[oi], v - vos[oi])

    # 每个体素的误差取其观测误差均值
    grp_err_sum = np.bincount(gid_k, weights=err[obs_idx], minlength=n_groups)
    grp_err = grp_err_sum / np.maximum(track_len, 1)

    good = (track_len >= min_track_len) & (grp_err <= max_reproj_err)
    gid2ptid = np.full(n_groups, -1, dtype=np.int64)
    gid2ptid[good] = np.arange(int(good.sum()), dtype=np.int64) + 1  # COLMAP id 从 1 开始

    kept_obs = np.zeros(n_obs, dtype=bool)
    kept_obs[obs_idx[good[gid_k]]] = True

    stats = {
        "n_obs": n_obs,
        "n_groups": n_groups,
        "n_points": int(good.sum()),
        "track_len_mean": float(track_len[good].mean()) if good.any() else 0.0,
        "reproj_err_mean": float(grp_err[good].mean()) if good.any() else 0.0,
        "reproj_err_p95": float(np.percentile(grp_err[good], 95)) if good.any() else 0.0,
        "dropped_by_track": int((track_len < min_track_len).sum()),
        "dropped_by_err": int(((track_len >= min_track_len) & ~good).sum()),
    }
    return xyz, rgb, gid, gid2ptid, kept_obs, grp_err, stats


def write_ply(path, xyz, rgb):
    """写 ASCII PLY,方便直接拖进 viewer 检查。"""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(xyz)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(xyz, rgb):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]} {c[1]} {c[2]}\n")


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="把 VGGT-Ω 的 predictions.npz 转成 COLMAP sparse model"
    )
    ap.add_argument("--npz", required=True, help="predictions.npz 路径")
    ap.add_argument(
        "--images-dir",
        default=None,
        help="原图目录(必须与 npz 的帧顺序一致:sorted(listdir) 的顺序)",
    )
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--image-resolution", type=int, default=512, help="demo 用的 image_resolution")
    ap.add_argument("--patch-size", type=int, default=16)
    ap.add_argument(
        "--orig-width", type=int, default=None, help="原图宽(读不到原图时手动指定)"
    )
    ap.add_argument("--orig-height", type=int, default=None)
    ap.add_argument(
        "--pixel-stride",
        type=int,
        default=12,
        help="原图分辨率下的采样步长(越小点越密,images.txt 越大)",
    )
    ap.add_argument(
        "--conf-thresh", type=float, default=3.0, help="depth_conf 阈值"
    )
    ap.add_argument(
        "--voxel-size",
        type=float,
        default=None,
        help="融合体素边长(默认按点云尺度自动估计)",
    )
    ap.add_argument(
        "--dedup-images",
        action="store_true",
        help="丢掉像素级完全重复的帧(默认保留,忠实于输入)",
    )
    ap.add_argument(
        "--max-reproj-err", type=float, default=4.0, help="重投影误差上限(原图像素)"
    )
    ap.add_argument("--min-track-len", type=int, default=2, help="每个 3D 点最少观测帧数")
    ap.add_argument(
        "--camera-mode",
        choices=["shared", "per_frame"],
        default="per_frame",
        help="per_frame=每帧一台相机(默认,VGGT 每帧内参有微小差异,共享会引入 "
        "~1px 系统误差);shared=所有帧共用一台平均相机",
    )
    ap.add_argument(
        "--copy-images",
        action="store_true",
        help="把原图复制到 <out>/images/(默认建软链接)",
    )
    ap.add_argument("--no-ply", action="store_true", help="不导出 points3D.ply")
    ap.add_argument(
        "--ascii-names",
        action="store_true",
        help="模型里用 ASCII 文件名(000001.jpg),原名记在 <out>/name_mapping.json。"
        "名字含空格/中文时必加:txt 格式会截断,官方 python loader 会崩",
    )
    ap.add_argument(
        "--cameras-json",
        default=None,
        help="同时导出 gsclean 用的 cameras.json(rotation 是 c2w,带真实 cx/cy)",
    )
    args = ap.parse_args()

    t0 = time.time()
    print(f"读取 {args.npz}")
    with np.load(args.npz) as npz:
        extrinsic = npz["extrinsic"].astype(np.float64)
        intrinsic = npz["intrinsic"].astype(np.float64)
        depth = npz["depth"]
        depth_conf = npz["depth_conf"].astype(np.float64)
        images = npz["images"].astype(np.float32)
        world_points = npz["world_points_from_depth"].astype(np.float64)

    n_frames, vh, vw = depth_conf.shape
    n_frames_orig = n_frames
    print(f"  帧数 {n_frames}, VGGT 分辨率 {vw}x{vh}")

    # --- 重复帧检测(像素级完全相同的帧)---
    flat = images.reshape(n_frames, -1)
    groups = []
    for s in range(n_frames):
        for g in groups:
            if np.array_equal(flat[s], flat[g[0]]):
                g.append(s)
                break
        else:
            groups.append([s])
    dup_groups = [g for g in groups if len(g) > 1]
    if dup_groups:
        print(
            f"  警告: {n_frames_orig} 帧里只有 {len(groups)} 帧唯一, "
            f"存在 {len(dup_groups)} 组像素级重复:"
        )
        for g in dup_groups:
            print(f"        帧 {g} 完全相同")
    src_index = list(range(n_frames))
    if args.dedup_images and dup_groups:
        src_index = [g[0] for g in groups]
        print(f"  --dedup-images: 保留 {len(src_index)} 帧")
    keep = np.array(src_index, dtype=np.int64)
    extrinsic = extrinsic[keep]
    intrinsic = intrinsic[keep]
    depth = depth[keep]
    depth_conf = depth_conf[keep]
    images = images[keep]
    world_points = world_points[keep]
    n_frames = len(keep)

    # --- 帧名映射: demo 用 sorted(glob(images/*)),与 sorted(listdir) 同序 ---
    names = None
    orig_w = args.orig_width
    orig_h = args.orig_height
    if args.images_dir:
        if not os.path.isdir(args.images_dir):
            print(f"错误: --images-dir 不存在: {args.images_dir}", file=sys.stderr)
            return 1
        entries = sorted(e for e in os.listdir(args.images_dir) if not e.startswith("."))
        if len(entries) != n_frames_orig:
            print(
                f"错误: images 目录有 {len(entries)} 个文件,npz 有 {n_frames_orig} 帧,不匹配",
                file=sys.stderr,
            )
            return 1
        names = [entries[i] for i in src_index]
        if orig_w is None or orig_h is None:
            try:
                from PIL import Image as PILImage

                with PILImage.open(os.path.join(args.images_dir, entries[0])) as im:
                    orig_w, orig_h = im.size
            except Exception as exc:  # 读不到就用 npz 分辨率
                print(f"  警告: 读不到原图尺寸({exc}),回退到 VGGT 分辨率")
                orig_w = orig_h = None

    # --- 文件名兼容性 ---
    # COLMAP 的 .txt 格式按空白分词取文件名 → 名字里有空格会被截断;
    # 官方 read_write_model.py / 3DGS 的 colmap_loader.py 逐字节 decode → 中文名会崩。
    # 所以提供 --ascii-names:模型里用 ASCII 名,原名记在 name_mapping.json。
    src_names = names
    if names and args.ascii_names:
        ext = os.path.splitext(names[0])[1] or ".jpg"
        ascii_names = [f"{i + 1:06d}{ext}" for i in range(len(names))]
        mapping = {new: old for new, old in zip(ascii_names, names)}
        map_path = os.path.join(args.out, "name_mapping.json")
        os.makedirs(args.out, exist_ok=True)
        with open(map_path, "w") as f:
            json.dump(mapping, f, ensure_ascii=False, indent=2)
        print(f"  --ascii-names: 模型里用 ASCII 名,原名映射见 {map_path}")
        names = ascii_names
    elif names:
        bad = [n for n in names if " " in n or not n.isascii()]
        if bad:
            print(
                f"  [!] 警告: {len(bad)} 个文件名含空格或非 ASCII 字符,例如 {bad[0]!r}。"
            )
            print(
                "      .bin 模型没问题(COLMAP 自己能读),但 .txt 格式会把名字在空格处截断,"
                "官方 read_write_model.py / 3DGS 的 colmap_loader.py 逐字节 decode 会直接崩。"
            )
            print("      要喂给 3DGS 训练请加 --ascii-names。")

    # --- 内参换算 ---
    if orig_w is None:
        orig_w, orig_h = vw, vh
        geom = {
            "crop_x0": 0,
            "crop_y0": 0,
            "crop_w": vw,
            "crop_h": vh,
            "target_w": vw,
            "target_h": vh,
        }
        rebuild_images = names is None
    else:
        geom = vggt_preprocess_geometry(
            orig_w, orig_h, args.image_resolution, args.patch_size
        )
        rebuild_images = False
        if geom["target_w"] != vw or geom["target_h"] != vh:
            print(
                f"  警告: 复现的目标尺寸 {geom['target_w']}x{geom['target_h']} "
                f"与 npz 的 {vw}x{vh} 不一致,内参换算可能有偏差"
            )

    K_list = [scale_intrinsics(intrinsic[s], geom) for s in range(n_frames)]
    E_list = [extrinsic[s] for s in range(n_frames)]
    print(
        f"  原图分辨率 {orig_w}x{orig_h}; "
        f"fx={K_list[0][0, 0]:.1f} fy={K_list[0][1, 1]:.1f} "
        f"cx={K_list[0][0, 2]:.1f} cy={K_list[0][1, 2]:.1f}"
    )

    # --- 采样 ---
    ax = geom["crop_w"] / geom["target_w"]
    ay = geom["crop_h"] / geom["target_h"]
    sv = max(1, int(round(args.pixel_stride / ax)))
    print(f"  采样步长: 原图 {args.pixel_stride}px ≈ VGGT {sv}px")

    v_idx = np.arange(0, vh, sv)
    u_idx = np.arange(0, vw, sv)
    VV, UU = np.meshgrid(v_idx, u_idx, indexing="ij")
    UU, VV = UU.ravel(), VV.ravel()

    all_pts, all_cols, all_confs, all_frames = [], [], [], []
    all_u, all_v = [], []
    for s in range(n_frames):
        conf = depth_conf[s][VV, UU]
        m = conf >= args.conf_thresh
        if not m.any():
            continue
        pts = world_points[s][VV[m], UU[m], :]
        cols = images[s][:, VV[m], UU[m]].transpose(1, 0) * 255.0
        all_pts.append(pts)
        all_cols.append(cols)
        all_confs.append(conf[m])
        all_frames.append(np.full(int(m.sum()), s, dtype=np.int32))
        # 原图分辨率下的像素坐标
        all_u.append(geom["crop_x0"] + (UU[m] + 0.5) * ax - 0.5)
        all_v.append(geom["crop_y0"] + (VV[m] + 0.5) * ay - 0.5)

    pts = np.concatenate(all_pts)
    cols = np.concatenate(all_cols)
    confs = np.concatenate(all_confs)
    frames = np.concatenate(all_frames)
    uos = np.concatenate(all_u)
    vos = np.concatenate(all_v)
    print(f"  置信度过滤(>={args.conf_thresh}): {len(pts)} 个观测")

    # --- 体素尺寸 ---
    if args.voxel_size is None:
        # 用 p1~p99 的稳健包围盒估计场景尺度,再除以一个经验密度系数。
        # 点云是"从单一视角看到的表面",本质是薄壳,体素过大时点数按 1/voxel^2 塌缩。
        span = np.percentile(pts, 99, axis=0) - np.percentile(pts, 1, axis=0)
        diag = float(np.linalg.norm(span))
        voxel = diag / 4000.0
        print(f"  自动体素边长 {voxel:.6f} (场景稳健尺度 {diag:.3f} / 4000)")
    else:
        voxel = args.voxel_size
        print(f"  指定体素边长 {voxel:.6f}")

    xyz, rgb, gid, gid2ptid, kept_obs, grp_err, stats = build_point_cloud(
        pts, cols, confs, frames, uos, vos, K_list, E_list,
        voxel, args.max_reproj_err, args.min_track_len,
    )
    print(
        f"  保留 3D 点 {stats['n_points']} "
        f"(track 均值 {stats['track_len_mean']:.2f}, "
        f"重投影误差均值 {stats['reproj_err_mean']:.2f}px / p95 {stats['reproj_err_p95']:.2f}px)"
    )
    print(
        f"  过滤: track<{args.min_track_len} 丢 {stats['dropped_by_track']}, "
        f"误差过大丢 {stats['dropped_by_err']}"
    )

    # 融合率过低 = 这批输入很可能不是同一场景的连续视角
    if stats["n_obs"] > 0:
        merge_ratio = stats["n_groups"] / stats["n_obs"]
        if merge_ratio > 0.9 and stats["track_len_mean"] < 2.5:
            print(
                f"\n  [!] 警告: 几乎没发生跨帧融合(体素数/观测数 = {merge_ratio:.3f}, "
                f"平均 track {stats['track_len_mean']:.2f})。"
            )
            print(
                "      通常说明这批图不是同一场景的连续视角(比如不同部位的特写、"
                "朝向差别很大的照片)。"
            )
            print(
                "      VGGT 前馈模型假设输入是同一场景的多个视角;此时跨帧深度/位姿不自洽,"
                "融合出来的 COLMAP 模型没有几何意义。"
            )
            print(
                "      如果你想要的是「每张图各自一份深度点云」,加 --min-track-len 1;"
                "如果想重建整体,建议用同一圈机位的连续素材,或直接跑 COLMAP 的"
                "feature_extractor + exhaustive_matcher + mapper。"
            )

    # --- 构建 COLMAP image / point3D ---
    # 每帧: 保留的观测按 (v,u) 排序,index 即 POINT2D_IDX
    out_images = []
    obs_ptid = np.full(len(pts), -1, dtype=np.int64)
    obs_ptid[kept_obs] = gid2ptid[gid[kept_obs]]

    image_ids = {}
    for s in range(n_frames):
        sel = np.where(kept_obs & (frames == s))[0]
        order = np.lexsort((uos[sel], vos[sel]))
        sel = sel[order]
        xys = np.stack([uos[sel], vos[sel]], axis=1)
        pid = obs_ptid[sel]
        image_ids[s] = (sel, pid)

    # track: 每个点 → [(image_id, point2D_idx)]
    tracks = collections.defaultdict(list)
    for s in range(n_frames):
        sel, pid = image_ids[s]
        for local_idx, (obs, p) in enumerate(zip(sel, pid)):
            tracks[int(p)].append((s + 1, local_idx))

    # --- 相机 ---
    cameras = {}
    if args.camera_mode == "shared":
        K_avg = np.mean(np.stack(K_list), axis=0)
        cam = Camera(
            id=1,
            model=PINHOLE,
            width=orig_w,
            height=orig_h,
            params=np.array([K_avg[0, 0], K_avg[1, 1], K_avg[0, 2], K_avg[1, 2]]),
        )
        cameras[cam.id] = cam
        cam_of_frame = {s: 1 for s in range(n_frames)}
    else:
        for s in range(n_frames):
            K = K_list[s]
            cam = Camera(
                id=s + 1,
                model=PINHOLE,
                width=orig_w,
                height=orig_h,
                params=np.array([K[0, 0], K[1, 1], K[0, 2], K[1, 2]]),
            )
            cameras[cam.id] = cam
        cam_of_frame = {s: s + 1 for s in range(n_frames)}

    # --- image 记录 ---
    images_out = {}
    for s in range(n_frames):
        R = E_list[s][:3, :3]
        t = E_list[s][:3, 3]
        q = rotmat2qvec(R)
        sel, pid = image_ids[s]
        xys = np.stack([uos[sel], vos[sel]], axis=1) if len(sel) else np.zeros((0, 2))
        name = names[s] if names else f"frame_{s:06d}.png"
        im = Image(
            id=s + 1,
            qvec=q,
            tvec=t,
            camera_id=cam_of_frame[s],
            name=name,
            xys=xys,
            point3D_ids=pid,
        )
        images_out[im.id] = im

    # --- point3D 记录 ---
    points_out = {}
    good_gid = np.where(gid2ptid > 0)[0]
    for g in good_gid:
        pid = int(gid2ptid[g])
        tr = tracks.get(pid, [])
        image_ids_l = [t[0] for t in tr]
        idxs_l = [t[1] for t in tr]
        pt = Point3D(
            id=pid,
            xyz=xyz[g],
            rgb=rgb[g],
            error=float(grp_err[g]),
            image_ids=image_ids_l,
            point2D_idxs=idxs_l,
        )
        points_out[pt.id] = pt

    # --- 写盘 ---
    sparse_dir = os.path.join(args.out, "sparse", "0")
    os.makedirs(sparse_dir, exist_ok=True)
    write_cameras_text(cameras, os.path.join(sparse_dir, "cameras.txt"))
    write_cameras_binary(cameras, os.path.join(sparse_dir, "cameras.bin"))
    write_images_text(images_out, os.path.join(sparse_dir, "images.txt"))
    write_images_binary(images_out, os.path.join(sparse_dir, "images.bin"))
    write_points3D_text(points_out, os.path.join(sparse_dir, "points3D.txt"))
    write_points3D_binary(points_out, os.path.join(sparse_dir, "points3D.bin"))

    # --- cameras.json(gsclean 的 mask 清洗流水线要这个格式)---
    if args.cameras_json:
        cam_entries = []
        for im in images_out.values():
            cam = cameras[im.camera_id]
            R_w2c = qvec2rotmat(im.qvec)
            R_c2w = R_w2c.T
            C = -R_c2w @ im.tvec
            cam_entries.append(
                {
                    "id": im.id,
                    "img_name": im.name,
                    "width": int(cam.width),
                    "height": int(cam.height),
                    "position": C.tolist(),
                    "rotation": R_c2w.tolist(),
                    "fx": float(cam.params[0]),
                    "fy": float(cam.params[1]),
                    "cx": float(cam.params[2]),
                    "cy": float(cam.params[3]),
                }
            )
        os.makedirs(os.path.dirname(os.path.abspath(args.cameras_json)) or ".", exist_ok=True)
        with open(args.cameras_json, "w") as f:
            json.dump(cam_entries, f, indent=2)
        print(f"  cameras.json: {args.cameras_json} ({len(cam_entries)} 个相机)")

    # --- images/ ---
    out_img_dir = os.path.join(args.out, "images")
    os.makedirs(out_img_dir, exist_ok=True)
    if names:
        for s, nm in enumerate(names):
            dst = os.path.join(out_img_dir, nm)
            if os.path.exists(dst) or os.path.islink(dst):
                continue
            src = os.path.join(args.images_dir, src_names[s])
            if args.copy_images:
                shutil.copy2(src, dst)
            else:
                os.symlink(os.path.abspath(src), dst)
    elif rebuild_images:
        # 读不到原图: 从 npz 重建预处理图(与内参严格一致)
        from PIL import Image as PILImage

        for s in range(n_frames):
            arr = np.clip(images[s].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            PILImage.fromarray(arr).save(
                os.path.join(out_img_dir, f"frame_{s:06d}.png")
            )

    if not args.no_ply:
        write_ply(
            os.path.join(args.out, "points3D.ply"),
            np.stack([xyz[g] for g in good_gid]),
            np.stack([rgb[g] for g in good_gid]),
        )

    # --- 汇总 ---
    centers = np.stack(
        [-E_list[s][:3, :3].T @ E_list[s][:3, 3] for s in range(n_frames)]
    )
    extent = centers.max(0) - centers.min(0)
    print("\n=== 汇总 ===")
    print(f"  相机: {len(cameras)} 台, 图像 {len(images_out)} 张")
    print(f"  3D 点: {len(points_out)}")
    print(f"  相机中心跨度: {np.round(extent, 4)} (VGGT 尺度)")
    print(f"  点云包围盒: {np.round(np.stack([xyz[g] for g in good_gid]).min(0), 3)} "
          f"~ {np.round(np.stack([xyz[g] for g in good_gid]).max(0), 3)}")
    print(f"  输出: {sparse_dir}")
    print(f"  耗时 {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
