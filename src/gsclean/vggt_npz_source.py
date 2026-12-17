"""从 VGGT 的 predictions.npz 直接生成 gsclean 需要的 (cameras.json, 点云 PLY)。

为什么要绕开 COLMAP
--------------------
gsclean 的清洗流水线只用到两样东西:**点云** 和 **相机**。
    - clean_points.py 把 3D 点投到各相机,统计 in_mask/visible
    - resize_data.py 只用 cameras.json 里的 width/height 对齐 mask 尺寸
COLMAP 模型只是 cameras.json 的一个来源,它的 track / 三角化结果从来不参与打分
(只在 clean_points.py --output_model 时用来重建观测关系)。
所以 npz → COLMAP → 清洗 这一步中间产物完全可以省掉。

npz 里有什么
------------
    extrinsic            (S,3,4)  world-to-camera,OpenCV 约定(x 右 y 下 z 前)
    intrinsic            (S,3,3)  **预处理分辨率**(如 592x448)下的内参,主点恒为 W/2,H/2
    depth                (S,H,W,1)
    depth_conf           (S,H,W)  置信度,下限 1.0
    images               (S,3,H,W) 预处理后的 RGB,float32 [0,1]
    world_points_from_depth (S,H,W,3) 世界坐标,float64

npz 里**没有文件名**,原图分辨率也要另外给(--images_dir 或 --orig_width/--orig_height)。

几何函数的出处
--------------
vggt_preprocess_geometry / scale_intrinsics 是从
    vggt/tools/vggt_to_colmap.py:214 / :249
逐字复制过来的(那边才是源头)。**改这里必须同步改那边**;
check_roundtrip() 会在运行时验证这套几何是否还和 npz 自洽,漂移会直接报错。
"""
from __future__ import annotations

import os

import numpy as np

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


# ---------------------------------------------------------------------------
# VGGT 预处理几何(复现 vggt_omega/utils/load_fn.py)
# ---------------------------------------------------------------------------
def vggt_preprocess_geometry(width, height, image_resolution=512, patch_size=16):
    """复现 demo 的裁剪 + balanced 目标尺寸,返回裁剪框与目标尺寸。

    返回 dict: crop_x0, crop_y0, crop_w, crop_h, target_w, target_h

    来源: vggt/tools/vggt_to_colmap.py:214 —— 改这里要同步改那边。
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

    来源: vggt/tools/vggt_to_colmap.py:249 —— 改这里要同步改那边。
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
# 读取
# ---------------------------------------------------------------------------
def load_npz(path):
    """读 VGGT 的 predictions.npz,只取需要的字段。"""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"找不到 npz: {path}")
    need = ("extrinsic", "intrinsic", "depth_conf", "images", "world_points_from_depth")
    with np.load(path) as z:
        missing = [k for k in need if k not in z]
        if missing:
            raise KeyError(f"{path} 里缺少字段: {missing}")
        out = {
            "extrinsic": z["extrinsic"].astype(np.float64),
            "intrinsic": z["intrinsic"].astype(np.float64),
            "depth_conf": z["depth_conf"].astype(np.float64),
            "images": z["images"].astype(np.float32),
            "world_points_from_depth": z["world_points_from_depth"].astype(np.float64),
        }
        if "depth" in z:
            out["depth"] = z["depth"].astype(np.float32)
    return out


def list_images(images_dir):
    """列出原图目录里的文件(已排序)。

    顺序必须和 npz 的帧序一致:demo 用 sorted(glob(images/*)),
    vggt_to_colmap.py:503 用 sorted(listdir),两者同序 —— 这里照抄后者。
    """
    if not os.path.isdir(images_dir):
        raise FileNotFoundError(f"--images_dir 不存在: {images_dir}")
    return sorted(e for e in os.listdir(images_dir) if not e.startswith("."))


def default_names(n_frames):
    """npz 没有文件名时的兜底命名(和 demo 的 frame_%04d.png 一致)。"""
    return [f"frame_{s:04d}.png" for s in range(n_frames)]


# ---------------------------------------------------------------------------
# 相机
# ---------------------------------------------------------------------------
def build_cameras(
    npz,
    names=None,
    orig_size=None,
    image_resolution=512,
    patch_size=16,
):
    """由 npz 生成 gsclean 的 cameras.json 内容。

    参数:
        npz          load_npz() 的结果
        names        每帧的文件名;None 时用 default_names()
        orig_size    (W, H) 原图尺寸;None 时退回 npz 的预处理分辨率
        image_resolution / patch_size  复现 demo 几何用

    返回 (cameras, geom, info):
        cameras  cameras.json 的条目列表
        geom     用到的裁剪/仿射几何
        info     {"work_size": (W,H), "vggt_size": (vw,vh), "scale": "orig"|"vggt"}

    cameras.json 的约定(和 gsclean 其它脚本一致):
        rotation = **c2w** 旋转(R_w2c.T),position = 相机中心,
        投影时 p_cam = (xyz - C) @ R。
    """
    E = npz["extrinsic"]
    K = npz["intrinsic"]
    n_frames = len(E)
    vh, vw = npz["depth_conf"].shape[1:3]

    if names is None:
        names = default_names(n_frames)
    elif len(names) != n_frames:
        raise ValueError(f"文件名个数 {len(names)} 和 npz 帧数 {n_frames} 不一致")

    if orig_size is not None:
        W, H = int(orig_size[0]), int(orig_size[1])
        geom = vggt_preprocess_geometry(W, H, image_resolution, patch_size)
        work_size = (W, H)
        scale = "orig"
    else:
        # 恒等仿射:VGGT 像素坐标原样保留
        geom = {
            "crop_x0": 0,
            "crop_y0": 0,
            "crop_w": vw,
            "crop_h": vh,
            "target_w": vw,
            "target_h": vh,
        }
        work_size = (vw, vh)
        scale = "vggt"

    cameras = []
    for s in range(n_frames):
        R_w2c = E[s][:3, :3]
        t = E[s][:3, 3]
        R_c2w = R_w2c.T
        C = -R_c2w @ t
        K_work = scale_intrinsics(K[s], geom)
        cameras.append(
            {
                "id": s + 1,
                "img_name": names[s],
                "width": int(work_size[0]),
                "height": int(work_size[1]),
                "position": C.tolist(),
                "rotation": R_c2w.tolist(),
                "fx": float(K_work[0, 0]),
                "fy": float(K_work[1, 1]),
                "cx": float(K_work[0, 2]),
                "cy": float(K_work[1, 2]),
            }
        )

    info = {
        "work_size": work_size,
        "vggt_size": (vw, vh),
        "scale": scale,
        "geom": geom,
    }
    return cameras, geom, info


# ---------------------------------------------------------------------------
# 点云
# ---------------------------------------------------------------------------
def _voxel_keys(xyz, voxel_size):
    """把坐标打成 int64 体素 key(单 key 可比较,便于 np.unique)。"""
    k = np.floor(xyz / voxel_size).astype(np.int64)
    off = 1 << 20
    return (k[:, 0] + off) * (1 << 42) + (k[:, 1] + off) * (1 << 21) + (k[:, 2] + off)


def fuse_by_voxel(xyz, rgb, conf, voxel_size):
    """体素融合:每个体素只保留置信度最高的那一条观测。

    voxel_size <= 0 时原样返回(默认行为:逐帧全采,不融合)。
    """
    if voxel_size is None or voxel_size <= 0 or len(xyz) == 0:
        return xyz, rgb, conf
    keys = _voxel_keys(xyz, voxel_size)
    # 按 key 排序,同 key 内按 -conf 排序 → 每组第一个就是置信度最高的
    order = np.lexsort((-conf, keys))
    sorted_keys = keys[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = sorted_keys[1:] != sorted_keys[:-1]
    sel = np.sort(order[first])
    return xyz[sel], rgb[sel], conf[sel]


def sample_points(npz, conf_thresh=2.0, stride=2, voxel_size=0.0):
    """逐帧在 VGGT 网格上采样高置信度点。

    返回 (xyz, rgb, per_frame, stats):
        xyz       (N,3) float64,世界坐标
        rgb       (N,3) uint8
        per_frame 每帧的 {frame, count, xyz, u, v}(u/v 是 VGGT 网格里的整数索引),
                  供 check_roundtrip() 用
        stats     统计信息(点数、包围盒、深度分布等)
    """
    conf_all = npz["depth_conf"]
    imgs = npz["images"]
    wp = npz["world_points_from_depth"]
    n_frames, vh, vw = conf_all.shape
    stride = max(1, int(stride))

    v_idx = np.arange(0, vh, stride)
    u_idx = np.arange(0, vw, stride)
    VV, UU = np.meshgrid(v_idx, u_idx, indexing="ij")

    all_xyz, all_rgb, all_conf = [], [], []
    per_frame = []
    for s in range(n_frames):
        conf = conf_all[s][VV, UU]
        m = conf >= conf_thresh
        if not m.any():
            per_frame.append({"frame": s, "count": 0, "xyz": None, "u": None, "v": None})
            continue
        pts = wp[s][VV[m], UU[m], :]
        cols = imgs[s][:, VV[m], UU[m]].transpose(1, 0) * 255.0
        all_xyz.append(pts)
        all_rgb.append(cols)
        all_conf.append(conf[m])
        per_frame.append(
            {
                "frame": s,
                "count": int(m.sum()),
                "xyz": pts,
                "u": UU[m].astype(np.int64),
                "v": VV[m].astype(np.int64),
            }
        )

    sampled_per_frame = int(VV.size)
    total_sampled = sampled_per_frame * n_frames
    if all_xyz:
        xyz = np.concatenate(all_xyz)
        rgb = np.clip(np.concatenate(all_rgb), 0, 255).astype(np.uint8)
        conf = np.concatenate(all_conf)
    else:
        xyz = np.zeros((0, 3), dtype=np.float64)
        rgb = np.zeros((0, 3), dtype=np.uint8)
        conf = np.zeros((0,), dtype=np.float64)

    n_before = len(xyz)
    xyz, rgb, conf = fuse_by_voxel(xyz, rgb, conf, voxel_size)

    stats = {
        "n_frames": n_frames,
        "stride": stride,
        "conf_thresh": float(conf_thresh),
        "vggt_size": (vw, vh),
        "sampled_total": total_sampled,
        "kept_before_voxel": n_before,
        "kept_total": int(len(xyz)),
        "kept_ratio": (n_before / total_sampled) if total_sampled else 0.0,
        "voxel_size": float(voxel_size or 0.0),
        "per_frame_counts": [pf["count"] for pf in per_frame],
    }
    if len(xyz):
        p1 = np.percentile(xyz, 1, axis=0)
        p99 = np.percentile(xyz, 99, axis=0)
        span = p99 - p1
        stats["bbox_p1"] = p1
        stats["bbox_p99"] = p99
        stats["diag"] = float(np.linalg.norm(span))
    return xyz, rgb, per_frame, stats


# ---------------------------------------------------------------------------
# 自检
# ---------------------------------------------------------------------------
def check_roundtrip(per_frame, cameras, geom, tol_px=0.5):
    """把每帧自己的点投回该帧,比对期望像素坐标。

    期望坐标 = 网格索引按 geom 的仿射换算到工作分辨率:
        u_exp = crop_x0 + (u + 0.5) * crop_w / target_w - 0.5

    这套内参换算和 demo 的反投影是同一个仿射(半像素项相消),
    所以误差应该是浮点级(0.000px)。如果这里变大,说明几何/内参和 npz 对不上。

    返回 {"median_px", "p99_px", "max_px", "n"};max 超过 tol_px 直接抛错。
    """
    ax = geom["crop_w"] / geom["target_w"]
    ay = geom["crop_h"] / geom["target_h"]
    errs = []
    zs = []
    for pf in per_frame:
        if not pf["count"]:
            continue
        cam = cameras[pf["frame"]]
        R = np.asarray(cam["rotation"], dtype=np.float64)
        C = np.asarray(cam["position"], dtype=np.float64)
        # 和 PLY 里存的一样是 float32,这里照做,保证自检覆盖真实数据
        pts = np.asarray(pf["xyz"], dtype=np.float32).astype(np.float64)
        p_c = (pts - C) @ R
        z = p_c[:, 2]
        z_safe = np.where(np.abs(z) < 1e-12, 1e-12, z)
        u = cam["fx"] * p_c[:, 0] / z_safe + cam["cx"]
        v = cam["fy"] * p_c[:, 1] / z_safe + cam["cy"]
        u_exp = geom["crop_x0"] + (pf["u"] + 0.5) * ax - 0.5
        v_exp = geom["crop_y0"] + (pf["v"] + 0.5) * ay - 0.5
        errs.append(np.hypot(u - u_exp, v - v_exp))
        zs.append(z)

    if not errs:
        return {"median_px": 0.0, "p99_px": 0.0, "max_px": 0.0, "n": 0}

    err = np.concatenate(errs)
    z = np.concatenate(zs)
    out = {
        "median_px": float(np.median(err)),
        "p99_px": float(np.percentile(err, 99)),
        "max_px": float(err.max()),
        "n": int(err.size),
        "depth_p5": float(np.percentile(z, 5)),
        "depth_p50": float(np.percentile(z, 50)),
        "depth_p95": float(np.percentile(z, 95)),
    }
    if out["max_px"] > tol_px:
        raise ValueError(
            f"重投影自检失败:最大误差 {out['max_px']:.4f}px > {tol_px}px。"
            "npz 的内参/位姿和复现出来的 VGGT 预处理几何对不上"
            "(检查 --npz_image_resolution / --npz_patch_size 是否和跑 VGGT 时一致)。"
        )
    return out
