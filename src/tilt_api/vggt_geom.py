"""VGGT 预处理几何:**补边感知 + 每帧自己的分辨率**。

## 为什么需要这个模块

`gsclean/vggt_npz_source.py` 的 `scale_intrinsics()` 把 npz 里的内参
(它是**画布**像素坐标)按 `target_w/target_h` 直接换算到原图,漏掉了
`vggt_omega/utils/load_fn.py` 里 `_pad_images_to_common_size()` 补的边,
而且所有帧共用**第 1 帧**的分辨率。

VGGT 的 balanced 模式是这样处理每帧的:

    1. `_crop_to_supported_aspect_ratio()` 极端长宽比先中心裁
    2. `_balanced_target_shape()`  按裁剪后的长宽比算 target_w × target_h
    3. `_pad_images_to_common_size()` 各帧 pad 到同一个画布(居中补边)
    4. 模型的相机头在**画布**上预测内参

第 3 步只在**各帧长宽比不一致**时才发生,而它一旦发生:

* 竖图(长宽比 > 1)左右补边 ⇒ 主点 cx 被平移 `(canvas_w - target_w)/2 × ax`
  (1280×1707 的竖图上约 **206 px**,是图宽的 16%)
* 某一帧分辨率和别的不一样(比如 1366×1024 混在 1280×1707 里)⇒ 那一帧的
  内参、掩码尺寸全部对不上

后果:掩码选点(`clean_points.py` 用 cameras.json 把 3D 点投回原图再查掩码)
会把**杆旁边的东西**当成杆选进来 —— 实测 55test 里选到的是桌面,
「杆点云」变成一张躺在地面上的平板,倾斜角自然是 80°~90°。

本模块按 load_fn.py 的真实流程重算几何,给出每帧正确的
(width, height, fx, fy, cx, cy),不改动 gsclean 任何文件。
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# load_fn.py 的几何复刻
# ---------------------------------------------------------------------------
def crop_to_supported_aspect_ratio(
    width: int, height: int, min_aspect: float = 0.5, max_aspect: float = 2.0
) -> Tuple[int, int, int, int]:
    """极端长宽比先中心裁,返回 (x0, y0, w, h)。和 load_fn 一致。"""
    aspect = height / max(width, 1)
    if aspect < min_aspect:
        crop_w = min(width, max(1, int(round(height / min_aspect))))
        left = max((width - crop_w) // 2, 0)
        return left, 0, crop_w, height
    if aspect > max_aspect:
        crop_h = min(height, max(1, int(round(width * max_aspect))))
        top = max((height - crop_h) // 2, 0)
        return 0, top, width, crop_h
    return 0, 0, width, height


def balanced_target_shape(
    aspect: float, image_resolution: int = 512, patch_size: int = 16
) -> Tuple[int, int]:
    """balanced 模式的目标尺寸,返回 (target_w, target_h)。"""
    token_number = (image_resolution // patch_size) ** 2
    w_patches = math.sqrt(token_number / max(aspect, 1e-9))
    h_patches = token_number / max(w_patches, 1e-9)
    w_patches = max(1, int(round(w_patches)))
    h_patches = max(1, int(round(h_patches)))
    return w_patches * patch_size, h_patches * patch_size


def canvas_geometry(
    sizes: Sequence[Tuple[int, int]],
    image_resolution: int = 512,
    patch_size: int = 16,
) -> dict:
    """按各帧自己的分辨率算画布和每帧的裁剪/目标/补边。

    sizes: [(W, H), ...],顺序就是 npz 的帧序。
    返回 {"canvas": (cw, ch), "frames": [ {...}, ... ]}
    """
    frames = []
    for (w, h) in sizes:
        x0, y0, cw, ch = crop_to_supported_aspect_ratio(int(w), int(h))
        tw, th = balanced_target_shape(ch / max(cw, 1), image_resolution, patch_size)
        frames.append({
            "orig_w": int(w), "orig_h": int(h),
            "crop_x0": x0, "crop_y0": y0, "crop_w": cw, "crop_h": ch,
            "target_w": tw, "target_h": th,
        })
    canvas_w = max(f["target_w"] for f in frames) if frames else 0
    canvas_h = max(f["target_h"] for f in frames) if frames else 0
    for f in frames:
        # _pad_images_to_common_size 是居中补边:pad_top = h_padding // 2
        f["pad_l"] = (canvas_w - f["target_w"]) // 2
        f["pad_t"] = (canvas_h - f["target_h"]) // 2
        f["ax"] = f["crop_w"] / f["target_w"]
        f["ay"] = f["crop_h"] / f["target_h"]
    return {"canvas": (canvas_w, canvas_h), "frames": frames}


# ---------------------------------------------------------------------------
# cameras.json
# ---------------------------------------------------------------------------
def build_cameras(
    npz: dict,
    names: Optional[Sequence[str]] = None,
    sizes: Optional[Sequence[Tuple[int, int]]] = None,
    image_resolution: int = 512,
    patch_size: int = 16,
) -> Tuple[List[dict], dict]:
    """由 npz + 每帧自己的原图尺寸生成**正确**的 cameras.json 内容。

    和 gsclean 的 build_cameras 的区别:
      * 内参换算减掉画布补边(pad_l / pad_t)
      * 每帧用自己的分辨率,不是全部套第 1 帧的
      * 原图尺寸缺省时退回 npz 的画布尺寸(= 退化情形,不会有补边)
    """
    import numpy as np

    E = np.asarray(npz["extrinsic"], dtype=np.float64)
    K = np.asarray(npz["intrinsic"], dtype=np.float64)
    n_frames = len(E)
    vh, vw = np.asarray(npz["depth_conf"]).shape[1:3]

    if names is None:
        names = [f"frame_{s:04d}.png" for s in range(n_frames)]
    if len(names) != n_frames:
        raise ValueError(f"文件名个数 {len(names)} 和 npz 帧数 {n_frames} 不一致")

    if sizes is None or len(sizes) != n_frames:
        # 退化:所有帧都用画布尺寸(等价于没有补边)
        sizes = [(vw, vh)] * n_frames
    geo = canvas_geometry(sizes, image_resolution, patch_size)

    cameras = []
    for s in range(n_frames):
        g = geo["frames"][s]
        R_w2c = E[s][:3, :3]
        t = E[s][:3, 3]
        R_c2w = R_w2c.T
        C = -R_c2w @ t
        fx, fy = float(K[s][0, 0]), float(K[s][1, 1])
        cx, cy = float(K[s][0, 2]), float(K[s][1, 2])
        # 画布像素 → 原图像素:先减补边,再按 crop/target 缩放
        ax, ay = g["ax"], g["ay"]
        cameras.append({
            "id": s + 1,
            "img_name": names[s],
            "width": int(g["orig_w"]),
            "height": int(g["orig_h"]),
            "position": C.tolist(),
            "rotation": R_c2w.tolist(),
            "fx": fx * ax,
            "fy": fy * ay,
            "cx": g["crop_x0"] + (cx - g["pad_l"] + 0.5) * ax - 0.5,
            "cy": g["crop_y0"] + (cy - g["pad_t"] + 0.5) * ay - 0.5,
        })
    info = {
        "canvas": list(geo["canvas"]),
        "npz_canvas": [int(vw), int(vh)],
        "canvas_matches_npz": (int(vw), int(vh)) == tuple(geo["canvas"]),
        "frames": geo["frames"],
    }
    return cameras, info


def camera_up_hint(cameras: Sequence[dict]) -> List[float]:
    """从相机姿态推「上方向」的候选(世界系)。

    VGGT 的世界系 = 第 1 帧相机的坐标系:**+X 右、+Y 下、+Z 前**。
    所以相机的「上」= -R_c2w[:,1](相机 Y 轴朝下)。把所有相机的这个方向平均,
    就得到一个不依赖地面点云的「上」参考 —— 用来给地面法向定正负号。

    ⚠️ gsclean 的 `fit_line.parse_up()` 用的是「法向翻到 +Z 半空间」,
    在这个坐标约定下 +Z 是**相机前方**不是天顶,竖着俯拍的场景会把上方向
    整个翻反(角度变成 180°−θ)。
    """
    import numpy as np

    acc = np.zeros(3)
    n = 0
    for cam in cameras:
        R = np.asarray(cam["rotation"], dtype=np.float64)   # c2w
        up = -R[:, 1]
        norm = float(np.linalg.norm(up))
        if norm < 1e-9:
            continue
        acc += up / norm
        n += 1
    if n == 0:
        return [0.0, 0.0, 1.0]
    norm = float(np.linalg.norm(acc))
    if norm < 1e-9:
        return [0.0, 0.0, 1.0]
    return [float(x) for x in (acc / norm)]


def orient_up(normal, up_hint) -> List[float]:
    """把法向翻到与 up_hint 同侧。"""
    import numpy as np

    n = np.asarray(normal, dtype=float)
    h = np.asarray(up_hint, dtype=float)
    if float(n @ h) < 0:
        n = -n
    return [float(x) for x in n]
