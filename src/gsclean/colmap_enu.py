"""由 COLMAP 模型 + GPS 对齐参数生成 **ENU 米制** 的 cameras.json。

为什么需要这个模块
------------------
`clean_points.cameras_from_colmap_model` 给出的是 COLMAP 世界系的相机,
点云还在 COLMAP 的任意尺度里。要把「掩码 + 点云」放到同一个**米制**空间,
必须把相机和点云一起搬到 ENU(东-北-地)米制系。

`gps/alignment.json` 里是一次 Umeyama 7 自由度对齐的结果:

    xyz_meter = scale · R · xyz_colmap + t

- **点**用上式(带 scale);
- **方向向量**不带 scale(旋转只有 R):`d_meter = R · d_colmap`;
- **相机的 c2w 旋转**:`R_c2w_enu = R · R_c2w_colmap`。

⚠️ 相机模型必须用**去畸变**的那份(`distort_free/sparse/0`):
掩码是在去畸变图上标的,和它同分辨率;原始 `sparse/0` 分辨率不同,像素会整体错位。

⚠️ 帧名 ↔ COLMAP 图像名的对应关系**必须显式给**,不能猜:
cabletest 里是 `frame_0000.png` ↔ `000001.jpg`(索引差 1),
不同数据集这个偏移不一样,猜错会导致掩码和相机错配。
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pointcloud_io as pio  # noqa: E402


# ---------------------------------------------------------------------------
# 对齐参数
# ---------------------------------------------------------------------------
def load_alignment(path):
    """读 `gps/alignment.json` → {"scale": float, "R": (3,3), "t": (3,), ...}。

    只保留用得到的字段;原文件里还有 rmse_m / gps_ref_* 等参考信息,
    调用方想看可以自己再读一遍。
    """
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    for key in ("scale", "rotation", "translation"):
        if key not in raw:
            raise KeyError(f"{path} 里缺少字段 {key}")
    return {
        "scale": float(raw["scale"]),
        "R": np.asarray(raw["rotation"], dtype=np.float64).reshape(3, 3),
        "t": np.asarray(raw["translation"], dtype=np.float64).reshape(3),
        "enu_convention": raw.get("enu_convention", ""),
        "rmse_m": raw.get("rmse_m"),
    }


def transform_points(xyz, alignment):
    """COLMAP 世界系 → ENU 米制(带 scale)。"""
    s = alignment["scale"]
    R = alignment["R"]
    t = alignment["t"]
    return (np.asarray(xyz, dtype=np.float64) @ R.T) * s + t


def transform_directions(v, alignment):
    """方向向量 COLMAP → ENU(**不带 scale**)。"""
    return np.asarray(v, dtype=np.float64) @ alignment["R"].T


# ---------------------------------------------------------------------------
# 帧名 ↔ COLMAP 图像名
# ---------------------------------------------------------------------------
def build_name_map(colmap_names, mask_names, colmap_fmt, mask_fmt, colmap_offset=0):
    """按**同一个 0 基索引**把 COLMAP 图像名和掩码名配对。

    colmap_fmt / mask_fmt 都是 `str.format` 模板,用 `{i}` 填索引:
        cabletest: colmap_fmt="{i:06d}.jpg" + colmap_offset=1  →  000001.jpg
                   mask_fmt="frame_{i:04d}.png"                   →  frame_0000.png

    偏移量单独做成参数,是因为 `str.format` 的字段名不支持 `{i+1}` 这种表达式。

    返回 {colmap_name: mask_name};配不上的就不出现。
    """
    mask_set = set(mask_names)
    out = {}
    for i in range(len(colmap_names)):
        cname = colmap_fmt.format(i=i + colmap_offset)
        mname = mask_fmt.format(i=i)
        if cname in colmap_names and mname in mask_set:
            out[cname] = mname
    return out


def list_image_names(d, exts=(".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
    """列出一个目录里的图像文件名(按名字排序)。"""
    if not os.path.isdir(d):
        return []
    names = [
        f
        for f in sorted(os.listdir(d))
        if os.path.splitext(f)[1].lower() in exts and not f.startswith(".")
    ]
    return names


# ---------------------------------------------------------------------------
# 相机
# ---------------------------------------------------------------------------
def cameras_from_colmap_enu(model_dir, alignment, name_map=None):
    """由 COLMAP 模型 + 对齐参数生成 ENU 米制的 cameras.json 条目。

    schema 与 gsclean 其它脚本一致:
        rotation = **c2w** 旋转(R_w2c.T),position = 相机中心,
        投影时 p_cam = (xyz - C) @ R(见 clean_points.project_points)。

    name_map: {colmap_name: mask_name};给定后,cameras 里的 img_name 用**掩码名**
    (这样 mask_match 走 exact 规则);没给就用 COLMAP 原名。
    """
    cameras, images, _points = pio.read_colmap_model(model_dir)
    entries = []
    for image_id in sorted(images):
        im = images[image_id]
        cam = cameras[im.camera_id]
        R_w2c = pio.qvec2rotmat(im.qvec)
        R_c2w = R_w2c.T
        C_colmap = -R_c2w @ im.tvec

        R_enu = alignment["R"] @ R_c2w
        C_enu = transform_points(C_colmap[None, :], alignment)[0]

        fx, fy, cx, cy = pio.camera_intrinsics(cam)
        img_name = im.name
        if name_map is not None and im.name in name_map:
            img_name = name_map[im.name]

        entries.append(
            {
                "id": image_id,
                "img_name": img_name,
                "colmap_name": im.name,
                "width": int(cam.width),
                "height": int(cam.height),
                "position": C_enu.tolist(),
                "rotation": R_enu.tolist(),
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(cx),
                "cy": float(cy),
            }
        )
    return entries


def check_against_gps(cameras, gps_enu_path, colmap_key="colmap_name"):
    """自检:ENU 相机中心 vs `gps/frames_enu.json` 的 GPS ENU 位置。

    返回 {"n": 匹配数, "median_m": 中位误差, "p95_m": p95 误差, "max_m": 最大误差}。
    这个检查能一次抓住三类错误:对齐参数读错、相机模型选错(畸变/去畸变)、
    以及帧↔图像映射错位。
    """
    with open(gps_enu_path, "r", encoding="utf-8") as f:
        gps = json.load(f)
    errs = []
    for cam in cameras:
        key = cam.get(colmap_key) or cam["img_name"]
        g = gps.get(key)
        if g is None:
            continue
        target = np.array([g["e"], g["n"], g["u"]], dtype=np.float64)
        errs.append(float(np.linalg.norm(np.asarray(cam["position"]) - target)))
    if not errs:
        return {"n": 0, "median_m": None, "p95_m": None, "max_m": None}
    e = np.asarray(errs)
    return {
        "n": int(e.size),
        "median_m": float(np.median(e)),
        "p95_m": float(np.percentile(e, 95)),
        "max_m": float(e.max()),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="由 COLMAP 模型 + GPS 对齐参数生成 ENU 米制 cameras.json"
    )
    ap.add_argument("--model", required=True, help="COLMAP sparse 模型目录(用去畸变的那份)")
    ap.add_argument("--alignment", required=True, help="gps/alignment.json")
    ap.add_argument("--out", required=True, help="输出 cameras.json")
    ap.add_argument(
        "--mask_dir",
        default=None,
        help="掩码目录;给了就用掩码名当 img_name(mask_match 才能 exact 匹配)",
    )
    ap.add_argument(
        "--colmap_name_fmt",
        default="{i:06d}.jpg",
        help="COLMAP 图像名模板,按索引 i 填(cabletest: {i:06d}.jpg)",
    )
    ap.add_argument(
        "--colmap_offset",
        type=int,
        default=1,
        help="COLMAP 名相对掩码名的索引偏移(cabletest: 000001.jpg ↔ frame_0000.png → 1)",
    )
    ap.add_argument(
        "--mask_name_fmt",
        default="frame_{i:04d}.png",
        help="掩码名模板,按同一个 0 基索引 i 填(cabletest: frame_{i:04d}.png)",
    )
    ap.add_argument("--gps_enu", default=None, help="gps/frames_enu.json,给了就做自检")
    args = ap.parse_args()

    alignment = load_alignment(args.alignment)
    print(f"[对齐] scale={alignment['scale']:.12f}  {alignment['enu_convention']}")

    name_map = None
    if args.mask_dir:
        mask_names = list_image_names(args.mask_dir)
        cams, images, _ = pio.read_colmap_model(args.model)
        colmap_names = {images[i].name for i in images}
        name_map = build_name_map(
            colmap_names,
            mask_names,
            args.colmap_name_fmt,
            args.mask_name_fmt,
            args.colmap_offset,
        )
        print(
            f"[映射] COLMAP 图像 {len(colmap_names)} 张,掩码 {len(mask_names)} 张,"
            f"配对 {len(name_map)} 对"
        )

    entries = cameras_from_colmap_enu(args.model, alignment, name_map)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    print(f"[Done] {len(entries)} 个相机 → {args.out}")

    if args.gps_enu:
        chk = check_against_gps(entries, args.gps_enu)
        print(
            f"[自检] ENU 相机中心 vs GPS: n={chk['n']} "
            f"中位 {chk['median_m']:.4f} m  p95 {chk['p95_m']:.4f} m  最大 {chk['max_m']:.4f} m"
        )


if __name__ == "__main__":
    main()
