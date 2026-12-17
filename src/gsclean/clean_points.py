"""基于 mask 的**点云**清洗(gsclean 的 clean_gs.py 的点云版)。

原理和 gsclean 的 mask 流水线完全一致:
    把每个 3D 点投影到每个相机,统计它
      - visible_counts: 在多少个相机的视野内
      - in_mask_counts: 在多少个相机的视野内**且**落在 mask 里
    score = in_mask_counts / visible_counts
    visible_counts > 0 且 score < threshold 的点被删除。

mask 的匹配规则、主点、z 保护现在和 clean_gs.py **完全统一**,实现在 mask_match.py:
    - mask 匹配:完全同名 → 同名换扩展名 → 递归子目录里 stem 唯一;同名多个判为歧义(跳过,不猜)
    - 主点:优先用相机的 cx/cy,没有才退回图像中心
    - z:接近 0 时保护,不改变符号

区别只在输入/输出:
    - 输入是普通点云(PLY / COLMAP points3D / XYZ),不是 3DGS 椭球 PLY
    - 输出保留点云自己的属性(PLY 的全部 vertex 属性 / COLMAP 的 track)
    - 额外提供 --require_all_views / --min_visible / --drop_invisible 等开关

用法:
    # 点云 PLY
    python clean_points.py --points cloud.ply --cameras cameras.json \
        --masks ./masks --output cleaned.ply

    # COLMAP sparse model(输出同时写一份干净模型)
    python clean_points.py --colmap_model ./sparse/0 --cameras cameras.json \
        --masks ./masks --output cleaned.ply --output_model ./sparse_clean
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pointcloud_io as pio  # noqa: E402
from mask_match import IMG_EXTS, MaskIndex, print_match_report  # noqa: E402


# ---------------------------------------------------------------------------
# mask 匹配(规则集中在 mask_match.py,和 clean_gs.py 共用同一套)
# ---------------------------------------------------------------------------
def build_mask_index(mask_dir):
    """(兼容旧接口)现在返回 mask_match.MaskIndex。"""
    return MaskIndex(mask_dir)


def find_mask(mask_dir, img_name, index):
    """(兼容旧接口)统一走 mask_match.MaskIndex 的匹配规则。

    规则:完全同名 → 同 stem 换扩展名 → 递归子目录里 stem 唯一;
    同名多个判为歧义,不猜(返回 None)。
    """
    if not isinstance(index, MaskIndex):
        index = MaskIndex(mask_dir)
    path, _how = index.find(img_name)
    return path


# ---------------------------------------------------------------------------
# 相机
# ---------------------------------------------------------------------------
def load_cameras(path):
    with open(path, "r") as f:
        cams = json.load(f)
    if isinstance(cams, dict):  # 兼容 {id: cam} 形式
        cams = [cams[k] for k in sorted(cams, key=lambda x: int(x))]
    return cams


def cameras_from_colmap_model(model_dir):
    """从 COLMAP sparse model 直接推导 cameras.json 的内容。

    schema 和 3DGS 的 camera_to_JSON 一致(rotation 是 **c2w** 旋转,
    position 是相机中心),额外带真实主点 cx/cy。
    """
    cameras, images, _points = pio.read_colmap_model(model_dir)
    entries = []
    for image_id in sorted(images):
        im = images[image_id]
        cam = cameras[im.camera_id]
        R_w2c = pio.qvec2rotmat(im.qvec)
        R_c2w = R_w2c.T
        C = -R_c2w @ im.tvec
        fx, fy, cx, cy = pio.camera_intrinsics(cam)
        entries.append(
            {
                "id": image_id,
                "img_name": im.name,
                "width": int(cam.width),
                "height": int(cam.height),
                "position": C.tolist(),
                "rotation": R_c2w.tolist(),
                "fx": float(fx),
                "fy": float(fy),
                "cx": float(cx),
                "cy": float(cy),
            }
        )
    return entries


def camera_principal_point(cam, cx_override, cy_override):
    w, h = int(cam["width"]), int(cam["height"])
    cx = cx_override if cx_override is not None else cam.get("cx", w / 2.0)
    cy = cy_override if cy_override is not None else cam.get("cy", h / 2.0)
    return float(cx), float(cy), w, h


def project_points(xyz, cam, convention, cx_override, cy_override):
    """投影到像素坐标,返回 (u, v, z, w, h)。约定与 clean_gs.py 一致:rotation 是 c2w。"""
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    p = xyz - C
    p_c = p @ R if convention == "c2w" else p @ R.T
    cx, cy, w, h = camera_principal_point(cam, cx_override, cy_override)
    z = p_c[:, 2]
    z_safe = np.where(np.abs(z) < 1e-8, 1e-8, z)
    u = cam["fx"] * p_c[:, 0] / z_safe + cx
    v = cam["fy"] * p_c[:, 1] / z_safe + cy
    return u, v, z, w, h


# ---------------------------------------------------------------------------
# 计算后端:有 torch 就走 GPU(和 clean_gs.py 一致),否则纯 numpy
# ---------------------------------------------------------------------------
class _NumpyBackend:
    name = "numpy"

    def __init__(self, xyz):
        self.xyz = np.asarray(xyz, dtype=np.float32)
        self.n = len(self.xyz)

    def zeros(self):
        return np.zeros(self.n, dtype=np.int64)

    def add(self, acc, bool_arr):
        acc += bool_arr.astype(np.int64)

    def project(self, cam, convention, cx_override, cy_override):
        R = np.asarray(cam["rotation"], dtype=np.float32)
        C = np.asarray(cam["position"], dtype=np.float32)
        p = self.xyz - C
        # 手工做 3x3 乘法,避免 BLAS 多线程把 CPU 打满(3x3 的规模用不着 BLAS)
        if convention == "c2w":
            # p_c = p @ R  →  p_c[:,k] = Σ_j p[:,j]·R[j,k]
            p_c = p[:, 0:1] * R[0] + p[:, 1:2] * R[1] + p[:, 2:3] * R[2]
        else:
            # p_c = p @ R.T  →  p_c[:,k] = Σ_j p[:,j]·R[k,j]
            p_c = p[:, 0:1] * R[:, 0] + p[:, 1:2] * R[:, 1] + p[:, 2:3] * R[:, 2]
        cx, cy, _, _ = camera_principal_point(cam, cx_override, cy_override)
        z = p_c[:, 2]
        z_safe = np.where(np.abs(z) < 1e-8, 1e-8, z)
        u = cam["fx"] * p_c[:, 0] / z_safe + cx
        v = cam["fy"] * p_c[:, 1] / z_safe + cy
        return u, v, z

    def in_view(self, u, v, z, w, h, z_near):
        return (z > z_near) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    def to_numpy(self, x):
        return x

    def mask_hits(self, mask_bool, u, v, w, h, in_view):
        # 越界的点索引先夹到合法范围,再用 in_view 掩掉,结果和只在 in_view 里查等价
        ui = np.clip(u.astype(np.int32), 0, w - 1)
        vi = np.clip(v.astype(np.int32), 0, h - 1)
        return mask_bool[vi, ui] & in_view


class _TorchBackend:
    name = "torch"

    def __init__(self, xyz):
        import torch

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.xyz = torch.as_tensor(np.asarray(xyz), dtype=torch.float32, device=self.device)
        self.n = len(self.xyz)

    def zeros(self):
        return self.torch.zeros(self.n, dtype=self.torch.int64, device=self.device)

    def add(self, acc, bool_arr):
        acc += bool_arr.long()

    def project(self, cam, convention, cx_override, cy_override):
        t = self.torch
        R = t.as_tensor(cam["rotation"], dtype=t.float32, device=self.device)
        C = t.as_tensor(cam["position"], dtype=t.float32, device=self.device)
        p = self.xyz - C
        p_c = p @ R if convention == "c2w" else p @ R.T
        cx, cy, _, _ = camera_principal_point(cam, cx_override, cy_override)
        z = p_c[:, 2]
        z_safe = t.where(z.abs() < 1e-8, t.full_like(z, 1e-8), z)
        u = cam["fx"] * p_c[:, 0] / z_safe + cx
        v = cam["fy"] * p_c[:, 1] / z_safe + cy
        return u, v, z

    def in_view(self, u, v, z, w, h, z_near):
        return (z > z_near) & (u >= 0) & (u < w) & (v >= 0) & (v < h)

    def to_numpy(self, x):
        return x.detach().cpu().numpy()

    def mask_hits(self, mask_bool, u, v, w, h, in_view):
        t = self.torch
        m = t.as_tensor(mask_bool, device=self.device)
        ui = u.long().clamp(0, w - 1)
        vi = v.long().clamp(0, h - 1)
        return m[vi, ui] & in_view


def _make_backend(xyz):
    if os.environ.get("POINTS_CLEAN_BACKEND", "").lower() == "numpy":
        return _NumpyBackend(xyz)
    try:
        backend = _TorchBackend(xyz)
        print(f"[-] 计算后端: {backend.name} ({backend.device})")
        return backend
    except Exception as exc:
        print(f"[-] torch 不可用({exc}),退回 numpy 后端")
        return _NumpyBackend(xyz)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def clean_points(
    xyz,
    colors=None,
    cameras=None,
    mask_dir=None,
    threshold=0.5,
    convention="c2w",
    cx_override=None,
    cy_override=None,
    z_near=0.1,
    min_visible=0,
    drop_invisible=False,
    require_all_views=False,
    mask_threshold=127,
    verbose=True,
):
    """返回 (keep_mask, stats)。keep_mask 是长度等于 len(xyz) 的布尔数组。"""
    import cv2

    n = len(xyz)
    mask_index = MaskIndex(mask_dir) if mask_dir else None
    matched = 0
    unmatched_examples = []
    ambiguous_examples = []
    if verbose and mask_index is not None:
        print_match_report(mask_dir, cameras, verbose=True, index=mask_index)

    # 有 torch 就走 GPU(和 clean_gs.py 一样),否则纯 numpy
    backend = _make_backend(xyz)
    visible = backend.zeros()
    in_mask = backend.zeros()

    for cam in cameras:
        img_name = cam.get("img_name", "")
        if mask_index is None:
            if len(unmatched_examples) < 5:
                unmatched_examples.append(img_name)
            continue
        mask_path, how = mask_index.find(img_name)
        if mask_path is None:
            if how.startswith("ambiguous"):
                ambiguous_examples.append((img_name, how))
            elif len(unmatched_examples) < 5:
                unmatched_examples.append(img_name)
            continue
        matched += 1

        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            print(f"[!] 读不了 mask: {mask_path}")
            continue
        _, mask = cv2.threshold(mask, mask_threshold, 255, cv2.THRESH_BINARY)
        _, _, w, h = camera_principal_point(cam, cx_override, cy_override)
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bool = mask > 128

        u, v, z = backend.project(cam, convention, cx_override, cy_override)
        in_view = backend.in_view(u, v, z, w, h, z_near)
        hits = backend.mask_hits(mask_bool, u, v, w, h, in_view)
        backend.add(visible, in_view)
        backend.add(in_mask, hits)

    visible_counts = backend.to_numpy(visible)
    in_mask_counts = backend.to_numpy(in_mask)

    if verbose:
        print(f"[-] 相机 {len(cameras)} 个,匹配到 mask 的 {matched} 个")
        if unmatched_examples:
            print(f"[!] 没找到 mask 的相机(前 5 个): {unmatched_examples}")
        if ambiguous_examples:
            print(
                f"[!] mask 同名歧义、已跳过的相机(前 5 个): {ambiguous_examples[:5]}"
            )
        print(f"[-] 至少被一个相机看到的点: {int((visible_counts > 0).sum())} / {n}")

    if matched == 0:
        raise RuntimeError("没有匹配到任何 mask,请检查文件名是否对应")

    if require_all_views:
        # 严格版:凡是看得到它的相机,都必须把它框在 mask 里
        keep = visible_counts > 0
        keep &= (in_mask_counts == visible_counts)
        rule = "require_all_views"
    else:
        score = in_mask_counts / np.maximum(visible_counts, 1)
        keep = ~((visible_counts > 0) & (score < threshold))
        rule = f"score>= {threshold}"
        if verbose:
            seen = visible_counts > 0
            if seen.any():
                s = score[seen]
                print(
                    f"[-] score 分布: 中位 {np.median(s):.3f}  "
                    f"p10 {np.percentile(s, 10):.3f}  p90 {np.percentile(s, 90):.3f}"
                )

    if min_visible > 0:
        keep &= visible_counts >= min_visible
    if drop_invisible:
        keep &= visible_counts > 0

    stats = {
        "n_input": n,
        "n_keep": int(keep.sum()),
        "n_removed": int((~keep).sum()),
        "n_matched_cameras": matched,
        "rule": rule,
    }
    return keep, stats


def main():
    ap = argparse.ArgumentParser(
        description="用 mask + 相机位姿清洗普通点云(gsclean clean_gs.py 的点云版)"
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", type=str, help="点云文件(.ply / .xyz / .xyzrgb)")
    src.add_argument("--colmap_model", type=str, help="COLMAP sparse model 目录")
    ap.add_argument(
        "--cameras",
        type=str,
        default=None,
        help="cameras.json;不给的话会从 --colmap_model 直接推导",
    )
    ap.add_argument(
        "--dump-cameras-json",
        type=str,
        default=None,
        help="把实际用的 cameras 存到这里(方便复用)",
    )
    ap.add_argument("--masks", type=str, required=True, help="mask 目录")
    ap.add_argument("--output", type=str, default="cleaned_points.ply", help="输出点云 PLY")
    ap.add_argument(
        "--output_model",
        type=str,
        default=None,
        help="输入是 --colmap_model 时,额外写一份清洗后的 COLMAP 模型到此目录",
    )
    ap.add_argument("--threshold", type=float, default=0.5, help="in_mask/visible 阈值")
    ap.add_argument(
        "--project_convention",
        choices=["c2w", "w2c"],
        default="c2w",
        help="cam['rotation'] 的解释(默认 c2w,与 clean_gs.py 一致)",
    )
    ap.add_argument("--cx_override", type=float, default=None, help="主点 x 覆盖")
    ap.add_argument("--cy_override", type=float, default=None, help="主点 y 覆盖")
    ap.add_argument("--z_near", type=float, default=0.1, help="近平面距离")
    ap.add_argument("--mask_threshold", type=int, default=127, help="mask 二值化阈值")
    ap.add_argument("--min_visible", type=int, default=0, help="点至少被多少个相机看到")
    ap.add_argument(
        "--drop_invisible",
        action="store_true",
        help="删掉一次都没被看到的点(默认保留,与 clean_gs.py 一致)",
    )
    ap.add_argument(
        "--require_all_views",
        action="store_true",
        help="严格版:凡是看得到它的相机都必须把它框在 mask 里",
    )
    args = ap.parse_args()

    # ---- 相机:优先用给的 cameras.json,否则从 COLMAP 模型推导 ----
    if args.cameras:
        cameras = load_cameras(args.cameras)
        print(f"[-] cameras: {args.cameras}")
    elif args.colmap_model:
        cameras = cameras_from_colmap_model(args.colmap_model)
        print(f"[-] cameras: 从 COLMAP 模型推导 ({args.colmap_model}),共 {len(cameras)} 个")
    else:
        raise SystemExit("错误: 需要 --cameras,或者用 --colmap_model 让程序自己推导")

    if args.dump_cameras_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.dump_cameras_json)) or ".", exist_ok=True)
        with open(args.dump_cameras_json, "w") as f:
            json.dump(cameras, f, indent=2)
        print(f"[-] cameras 已存到 {args.dump_cameras_json}")

    # ---- 载入点云 ----
    ply_template = None
    colmap_ctx = None
    if args.points:
        path = args.points
        if path.lower().endswith(".ply"):
            xyz, colors, ply_template = pio.read_ply_points(path)
        elif path.lower().endswith((".xyz", ".xyzrgb")):
            xyz, colors = pio.read_xyz_points(path)
        else:
            raise ValueError(f"不认识的点云格式: {path}")
        print(f"[-] 点云: {path}, {len(xyz)} 点")
    else:
        cameras_col, images_col, points_col = pio.read_colmap_model(args.colmap_model)
        ids = sorted(points_col)
        xyz = np.stack([points_col[i].xyz for i in ids]).astype(np.float64)
        colors = np.stack([points_col[i].rgb for i in ids]).astype(np.uint8)
        colmap_ctx = (cameras_col, images_col, points_col, ids)
        print(f"[-] COLMAP 模型: {args.colmap_model}, {len(xyz)} 个 3D 点")

    # ---- 过滤 ----
    keep, stats = clean_points(
        xyz,
        colors=colors,
        cameras=cameras,
        mask_dir=args.masks,
        threshold=args.threshold,
        convention=args.project_convention,
        cx_override=args.cx_override,
        cy_override=args.cy_override,
        z_near=args.z_near,
        min_visible=args.min_visible,
        drop_invisible=args.drop_invisible,
        require_all_views=args.require_all_views,
        mask_threshold=args.mask_threshold,
    )

    # ---- 输出 ----
    if ply_template is not None:
        pio.write_ply_from_template(args.output, ply_template, keep)
    else:
        pio.write_ply_points(args.output, xyz[keep], colors[keep] if colors is not None else None)

    if colmap_ctx is not None and args.output_model:
        cameras_col, images_col, points_col, ids = colmap_ctx
        id_map = {}
        new_points = {}
        for new_id, old_id in enumerate([i for i, k in zip(ids, keep) if k], start=1):
            id_map[old_id] = new_id
            pt = points_col[old_id]
            new_points[new_id] = pio.Point3D(
                id=new_id,
                xyz=pt.xyz,
                rgb=pt.rgb,
                error=pt.error,
                image_ids=list(pt.image_ids),
                point2D_idxs=list(pt.point2D_idxs),
            )
        new_images = {}
        for iid, im in images_col.items():
            new_ids = np.array(
                [id_map.get(int(p), -1) for p in im.point3D_ids], dtype=np.int64
            )
            new_images[iid] = pio.Image(
                id=im.id,
                qvec=im.qvec,
                tvec=im.tvec,
                camera_id=im.camera_id,
                name=im.name,
                xys=im.xys,
                point3D_ids=new_ids,
            )
        pio.write_colmap_model(args.output_model, cameras_col, new_images, new_points)
        print(f"[-] 清洗后的 COLMAP 模型: {args.output_model}")

    print(
        f"[Done] 保留 {stats['n_keep']} / {stats['n_input']} 点 "
        f"(删除 {stats['n_removed']}, 规则 {stats['rule']})"
    )
    print(f"[Done] 输出: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
