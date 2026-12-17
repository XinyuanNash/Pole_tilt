"""导线与树的最短净空距离(cable ↔ tree clearance)。

输入:
    · wires.json      —— fit_cable_3d.py 输出的三维导线(含每帧匹配上的 2D 笔画)
    · 树点云           —— clean_points 分割出来的树表面(PLY / npy)
    · cameras.json    —— ENU 米制相机(rotation = **c2w**)
    · cable_masks/    —— 电缆掩码(用于「导线在哪些像素被看到」的兜底判定)

输出:
    clearance.json —— 每根导线的净空、状态、观测帧明细
    可选叠加图      —— 原图 + 电缆掩码(红) + 导线投影(彩) + 最近树点(黄圈)

⚠️ 四个必须记住的约定 / 陷阱:

1. **净空 = 树点到「观测线段」的三维距离**,不是到无限直线的垂距。
   导线沿街方向延伸、几乎平行于视线方向时,垂距会把「纵向差几十米、横向只差
   10 cm」的树点算成 10 cm 的净空 —— 实测假值 0.11 m(真实距离 > 6 m)。
   线段距离才是「线擦到树」的物理含义。

2. **观测段必须由「匹配上的那条 2D 笔画」定**,不能用整张掩码:
   掩码里同时有别的电缆和路面上的电线阴影,用整张掩码会把线延长到
   完全不相干的笔画上。

3. **行向量投影约定**:`rotation` 是 c2w,所以 `p_cam = (xyz − C) @ R`。
   写成 `@ R.T` 会把旋转转置,观测段会落在完全错误的位置(89° 量级)。

4. **「穿过树」不能只看最近点距离**。树点云只是**可见表面**:导线钻进树冠
   内部时,离「壳子」可以好几米,最近点距离会漏判。
   必须配**遮挡判据**:同一像素邻域里,树表面比导线更靠前 → 净空判 0。

用法:
    python cable_clearance.py \
        --wires out_cable/wires.json \
        --tree_ply out_cable/tree/first_cleaned.ply \
        --cameras out_cable/cameras.json \
        --cable_masks data/cabletest/cable_masks \
        --json_out out_cable/clearance.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mask_line as ml  # noqa: E402


# --------------------------------------------------------------------------
# 基础 IO
# --------------------------------------------------------------------------

def load_cameras(path):
    with open(path, "r", encoding="utf-8") as f:
        cams = json.load(f)
    out = {}
    for c in cams:
        c = dict(c)
        c["rotation"] = np.asarray(c["rotation"], dtype=np.float64)
        c["position"] = np.asarray(c["position"], dtype=np.float64)
        out[c.get("img_name", "")] = c
    return out


def load_mask(path, w, h):
    import cv2
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[..., 0]
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    return img > 127


def load_tree_points(path, box=None):
    if path.lower().endswith(".npy"):
        pts = np.asarray(np.load(path), dtype=np.float64)
    else:
        from pointcloud_io import read_ply_points
        xyz, _c, _p = read_ply_points(path)
        pts = np.asarray(xyz, dtype=np.float64)
    if box is not None:
        x0, x1, y0, y1, z0, z1 = box
        keep = ((pts[:, 0] > x0) & (pts[:, 0] < x1)
                & (pts[:, 1] > y0) & (pts[:, 1] < y1)
                & (pts[:, 2] > z0) & (pts[:, 2] < z1))
        n0 = len(pts)
        pts = pts[keep]
        print(f"[树] 场景盒过滤: {n0} → {len(pts)} 点")
    return pts


def project(pts, cam):
    """ENU 点 → 像素。行向量约定:p_cam = (p − C) @ R_c2w。"""
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    pc = (np.asarray(pts, dtype=np.float64) - C[None, :]) @ R
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = cam["fx"] * pc[:, 0] / zs + cam["cx"]
    v = cam["fy"] * pc[:, 1] / zs + cam["cy"]
    return u, v, z


# --------------------------------------------------------------------------
# 每帧的树表面深度索引
# --------------------------------------------------------------------------

class FrameTree:
    """某一帧里树点云的 2D 索引 + 深度。

    投影所有树点 → (u, v, z),建 2D KD-tree。查询某像素邻域的**最小深度**
    = 该邻域里最近的树表面(即可见表面)。
    """

    def __init__(self, pts, cam, w, h, min_depth=0.3):
        from scipy.spatial import cKDTree
        u, v, z = project(pts, cam)
        ok = (z > min_depth) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        self.uv = np.stack([u[ok], v[ok]], axis=1)
        self.z = z[ok]
        self.tree = cKDTree(self.uv) if len(self.uv) else None
        self.n = int(ok.sum())

    def min_depth_near(self, uv, win_px):
        """每个 uv 邻域内的最小树深度(没有树点 → inf)。"""
        if self.tree is None:
            return np.full(len(uv), np.inf)
        out = np.full(len(uv), np.inf)
        for i in range(len(uv)):
            nb = self.tree.query_ball_point(uv[i], win_px)
            if nb:
                out[i] = float(np.min(self.z[nb]))
        return out


# --------------------------------------------------------------------------
# 观测段:导线在某一帧里被看到的那一段
# --------------------------------------------------------------------------

def segment_from_stroke(p0, d, cam, abc, ends=None, step=0.25, tau_px=12.0,
                        max_gap=3, t_range=400.0, z_near=0.5, margin_px=30.0):
    """导线 + **匹配上的那条 2D 笔画** → 三维观测段。

    做法:沿导线等步长采样 → 投影到该帧 → 量到笔画直线的垂距 → 取垂距 ≤ tau_px
    **且投影落在笔画的像素范围内**的连续采样段。

    ⚠️ **必须同时用「像素范围」截断**,只用无限直线会出大错:
    导线几乎平行于视线方向时,所有远处样本都投影到**灭点**上,而灭点就在
    那条直线上 → 垂距全部合格 → 观测段一路延伸到 190 m 深。
    那个深度是「导线与锚点反投影面的交点」,和「被看到的那一段」毫无关系。

    为什么不直接用整张掩码:掩码里同时有**别的电缆**和**路面上的电线阴影**,
    用整张掩码会把导线"延长"到不相干的笔画上,净空就变成假值。
    """
    p0 = np.asarray(p0, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    a, b, c = [float(x) for x in abc]
    H, W = int(cam["height"]), int(cam["width"])

    ts = np.arange(-t_range, t_range + step, step)
    Wp = p0[None, :] + ts[:, None] * d[None, :]
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    pc = (Wp - C) @ R                       # ← c2w 行向量约定
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = cam["fx"] * pc[:, 0] / zs + cam["cx"]
    v = cam["fy"] * pc[:, 1] / zs + cam["cy"]
    dist = np.abs(a * u + b * v + c)       # 到笔画直线的垂距(px)

    in_span = np.ones(len(ts), dtype=bool)
    if ends is not None:
        e0 = np.asarray(ends[0], dtype=np.float64)
        e1 = np.asarray(ends[1], dtype=np.float64)
        ev = e1 - e0
        L = float(np.linalg.norm(ev))
        if L > 1e-6:
            eh = ev / L
            # 投影点到笔画两端点的沿线参数
            s = (np.stack([u - e0[0], v - e0[1]], axis=1) @ eh)
            in_span = (s >= -margin_px) & (s <= L + margin_px)

    ok = ((z > z_near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
          & (dist <= tau_px) & in_span)
    if not ok.any():
        return []

    idx = np.where(ok)[0]
    runs = []
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))

    out = []
    for (i0, i1) in runs:
        sel = slice(i0, i1 + 1)
        t0, t1 = float(ts[i0]), float(ts[i1])
        length = float(np.linalg.norm(Wp[i1] - Wp[i0]))
        out.append({
            "t0": t0, "t1": t1,
            "pts": Wp[sel], "uv": np.stack([u[sel], v[sel]], axis=1),
            "z": z[sel], "length": length,
            "mean_perp_px": float(np.mean(dist[sel])),
            "z_min": float(z[sel].min()), "z_max": float(z[sel].max()),
        })
    return out


def dist_point_to_segment(T, A, B):
    """点到线段的距离(垂足超出端点时取端点距离)。"""
    AB = B - A
    denom = float(AB @ AB)
    if denom < 1e-12:
        return float(np.linalg.norm(T - A))
    s = float((T - A) @ AB) / denom
    s = min(max(s, 0.0), 1.0)
    P = A + s * AB
    return float(np.linalg.norm(T - P))


def nearest_tree_to_segment(seg_pts, tree_kd, tree_pts, margin=0.5):
    """线段采样点到树点云的最短距离 + 对应的树点。

    两步法(避免长线段时一次大范围球查询):
      1) 每个采样点查最近邻 → 得到一个上界 d0;
      2) 以 d0+margin 为半径,把所有候选树点捞出来,对它们算**精确的
         点到线段距离**,取最小。

    为什么不用「点到无限直线的垂距」:导线几乎平行于视线方向时,垂距会把
    「纵向差好几米、横向只差 0.1 m」的树点算成 0.1 m 的净空 —— 假值。
    """
    if len(seg_pts) == 0:
        return float("inf"), None
    d_nn, _idx = tree_kd.query(seg_pts, k=1)
    d0 = float(np.min(d_nn)) if len(d_nn) else float("inf")
    if not np.isfinite(d0):
        return float("inf"), None
    cand = tree_kd.query_ball_point(seg_pts, r=d0 + margin)
    if len(cand):
        cand = np.unique(np.concatenate([np.asarray(c, dtype=int) for c in cand]))
    else:
        cand = np.array([], dtype=int)
    if len(cand) == 0:
        return float("inf"), None
    A = seg_pts[0]
    B = seg_pts[-1]
    cand_pts = tree_pts[cand]
    dists = np.empty(len(cand_pts))
    for i, T in enumerate(cand_pts):
        dists[i] = dist_point_to_segment(T, A, B)
    j = int(np.argmin(dists))
    return float(dists[j]), cand_pts[j].tolist()


def perp_to_infinite_line(T, p0, d):
    """点到**无限直线**的垂距,以及沿线的偏移量(诊断用,不是净空)。

    这是**错误**的净空度量:垂距只管横向,完全无视「沿导线方向差了多少」。
    导线几乎平行于视线方向时,一个在导线**后面 6 m**、横向只差 0.1 m 的
    树点,垂距会报 0.1 m —— 看上去「擦得很近」,实际差了 6 m。
    """
    T = np.asarray(T, dtype=np.float64)
    p0 = np.asarray(p0, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)
    v = T - p0
    along = float(v @ d)
    perp = float(np.linalg.norm(v - along * d))
    return perp, along


# --------------------------------------------------------------------------
# 单根导线的净空
# --------------------------------------------------------------------------

def wire_clearance(wire, cams, tree_pts, tree_kd, mask_dir, args, ft_cache=None):
    """一根导线 → 净空明细。"""
    p0 = np.asarray(wire["p0"], dtype=np.float64)
    d = np.asarray(wire["direction"], dtype=np.float64)
    d = d / max(np.linalg.norm(d), 1e-12)

    per_view = []
    best = None          # 净空最小的那一段
    tot_occ = 0
    tot_n = 0
    obs_len_total = 0.0
    n_seg = 0

    for v in wire.get("views", []):
        nm = v["img_name"]
        cam = cams.get(nm)
        if cam is None:
            continue
        W, H = int(cam["width"]), int(cam["height"])

        segs = None
        abc = v.get("line_abc")
        if abc is not None:
            segs = segment_from_stroke(p0, d, cam, abc, ends=v.get("ends"),
                                       step=args.sample_step,
                                       tau_px=args.seg_tau_px,
                                       max_gap=args.max_gap,
                                       t_range=args.t_range,
                                       z_near=args.z_near)
        if not segs:
            # 没有匹配笔画 → 退回到「整张掩码」,但只用来判断「看不见」
            mask = load_mask(os.path.join(mask_dir, nm), W, H)
            if mask is not None:
                segs = ml.observed_segment(p0, d, cam, mask,
                                           step=args.sample_step,
                                           t_range=args.t_range,
                                           dilate_px=args.mask_dilate_px,
                                           max_gap=args.max_gap,
                                           z_near=args.z_near)
            segs = [s for s in (segs or []) if s["length"] >= args.min_seg_len]
            for s in segs:
                s["mean_perp_px"] = None
                s["t0"] = None
                s["t1"] = None
        segs = [s for s in segs if s["length"] >= args.min_seg_len]
        if not segs:
            per_view.append({"img_name": nm, "n_segments": 0,
                             "note": "no_observed_segment"})
            continue

        ft = None
        if ft_cache is not None and nm in ft_cache:
            ft = ft_cache[nm]
        else:
            ft = FrameTree(tree_pts, cam, W, H)
            if ft_cache is not None:
                ft_cache[nm] = ft

        for si, seg in enumerate(segs):
            pts = seg["pts"]
            uv = seg["uv"]
            z = seg["z"]

            # 树点到**线段**的三维距离(不是到无限直线的垂距)
            perp, at_pt = nearest_tree_to_segment(pts, tree_kd, tree_pts)
            inf_perp = inf_along = None
            if at_pt is not None:
                inf_perp, inf_along = perp_to_infinite_line(at_pt, p0, d)

            # 遮挡判据:导线像素邻域里,树表面是否更靠前
            z_tree = ft.min_depth_near(uv, args.occlude_win_px)
            occ = z_tree < (z - args.occlude_depth_tol)
            occ_ratio = float(occ.mean()) if len(occ) else 0.0

            rec = {
                "img_name": nm, "seg_idx": si,
                "length_m": seg["length"],
                "t0": seg.get("t0"), "t1": seg.get("t1"),
                "mean_perp_px": seg.get("mean_perp_px"),
                "z_min": seg.get("z_min"), "z_max": seg.get("z_max"),
                "dist_m": None if not np.isfinite(perp) else perp,
                "closest_point_enu": at_pt,
                # 诊断:同一个树点,若误用「无限直线垂距」会得到多少(假值)
                "infinite_line_perp_m": inf_perp,
                "along_wire_offset_m": inf_along,
                "occluded_ratio": occ_ratio,
                "wire_depth_median_m": float(np.median(z)),
                "tree_depth_median_m": (float(np.median(z_tree[np.isfinite(z_tree)]))
                                        if np.isfinite(z_tree).any() else None),
            }
            per_view.append(rec)
            n_seg += 1
            tot_occ += int(occ.sum())
            tot_n += len(occ)
            obs_len_total += seg["length"]
            if best is None or (np.isfinite(perp) and perp < best["_dist"]):
                best = dict(rec)
                best["_dist"] = perp if np.isfinite(perp) else np.inf

    occ_ratio_all = (tot_occ / tot_n) if tot_n else 0.0
    dist = best["dist_m"] if best else None

    # ---- 判定 ----------------------------------------------------------
    if best is None or tot_n == 0:
        status, value = "unknown", None
    elif occ_ratio_all > args.embedded_ratio:
        status, value = "embedded", 0.0
    elif occ_ratio_all > args.partial_ratio:
        status, value = "partial", 0.0
    else:
        status = "free"
        value = None if dist is None else float(dist - args.wire_radius)
        value = max(0.0, value)

    out = {
        "id": wire.get("id"),
        "family": wire.get("family"),
        "p0": list(map(float, p0)),
        "direction": list(map(float, d)),
        "clearance": {
            "value_m": value,
            "status": status,
            "min_dist_m": dist,
            "infinite_line_perp_m": best.get("infinite_line_perp_m") if best else None,
            "along_wire_offset_m": best.get("along_wire_offset_m") if best else None,
            "occluded_ratio": occ_ratio_all,
            "observed_len_m": obs_len_total,
            "n_segments": n_seg,
            "n_views": len({r["img_name"] for r in per_view if "seg_idx" in r}),
            "closest_point_enu": best["closest_point_enu"] if best else None,
            "closest_frame": best["img_name"] if best else None,
            "wire_depth_median_m": best["wire_depth_median_m"] if best else None,
            "tree_depth_median_m": best["tree_depth_median_m"] if best else None,
            "clearance_is_lower_bound": True,
        },
        "per_view": per_view,
    }
    return out


# --------------------------------------------------------------------------
# 点云路线:掩码 → 合成点云(视觉外壳)→ 点-点距离
#
# 这条路线**不依赖方向族**,也不用「线往哪走」的先验:它把掩码反投影成
# 一个多视角一致的三维点云,再直接算点-点距离。代价是:
#   · 外壳是导线的**超集** ⇒ 点-点距离是真实净空的**下界**;
#   · 相机与线**共面**时(沿街飞行 + 沿街的线)外壳退化成一张板 ⇒
#     根本定不出线的位置,cable_hull.py 会标 degenerate,这里就不报数。
# --------------------------------------------------------------------------

def load_hull(path):
    """npz(含 pts/label/support)或 npy(裸点,当作一个分量)。"""
    if path.lower().endswith(".npy"):
        pts = np.asarray(np.load(path), dtype=np.float64)
        return pts, np.zeros(len(pts), dtype=int), None, {}, False
    z = np.load(path, allow_pickle=True)
    pts = np.asarray(z["pts"], dtype=np.float64)
    lab = (np.asarray(z["label"], dtype=int) if "label" in z
           else np.zeros(len(pts), dtype=int))
    sup = np.asarray(z["support"]) if "support" in z else None
    extra = {}
    for k in ("comp_degenerate", "comp_coplanar_ratio", "comp_shape"):
        if k in z:
            extra[k] = z[k]
    hull_deg = bool(np.asarray(z["hull_degenerate"])) if "hull_degenerate" in z \
        else False
    return pts, lab, sup, extra, hull_deg


def hull_axis(pts):
    """外壳分量的主方向、观测到的轴段、PCA 展布。

    观测段 = 主方向上 5%~95% 分位之间的那一段(外壳两端是「勉强通过」的点,
    不该算进来)。
    """
    cen = pts.mean(axis=0)
    _u, s, vt = np.linalg.svd(pts - cen, full_matrices=False)
    d = vt[0]
    proj = (pts - cen) @ d
    p5, p95 = np.percentile(proj, [5, 95])
    A = cen + p5 * d
    B = cen + p95 * d
    ext = s / np.sqrt(len(pts))
    return cen, d, A, B, ext


def hull_component_clearance(sel, sup, cams, tree_pts, tree_kd, args,
                              occ_tree, ft_cache, comp_id, deg_info):
    """一个外壳分量(= 一根线)→ 净空明细。

    报两个数(用户要求):
      · 主数值 = 外壳**轴线**(观测段)到树点云的最短距离;
      · 严格下界 = 外壳**点云**到树点云的最短距离(必然 ≤ 主数值)。
    另报外壳半径,让人判断保守程度。
    """
    cen, d, A, B, ext = hull_axis(sel)
    radius = float(np.median(np.linalg.norm(
        (sel - cen) - np.outer((sel - cen) @ d, d), axis=1)))

    # ---- 严格下界:外壳点到树 -------------------------------------------
    dnn, _ = tree_kd.query(sel, k=1)
    lower = float(np.min(dnn)) if len(dnn) else float("inf")

    # ---- 主数值:轴线(观测段)到树 ---------------------------------------
    n_s = max(int(np.linalg.norm(B - A) / max(args.sample_step, 1e-3)) + 1, 2)
    seg = np.linspace(A, B, n_s)
    axis_dist, at_pt = nearest_tree_to_segment(seg, tree_kd, tree_pts)

    # ---- 遮挡判据:树表面是否比外壳更靠前 ------------------------------
    rng = np.random.default_rng(0)
    if len(sel) > args.hull_occ_samples:
        sub = sel[rng.choice(len(sel), args.hull_occ_samples, replace=False)]
    else:
        sub = sel
    occ_n = occ_tot = 0
    n_frames_seen = 0
    for nm, cam in cams.items():
        u, v, z = project(sub, cam)
        W, H = int(cam["width"]), int(cam["height"])
        ok = (z > args.z_near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        if not ok.any():
            continue
        n_frames_seen += 1
        uu, vv, zz = u[ok], v[ok], z[ok]
        ft = ft_cache.get(nm)
        if ft is None:
            ft = FrameTree(occ_tree, cam, W, H)
            ft_cache[nm] = ft
        z_tree = ft.min_depth_near(np.stack([uu, vv], axis=1),
                                   args.occlude_win_px)
        occ = z_tree < (zz - args.occlude_depth_tol)
        occ_n += int(occ.sum())
        occ_tot += len(occ)
    occ_ratio = (occ_n / occ_tot) if occ_tot else 0.0

    # ---- 判定 ----------------------------------------------------------
    degenerate = bool(deg_info.get("degenerate", False))
    if degenerate:
        status, value = "unknown", None
    elif occ_tot == 0:
        status, value = "unknown", None
    elif occ_ratio > args.embedded_ratio:
        status, value = "embedded", 0.0
    elif occ_ratio > args.partial_ratio:
        status, value = "partial", 0.0
    else:
        status = "free"
        value = None if not np.isfinite(axis_dist) else \
            max(0.0, float(axis_dist - args.wire_radius))

    return {
        "id": comp_id,
        "method": "hull",
        "p0": [float(x) for x in A],
        "direction": [float(x) for x in d],
        "clearance": {
            "value_m": value,
            "status": status,
            "min_dist_m": None if not np.isfinite(axis_dist) else float(axis_dist),
            "hull_lower_bound_m": (None if not np.isfinite(lower)
                                   else float(lower)),
            "hull_radius_m": radius,
            "hull_length_m": float(np.linalg.norm(B - A)),
            "n_points": int(len(sel)),
            "support_median": (None if sup is None
                                else float(np.median(sup))),
            "occluded_ratio": occ_ratio,
            "n_frames_seen": n_frames_seen,
            "closest_point_enu": at_pt,
            "clearance_is_lower_bound": True,
            "note": ("外壳退化(相机与线共面),不报数"
                     if degenerate else None),
        },
        "quality": {
            "pca_extents_m": [float(x) for x in ext],
            "shape": deg_info.get("shape"),
            "camera_coplanar_ratio": deg_info.get("coplanar_ratio"),
            "degenerate": degenerate,
        },
    }


def hull_route(hull_path, cams, tree_pts, tree_kd, args):
    """外壳 → 逐分量的净空。"""
    pts, lab, sup, extra, hull_deg = load_hull(hull_path)
    print(f"[外壳] {len(pts)} 点 ← {hull_path}"
          + ("  (**整体退化**)" if hull_deg else ""))
    comp_deg = extra.get("comp_degenerate")
    comp_cr = extra.get("comp_coplanar_ratio")
    comp_sh = extra.get("comp_shape")

    # 遮挡判据用的树(抽样,只要可见表面就够)
    occ_tree = tree_pts
    if len(tree_pts) > args.hull_tree_sample:
        rng = np.random.default_rng(0)
        occ_tree = tree_pts[rng.choice(len(tree_pts), args.hull_tree_sample,
                                       replace=False)]

    ft_cache = {}
    results = []
    for ci in np.unique(lab):
        sel = pts[lab == ci]
        if len(sel) < args.hull_min_pts:
            continue
        deg_info = {
            "degenerate": bool(comp_deg[ci]) if comp_deg is not None
            else bool(hull_deg),
            "coplanar_ratio": (float(comp_cr[ci]) if comp_cr is not None
                               else None),
            "shape": (str(comp_sh[ci]) if comp_sh is not None else None),
        }
        s_sel = sup[lab == ci] if sup is not None else None
        res = hull_component_clearance(sel, s_sel, cams, tree_pts, tree_kd,
                                       args, occ_tree, ft_cache, int(ci),
                                       deg_info)
        results.append(res)
        c = res["clearance"]
        print(f"  分量 {ci:>3}: {c['status']:<8} 轴线距离={c['min_dist_m']} "
              f"下界={c['hull_lower_bound_m']} 外壳半径={c['hull_radius_m']:.3f} m "
              f"形状={res['quality']['shape']} 共面比="
              f"{res['quality']['camera_coplanar_ratio']}")
    return results


# --------------------------------------------------------------------------
# 叠加图
# --------------------------------------------------------------------------

def render_viz(wires_res, cams, mask_dir, image_dir, out_dir, args):
    import cv2
    os.makedirs(out_dir, exist_ok=True)
    COLORS = [(255, 0, 0), (0, 255, 255), (0, 255, 0), (255, 128, 0),
              (255, 0, 255), (255, 255, 255), (128, 255, 255), (0, 128, 255)]
    for wr in wires_res:
        wire = wr["wire"]
        p0 = np.asarray(wire["p0"], dtype=np.float64)
        d = np.asarray(wire["direction"], dtype=np.float64)
        segs = [r for r in wr["per_view"] if "seg_idx" in r]
        if not segs:
            continue
        segs.sort(key=lambda r: (r["dist_m"] is None,
                                  r["dist_m"] if r["dist_m"] is not None else 1e9))
        picked = segs[: args.viz_per_wire]
        for r in picked:
            nm = r["img_name"]
            cam = cams[nm]
            W, H = int(cam["width"]), int(cam["height"])
            img = cv2.imread(os.path.join(image_dir, nm), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.shape[:2] != (H, W):
                img = cv2.resize(img, (W, H))
            vis = img.copy()
            mask = load_mask(os.path.join(mask_dir, nm), W, H)
            if mask is not None and mask.any():
                col = vis[mask].astype(np.float32)
                vis[mask] = (0.45 * col + 0.55 * np.array([0, 0, 255],
                                                           dtype=np.float32)).astype(np.uint8)
            pr = ml.project_line_to_image(p0, d, cam)
            if pr is not None:
                a, b, c = pr
                if abs(b) > 1e-9:
                    u0, u1 = 0.0, float(W - 1)
                    v0 = -(a * u0 + c) / b
                    v1 = -(a * u1 + c) / b
                else:
                    v0, v1 = 0.0, float(H - 1)
                    u0 = -c / a if abs(a) > 1e-9 else 0.0
                    u1 = u0
                col = COLORS[(wire.get("id") or 0) % len(COLORS)]
                cv2.line(vis, (int(u0), int(v0)), (int(u1), int(v1)), col, 4, cv2.LINE_AA)
            cp = r.get("closest_point_enu")
            if cp is not None:
                cu, cv_, cz = project(np.asarray([cp]), cam)
                if np.isfinite(cu[0]) and 0 <= cu[0] < W and 0 <= cv_[0] < H:
                    cv2.circle(vis, (int(cu[0]), int(cv_[0])), 26, (0, 255, 255), 5)
                    cv2.putText(vis, f"{r['dist_m']:.2f}m",
                                (int(cu[0]) + 30, int(cv_[0])), cv2.FONT_HERSHEY_SIMPLEX,
                                1.4, (0, 255, 255), 4)
            txt = (f"wire {wire.get('id')} {wr['clearance']['status']} "
                   f"dist={r['dist_m']} occ={r['occluded_ratio']:.2f} "
                   f"zw={r['wire_depth_median_m']:.1f} zt={r['tree_depth_median_m']}")
            cv2.putText(vis, txt, (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
            if args.scale != 1.0:
                vis = cv2.resize(vis, (int(W * args.scale), int(H * args.scale)))
            out = os.path.join(out_dir, f"wire{wire.get('id')}_{nm.replace('.png', '.jpg')}")
            cv2.imwrite(out, vis)
            print(f"[viz] → {out}")


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="导线↔树 最短净空距离")
    ap.add_argument("--wires", default=None,
                    help="fit_cable_3d.py 的输出 JSON(「线路线」)")
    ap.add_argument("--hull_points", default=None,
                    help="cable_hull.py 的输出 npz/npy(「点云路线」)")
    ap.add_argument("--tree_ply", default=None)
    ap.add_argument("--tree_points", default=None)
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--cable_masks", required=True)
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--wire_radius", type=float, default=0.0)
    ap.add_argument("--min_seg_len", type=float, default=3.0)
    ap.add_argument("--sample_step", type=float, default=0.25)
    ap.add_argument("--t_range", type=float, default=400.0)
    ap.add_argument("--seg_tau_px", type=float, default=12.0,
                    help="导线投影与匹配笔画的垂距上限(px):超过就不算「这一段被看到」")
    ap.add_argument("--mask_dilate_px", type=int, default=5)
    ap.add_argument("--max_gap", type=int, default=3)
    ap.add_argument("--z_near", type=float, default=0.5)
    ap.add_argument("--occlude_win_px", type=float, default=6.0)
    ap.add_argument("--occlude_depth_tol", type=float, default=0.15)
    ap.add_argument("--embedded_ratio", type=float, default=0.5)
    ap.add_argument("--partial_ratio", type=float, default=0.15)
    ap.add_argument("--tree_box", default="",
                    help="树点云场景盒 x0,x1,y0,y1,z0,z1(米);空=不过滤")
    # 点云路线专用
    ap.add_argument("--hull_min_pts", type=int, default=200,
                    help="小于这个点数的连通域当噪声丢掉")
    ap.add_argument("--hull_occ_samples", type=int, default=2000,
                    help="遮挡判据每个分量最多取多少个外壳点(统计量,抽样够)")
    ap.add_argument("--hull_tree_sample", type=int, default=300000,
                    help="遮挡判据用的树点云抽样数")
    ap.add_argument("--viz_dir", default=None)
    ap.add_argument("--images", default=None)
    ap.add_argument("--viz_per_wire", type=int, default=3)
    ap.add_argument("--scale", type=float, default=0.4)
    args = ap.parse_args()

    if not (args.wires or args.hull_points):
        ap.error("必须给 --wires(线路线)或 --hull_points(点云路线)")
    if args.wires and args.hull_points:
        ap.error("--wires 与 --hull_points 二选一")

    t0 = time.time()
    if not (args.tree_ply or args.tree_points):
        ap.error("必须给 --tree_ply 或 --tree_points")
    tree_path = args.tree_ply or args.tree_points
    box = None
    if args.tree_box:
        box = tuple(float(x) for x in args.tree_box.split(","))
    tree_pts = load_tree_points(tree_path, box)
    print(f"[树] {len(tree_pts)} 点 ← {tree_path}")

    from scipy.spatial import cKDTree
    tree_kd = cKDTree(tree_pts)
    print(f"[树] KD-tree 建好({time.time() - t0:.1f}s)")

    cams = load_cameras(args.cameras)

    results = []
    method = "line"
    if args.hull_points:
        method = "hull"
        results = hull_route(args.hull_points, cams, tree_pts, tree_kd, args)
    else:
        with open(args.wires, "r", encoding="utf-8") as f:
            W = json.load(f)
        wires = W["wires"] if isinstance(W, dict) else W
        ft_cache = {}
        for wire in wires:
            res = wire_clearance(wire, cams, tree_pts, tree_kd, args.cable_masks,
                                 args, ft_cache=ft_cache)
            res["wire"] = wire
            results.append(res)
            c = res["clearance"]
            print(f"  导线 {res['id']:>3} [{res['family']}] "
                  f"{c['status']:<8} 净空={c['value_m']} "
                  f"距离={c['min_dist_m']} 遮挡率={c['occluded_ratio']:.2f} "
                  f"导线深={c['wire_depth_median_m']} 树深={c['tree_depth_median_m']} "
                  f"观测段={c['n_segments']}")

    free = [r["clearance"]["value_m"] for r in results
            if r["clearance"]["status"] == "free" and r["clearance"]["value_m"] is not None]
    n_emb = sum(1 for r in results if r["clearance"]["status"] == "embedded")
    n_par = sum(1 for r in results if r["clearance"]["status"] == "partial")
    n_unk = sum(1 for r in results if r["clearance"]["status"] == "unknown")
    # ⚠️ **场景最小净空必须把「穿过树」的 0 算进去**:
    #    只在 free 里取最小值的话,一根线扎进树冠(净空 0)会被跳过,
    #    summary 会报出 0.0125 m 这种「看着还有间隙」的数 —— 那是误导。
    #    min_clearance_m      = 场景最小净空(含 embedded/partial 的 0)
    #    min_free_clearance_m = 只在没有穿树的线上取最小值(诊断用)
    all_vals = [r["clearance"]["value_m"] for r in results
                if r["clearance"]["value_m"] is not None]
    summary = {
        "method": method,
        "n_wires": len(results),
        "n_embedded": n_emb, "n_partial": n_par,
        "n_free": len(free), "n_unknown": n_unk,
        "min_clearance_m": min(all_vals) if all_vals else None,
        "min_free_clearance_m": min(free) if free else None,
        "clearance_is_lower_bound": True,
    }
    if method == "hull":
        lb = [r["clearance"]["hull_lower_bound_m"] for r in results
              if r["clearance"]["hull_lower_bound_m"] is not None]
        summary["min_hull_lower_bound_m"] = min(lb) if lb else None
        summary["n_degenerate"] = sum(
            1 for r in results if r.get("quality", {}).get("degenerate"))

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        payload = {
            "meta": {
                "unit": "meter", "frame": "ENU",
                "method": method,
                "wires": args.wires, "hull_points": args.hull_points,
                "tree": tree_path,
                "cameras": args.cameras, "cable_masks": args.cable_masks,
                "n_tree_points": int(len(tree_pts)),
                "params": vars(args),
                "runtime_s": round(time.time() - t0, 2),
            },
            "wires": results,
            "summary": summary,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print(f"[Done] → {args.json_out}(用时 {time.time() - t0:.1f}s)")

    print("\n=== 汇总 ===")
    print(f"  导线 {summary['n_wires']} 根: embedded={n_emb} partial={n_par} "
          f"free={summary['n_free']} unknown={n_unk}")
    print(f"  最小净空(含穿过树的)= {summary['min_clearance_m']}"
          f"   最小净空(仅 free)= {summary['min_free_clearance_m']}")
    if method == "hull":
        print(f"  外壳严格下界最小 = {summary.get('min_hull_lower_bound_m')}"
              f"  退化分量 {summary.get('n_degenerate')}")

    if args.viz_dir and args.images and method == "line":
        render_viz(results, cams, args.cable_masks, args.images, args.viz_dir, args)


if __name__ == "__main__":
    main()
