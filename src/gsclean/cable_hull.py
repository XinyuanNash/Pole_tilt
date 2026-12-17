"""电缆掩码 → **多视角一致的合成点云**(视觉外壳)→ 导线的位置。

这就是用户提议的「虚拟模拟该空间中的点为均匀分布」的那条路线:
在场景 ROI 里**均匀撒点**(规则体素格心),逐帧把与掩码笔画**不一致**的点剔除,
活下来的点就是导线的合成点云(它**必然包含**真实导线 —— 多视角都一致的点
只能落在导线上)。

与 `fit_cable_3d.py`(方向族 + 1 自由度扫描)的关系:
    · 完全**独立**:不需要「线往哪个方向走」的先验,也不需要深度扫描;
    · 参数全是**像素/几何量**(体素边长、容差 px、支持度),不含场景物理量
      → 换场景不用重调;
    · 天然分出多根线:掩码里有几根线,点云就连通成几个分量。

⚠️ 五个必须记住的坑(和净空那条路线同源):

1. **笔画要按线段算距离**,不能用无限直线 —— 远处的点会投影到线上但根本不在
   被看到的那一段(投影在灭点附近时,无限直线会「命中」几百米外的点)。
2. **只能算被观测到的体素** —— 沿导线方向若与视线接近平行,外壳会一路延伸
   (本场景正是如此:相机沿街走,线也沿街走)。所以要记录每个体素的**支持度**
   (多少帧通过),并把「沿导线方向不受约束」标出来。
3. **树可能在导线前面** —— 只看点-点距离会漏判「穿过树」,必须配遮挡判据。
4. **外壳是导线的超集** —— 点-点距离是真实净空的**下界**,输出里要标
   `clearance_is_lower_bound`,并同时给出外壳半径让人判断保守程度。
5. **外壳可能是空的** —— 5 个原因(ROI 推错 / τ 太紧 / 支持度太高 / 某帧笔画
   提取失败 / 几何退化)。对策是**自适应阶梯**:τ ∈ {6,12,20,32} px ×
   支持度 ∈ {max(4,0.25n), max(2,0.10n), 1} × 测试级别(紧→松) × ROI 放大。
   **全空 ⇒ `status="unknown"`,绝不报数**(仓库既有原则:拒绝出假数)。

用法:
    python cable_hull.py --cameras out_cable/cameras.json \
        --masks data/cabletest/cable_masks --cache_2d /tmp/lines_all.json \
        --tree_ply out_cable/tree/first_cleaned.ply \
        --out out_cable/cable_hull.npz --json_out out_cable/cable_hull.json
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
import fit_line_masks as flm  # noqa: E402


# ---------------------------------------------------------------------------
# 帧:掩码 + 2D 笔画 + 相机
# ---------------------------------------------------------------------------

def load_frames(cams, mask_dir, cache_path, tau_px, min_px, max_lines, seed,
                ransac_iters, max_score_pts):
    """每一帧 = 相机 + 掩码 + 若干条 2D 直线(带端点)。"""
    by_name = {c.get("img_name", ""): c for c in cams}
    cached = {}
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            for fr in json.load(f)["frames"]:
                cached[fr["img_name"]] = fr["lines"]
    names = sorted(f for f in os.listdir(mask_dir)
                   if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp"))
    frames = []
    for nm in names:
        cam = by_name.get(nm)
        if cam is None:
            continue
        W, H = int(cam["width"]), int(cam["height"])
        m = flm.load_mask(os.path.join(mask_dir, nm), W, H)
        if m is None or int(m.sum()) < min_px:
            continue
        lines = cached.get(nm)
        if not lines:
            lines = flm.frame_2d_lines(m, tau_px, max_lines, min_px, seed,
                                       0.001, 0.001, 400.0, 2.0,
                                       ransac_iters, max_score_pts)
        if not lines:
            continue
        e0 = np.empty((len(lines), 2))
        e1 = np.empty((len(lines), 2))
        for li, l in enumerate(lines):
            a, b = ml._line_ends(l)
            e0[li] = a
            e1[li] = b
        frames.append({
            "img_name": nm, "cam": cam, "mask": m, "lines": lines,
            "e0": e0, "e1": e1,
            "R": np.asarray(cam["rotation"], dtype=np.float64),
            "C": np.asarray(cam["position"], dtype=np.float64),
        })
    return frames


def project(pts, cam):
    """世界点 → (u, v, z)。行向量约定:p_cam = (p − C) @ R_c2w。"""
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    pc = (np.asarray(pts, dtype=np.float64) - C[None, :]) @ R
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    return (cam["fx"] * pc[:, 0] / zs + cam["cx"],
            cam["fy"] * pc[:, 1] / zs + cam["cy"],
            z)


# ---------------------------------------------------------------------------
# 树的深度图(每帧):掩码像素处「树表面在多深」
# ---------------------------------------------------------------------------

class DepthMap:
    """一帧里树表面深度的**网格最小值**图(16 px 一格)。

    为什么用网格而不是 KD-tree:207 帧 × 116 万点建 KD-tree 要好几分钟,
    网格最小值只要一次向量化 scatter-min,快两个数量级。
    """

    def __init__(self, tree_pts, cam, W, H, cell_px=16):
        self.cell = int(cell_px)
        self.gw = (W + self.cell - 1) // self.cell
        self.gh = (H + self.cell - 1) // self.cell
        u, v, z = project(tree_pts, cam)
        ok = (z > 0.3) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
        g = np.full((self.gh * self.gw,), np.inf)
        if ok.any():
            gi = np.minimum((v[ok] / self.cell).astype(int), self.gh - 1)
            gj = np.minimum((u[ok] / self.cell).astype(int), self.gw - 1)
            np.minimum.at(g, gi * self.gw + gj, z[ok])
        self.grid = g.reshape(self.gh, self.gw)
        self.n = int(ok.sum())

    def at(self, u, v):
        """查询像素 (u,v) 处的树表面深度(没有 → inf)。"""
        gi = np.clip((v / self.cell).astype(int), 0, self.gh - 1)
        gj = np.clip((u / self.cell).astype(int), 0, self.gw - 1)
        return self.grid[gi, gj]


# ---------------------------------------------------------------------------
# ROI:从数据推出来,不用手调
# ---------------------------------------------------------------------------

def derive_roi(frames, tree_pts=None, roi_margin=12.0, z_half=15.0,
               depth_slab=5.0, min_pts=200):
    """ROI = 相机位置包围盒(外扩 margin)× z 范围。

    z 范围:相机高度 ± z_half,再用「掩码像素处的树表面」的 z 分布收紧
    (导线就在树的前面一点点,这个面就是导线所在的高度带)。
    """
    C = np.stack([f["C"] for f in frames])
    lo = C.min(axis=0) - np.array([roi_margin, roi_margin, 0.0])
    hi = C.max(axis=0) + np.array([roi_margin, roi_margin, 0.0])
    lo[2] = C[:, 2].min() - z_half
    hi[2] = C[:, 2].max() + z_half
    info = {"z_half_m": z_half}
    if tree_pts is not None and len(tree_pts):
        surf = []
        for f in frames:
            dm = DepthMap(tree_pts, f["cam"], int(f["cam"]["width"]),
                          int(f["cam"]["height"]))
            ys, xs = np.nonzero(f["mask"])
            if len(ys) == 0:
                continue
            step = max(1, len(ys) // 20000)
            ys, xs = ys[::step], xs[::step]
            d = dm.at(xs.astype(float), ys.astype(float))
            fin = np.isfinite(d)
            if not fin.any():
                continue
            u = xs[fin].astype(float)
            v = ys[fin].astype(float)
            xn = (u - f["cam"]["cx"]) / f["cam"]["fx"]
            yn = (v - f["cam"]["cy"]) / f["cam"]["fy"]
            w = np.stack([xn, yn, np.ones(len(xn))], axis=1) @ f["R"].T
            w = w / np.linalg.norm(w, axis=1)[:, None]
            surf.append(f["C"][None, :] + d[fin][:, None] * w)
        if surf:
            P = np.concatenate(surf, axis=0)
            sz0 = float(np.percentile(P[:, 2], 1.0))
            sz1 = float(np.percentile(P[:, 2], 99.0))
            lo[2] = max(lo[2], sz0 - depth_slab)
            hi[2] = min(hi[2], sz1 + depth_slab)
            info["tree_surface_z"] = [sz0, sz1]
    return lo, hi, info


def grid_centers(lo, hi, h):
    """规则体素的格心。"""
    n = np.maximum(np.round((hi - lo) / h).astype(int), 1)
    axes = [lo[i] + h / 2.0 + h * np.arange(n[i]) for i in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)
    return g.reshape(-1, 3), h


def subdivide(pts, h):
    """每个幸存的格子 → 8 个子格的格心。"""
    off = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                    for sz in (-1, 1)], dtype=np.float64) * (h / 4.0)
    return (pts[:, None, :] + off[None, :, :]).reshape(-1, 3), h / 2.0


# ---------------------------------------------------------------------------
# 一致性测试
# ---------------------------------------------------------------------------

def seg_distance(uv, e0, e1):
    """点到若干条**线段**的最小像素距离。

    ⚠️ 必须是线段:用无限直线时,远处的点会投影到灭点附近而「命中」,
    把几百米外的背景也算成导线上的点。
    """
    ev = e1 - e0
    L = np.linalg.norm(ev, axis=1)
    eh = ev / np.maximum(L, 1e-9)[:, None]
    d = uv[:, None, :] - e0[None, :, :]                  # (N,L,2)
    s = np.clip((d * eh[None, :, :]).sum(axis=2), 0.0, L[None, :])
    proj = e0[None, :, :] + s[..., None] * eh[None, :, :]
    return np.linalg.norm(uv[:, None, :] - proj, axis=2).min(axis=1)


def carve(pts, frames, tau_px, test_level, cell_r=0.0, z_near=0.5,
          depth_tol=None, depths=None):
    """逐帧雕刻,返回 (通过帧数 n_pass, 可见帧数 n_seen)。

    test_level:
        "tight" —— 投影后到该帧笔画**线段**的像素距离 ≤ tau_px;
        "loose" —— 投影落进**膨胀后的电缆掩码**就算通过(掩码是实心区域,
                    不会因为某帧笔画没抓到而失败)。

    ⚠️ `cell_r` = 当前体素的外接球半径(米)。**容差必须随体素大小放大**:
       一个 0.8 m 的格子在 20 m 外投影出来有 100 多 px 大,只拿格心去量
       6 px 的容差,格子中心永远「不合格」—— 粗层会把整根导线全杀掉。
       正确的判据是「格子里**有一点**落在容差内」,于是像素容差要加上
       格子自己投影出来的半径:r_px = cell_r · f / z。
    """
    N = len(pts)
    n_pass = np.zeros(N, dtype=np.int32)
    n_seen = np.zeros(N, dtype=np.int32)
    for fj, f in enumerate(frames):
        cam = f["cam"]
        W, H = int(cam["width"]), int(cam["height"])
        u, v, z = project(pts, cam)
        uu = np.rint(u).astype(np.int64)
        vv = np.rint(v).astype(np.int64)
        seen = (z > z_near) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
        n_seen += seen
        if not seen.any():
            continue
        idx = np.nonzero(seen)[0]
        if test_level == "loose":
            m = f["mask_dilated"]
            ok = m[np.clip(vv[idx], 0, H - 1), np.clip(uu[idx], 0, W - 1)]
            # 体素比像素大 → 中心落在掩码外也可能整格相交 ⇒ 再看 6 个面心
            if cell_r > 0:
                h = cell_r * 2.0 / np.sqrt(3.0)
                for ax in range(3):
                    for sgn in (-1.0, 1.0):
                        off = np.zeros(3)
                        off[ax] = sgn * h
                        u2, v2, _ = project(pts[idx] + off[None, :], cam)
                        ok |= m[np.clip(np.rint(v2).astype(np.int64), 0, H - 1),
                                np.clip(np.rint(u2).astype(np.int64), 0, W - 1)]
        else:
            uv = np.stack([u[idx], v[idx]], axis=1)
            dist = seg_distance(uv, f["e0"], f["e1"])
            tol = tau_px + (cell_r * cam["fx"] / np.maximum(z[idx], 1e-6))
            ok = dist <= tol
        if depth_tol is not None and depths is not None:
            dm = depths[fj]
            dtree = dm.at(u[idx], v[idx])
            ok = ok & (dtree > (z[idx] - depth_tol))
        n_pass[idx[ok]] += 1
    return n_pass, n_seen


# ---------------------------------------------------------------------------
# 自适应阶梯:外壳为空时的兜底
# ---------------------------------------------------------------------------

def ladder(tau_list, support_list, levels):
    """按「τ 从小到大、支持度从高到低」的顺序给出所有组合。"""
    out = []
    for level in levels:
        for tau in tau_list:
            for sup in support_list:
                out.append({"tau_px": tau, "support": sup, "test_level": level})
    return out


def support_threshold(sup_spec, n_seen):
    """支持度阈值 = max(绝对下限, ceil(比例 × 看得见的帧数))。

    ⚠️ 绝对下限**不能省**:只看比例时,「只在 1~2 帧里被看见」的点会拿到
    阈值 1,于是「蒙混过关 1 帧」的点全部留下 —— 外壳会变成一坨浆糊
    (合成用例里 168 万个点、离真线 17 m,就是这么来的)。
    """
    if isinstance(sup_spec, tuple):
        abs_min, frac = sup_spec
        return np.maximum(int(abs_min),
                          np.ceil(frac * n_seen)).astype(np.int32)
    return np.full(len(n_seen), int(sup_spec), dtype=np.int32)


def build_hull(frames, lo, hi, voxel, combos, min_pts, coarse_factor=8,
               n_levels=None, z_near=0.5, depth_tol=None, depths=None,
               min_probe=2, log=print):
    """按阶梯逐个组合试,返回第一个能出 ≥min_pts 个点的外壳。

    ⚠️ 粗层只是**可行性探针**:一根细导线在最粗的一层上只占 1~几个格子,
       远少于 `min_pts` —— 所以粗层只要求「至少 min_probe 个格子活下来」,
       `min_pts` 要在**最细**一层上判定。
    """
    tried = []
    for combo in combos:
        # 先在**最粗**一层上试:能不能活下来
        h = voxel * coarse_factor
        pts, h = grid_centers(lo, hi, h)
        cell_r = h * np.sqrt(3.0) / 2.0
        n_pass, n_seen = carve(pts, frames, combo["tau_px"], combo["test_level"],
                               cell_r=cell_r, z_near=z_near,
                               depth_tol=depth_tol, depths=depths)
        thr = support_threshold(combo["support"], n_seen)
        keep = n_pass >= thr
        n0 = int(keep.sum())
        tried.append({**combo, "coarse_pts": int(len(pts)),
                      "coarse_kept": n0, "level": "coarse"})
        log(f"  [粗] τ={combo['tau_px']:>4} 支持={combo['support']} "
            f"级别={combo['test_level']}: {n0}/{len(pts)} 个粗格存活")
        if n0 < min_probe:
            continue
        # 逐层细分
        cur = pts[keep]
        support = n_pass[keep]
        nlevel = n_levels if n_levels else int(round(np.log2(coarse_factor)))
        for lv in range(nlevel):
            cur, h = subdivide(cur, h)
            cell_r = h * np.sqrt(3.0) / 2.0
            n_pass, n_seen = carve(cur, frames, combo["tau_px"],
                                   combo["test_level"], cell_r=cell_r,
                                   z_near=z_near, depth_tol=depth_tol,
                                   depths=depths)
            thr = support_threshold(combo["support"], n_seen)
            keep2 = n_pass >= thr
            support = n_pass[keep2]
            n_kept = int(keep2.sum())
            if n_kept == 0:
                cur = cur[:0]
                support = support[:0]
                break
            cur = cur[keep2]
            log(f"  [细] 层 {lv + 1}: 体素 {h:.3f} m,存活 {n_kept}/{len(keep2)}")
        if len(cur) >= min_pts:
            tried[-1]["level"] = "full"
            return cur, support, h, combo, tried
        tried[-1]["fine_pts"] = int(len(cur))
    return None, None, None, None, tried


# ---------------------------------------------------------------------------
# 连通域:一根线 = 一个分量
# ---------------------------------------------------------------------------

def components(pts, radius):
    """KD-tree 连通域(体素级的聚类)。"""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(pts) == 0:
        return np.zeros(0, dtype=int), 0
    kd = cKDTree(pts)
    pairs = kd.query_pairs(radius, output_type="ndarray")
    n = len(pts)
    if len(pairs) == 0:
        return np.arange(n), n
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                   shape=(n, n))
    ncomp, lab = connected_components(g, directed=False)
    return lab, ncomp


# ---------------------------------------------------------------------------
# 退化检测:这个外壳能不能拿来算净空?
# ---------------------------------------------------------------------------

def coplanar_ratio(cam_positions, p0, d):
    """相机与「线」共面的程度。

    一根三维直线被 N 个相机看到时,「像直线的锥」= **过该相机且含该线的平面**。
    这些平面之交:
      · 相机位置**不**与该线共面 → 交于**一条线** ⇒ 外壳是**细管** ✅
      · 相机与该线**共面**(比如沿街飞行、线也沿街)→ 交于**一个平面**
        ⇒ 外壳是**一张板** ❌ —— 板没有「横向厚度」,点-点距离算不出净空。

    判据:把所有相机位置投影到 ⊥d 平面上,它们应当张成一个**二维**区域;
    若只张成一条线(第二奇异值 ≈ 0),说明相机全在同一个 ⊥d 平面里 ⇒ 共面。
    返回 s1/s0:0 = 完全共面(退化),1 = 视差充分。
    """
    P = np.asarray(cam_positions, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    v = P - np.asarray(p0, dtype=np.float64)[None, :]
    perp = v - np.outer(v @ d, d)
    cen = perp.mean(axis=0)
    _u, s, _vt = np.linalg.svd(perp - cen, full_matrices=False)
    s = np.asarray(s, dtype=np.float64)
    if len(s) < 2 or s[0] < 1e-9:
        return 0.0
    return float(s[1] / s[0])


def shape_of(ext):
    """按 PCA 展布判形状:tube(细管)/ sheet(板)/ blob(团)。"""
    e = np.sort(np.asarray(ext, dtype=np.float64))[::-1]
    if e[0] < 1e-9:
        return "degenerate"
    if e[1] < 0.5 * e[0] and e[2] < 0.5 * e[0]:
        return "tube"
    if e[2] < 0.5 * e[0]:
        return "sheet"
    return "blob"


def cross_section_profile(sel, cen, d, cam_pos=None):
    """横截面半径随「深度」怎么变(切 4 档)。

    视觉外壳的经典毛病是**锥形**:离相机越远,像素容差允许的锥越粗,
    于是外壳在远端越张越开,把好几根平行的线糊成一团。
    所以要按**深度**(到最近相机的距离)分档,而不是按主方向的位置分档。
    """
    v = sel - cen
    perp = v - np.outer(v @ d, d)
    r = np.linalg.norm(perp, axis=1)
    if cam_pos is not None and len(cam_pos):
        # 到最近相机的距离当作深度
        dep = np.min(np.linalg.norm(
            sel[:, None, :] - cam_pos[None, :, :], axis=2), axis=1)
    else:
        dep = v @ d
    qs = np.percentile(dep, [0, 25, 50, 75, 100])
    prof = []
    for i in range(4):
        m = (dep >= qs[i]) & (dep <= qs[i + 1])
        prof.append(float(np.median(r[m])) if m.any() else 0.0)
    return prof


def classify_hull(sel, cen, d, ext, prof, expected_thickness, voxel=0.0):
    """给一个外壳分量定性:tube / cone / sheet / blob,以及「太肥」与否。

    expected_thickness = 像素容差在该深度上的三维厚度(τ·z/f):
    理想的外壳管半径应该跟它同量级。半径大出好几倍 ⇒ 外壳把好几根线糊在一起,
    或者把线旁边的背景也雕进来了 ⇒ 不能拿来算「某一根线」的净空。

    ⚠️ 判「太肥」的下限不能只用像素厚度:外壳是**体素**点云,半径再小也
    小不过体素本身(0.1 m 体素 ⇒ 最小半径 ~0.06 m)。所以下限取
    max(3×像素厚度, 1.5×体素)。
    """
    e = np.sort(np.asarray(ext, dtype=np.float64))[::-1]
    aspect = (e[1] / e[2]) if e[2] > 1e-9 else float("inf")
    growth = (prof[-1] / prof[0]) if prof[0] > 1e-9 else float("inf")
    radius = float(np.median(prof))
    if growth >= 2.0 and (prof[-1] - prof[0]) >= 0.25:
        shape = "cone"
    elif aspect >= 5.0:
        shape = "sheet"
    elif e[1] < 0.5 * e[0] and e[2] < 0.5 * e[0]:
        shape = "tube"
    else:
        shape = "blob"
    lim = max(3.0 * expected_thickness, 1.5 * voxel)
    fat = radius > lim
    return shape, aspect, growth, radius, fat


def median_depth(sel, cams, max_sample=2000, seed=0):
    """这个分量在相机前方的**深度中位数**(沿光轴,不是欧氏距离)。

    外壳的「该有多粗」是按深度算的:像素容差 τ 在深度 z 处对应三维厚度
    ≈ τ·z/f。所以要先知道这个分量大概在多深的地方。
    """
    if len(cams) == 0 or len(sel) == 0:
        return 0.0
    rng = np.random.default_rng(seed)
    if len(sel) > max_sample:
        sel = sel[rng.choice(len(sel), max_sample, replace=False)]
    zs = []
    for c in cams:
        R = np.asarray(c["rotation"], dtype=np.float64)
        C = np.asarray(c["position"], dtype=np.float64)
        z = (sel - C[None, :]) @ R[:, 2]
        z = z[z > 0.5]
        if len(z):
            zs.append(float(np.median(z)))
    return float(np.median(zs)) if zs else 0.0


def expected_thickness(cam_pos, fx_list, cen, tau_px, depth=None):
    """像素容差 τ 在这个深度上的三维厚度 ≈ τ·z/f(m)。

    一根真的电线,外壳管半径应该是这个量级;大出好几倍说明外壳「胖」了。
    """
    if depth is None:
        d = np.linalg.norm(cam_pos - cen[None, :], axis=1)
        depth = float(np.median(d))
    f = float(np.median(fx_list)) if len(fx_list) else 1200.0
    if depth <= 1e-6 or f <= 1e-6:
        return 0.0
    return float(tau_px * depth / f)


def save_hull_npz(path, pts, support, label, h, comps, n_degen):
    """存 npz:点 + 支持度 + 分量标签 + 逐分量的退化信息。

    退化信息也放进 npz,免得下游工具(cable_clearance.py)再去翻 JSON。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    ncomp = int(max(int(label.max()) + 1, len(comps), 1))
    cr = np.zeros(ncomp, dtype=np.float64)
    cdeg = np.zeros(ncomp, dtype=bool)
    csh = np.array([""] * ncomp, dtype=object)
    cfat = np.zeros(ncomp, dtype=bool)
    for c in comps:
        i = int(c["label"])
        if i >= ncomp:
            continue
        cr[i] = c["camera_coplanar_ratio"]
        cdeg[i] = c["degenerate"]
        csh[i] = c["shape"]
        cfat[i] = c["too_fat"]
    np.savez_compressed(path, pts=pts, support=support, label=label,
                        voxel=h, comp_degenerate=cdeg,
                        comp_coplanar_ratio=cr, comp_shape=csh,
                        comp_too_fat=cfat,
                        hull_degenerate=np.array(bool(n_degen)))
    print(f"[Done] → {path}")


# ---------------------------------------------------------------------------

def analyze_components(pts, support, lab, ncomp, cam_pos, fx_list, args,
                       cams=None, log=print):
    """逐分量的统计 + 退化判定。返回 (comps, n_degenerate)。"""
    comps = []
    n_degen = 0
    for ci in range(ncomp):
        sel = pts[lab == ci]
        if len(sel) < args.min_comp_pts:
            continue
        cen = sel.mean(axis=0)
        _u, s_, vt = np.linalg.svd(sel - cen, full_matrices=False)
        d = vt[0]
        ext = s_ / np.sqrt(len(sel))
        proj = (sel - cen) @ d
        length = float(np.percentile(proj, 95) - np.percentile(proj, 5))
        prof = cross_section_profile(sel, cen, d, cam_pos)
        rad = float(np.median(np.linalg.norm(
            (sel - cen) - np.outer((sel - cen) @ d, d), axis=1)))
        dep = median_depth(sel, cams) if cams is not None else 0.0
        et = expected_thickness(cam_pos, fx_list, cen, args.tau_px, depth=dep)
        shape, aspect, growth, radius, fat = classify_hull(
            sel, cen, d, ext, prof, et, voxel=args.voxel)
        cr = coplanar_ratio(cam_pos, cen, d)

        reasons = []
        if shape == "cone":
            reasons.append("外壳是**锥形**(越深越宽,末端半径 %.2f m ÷ 首端 %.2f m):"
                           "它把好几根平行的线糊成了一团"
                           % (prof[-1], prof[0]))
        elif shape == "sheet":
            reasons.append("外壳是**一张板**(横截面长短轴比 %.1f):"
                           "定不出线的位置" % aspect)
        elif shape != "tube":
            reasons.append("外壳是**一团**(不是细管):PCA 展布 %s m"
                           % np.round(ext, 3).tolist())
        if fat:
            lim = max(3.0 * et, 1.5 * args.voxel)
            reasons.append("外壳**太肥**:半径 %.2f m,像素容差只该有 %.2f m"
                           "(体素下限 %.2f m)—— 分不清是几根线还是一片背景"
                           % (radius, et, lim))
        if cr < args.coplanar_ratio_min:
            reasons.append("相机与这条线近乎共面(共面比 %.3f < %.3f):"
                           "视觉外壳退化成一个平面"
                           % (cr, args.coplanar_ratio_min))
        degen = bool(reasons)
        if degen:
            n_degen += 1
        comps.append({
            "label": int(ci), "n_points": int(len(sel)),
            "centroid": cen.tolist(), "axis": d.tolist(),
            "length_m": length, "radius_m": rad,
            "bbox_min": sel.min(axis=0).tolist(),
            "bbox_max": sel.max(axis=0).tolist(),
            "support_median": float(np.median(support[lab == ci])),
            "pca_extents_m": ext.tolist(),
            "shape": shape,
            "cross_section_profile_m": prof,
            "cross_section_growth": growth,
            "cross_section_aspect": aspect,
            "median_depth_m": dep,
            "expected_thickness_m": et,
            "too_fat": bool(fat),
            "camera_coplanar_ratio": cr,
            "degenerate": degen,
            "degenerate_reason": ("; ".join(reasons) if reasons else None),
        })
        log(f"   分量 {ci}: {len(sel):7d} 点 长 {length:6.2f} m "
            f"半径 {rad:.3f} m 支持中位 {np.median(support[lab == ci]):.0f} "
            f"形状={shape} 端半径 {prof[0]:.2f}→{prof[-1]:.2f} "
            f"共面比={cr:.3f}"
            + ("  ** 退化 **" if degen else ""))
    return comps, n_degen


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(
        description="电缆掩码 → 多视角一致的合成点云(视觉外壳)")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--cache_2d", default=None, help="2D 笔画缓存(JSON)")
    ap.add_argument("--tree_ply", default=None,
                    help="树点云:给「导线在树前面」提供深度标尺 + 收紧 ROI")
    ap.add_argument("--out", default=None, help="输出 npz(点 + 支持度 + 分量)")
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--voxel", type=float, default=0.10, help="最终体素边长(m)")
    ap.add_argument("--tau_px", type=float, default=6.0,
                    help="像素容差(默认 6;空了就按阶梯自动放宽)")
    ap.add_argument("--min_support", type=int, default=4)
    ap.add_argument("--min_view_frac", type=float, default=0.25)
    ap.add_argument("--min_pts", type=int, default=200)
    ap.add_argument("--min_comp_pts", type=int, default=20,
                    help="小于这个点数的连通域当噪声丢掉")
    ap.add_argument("--coplanar_ratio_min", type=float, default=0.05,
                    help="相机/线共面比的下限:低于它就判这个分量退化"
                         "(共面 ⇒ 视觉外壳退化成一张板)")
    ap.add_argument("--roi_margin", type=float, default=12.0)
    ap.add_argument("--z_half", type=float, default=15.0)
    ap.add_argument("--roi", default="", help="手动 ROI x0,x1,y0,y1,z0,z1")
    ap.add_argument("--mask_dilate_px", type=int, default=5)
    ap.add_argument("--depth_tol", type=float, default=0.0,
                    help=">0 时要求候选点比该像素处的树表面更靠前(米)")
    ap.add_argument("--tree_sample", type=int, default=300000)
    ap.add_argument("--z_near", type=float, default=0.5)
    ap.add_argument("--max_lines", type=int, default=14)
    ap.add_argument("--tau2d_px", type=float, default=4.0)
    ap.add_argument("--min_px", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ransac_iters", type=int, default=6000)
    ap.add_argument("--max_score_pts", type=int, default=6000)
    ap.add_argument("--analyze_only", default=None,
                    help="只对已有的 npz 重算分量统计/退化判定(不重新雕刻)")
    ap.add_argument("--log", default="")
    args = ap.parse_args()

    t0 = time.time()
    cams = flm.load_cameras(args.cameras)

    # ---- 只重算分析(不重新雕刻) ---------------------------------------
    if args.analyze_only:
        z = np.load(args.analyze_only, allow_pickle=True)
        pts = np.asarray(z["pts"], dtype=np.float64)
        support = np.asarray(z["support"])
        lab = np.asarray(z["label"], dtype=int)
        h = float(z["voxel"])
        args.voxel = h
        ncomp = int(lab.max()) + 1
        cam_pos = np.array([np.asarray(c["position"], float) for c in cams])
        fx_list = [float(c.get("fx", 1200.0)) for c in cams]
        print(f"[外壳] 从 {args.analyze_only} 读入 {len(pts)} 点,{ncomp} 个分量")
        comps, n_degen = analyze_components(pts, support, lab, ncomp, cam_pos,
                                            fx_list, args, cams=cams, log=print)
        if n_degen:
            print(f"[外壳] ⚠️ {n_degen}/{len(comps)} 个分量退化")
        else:
            print("[外壳] 所有分量都可用")
        if args.out:
            save_hull_npz(args.out, pts, support, lab, h, comps, n_degen)
        if args.json_out:
            payload = {
                "meta": {"tool": "cable_hull", "mode": "analyze_only",
                         "source": args.analyze_only,
                         "cameras": args.cameras,
                         "params": vars(args),
                         "runtime_s": round(time.time() - t0, 2)},
                "status": "ok",
                "effective": {"voxel_m": h, "n_points": int(len(pts))},
                "n_components": int(ncomp),
                "n_degenerate": int(n_degen),
                "degenerate": bool(n_degen),
                "components": comps,
            }
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".",
                        exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            print(f"[Done] → {args.json_out}")
        return

    frames = load_frames(cams, args.masks, args.cache_2d, args.tau2d_px,
                         args.min_px, args.max_lines, args.seed,
                         args.ransac_iters, args.max_score_pts)
    print(f"[帧] {len(frames)} 帧,共 {sum(len(f['lines']) for f in frames)} 条 2D 笔画")
    for f in frames:
        f["mask_dilated"] = ml.dilate_mask(f["mask"], args.mask_dilate_px)

    tree_pts = None
    depths = None
    if args.tree_ply:
        from pointcloud_io import read_ply_points
        xyz, _, _ = read_ply_points(args.tree_ply)
        tree_pts = np.asarray(xyz, dtype=np.float64)
        if len(tree_pts) > args.tree_sample:
            rng = np.random.default_rng(0)
            tree_pts = tree_pts[rng.choice(len(tree_pts), size=args.tree_sample,
                                           replace=False)]
        print(f"[树] {len(tree_pts)} 点 ← {args.tree_ply}")

    if args.roi:
        v = [float(x) for x in args.roi.split(",")]
        lo = np.array(v[0::2])
        hi = np.array(v[1::2])
        roi_info = {"manual": True}
    else:
        lo, hi, roi_info = derive_roi(frames, tree_pts, args.roi_margin,
                                       args.z_half)
    print(f"[ROI] {np.round(lo, 2)} .. {np.round(hi, 2)}  {roi_info}")

    if args.depth_tol > 0 and tree_pts is not None:
        print("[深度] 逐帧建树表面深度图 ...")
        depths = []
        for f in frames:
            depths.append(DepthMap(tree_pts, f["cam"], int(f["cam"]["width"]),
                                    int(f["cam"]["height"])))
        print(f"[深度] {len(depths)} 张深度图")

    # ---- 自适应阶梯 ----------------------------------------------------
    tau_list = sorted({args.tau_px, 6.0, 12.0, 20.0, 32.0})
    sup_list = [(args.min_support, args.min_view_frac),
                (2, 0.10), (1, 0.0)]
    combos = ladder(tau_list, sup_list, ["tight", "loose"])

    pts, support, h, combo, tried = build_hull(
        frames, lo, hi, args.voxel, combos, args.min_pts,
        depth_tol=(args.depth_tol if args.depth_tol > 0 else None),
        depths=depths, z_near=args.z_near)

    if pts is None:
        print(f"[外壳] ❌ 空 —— 试过 {len(tried)} 个组合都没有 ≥{args.min_pts} 个点")
        print("[外壳] ⇒ status=unknown,不报任何数值")
        if args.json_out:
            payload = {
                "meta": {"tool": "cable_hull", "cameras": args.cameras,
                         "masks": args.masks, "params": vars(args),
                         "runtime_s": round(time.time() - t0, 2)},
                "status": "unknown",
                "reason": "empty_hull",
                "roi": {"lo": lo.tolist(), "hi": hi.tolist(), **roi_info},
                "tried": tried,
            }
            os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".",
                        exist_ok=True)
            with open(args.json_out, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=1)
            print(f"[Done] → {args.json_out}")
        return

    print(f"[外壳] {len(pts)} 点,体素 {h:.3f} m,生效组合 {combo}")
    lab, ncomp = components(pts, radius=h * 1.8)
    print(f"[分量] {ncomp} 个(其中 ≥{args.min_comp_pts} 点的才有意义)")
    cam_pos = np.array([f["C"] for f in frames], dtype=np.float64)
    fx_list = [float(f["cam"].get("fx", 1200.0)) for f in frames]
    comps, n_degen = analyze_components(pts, support, lab, ncomp, cam_pos,
                                        fx_list, args, cams=cams, log=print)

    if n_degen:
        print(f"[外壳] ⚠️ {n_degen}/{len(comps)} 个分量退化 —— "
              f"这个外壳**不能**用来算净空(见 JSON 的 degenerate 字段)")
    else:
        print("[外壳] 所有分量都是细管且相机有视差 → 外壳可用")

    if args.out:
        save_hull_npz(args.out, pts, support, lab, h, comps, n_degen)

    if args.json_out:
        payload = {
            "meta": {"tool": "cable_hull", "cameras": args.cameras,
                     "masks": args.masks, "tree": args.tree_ply,
                     "params": vars(args),
                     "runtime_s": round(time.time() - t0, 2)},
            "status": "ok",
            "roi": {"lo": lo.tolist(), "hi": hi.tolist(), **roi_info},
            "effective": {**combo, "voxel_m": h, "n_points": int(len(pts))},
            "tried": tried,
            "n_components": int(ncomp),
            "n_degenerate": int(n_degen),
            "degenerate": bool(n_degen),
            "degenerate_note":
                ("存在退化分量:相机与线共面(沿街飞行 + 沿街的线)⇒ 视觉外壳"
                 "退化成一个平面,点-点距离**不能**代表净空。"
                 "这条路线只适合相机与线**不共面**的场景(比如绕线飞行)。"
                 if n_degen else None),
            "components": comps,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".",
                    exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print(f"[Done] → {args.json_out}")


if __name__ == "__main__":
    main()
