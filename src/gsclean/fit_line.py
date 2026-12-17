"""杆塔直线拟合:把清洗后的点云拟合成一条直线,给出直线方程和与地面的倾斜角。

输入通常是 run_cleaning_points.py 跑出来的 final_cleaned.ply
(clean_points.py 用 mask 从「杆塔 + 周围环境」里筛出来的杆塔点)。

方法:
    1. 可选:先用 DBSCAN(复用 dbscan_fallback.cluster_keep_mask)剔掉离群块
    2. RANSAC 直线拟合(两点最小集)→ 用内点做 TLS(总体最小二乘 / PCA)精修,迭代收敛
    3. 沿直线把内点做一维聚类分段,报告每段的区间、长度和与主方向的夹角(看杆身有没有折)
    4. 选一个「上方向」当作地面的法向,算直线与竖直方向、与地平面的夹角

关于「上方向」:
    VGGT 的世界坐标系**不是**重力对齐的(它的原点朝向由第一帧相机决定),
    所以「竖直」必须显式指定。本脚本支持:
        --up camera0        用 cameras.json 第 1 帧的相机上方向(默认,有 cameras.json 时)
        --up cameras        所有帧相机上方向的平均值
        --up z / y / x      直接取世界坐标某个轴
        --up vx,vy,vz       手动给一个向量
        --ground_ply        从一份地面点云拟合平面,用平面法向当「上」——最严谨的做法
    报告会把它算出来的每一种参考都列一遍,方便对比。

用法:
    python fit_line.py --ply ./out/final_cleaned.ply \
        --cameras_json ./out/cameras.json --json_out ./out/tower_line.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pointcloud_io as pio  # noqa: E402


# ---------------------------------------------------------------------------
# 读点
# ---------------------------------------------------------------------------
def load_points(path):
    """读点云(.ply / .xyz),返回 (N,3) float64。"""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".xyz", ".xyzrgb", ".txt", ".pts"):
        xyz, _colors = pio.read_xyz_points(path)
    else:
        xyz, _colors, _ply = pio.read_ply_points(path)
    xyz = np.asarray(xyz, dtype=np.float64)
    if len(xyz) < 3:
        raise ValueError(f"{path} 里只有 {len(xyz)} 个点,拟合不了直线")
    return xyz


def median_nn_distance(xyz, max_sample=20000, seed=0):
    """最近邻距离的中位数(和 cleanply.py 的 auto_eps 同一个思路,用来自动定阈值)。"""
    from scipy.spatial import cKDTree

    n = len(xyz)
    if n > max_sample:
        rng = np.random.default_rng(seed)
        xyz = xyz[rng.choice(n, max_sample, replace=False)]
    tree = cKDTree(xyz)
    d, _ = tree.query(xyz, k=2)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]
    if len(nn) == 0:
        return 0.0
    return float(np.median(nn))


# ---------------------------------------------------------------------------
# 直线
# ---------------------------------------------------------------------------
def point_line_distance(pts, p0, d):
    """点到直线的距离(直线过 p0、方向为单位向量 d)。"""
    v = pts - p0
    perp = v - np.outer(v @ d, d)
    return np.linalg.norm(perp, axis=1)


def tls_line(xyz):
    """总体最小二乘(PCA)拟合直线,返回 (直线上一点 p0, 单位方向 d, 奇异值 s)。

    奇异值 s[0] >= s[1] >= s[2],是 **Frobenius 范数**意义下的:
        标准差 = s / sqrt(N)
    s[0]/s[1] 越大,点云越像一条线;接近 1 说明更像一片面/一个球。
    """
    c = xyz.mean(axis=0)
    _u, s, vt = np.linalg.svd(xyz - c, full_matrices=False)
    return c, vt[0], s


def tls_line_spread(xyz):
    """返回 PCA 的三个主方向上的标准差(沿直线 / 垂直两个方向)。"""
    if len(xyz) < 2:
        return np.zeros(3)
    _u, s, _vt = np.linalg.svd(xyz - xyz.mean(axis=0), full_matrices=False)
    return s / np.sqrt(len(xyz))


def ransac_line(xyz, iters=2000, inlier_dist=0.01, seed=0, max_score_pts=20000):
    """RANSAC 直线拟合(两点最小集)。返回 (p0, d, 内点数)。"""
    n = len(xyz)
    rng = np.random.default_rng(seed)
    if n > max_score_pts:
        sub = xyz[rng.choice(n, max_score_pts, replace=False)]
    else:
        sub = xyz

    best_p0, best_d, best_cnt = None, None, -1
    for _ in range(iters):
        i, j = rng.integers(0, n, 2)
        if i == j:
            continue
        p0 = xyz[i]
        d = xyz[j] - p0
        length = float(np.linalg.norm(d))
        if length < 1e-12:
            continue
        d = d / length
        cnt = int((point_line_distance(sub, p0, d) <= inlier_dist).sum())
        if cnt > best_cnt:
            best_cnt, best_p0, best_d = cnt, p0, d
    if best_p0 is None:
        raise ValueError("RANSAC 没能取到一条有效直线")
    return best_p0, best_d, best_cnt


def refine_line(xyz, p0, d, inlier_dist, iters=10):
    """用内点做 TLS 精修并迭代重新选内点。返回 (p0, d, 内点掩码)。"""
    mask = point_line_distance(xyz, p0, d) <= inlier_dist
    for _ in range(iters):
        if int(mask.sum()) < 2:
            break
        c, d_new, _s = tls_line(xyz[mask])
        new_mask = point_line_distance(xyz, c, d_new) <= inlier_dist
        if np.array_equal(new_mask, mask):
            return c, d_new, mask
        p0, d, mask = c, d_new, new_mask
    return p0, d, mask


def segment_inliers(xyz, p0, d, mask, gap=None):
    """沿直线把内点做一维聚类分段。

    gap: 相邻两点的 t 间距超过它就算断开。默认按「点间距」的若干倍给,
          比按 t 的中位间距更稳(点云疏密不均时后者会被密集段带偏)。

    返回 [{"t_min", "t_max", "count", "length", "angle_to_main"}]
    angle_to_main 是这一段自己的方向与主直线的夹角(度),用来判断杆身有没有折/斜。
    """
    pts = xyz[mask]
    if len(pts) < 2:
        return []
    t = (pts - p0) @ d
    order = np.argsort(t)
    t = t[order]
    pts = pts[order]
    dt = np.diff(t)
    if gap is None:
        gap = float(np.median(dt))
    cuts = list(np.where(dt > gap)[0])

    segments = []
    bounds = []
    start = 0
    for c in cuts:
        bounds.append((start, int(c)))
        start = int(c) + 1
    bounds.append((start, len(t) - 1))

    for a, b in bounds:
        if b <= a:
            continue
        seg_pts = pts[a : b + 1]
        seg_len = float(t[b] - t[a])
        ang = 0.0
        if len(seg_pts) >= 2:
            _c, d_seg, _s = tls_line(seg_pts)
            if float(d_seg @ d) < 0:
                d_seg = -d_seg
            ang = float(np.degrees(np.arccos(np.clip(float(d_seg @ d), -1.0, 1.0))))
        segments.append(
            {
                "t_min": float(t[a]),
                "t_max": float(t[b]),
                "count": int(b - a + 1),
                "length": seg_len,
                "angle_to_main": ang,
            }
        )
    return segments


# ---------------------------------------------------------------------------
# 分层拟合(layered):逐层取中心,再用中心点拟合直线
#
# 实验室方法:把杆身沿高度方向切成若干层,每层取 X / Y / Z 的中位作为该层中心,
# 再用这些中心点拟合一条空间直线。用中位数而不是均值,是为了让少量错点不影响中心。
#
# 两条实测经验(data/test2 的 VGGT 杆塔数据,见 README 的 Pipeline 5):
#   1) 必须用**逐坐标**中位 np.median(pts, axis=0)。换成「截面 2D 取中位 + 单独再算
#      一个 t」,方向误差会从 0.33° 变成 0.67°。
#   2) 每层只看到杆身 58%~88% 的圆周,圆心外推是病态的 —— 自由半径的圆拟合比中位
#      中心差 10 倍(3.83° vs 0.33°)。所以圆拟合只作可选开关,而且必须报告弧覆盖度、
#      并在退化时自动回退到中位中心。
# ---------------------------------------------------------------------------
def angle_between(d1, d2):
    """两个方向向量的夹角(度)。对符号不敏感(取 |dot|),0° = 同向。"""
    a = np.asarray(d1, dtype=np.float64)
    b = np.asarray(d2, dtype=np.float64)
    c = abs(float(np.clip(float(a @ b), -1.0, 1.0)))
    return float(np.degrees(np.arccos(c)))


def cross_section_basis(d):
    """给定轴向 d,返回与 d 正交的两个单位向量 (e1, e2):截面坐标系。

    构造法和本文件「隐式形式」那段(helper / n1 / n2)一样。
    """
    d = np.asarray(d, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(d @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    e1 = np.cross(d, helper)
    e1 = e1 / max(float(np.linalg.norm(e1)), 1e-12)
    e2 = np.cross(d, e1)
    return e1, e2


def slice_layers(t, n_layers, mode="height"):
    """把沿轴的投影 t 分层,返回「索引数组」列表(索引指向传入的 t 数组)。

    mode="height": 等高分箱,np.linspace(t_min, t_max, n+1) 划边界(最后一层闭合)。
    mode="count":  等点数分箱,base = n // N,前 rem 层多 1 个点。
    """
    t = np.asarray(t, dtype=np.float64)
    n = len(t)
    n_layers = max(1, int(n_layers))
    order = np.argsort(t, kind="stable")
    ts = t[order]

    if mode == "count":
        base, rem = divmod(n, n_layers)
        slices = []
        pos = 0
        for i in range(n_layers):
            size = base + (1 if i < rem else 0)
            slices.append(order[pos : pos + size])
            pos += size
        return slices

    # 等高
    edges = np.linspace(float(ts[0]), float(ts[-1]), n_layers + 1)
    slices = []
    for i in range(n_layers):
        lo, hi = edges[i], edges[i + 1]
        if i < n_layers - 1:
            sel = (ts >= lo) & (ts < hi)
        else:
            sel = ts >= lo
        slices.append(order[sel])
    return slices


def layer_median_center(pts):
    """层中心 = 逐坐标取中位(X / Y / Z 分开),对应实验室的「中位数」方法。

    不要改成「截面 2D 取中位 + 单独再算一个 t」—— 见本节开头的实测经验 1)。
    """
    return np.median(np.asarray(pts, dtype=np.float64), axis=0)


def arc_coverage(xy, center):
    """点集相对 center 的角覆盖度 = 1 − 最大角间隙 / 2π。

    覆盖度低说明只看到杆身一侧的弧(圆心外推病态)。
    要以**中位中心**为圆心量,而不是拟合出来的圆心。
    """
    xy = np.asarray(xy, dtype=np.float64)
    if len(xy) < 3:
        return 0.0
    ang = np.sort(np.arctan2(xy[:, 1] - center[1], xy[:, 0] - center[0]))
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2.0 * np.pi]]))
    return float(1.0 - float(gaps.max()) / (2.0 * np.pi))


def fit_circle_2d(xy, radius_mode="auto", fixed_radius=None):
    """在截面平面内拟合圆。

    1) Kasa 代数初值:解 [2x 2y 1]·[D E F]ᵀ = x²+y² → 圆心 (−D/2, −E/2)
    2) 几何精修(scipy.optimize.least_squares,soft_l1 损失):残差 ‖q − c‖ − R
    3) radius_mode="global":半径固定为 fixed_radius,只解 (cx, cy)
       —— 弧不完整时比自由半径稳得多(实测 3.83° → 0.96°)
    4) 由雅可比的 pinv(JᵀJ) 估圆心两分量的标准差

    返回 dict: ok, reason, center(2,), radius, rms, se(2,), n_used
    """
    from scipy.optimize import least_squares

    xy = np.asarray(xy, dtype=np.float64)
    n = len(xy)
    if n < 3:
        return {"ok": False, "reason": "点数不足(>=3)"}

    A = np.column_stack([2.0 * xy[:, 0], 2.0 * xy[:, 1], np.ones(n)])
    b = xy[:, 0] ** 2 + xy[:, 1] ** 2
    sol, _res, _rank, _sv = np.linalg.lstsq(A, b, rcond=None)
    cx0, cy0 = -sol[0] / 2.0, -sol[1] / 2.0
    r2 = sol[2] + cx0 * cx0 + cy0 * cy0
    if not np.isfinite(r2) or r2 <= 0:
        return {"ok": False, "reason": "代数初值退化"}
    r0 = float(np.sqrt(r2))

    if radius_mode == "global" and fixed_radius is not None and fixed_radius > 0:
        def resid(p):
            return np.linalg.norm(xy - p[:2], axis=1) - float(fixed_radius)

        p0 = np.array([cx0, cy0])
        bounds = ([-np.inf, -np.inf], [np.inf, np.inf])
        n_par = 2
    else:
        def resid(p):
            return np.linalg.norm(xy - p[:2], axis=1) - p[2]

        p0 = np.array([cx0, cy0, r0])
        bounds = ([-np.inf, -np.inf, 1e-9], [np.inf, np.inf, 10.0 * r0])
        n_par = 3

    try:
        fit = least_squares(
            resid, p0, method="trf", loss="soft_l1",
            f_scale=max(0.3 * r0, 1e-12), bounds=bounds,
        )
    except Exception as exc:  # pragma: no cover - scipy 极少失败
        return {"ok": False, "reason": f"几何精修失败: {exc}"}

    p = fit.x
    c = p[:2]
    R = float(p[2]) if n_par == 3 else float(fixed_radius)
    if not np.isfinite(R) or R <= 0:
        return {"ok": False, "reason": "拟合半径非法"}

    r = np.linalg.norm(xy - c, axis=1)
    resid_v = r - R
    rms = float(np.sqrt((resid_v ** 2).mean()))

    # 雅可比 → 圆心标准差
    inv = np.where(r > 1e-12, 1.0 / np.maximum(r, 1e-12), 0.0)
    if n_par == 3:
        J = np.column_stack([(c[0] - xy[:, 0]) * inv, (c[1] - xy[:, 1]) * inv, -np.ones(n)])
    else:
        J = np.column_stack([(c[0] - xy[:, 0]) * inv, (c[1] - xy[:, 1]) * inv])
    dof = max(1, n - n_par)
    try:
        cov = np.linalg.pinv(J.T @ J) * (float((resid_v ** 2).sum()) / dof)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:  # pragma: no cover
        se = np.array([np.inf, np.inf])

    return {
        "ok": True,
        "center": np.asarray(c, dtype=np.float64),
        "radius": R,
        "rms": rms,
        "se": np.asarray(se, dtype=np.float64),
        "n_used": int(n),
    }


def extract_layer_center(
    pts,
    p0,
    d,
    method="median",
    circle_radius_mode="auto",
    circle_fixed_radius=None,
    min_coverage=0.5,
    max_se_ratio=0.5,
    max_offset=None,
):
    """统一的「层中心」提取。

    返回 dict:
        center               层中心(3,)
        method               "median" / "circle" / "median(回退:原因)"
        note                 回退原因(没回退时为空)
        arc_coverage         以中位中心为圆心量到的弧覆盖度
        arc_coverage_fitted  以拟合圆心量到的弧覆盖度
        circle_center / circle_radius / circle_rms / circle_center_se
    """
    pts = np.asarray(pts, dtype=np.float64)
    med_center = np.median(pts, axis=0)

    e1, e2 = cross_section_basis(d)
    origin = np.asarray(p0, dtype=np.float64)
    uv = np.column_stack([(pts - origin) @ e1, (pts - origin) @ e2])
    c_med_uv = np.array([(med_center - origin) @ e1, (med_center - origin) @ e2])

    cov_med = arc_coverage(uv, c_med_uv)
    r_med = float(np.median(np.linalg.norm(uv - c_med_uv, axis=1)))

    out = {
        "center": med_center,
        "method": "median",
        "note": "",
        "arc_coverage": cov_med,
        "arc_coverage_fitted": None,
        "circle_center": None,
        "circle_radius": None,
        "circle_rms": None,
        "circle_center_se": None,
    }
    if method != "circle":
        return out

    # --- 圆拟合 + 退化门限 ---
    res = fit_circle_2d(uv, radius_mode=circle_radius_mode,
                        fixed_radius=circle_fixed_radius)
    if not res.get("ok"):
        out["method"] = f"median(回退: {res.get('reason', '圆拟合失败')})"
        out["note"] = res.get("reason", "圆拟合失败")
        return out

    c_circ = res["center"]
    R = res["radius"]
    se = res["se"]
    out["circle_center"] = c_circ
    out["circle_radius"] = R
    out["circle_rms"] = res["rms"]
    out["circle_center_se"] = se
    out["arc_coverage_fitted"] = arc_coverage(uv, c_circ)

    def fallback(reason):
        out["method"] = f"median(回退: {reason})"
        out["note"] = reason

    if len(pts) < 6:
        fallback(f"点数 {len(pts)} < 6")
        return out
    if cov_med < min_coverage:
        fallback(f"弧覆盖度 {cov_med:.2f} < {min_coverage:.2f}")
        return out
    se_max = float(np.max(se))
    if se_max > max_se_ratio * R:
        fallback(f"圆心标准差/半径 = {se_max / R:.2f} > {max_se_ratio:.2f}")
        return out
    if not (0.2 * r_med <= R <= 3.0 * r_med):
        fallback(f"半径 {R:.5f} 超出合理区间 [{0.2 * r_med:.5f}, {3.0 * r_med:.5f}]")
        return out
    if max_offset is not None:
        off = float(np.linalg.norm(c_circ - c_med_uv))
        if off > max_offset:
            fallback(f"圆心偏离中位中心 {off:.5f} > {max_offset:.5f}")
            return out
    # 弧太短(居中 2D 的两个奇异值比太小)→ 退化
    centred = uv - uv.mean(axis=0)
    if len(centred) >= 3:
        sv = np.linalg.svd(centred, compute_uv=False)
        if sv[1] <= 0 or sv[0] / sv[1] < 0.05:
            fallback("弧太短(截面点近似共线)")
            return out

    # 用圆心(在 3D 里 = 圆心截面坐标 + 轴向坐标)
    t_axis = float((med_center - origin) @ np.asarray(d, dtype=np.float64))
    center3 = (
        origin
        + c_circ[0] * e1
        + c_circ[1] * e2
        + t_axis * np.asarray(d, dtype=np.float64)
    )
    out["center"] = center3
    out["method"] = "circle"
    return out


def fit_line_through_centers(centers):
    """对层中心做 TLS(复用 tls_line,不偏袒任何坐标轴)。"""
    C = np.asarray(centers, dtype=np.float64)
    p0, d, _s = tls_line(C)
    resid = point_line_distance(C, p0, d)
    rms = float(np.sqrt((resid ** 2).mean()))
    return p0, d, resid, rms, float(resid.max())


def _group_layers(slices, min_points, sparse):
    """按稀疏策略把层分组。

    sparse="drop":  点数不足的层丢掉(单独记录)。
    sparse="merge": 点数不足的层并入相邻的非稀疏层(从左到右累积)。

    返回 (groups, dropped):
        groups   [ {"src": [层索引...], "idx": 点索引数组} ]
        dropped  [ {"src": [层索引...], "idx": 点索引数组} ]
    """
    groups = []
    dropped = []
    pending_idx = []
    pending_pts = []

    for i, sl in enumerate(slices):
        if len(sl) == 0:
            continue  # 空层(等高分箱时高度范围内没点),不记入任何一组
        if len(sl) >= min_points:
            if pending_idx:
                groups.append(
                    {"src": list(pending_idx) + [i],
                     "idx": np.concatenate(pending_pts + [sl])}
                )
                pending_idx, pending_pts = [], []
            else:
                groups.append({"src": [i], "idx": sl})
        else:
            if sparse == "merge":
                pending_idx.append(i)
                pending_pts.append(sl)
            else:
                dropped.append({"src": [i], "idx": sl})

    if pending_idx:  # 末尾还攒着稀疏层
        if groups:
            g = groups[-1]
            g["src"] = g["src"] + pending_idx
            g["idx"] = np.concatenate([g["idx"]] + pending_pts)
        else:
            dropped.append({"src": list(pending_idx), "idx": np.concatenate(pending_pts)})
    return groups, dropped


def layered_line_fit(
    xyz,
    mask,
    p0,
    d,
    inlier_dist,
    up=None,
    n_layers=8,
    mode="height",
    center_method="median",
    min_points=5,
    sparse="drop",
    seg_mode="count",
    layer_axis="axis",
    circle_radius_mode="auto",
    circle_fixed_radius=None,
    circle_min_coverage=0.5,
    circle_max_se_ratio=0.5,
    loo_max_deg=0.0,
    max_angle_deg=10.0,
    bootstrap=0,
    gap=None,
    seed=0,
):
    """完整分层流程。

    返回 dict:
        ok                  True = 可用;False = 调用方应回退到直接拟合
        reason              失败 / 回退原因
        layers              每层明细(表格用)
        dropped_layers      被丢弃的层
        line                {"p0","direction","residuals","rms","rms_max",...}
        angle_to_direct_deg 与直接拟合的方向夹角
    """
    inl = xyz[mask]
    if len(inl) < 3:
        return {"ok": False, "reason": "内点太少"}

    # --- 1. 沿 RANSAC 轴分段,选主体段 ---
    segments = segment_inliers(xyz, p0, d, mask, gap=gap)
    seg_info = {
        "n_segments": len(segments),
        "segments": [
            {"t_min": s["t_min"], "t_max": s["t_max"], "count": s["count"],
             "length": s["length"], "angle_to_main": s["angle_to_main"]}
            for s in segments
        ],
    }
    if not segments:
        return {"ok": False, "reason": "内点分不出连续段", "segments_info": seg_info}

    if seg_mode == "long":
        main_i = max(range(len(segments)), key=lambda i: segments[i]["length"])
    else:
        main_i = max(range(len(segments)), key=lambda i: segments[i]["count"])
    main = segments[main_i]
    t_all = (inl - p0) @ d
    sel = (t_all >= main["t_min"]) & (t_all <= main["t_max"])
    main_pts = inl[sel]
    # 主体段点在 xyz 里的下标(第二阶段的整体圆柱拟合要用)
    main_idx = np.flatnonzero(mask)[sel]
    if len(main_pts) < 3:
        return {"ok": False, "reason": f"主体段点数太少 ({len(main_pts)})",
                "segments_info": seg_info}

    # --- 2. 在主体段上重拟合轴(避免两个结构被一个方向串起来) ---
    p1, d1, _s = tls_line(main_pts)
    if float(d1 @ d) < 0:
        d1 = -d1
    # 主体段自己的 TLS 方向(作为「同口径」的对照)
    seg_dir = d1

    # --- 3. 切片轴 ---
    if layer_axis == "up" and up is not None:
        slice_axis = np.asarray(up, dtype=np.float64)
        slice_axis = slice_axis / max(float(np.linalg.norm(slice_axis)), 1e-12)
        slice_origin = main_pts.mean(axis=0)
        slice_axis_name = "上方向(水平切片)"
    else:
        slice_axis = d1
        slice_origin = p1
        slice_axis_name = "杆轴方向(主体段重新拟合)"

    # --- 4. 分层 ---
    s_coord = (main_pts - slice_origin) @ slice_axis
    slices = slice_layers(s_coord, n_layers, mode=mode)
    groups, dropped = _group_layers(slices, min_points, sparse)

    layers = []
    for gi, g in enumerate(groups, 1):
        pts = main_pts[g["idx"]]
        ts = s_coord[g["idx"]]
        rec = extract_layer_center(
            pts, slice_origin, slice_axis, method=center_method,
            circle_radius_mode=circle_radius_mode,
            circle_fixed_radius=circle_fixed_radius,
            min_coverage=circle_min_coverage,
            max_se_ratio=circle_max_se_ratio,
            max_offset=inlier_dist,
        )
        rec.update({
            "group": gi,
            "src": g["src"],
            "count": int(len(pts)),
            "t_min": float(ts.min()),
            "t_max": float(ts.max()),
            "t_center": float(np.median(ts)),
            "used": True,
            "residual": None,
        })
        layers.append(rec)

    for g in dropped:
        pts = main_pts[g["idx"]]
        ts = s_coord[g["idx"]]
        layers.append({
            "group": None,
            "src": g["src"],
            "count": int(len(pts)),
            "t_min": float(ts.min()) if len(ts) else None,
            "t_max": float(ts.max()) if len(ts) else None,
            "t_center": float(np.median(ts)) if len(ts) else None,
            "center": None,
            "method": "median",
            "note": f"点数 {len(pts)} < {min_points},已丢弃",
            "arc_coverage": None,
            "arc_coverage_fitted": None,
            "circle_center": None,
            "circle_radius": None,
            "circle_rms": None,
            "circle_center_se": None,
            "used": False,
            "residual": None,
        })
    layers.sort(key=lambda r: (r["t_min"] if r["t_min"] is not None else 0.0))

    used = [r for r in layers if r["used"]]
    if len(used) < 3:
        return {"ok": False,
                "reason": f"可用层数不足 3(只有 {len(used)} 层)",
                "layers": layers, "segments_info": seg_info}

    centers = np.array([r["center"] for r in used], dtype=np.float64)
    cp0, cd, cresid, crms, crms_max = fit_line_through_centers(centers)
    if float(cd @ d) < 0:
        cd = -cd  # 方向只是符号变了,残差不变

    # 层 → 直线的残差
    for r, v in zip(used, cresid):
        r["residual"] = float(v)

    # --- 5. 留一法 ---
    loo_angles = []
    for i in range(len(used)):
        if len(used) - 1 < 3:
            break
        rest = np.delete(centers, i, axis=0)
        _p, dd, _s = tls_line(rest)
        loo_angles.append(angle_between(dd, cd))
    loo_max = float(max(loo_angles)) if loo_angles else 0.0
    loo_worst = int(np.argmax(loo_angles)) + 1 if loo_angles else None

    rejected = []
    if loo_max_deg > 0 and loo_angles and loo_max > loo_max_deg:
        worst = int(np.argmax(loo_angles))
        rejected.append(used[worst]["group"])
        used[worst]["used"] = False
        used[worst]["note"] = (used[worst].get("note", "")
                               + " 留一剔除(方向变化超过阈值)")
        kept = [r for r in used if r["used"]]
        centers = np.array([r["center"] for r in kept], dtype=np.float64)
        cp0, cd, cresid, crms, crms_max = fit_line_through_centers(centers)
        if float(cd @ d) < 0:
            cd = -cd
        for r, v in zip(kept, cresid):
            r["residual"] = float(v)
        used = kept

    # --- 6. 自助法 ---
    boot = None
    if bootstrap and bootstrap > 0:
        rng = np.random.default_rng(seed)
        angs = []
        for _ in range(int(bootstrap)):
            cents = []
            for g in groups:
                pts = main_pts[g["idx"]]
                if len(pts) == 0:
                    continue
                pick = rng.integers(0, len(pts), len(pts))
                cents.append(np.median(pts[pick], axis=0))
            if len(cents) < 3:
                continue
            _p, dd, _s = tls_line(np.array(cents))
            angs.append(angle_between(dd, cd))
        if angs:
            a = np.asarray(angs)
            boot = {
                "n": int(len(a)),
                "angle_median_deg": float(np.median(a)),
                "angle_p05_deg": float(np.percentile(a, 5)),
                "angle_p95_deg": float(np.percentile(a, 95)),
                "angle_max_deg": float(a.max()),
            }

    ang_direct = angle_between(cd, d)

    # 参与拟合的层在主体段上覆盖了多长(防止「只用了杆身一小截」却看不出来)
    seg_len = float(main["t_max"]) - float(main["t_min"])
    t_used = [r["t_center"] for r in used if r["t_center"] is not None]
    if t_used and seg_len > 0:
        span = (max(t_used) - min(t_used)) / seg_len
    else:
        span = 0.0

    out = {
        "ok": True,
        "reason": "",
        "mode": mode,
        "n_layers": int(n_layers),
        "center_method": center_method,
        "slice_axis": slice_axis_name,
        "slice_axis_vector": [float(x) for x in slice_axis],
        "slice_origin": [float(x) for x in slice_origin],
        "min_points_per_layer": int(min_points),
        "sparse_policy": sparse,
        "main_segment": {
            "index": main_i + 1,
            "count": int(len(main_pts)),
            "t_min": float(main["t_min"]),
            "t_max": float(main["t_max"]),
            "slice_t_min": float(s_coord.min()),
            "slice_t_max": float(s_coord.max()),
            "axis": [float(x) for x in d1],
        },
        "segments_info": seg_info,
        "layers": layers,
        "dropped_layers": [r["group"] if r["group"] is not None else r["src"]
                            for r in layers if not r["used"]],
        "used_layers": len(used),
        "used_span_ratio": float(span),
        "line": {
            "p0": [float(x) for x in cp0],
            "direction": [float(x) for x in cd],
            "residuals": [float(x) for x in cresid],
            "rms": crms,
            "rms_max": crms_max,
            "angle_to_direct_deg": ang_direct,
            "loo_angles_deg": [float(x) for x in loo_angles],
            "loo_max_deg": loo_max,
            "loo_worst_layer": loo_worst,
            "bootstrap": boot,
            "rejected_layers": rejected,
            "angle_to_segment_direct_deg": angle_between(cd, seg_dir),
        },
        "angle_to_direct_deg": ang_direct,
        # 下划线开头 = 内部用,不进 JSON(_jsonify_layered 会剔掉)
        "_main_segment_index": main_idx,
    }
    if ang_direct > max_angle_deg:
        out["ok"] = False
        out["reason"] = (
            f"分层直线与直接拟合差 {ang_direct:.2f}° > {max_angle_deg:.0f}°"
        )
    return out


# ---------------------------------------------------------------------------
# 上方向 / 地面
# ---------------------------------------------------------------------------
def camera_up_candidates(cameras_json):
    """从 cameras.json 估「上方向」。

    cameras.json 的 rotation 是 c2w 旋转,相机的 y 轴在 OpenCV 约定下朝下,
    所以相机的上方向 = -R_c2w[:, 1]。
    返回 {"camera0": ..., "cameras_mean": ...}
    """
    with open(cameras_json, "r") as f:
        cams = json.load(f)
    if isinstance(cams, dict):
        cams = [cams[k] for k in sorted(cams, key=lambda x: int(x))]
    ups = []
    for c in cams:
        R = np.asarray(c["rotation"], dtype=np.float64)
        ups.append(-R[:, 1])
    ups = np.asarray(ups, dtype=np.float64)
    u0 = ups[0]
    u0 = u0 / max(float(np.linalg.norm(u0)), 1e-12)
    mean = ups.mean(axis=0)
    if float(np.linalg.norm(mean)) < 1e-9:
        mean = ups[0]
    mean = mean / max(float(np.linalg.norm(mean)), 1e-12)
    return {"camera0": u0, "cameras_mean": mean}


def fit_plane(xyz, iters=1000, inlier_dist=None, seed=0):
    """RANSAC 平面拟合(三点最小集)。返回 (平面上一点, 单位法向, 内点掩码)。"""
    n = len(xyz)
    if n < 3:
        raise ValueError("点太少,拟合不了平面")
    if inlier_dist is None:
        inlier_dist = 3.0 * median_nn_distance(xyz, seed=seed)
    rng = np.random.default_rng(seed)
    best = None
    best_cnt = -1
    for _ in range(iters):
        idx = rng.choice(n, 3, replace=False)
        p0, p1, p2 = xyz[idx]
        nvec = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(nvec))
        if norm < 1e-12:
            continue
        nvec = nvec / norm
        cnt = int((np.abs((xyz - p0) @ nvec) <= inlier_dist).sum())
        if cnt > best_cnt:
            best_cnt = cnt
            best = (p0, nvec)
    if best is None:
        raise ValueError("RANSAC 没能拟合出平面")
    p0, nvec = best
    # 用内点做一次 TLS 精修
    mask = np.abs((xyz - p0) @ nvec) <= inlier_dist
    if int(mask.sum()) >= 3:
        c = xyz[mask].mean(axis=0)
        _u, _s, vt = np.linalg.svd(xyz[mask] - c, full_matrices=False)
        nvec = vt[2]
    return p0, nvec, mask


def tilt_angles(d, up):
    """直线方向 d 相对「上方向」up 的角度。

    返回 (与竖直方向夹角, 与地平面夹角, 水平投影方向)
        与竖直方向夹角:0° = 完全竖直,90° = 完全躺倒
        与地平面夹角:90° = 完全竖直,0° = 完全躺倒
    """
    u = np.asarray(up, dtype=np.float64)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    c = float(np.clip(float(d @ u), -1.0, 1.0))
    ang_vert = float(np.degrees(np.arccos(c)))
    horiz = d - c * u
    hn = float(np.linalg.norm(horiz))
    lean = (horiz / hn) if hn > 1e-9 else None
    return ang_vert, 90.0 - ang_vert, lean


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def parse_up(args):
    """决定用哪个「上方向」。返回 (名字, 向量, 说明)。"""
    if args.ground_ply:
        g = load_points(args.ground_ply)
        p0, nvec, mask = fit_plane(g, inlier_dist=args.ground_inlier_dist)
        if float(nvec @ np.array([0.0, 0.0, 1.0])) < 0:
            nvec = -nvec
        return (
            "ground_plane",
            nvec,
            f"从 {os.path.basename(args.ground_ply)} 拟合的地面平面法向(内点 {int(mask.sum())}/{len(g)})",
        )
    if args.up and args.up.lower() not in ("camera0", "cameras"):
        if args.up.lower() in ("x", "y", "z"):
            v = np.zeros(3)
            v["xyz".index(args.up.lower())] = 1.0
            return ("world_axis", v, f"世界坐标 {args.up.upper()} 轴")
        parts = [float(x) for x in args.up.split(",")]
        if len(parts) != 3:
            raise SystemExit("错误: --up vx,vy,vz 要三个数字")
        v = np.array(parts, dtype=np.float64)
        if float(np.linalg.norm(v)) < 1e-12:
            raise SystemExit("错误: --up 的向量不能是零")
        return ("manual", v, "手动指定的上方向")
    if args.cameras_json:
        cands = camera_up_candidates(args.cameras_json)
        if args.up and args.up.lower() == "cameras":
            return ("cameras_mean", cands["cameras_mean"], "所有帧相机上方向的平均值")
        return ("camera0", cands["camera0"], "第 1 帧相机的上方向(VGGT 的世界系由第 1 帧定义)")
    return ("world_axis", np.array([0.0, 0.0, 1.0]), "世界坐标 Z 轴(没有 cameras.json,只能这样)")


def line_block(p0, d, xyz, inliers):
    """把一条直线整理成 JSON 里的 line 结构(点向式 + 隐式双平面)。

    隐式平面用「取一个和 d 不平行的辅助向量 n1,再取 n2 = d × n1」的做法。
    """
    t_in = (inliers - p0) @ d
    t_all = (xyz - p0) @ d
    t0, t1 = float(t_in.min()), float(t_in.max())
    a0, a1 = float(t_all.min()), float(t_all.max())
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(d @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    n1 = np.cross(d, helper)
    n1 = n1 / max(float(np.linalg.norm(n1)), 1e-12)
    n2 = np.cross(d, n1)
    return {
        "p0": [float(x) for x in p0],
        "direction": [float(x) for x in d],
        "t_min": t0,
        "t_max": t1,
        "length": t1 - t0,
        "t_all_min": a0,
        "t_all_max": a1,
        "endpoints": [
            [float(x) for x in (p0 + t0 * d)],
            [float(x) for x in (p0 + t1 * d)],
        ],
        "implicit_planes": [
            {"n": [float(x) for x in n1], "d": float(n1 @ p0)},
            {"n": [float(x) for x in n2], "d": float(n2 @ p0)},
        ],
    }


def _fmt_center(c):
    return f"({c[0]:+.5f}, {c[1]:+.5f}, {c[2]:+.5f})"


def _jsonify(obj):
    """把 numpy 标量 / 数组转成 JSON 能写的类型。"""
    if isinstance(obj, dict):
        return {k: _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonify(v) for v in obj.tolist()]
    if isinstance(obj, (np.floating, float)):
        return float(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if obj is None or isinstance(obj, str):
        return obj
    return obj


def _jsonify_layered(layered):
    """分层结果 → JSON 结构(把 numpy 类型都转掉)。"""
    if layered is None:
        return None
    # 下划线开头的键是内部用的(比如主体段的下标数组),不进 JSON
    out = _jsonify({k: v for k, v in layered.items() if not k.startswith("_")})
    # 段信息里的 float('nan') 之类在 json 里会被写成 NaN,标准 JSON 不认,换成 None
    return out


def print_layer_table(layers, center_method):
    """打印分层明细表。circle 模式多几列(弧覆盖度 / 半径 / 圆心标准差 / 状态)。"""
    if center_method == "circle":
        print("  层   点数   t 区间(切片坐标)       中心 X       中心 Y       中心 Z"
              "     覆盖度    半径      圆心标准差  状态")
    else:
        print("  层   点数   t 区间(切片坐标)       中心 X       中心 Y       中心 Z"
              "      残差")
    for r in layers:
        idx = r["group"] if r["group"] is not None else "-"
        c = r["center"]
        tmin = r["t_min"]
        tmax = r["t_max"]
        t_s = (
            f"[{tmin:+.4f},{tmax:+.4f}]"
            if tmin is not None and tmax is not None
            else "[    --,    --]"
        )
        if c is None:
            print(f"   {str(idx):>2}  {r['count']:5d}   "
                  f"{t_s}   "
                  f"← 点数 {r['count']} < 阈值,已丢弃")
            continue
        cs = f"{c[0]:+.5f}  {c[1]:+.5f}  {c[2]:+.5f}"
        if center_method == "circle":
            cov = r["arc_coverage"]
            rad = r["circle_radius"]
            se = r["circle_center_se"]
            status = "圆拟合" if r["method"] == "circle" else (r["method"] or "")
            cov_s = f"{cov:.2f}" if cov is not None else "  -  "
            rad_s = f"{rad:.5f}" if rad is not None else "  -   "
            se_s = f"{float(np.max(se)):.5f}" if se is not None else "  -   "
            print(f"   {str(idx):>2}  {r['count']:5d}   "
                  f"{t_s}   {cs}   "
                  f"{cov_s}  {rad_s}  {se_s}  {status}")
        else:
            res = r["residual"]
            res_s = f"{res:.6f}" if res is not None else "   -   "
            print(f"   {str(idx):>2}  {r['count']:5d}   "
                  f"{t_s}   {cs}   {res_s}")


def print_cylinder_block(cyl, source="主体段", mv_skipped=False):
    """打印整体圆柱/锥台联合拟合的结果块(第二阶段)。"""
    print("\n--- 整体圆柱/锥台联合拟合(轴线 + 底部半径 + 锥度) ---")
    if not cyl:
        print("  [!] 没有结果")
        return
    if not cyl.get("ok"):
        print(f"  [!] 不可用:{cyl.get('reason', '未知原因')}")
        return

    ax = cyl["axis"]
    rad = cyl["radius"]
    tap = cyl["taper"]
    res = cyl["residual"]
    cpl = cyl["coupling"]
    pr = rad.get("prior") or {}

    print(f"  点集: {source} {cyl['n_points']} 点"
          f"   鲁棒损失: {cyl['loss']}(f_scale = {cyl['f_scale']:.6f})")

    # --- 上报档 ---
    if pr.get("mode") == "none":
        head = "  上报档(未加先验,完全自由)"
    else:
        head = (f"  上报档(半径先验 σ={pr.get('sigma', 0.0) / pr['value']:.1f}r,"
                f"先验 r={pr.get('value', 0.0):.5f}"
                + (",来自整体 PCA 截面半径" if pr.get("mode") == "pca" else "") + ")")
    print(head)
    d = ax["direction"]
    print(f"    轴线 d = ({d[0]:+.6f}, {d[1]:+.6f}, {d[2]:+.6f})"
          f"   相对阶段一轴线摆动 {ax.get('angle_to_stage1_deg', 0.0):.2f}°")
    off = ax.get("offset")
    orat = ax.get("offset_ratio")
    if off is not None:
        off_s = f"    轴心偏移: {off:.5f}"
        if orat is not None:
            off_s += f" ({orat * 100:.0f}% 半径)"
        print(off_s)
    r0s = f"    底部半径 r0 = {rad['r0']:.6f}"
    if rad.get("r0_se") is not None:
        r0s += f" ± {rad['r0_se']:.6f}(后验标准差)"
    print(r0s)
    # 半径的不确定度到底由谁决定:先验宽还是数据紧 —— 说清楚,别让人误读后验 se
    if pr.get("mode") != "none" and pr.get("sigma"):
        print(f"      半径不确定度由**先验**主导(先验 σ = {pr['sigma']:.6f});"
              "数据单独能定到")
        if cpl.get("free_r0_se") is not None:
            print(f"      ± {cpl['free_r0_se']:.6f}(见下方诊断档,那一档没有先验)")
    ks = f"    锥度     k  = {tap['k']:+.4f}"
    if tap.get("k_se") is not None:
        ks += f" ± {tap['k_se']:.4f}"
    sig = tap.get("significance")
    if sig is not None:
        if sig >= 2.0:
            ks += f"   → |k|/se = {sig:.1f} ≥ 2,判为「锥台」(锥度显著)"
        else:
            ks += f"   → |k|/se = {sig:.1f} < 2,判为「圆柱」(锥度不显著)"
    print(ks)
    print(f"    径向残差: RMS {res['rms']:.6f}  p95 {res['p95']:.6f}  最大 {res['max']:.6f}")

    # --- 诊断档(自由拟合) ---
    sens = cpl.get("center_shift_vs_radius") or {}
    if sens.get("ok"):
        ratio = sens.get("shift_ratio")
        if ratio is not None:
            c_s = (f"  半径↔轴心耦合(剖面法):半径每变 1%,轴心跟着挪 "
                   f"{ratio:.2f}% 半径  → {sens.get('verdict', '')}")
        else:
            c_s = "  半径↔轴心耦合(剖面法):算不出来"
        if cpl.get("prior_mode") != "none":
            print("  诊断档(完全自由,无任何先验):")
            print(f"  {c_s}")
            if cpl.get("free_axis_swing_deg") is not None:
                fo = cpl.get("free_offset")
                fr = cpl.get("free_offset_ratio")
                fs = f"    轴线最多摆动 {cpl['free_axis_swing_deg']:.2f}°"
                if fo is not None:
                    fs += f"   中心偏移可达 {fo:.5f}"
                    if fr is not None:
                        fs += f" ({fr * 100:.0f}% 半径)"
                print(fs)
            if cpl.get("free_r0") is not None:
                fs = f"    r0 = {cpl['free_r0']:.6f}"
                if cpl.get("free_r0_se") is not None:
                    fs += f" ± {cpl['free_r0_se']:.6f}"
                if cpl.get("free_k") is not None:
                    fs += f"   k = {cpl['free_k']:+.4f}"
                    if cpl.get("free_k_se") is not None:
                        fs += f" ± {cpl['free_k_se']:.4f}"
                print(fs)
        else:
            print(f"  {c_s}")

    # --- 轴先验档(可选) ---
    if cpl.get("axis_prior_offset") is not None:
        print(f"  轴先验档:轴心偏移 {cpl['axis_prior_offset']:.5f}"
              f"   轴线摆动 {cpl.get('axis_prior_axis_swing_deg', 0.0):.2f}°"
              "   ← 轴先验才是真正钉住中心的那一个")

    # --- 截面形状诊断 ---
    cs = cyl.get("cross_section")
    if cs and cs.get("circle_rms") is not None:
        print("  截面形状诊断:")
        s = f"    圆 RMS {cs['circle_rms']:.6f}"
        if cs.get("ellipse_rms") is not None:
            s += f"   椭圆 RMS {cs['ellipse_rms']:.6f}"
        if cs.get("axis_ratio") is not None:
            s += f"   长短轴比 {cs['axis_ratio']:.3f}"
            if cs.get("ellipse_rotation_deg") is not None:
                s += f"(旋转 {cs['ellipse_rotation_deg']:.1f}°)"
        elif cs.get("ellipse_note"):
            s += f"   椭圆拟合退化({cs['ellipse_note']})"
        print(s)
        me = cs.get("model_error_pct")
        aniso = cs.get("anisotropy_pct")
        like = cs.get("section_likeness")
        if like is not None and like < 0.1:
            print(f"    → 截面上的点几乎共线(σ2/σ1 = {like:.3f}),"
                  "这不是一根杆的表面截面")
        elif aniso is not None and aniso > 5.0:
            print(f"    → 截面不是圆(长短轴差 ~{aniso:.0f}%),"
                  "「圆柱」模型有形状误差,半径只能当量级看")
        elif me is not None and me > 5.0:
            print(f"    → 截面接近圆,但圆模型残差比椭圆高 ~{me:.0f}%,仍要注意")
        else:
            print("    → 截面接近圆,圆柱模型成立")

    # --- 多视角校验 ---
    mv = cyl.get("multiview")
    if mv:
        print("  多视角校验:")
        if mv.get("azimuth_span_deg") is not None:
            s = f"    相机方位角跨度 {mv['azimuth_span_deg']:.1f}°"
            if mv.get("max_gap_deg") is not None:
                s += f"(最大间隙 {mv['max_gap_deg']:.1f}°"
                if mv.get("blind_sector_center_deg") is not None:
                    s += f",盲区中心方位角 {mv['blind_sector_center_deg']:+.1f}°"
                s += ")"
            print(s)
        dor = mv.get("dist_over_radius")
        if dor:
            print(f"    相机到轴线距离 / 半径 = {min(dor):.0f} ~ {max(dor):.0f}"
                  f"(中位 {mv.get('dist_over_radius_median', 0.0):.0f})"
                  + (",视差弱" if (mv.get("dist_over_radius_median") or 0) > 30 else ""))
        h = mv.get("view_count_hist") or {}
        if h:
            print(f"    可见视角数: 0 帧 {h.get('0', 0)} 点 / 1 帧 {h.get('1', 0)} 点 /"
                  f" 2 帧 {h.get('2', 0)} 点 / ≥3 帧 {h.get('3+', 0)} 点"
                  f"(中位 {mv.get('view_count_median', 0.0):.0f})")
        print(f"    → 轴心可辨识性: {mv.get('identifiable', '?')}"
              f"({mv.get('reason', '')})")
    elif mv_skipped:
        print("  多视角校验: 跳过(没给 --cameras_json)")

    for w in cyl.get("warnings") or []:
        print(f"  [!] {w}")


def main():
    ap = argparse.ArgumentParser(
        description="杆塔直线拟合:分层取中心 → 层中心拟合直线,输出直线方程和与地面的倾斜角"
    )
    ap.add_argument("--ply", type=str, required=True, help="待拟合的点云(.ply / .xyz)")
    ap.add_argument("--cameras_json", type=str, default=None,
                    help="cameras.json:用来估「上方向」")
    ap.add_argument("--ground_ply", type=str, default=None,
                    help="地面点云:拟合平面,用法向当「上方向」(最严谨)")
    ap.add_argument("--ground_inlier_dist", type=float, default=None,
                    help="地面平面拟合的内点阈值(默认自动)")

    ap.add_argument("--up", type=str, default=None,
                    help="上方向:camera0(默认) | cameras | x | y | z | vx,vy,vz")
    ap.add_argument("--inlier_dist", type=float, default=None,
                    help="RANSAC 内点阈值(默认 3 倍最近邻距离中位数)")
    ap.add_argument("--gap", type=float, default=None,
                    help="沿直线分段的断点间距(默认 5 倍最近邻距离中位数)")
    ap.add_argument("--ransac_iters", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)

    ap.add_argument("--cluster", action="store_true",
                    help="拟合前先用 DBSCAN 剔掉离群块(复用 dbscan_fallback)")
    ap.add_argument("--cluster_eps", type=float, default=-1.0, help="DBSCAN 半径(<=0 自动)")
    ap.add_argument("--cluster_min_points", type=int, default=5)

    # --- 分层拟合 ---
    ap.add_argument("--method", type=str, default="layered", choices=["layered", "direct"],
                    help="拟合方式:layered=分层取中心(默认) | direct=直接对全部内点拟合")
    ap.add_argument("--layer_count", type=int, default=8,
                    help="分层数(默认 8)")
    ap.add_argument("--layer_mode", type=str, default="height", choices=["height", "count"],
                    help="分箱方式:height=等高(默认,严格按高度范围) | count=等点数")
    ap.add_argument("--layer_axis", type=str, default="axis", choices=["axis", "up"],
                    help="切片轴:axis=沿杆轴(默认) | up=沿上方向切(水平切片)")
    ap.add_argument("--layer_center", type=str, default="median", choices=["median", "circle"],
                    help="层中心取法:median=逐坐标取中位(默认) | circle=截面圆拟合取圆心")
    ap.add_argument("--layer_min_points", type=int, default=5,
                    help="每层最少点数,少于则按 --layer_sparse 处理(默认 5)")
    ap.add_argument("--layer_sparse", type=str, default="drop", choices=["drop", "merge"],
                    help="稀疏层处理:drop=丢弃(默认) | merge=并入相邻层")
    ap.add_argument("--layer_seg", type=str, default="count", choices=["count", "long"],
                    help="主体段选择:count=点数最多的段(默认) | long=最长的段")
    ap.add_argument("--layer_circle_radius", type=str, default="auto",
                    choices=["auto", "global"],
                    help="圆拟合半径:auto=每层自由拟合 | global=固定为整杆截面半径(部分弧更稳)")
    ap.add_argument("--layer_circle_min_coverage", type=float, default=0.5,
                    help="圆拟合的最小弧覆盖度,低于此值该层退回中位中心(默认 0.5)")
    ap.add_argument("--layer_circle_max_se_ratio", type=float, default=0.5,
                    help="圆心标准差/半径 的上限,超过说明圆心不可信(默认 0.5)")
    ap.add_argument("--layer_loo_max_deg", type=float, default=0.0,
                    help="留一法方向变化超过该值就剔除该层;0=只报告不剔除(默认)")
    ap.add_argument("--layer_max_angle_deg", type=float, default=10.0,
                    help="分层直线与直接拟合方向差超过该值就回退到直接拟合(默认 10)")
    ap.add_argument("--layer_bootstrap", type=int, default=0,
                    help="自助重采样次数,给出分层直线方向的不确定度;0=不跑(默认)")
    ap.add_argument("--dump_layers", type=str, default=None,
                    help="把层中心点写成 PLY")

    # --- 整体圆柱/锥台联合拟合(第二阶段)---
    ap.add_argument("--cylinder", type=str, default="on", choices=["on", "off"],
                    help="整体圆柱/锥台联合拟合(第二阶段);默认 on。"
                         "它和分层直线**并列报告**,不替换上报的直线")
    ap.add_argument("--cyl_radius_prior", type=str, default="auto",
                    choices=["auto", "none"],
                    help="半径先验来源:auto=各层实测半径的中位;none=完全自由拟合(默认 auto)")
    ap.add_argument("--cyl_radius_prior_sigma", type=float, default=0.5,
                    help="半径先验标准差,单位是「半径的倍数」(默认 0.5)")
    ap.add_argument("--cyl_axis_prior_sigma", type=float, default=0.0,
                    help="轴心先验标准差,单位是「半径的倍数」;0=不加轴先验(默认)。"
                         "实测:轴先验才是真正钉住中心的那一个")
    ap.add_argument("--cyl_loss", type=str, default="huber",
                    choices=["huber", "soft_l1", "linear"],
                    help="径向残差的鲁棒损失(默认 huber)")
    ap.add_argument("--cyl_f_scale_frac", type=float, default=0.3,
                    help="f_scale = 该系数 × r0(默认 0.3)")
    ap.add_argument("--cyl_mv_check", type=str, default="on", choices=["on", "off"],
                    help="多视角校验(相机方位角覆盖 + 可见视角数);默认 on,"
                         "没有 --cameras_json 时自动跳过")

    ap.add_argument("--json_out", type=str, default=None, help="把结果写成 JSON")
    args = ap.parse_args()

    if args.layer_count < 2:
        raise SystemExit("错误: --layer_count 至少为 2")
    if args.layer_axis == "up" and args.layer_center == "circle":
        print("[警告] --layer_axis up 是水平切片,截面是椭圆不是圆;"
              "圆拟合不适用,本层中心改用中位数")
        args.layer_center = "median"

    xyz = load_points(args.ply)
    print("=" * 60)
    print("杆塔直线拟合")
    print("=" * 60)
    print(f"输入: {args.ply}")
    print(f"点数: {len(xyz)}")

    # --- 可选:先剔离群块 ---
    if args.cluster:
        from dbscan_fallback import cluster_keep_mask

        keep = cluster_keep_mask(
            xyz,
            eps=args.cluster_eps,
            min_points=args.cluster_min_points,
            top_k=0,
            keep_ratio=0.9,
            eps_mult=3.0,
        )
        print(f"[DBSCAN] 保留 {int(keep.sum())} / {len(xyz)} 点")
        xyz = xyz[keep]
        if len(xyz) < 3:
            raise SystemExit("错误: 聚类之后点太少,拟合不了直线")

    # --- 阈值 ---
    spacing = median_nn_distance(xyz, seed=args.seed)
    if args.inlier_dist is None:
        inlier_dist = 3.0 * spacing
        auto_dist = True
    else:
        inlier_dist = args.inlier_dist
        auto_dist = False
    gap = args.gap if args.gap is not None else 5.0 * spacing
    diag = float(np.linalg.norm(xyz.max(axis=0) - xyz.min(axis=0)))
    print(f"点间距中位数: {spacing:.6f}   点云对角线: {diag:.4f}")
    print(f"内点阈值: {inlier_dist:.6f} ({'自动 = 3×点间距' if auto_dist else '手动'})"
          f"   分段断点间距: {gap:.6f}")

    # --- 上方向(要提前拿到:分层切片可能要用它) ---
    up_name, up, up_desc = parse_up(args)

    # --- 拟合 ---
    p0, d, _cnt = ransac_line(
        xyz, iters=args.ransac_iters, inlier_dist=inlier_dist, seed=args.seed
    )
    p0, d, mask = refine_line(xyz, p0, d, inlier_dist)
    inliers = xyz[mask]
    n_in = int(mask.sum())

    # 方向符号对齐到「上」:后面的分段区间、直线方程都要用同一个 d
    if float(d @ up) < 0:
        d = -d

    # 残差
    dist = point_line_distance(inliers, p0, d)
    rms = float(np.sqrt((dist ** 2).mean())) if n_in else 0.0
    res_all = point_line_distance(xyz, p0, d)
    spread = tls_line_spread(inliers) if n_in >= 2 else np.zeros(3)
    linearity = float(spread[0] / spread[1]) if n_in >= 2 and spread[1] > 0 else float("nan")
    radius = float(np.hypot(spread[1], spread[2])) if n_in >= 2 else 0.0

    print("\n--- 直接拟合(RANSAC + TLS 精修,作为对照) ---")
    print(f"内点: {n_in} / {len(xyz)} ({n_in / len(xyz) * 100:.1f}%)")
    print(f"内点残差: RMS {rms:.6f}  最大 {float(dist.max()) if n_in else 0:.6f}")
    print("全体点的残差分位: "
          + "  ".join(f"p{p}={np.percentile(res_all, p):.5f}" for p in (50, 75, 90, 95, 99)))
    print(f"内点散布(标准差): 沿直线 {spread[0]:.5f}  横向 {spread[1]:.5f} / {spread[2]:.5f}"
          f"   杆身横截面半径≈{radius:.5f}")
    print(f"线状度 s1/s2 = {linearity:.2f}  (越大越像一条线,接近 1 说明更像面/球)")

    # --- 阈值敏感性:换几个内点阈值,方向差多少 ---
    dirs = []
    for k in (0.5, 1.0, 2.0):
        ind_k = inlier_dist * k
        pk, dk, _ = ransac_line(xyz, iters=args.ransac_iters, inlier_dist=ind_k,
                                seed=args.seed)
        pk, dk, _mk = refine_line(xyz, pk, dk, ind_k)
        if float(dk @ d) < 0:
            dk = -dk
        dirs.append(dk)
    spread_ang = 0.0
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            spread_ang = max(spread_ang, float(np.degrees(np.arccos(
                np.clip(float(dirs[i] @ dirs[j]), -1.0, 1.0)))))
    print(f"内点阈值 ×0.5 / ×1 / ×2 时,直线方向最大差 {spread_ang:.2f}°"
          f"  (小 = 方向稳,大 = 阈值敏感,需要人工定阈值)")

    # --- 分层拟合 ---
    layered = None
    use_layered = False
    if args.method == "layered":
        layered = layered_line_fit(
            xyz, mask, p0, d, inlier_dist,
            up=up,
            n_layers=args.layer_count,
            mode=args.layer_mode,
            center_method=args.layer_center,
            min_points=args.layer_min_points,
            sparse=args.layer_sparse,
            seg_mode=args.layer_seg,
            layer_axis=args.layer_axis,
            circle_radius_mode=args.layer_circle_radius,
            circle_fixed_radius=radius if args.layer_circle_radius == "global" else None,
            circle_min_coverage=args.layer_circle_min_coverage,
            circle_max_se_ratio=args.layer_circle_max_se_ratio,
            loo_max_deg=args.layer_loo_max_deg,
            max_angle_deg=args.layer_max_angle_deg,
            bootstrap=args.layer_bootstrap,
            gap=gap,
            seed=args.seed,
        )
        print("\n--- 分层中位中心拟合(逐层取中心 → 层中心 → 再拟合直线) ---")
        print(f"分层方式: {'等高(height)' if args.layer_mode == 'height' else '等点数(count)'}"
              f"   层数: {args.layer_count}"
              f"   层中心算法: {'坐标中位(median)' if args.layer_center == 'median' else '截面圆拟合(circle)'}")
        if layered.get("layers"):
            sav = layered.get("slice_axis_vector")
            if sav is not None:
                print(f"切片轴: {layered.get('slice_axis', '?')} "
                      f"d = ({sav[0]:+.6f}, {sav[1]:+.6f}, {sav[2]:+.6f})")
            ms = layered.get("main_segment")
            if ms:
                print(f"主体段: 第 {ms['index']} 段({ms['count']} 点,"
                      f"切片坐标 t ∈ [{ms.get('slice_t_min', 0.0):+.4f}, "
                      f"{ms.get('slice_t_max', 0.0):+.4f}]"
                      f"(切片原点 = 主体段质心)")
            print_layer_table(layered["layers"], args.layer_center)
            used = [r for r in layered["layers"] if r["used"]]
            n_drop = len(layered["layers"]) - len(used)
            print(f"  参与拟合: {len(used)} 层"
                  + (f"(丢弃 {n_drop} 层)" if n_drop else ""))
            ll = layered.get("line") or {}
            if ll:
                lp0 = ll["p0"]
                ld = ll["direction"]
                print(f"  层中心直线: P0 = ({lp0[0]:+.6f}, {lp0[1]:+.6f}, {lp0[2]:+.6f})")
                print(f"              d  = ({ld[0]:+.6f}, {ld[1]:+.6f}, {ld[2]:+.6f})")
                print(f"  与直接拟合(RANSAC+TLS)的夹角: {ll['angle_to_direct_deg']:.2f}°")
                asd = ll.get("angle_to_segment_direct_deg")
                if asd is not None:
                    print(f"  与主体段自身 TLS 的夹角: {asd:.2f}°  (同口径对照)")
                print(f"  层中心到该直线的残差: RMS {ll['rms']:.6f}  最大 {ll['rms_max']:.6f}")
                span = layered.get("used_span_ratio")
                if span is not None and span < 0.5:
                    print(f"  [!] 参与拟合的层只覆盖主体段的 {span * 100:.0f}%"
                          "(层太稀或高度范围太窄),建议加大 --layer_count 或改用 --layer_mode count")
                loo = ll.get("loo_angles_deg") or []
                if loo:
                    print(f"  留一法: 去掉任意一层后方向变化 "
                          f"{min(loo):.2f}° ~ {max(loo):.2f}°")
                boot = ll.get("bootstrap")
                if boot:
                    print(f"  自助法({boot['n']} 次重采样): 与直接拟合夹角中位 "
                          f"{boot['angle_median_deg']:.2f}°,"
                          f"5%~95% 分位 {boot['angle_p05_deg']:.2f}° ~ "
                          f"{boot['angle_p95_deg']:.2f}°")
                if ll.get("rejected_layers"):
                    print(f"  留一剔除: 剔除了第 {ll['rejected_layers']} 层")
        if layered.get("ok"):
            use_layered = True
            print("  → 采用分层直线作为结果")
        else:
            print(f"  [!] 分层拟合不可用({layered.get('reason', '未知原因')}),"
                  f"回退到直接拟合")

        print("\n--- 说明(每层中位中心的固有限制) ---")
        print("  每层取坐标中位得到的是「近似」截面中心:若点云只恢复到杆身一侧表面,")
        print("  中位中心会偏离真实圆柱轴心(偏移 ≈ 半个可见弧的弦高)。")
        print("  更严谨的做法是每层做圆柱截面拟合(--layer_center circle),该模式逐层报告")
        print("  弧覆盖度,覆盖度不足时自动退回中位中心并在层表里标出原因。")
        if args.layer_center == "circle":
            n_circ = sum(
                1 for L in layered.get("layers", [])
                if L.get("method") == "circle"
            )
            n_used_layers = sum(1 for L in layered.get("layers", []) if L.get("used"))
            print(f"  本次: {n_circ}/{n_used_layers} 层采用了圆拟合圆心,"
                  f"其余层因退化门限退回中位中心(原因见层表「状态」列)。")
            if args.layer_circle_radius == "auto":
                print("  自由半径时部分弧的圆心外推是病态的(圆心标准差/半径 常常 > 1),"
                      "所以多数层会被门限挡下;")
                print("  想要更好的圆心可以用 --layer_circle_radius global 把半径固定为"
                      "整杆截面半径。")
        else:
            print("  实测(本机 data/test2 的 VGGT 杆塔):自由半径的圆拟合与直接拟合"
                  "差 3.83°(比中位中心差 10 倍),")
            print("  半径固定为整杆截面半径后降到 0.96° —— 仍不如中位中心稳,"
                  "所以默认用中位中心。")

    # --- 整体圆柱/锥台联合拟合(第二阶段)---
    # 和分层直线**并列报告**,不替换上报的直线。
    cylinder = None
    mv_skipped = False
    if args.cylinder == "on":
        from fit_cylinder import load_cameras_json, run_cylinder_stage

        if (layered and layered.get("ok")
                and layered.get("_main_segment_index") is not None
                and len(layered["_main_segment_index"]) > 0):
            cyl_idx = layered["_main_segment_index"]
            cyl_p0 = np.asarray(layered["line"]["p0"], dtype=np.float64)
            cyl_d = np.asarray(layered["line"]["direction"], dtype=np.float64)
            cyl_origin = np.asarray(layered["slice_origin"], dtype=np.float64)
            cyl_axis = np.asarray(layered["slice_axis_vector"], dtype=np.float64)
            cyl_layers = layered["layers"]
            cyl_src = "主体段"
        else:
            # 分层不可用 → 退回「直接拟合的轴线 + 全部内点」
            cyl_idx = np.flatnonzero(mask)
            cyl_p0 = np.asarray(p0, dtype=np.float64)
            cyl_d = np.asarray(d, dtype=np.float64)
            cyl_origin = np.asarray(p0, dtype=np.float64)
            cyl_axis = np.asarray(d, dtype=np.float64)
            cyl_layers = []
            cyl_src = "全部内点(分层不可用,退回直接拟合的轴线)"

        cams = None
        if args.cyl_mv_check == "on":
            if args.cameras_json:
                try:
                    cams = load_cameras_json(args.cameras_json)
                except Exception as exc:
                    print(f"[!] 读 cameras.json 失败({exc}),跳过多视角校验")
                    mv_skipped = True
            else:
                mv_skipped = True

        try:
            cylinder = run_cylinder_stage(
                xyz, cyl_idx, cyl_p0, cyl_d,
                slice_origin=cyl_origin, slice_axis=cyl_axis, layers=cyl_layers,
                cameras=cams,
                radius_prior_mode=args.cyl_radius_prior,
                radius_prior_sigma=args.cyl_radius_prior_sigma,
                axis_prior_sigma=args.cyl_axis_prior_sigma,
                loss=args.cyl_loss,
                f_scale_frac=args.cyl_f_scale_frac,
                mv_check=(args.cyl_mv_check == "on"),
            )
        except Exception as exc:  # 整体拟合不该把整个脚本带崩
            cylinder = {"ok": False, "reason": f"整体拟合异常:{exc}"}

        print_cylinder_block(cylinder, cyl_src, mv_skipped=mv_skipped)

    # --- 上报的直线 ---
    if use_layered:
        rep_p0 = np.asarray(layered["line"]["p0"], dtype=np.float64)
        rep_d = np.asarray(layered["line"]["direction"], dtype=np.float64)
        rep_mask = point_line_distance(xyz, rep_p0, rep_d) <= inlier_dist
        if int(rep_mask.sum()) < 3:
            rep_p0, rep_d, rep_mask = p0, d, mask
    else:
        rep_p0, rep_d, rep_mask = p0, d, mask
    rep_inliers = xyz[rep_mask]

    # --- 分段 ---
    segments = segment_inliers(xyz, rep_p0, rep_d, rep_mask, gap=gap)
    print("\n--- 沿直线分段(一维聚类) ---")
    if not segments:
        print("内点太少,无法分段")
    for i, s in enumerate(segments, 1):
        print(
            f"  段 {i}: t ∈ [{s['t_min']:+.4f}, {s['t_max']:+.4f}]  "
            f"{s['count']:5d} 点  长 {s['length']:.4f}  "
            f"与主方向夹角 {s['angle_to_main']:.2f}°"
        )

    # --- 上方向 / 倾斜角 ---
    ang_vert, ang_ground, lean = tilt_angles(rep_d, up)
    print("\n--- 倾斜角 ---")
    print(f"上方向来源: {up_name} — {up_desc}")
    print(f"  上方向 u = ({up[0]:+.4f}, {up[1]:+.4f}, {up[2]:+.4f})")
    print(f"  与竖直方向夹角: {ang_vert:.2f}°   (0° = 完全竖直)")
    print(f"  与地平面夹角  : {ang_ground:.2f}°   (90° = 完全竖直)")
    if lean is not None:
        print(f"  倾斜方向(水平投影): ({lean[0]:+.4f}, {lean[1]:+.4f}, {lean[2]:+.4f})")
    if up_name == "camera0" and args.cameras_json:
        cands = camera_up_candidates(args.cameras_json)
        alt_name, alt = "cameras_mean", cands["cameras_mean"]
        a2, g2, _l2 = tilt_angles(rep_d, alt)
        print(f"  (参考: {alt_name} → 与竖直 {a2:.2f}°,与地平面 {g2:.2f}°;"
              f"相机姿态差异大时这个值会差不少)")
    if use_layered:
        av0, ag0, _l0 = tilt_angles(d, up)
        print(f"  (直接拟合对照: 与竖直 {av0:.2f}°,与地平面 {ag0:.2f}°,"
              f"与分层直线差 {angle_between(rep_d, d):.2f}°)")

    # --- 直线方程 ---
    line = line_block(rep_p0, rep_d, xyz, rep_inliers)
    t0, t1 = line["t_min"], line["t_max"]
    a0, a1 = line["t_all_min"], line["t_all_max"]
    print("\n--- 直线方程 ---")
    print(f"  (来源: {'分层中心' if use_layered else '直接拟合'})")
    print("  点向式:  P(t) = P0 + t · d")
    print(f"    P0 = ({rep_p0[0]:+.6f}, {rep_p0[1]:+.6f}, {rep_p0[2]:+.6f})")
    print(f"    d  = ({rep_d[0]:+.6f}, {rep_d[1]:+.6f}, {rep_d[2]:+.6f})   (单位向量)")
    print(f"  内点覆盖区间: t ∈ [{t0:+.4f}, {t1:+.4f}]  长 {t1 - t0:.4f}")
    print(f"  全部点区间  : t ∈ [{a0:+.4f}, {a1:+.4f}]  长 {a1 - a0:.4f}")
    print(f"  两端点: {np.round(rep_p0 + t0 * rep_d, 4)}  →  {np.round(rep_p0 + t1 * rep_d, 4)}")
    print("  隐式形式(两个过直线的平面):")
    for pl in line["implicit_planes"]:
        print(f"    {pl['n'][0]:+.6f}x {pl['n'][1]:+.6f}y {pl['n'][2]:+.6f}z = {pl['d']:+.6f}")

    # --- 层中心 PLY ---
    if args.dump_layers and layered and layered.get("layers"):
        used = [r for r in layered["layers"] if r["used"] and r["center"] is not None]
        if used:
            cen = np.array([r["center"] for r in used], dtype=np.float64)
            n = len(cen)
            ramp = np.linspace(0.0, 1.0, n) if n > 1 else np.zeros(1)
            cols = np.column_stack([
                255.0 * ramp,
                np.full(n, 160.0),
                255.0 * (1.0 - ramp),
            ])
            cols = np.clip(cols, 0, 255).astype(np.uint8)
            pio.write_ply_points(args.dump_layers, cen, cols)
            print(f"\n层中心点已写入 {args.dump_layers} ({n} 个)")

    result = {
        "input": args.ply,
        "n_points": int(len(xyz)),
        "n_inliers": n_in,
        "inlier_ratio": n_in / len(xyz),
        "inlier_dist": inlier_dist,
        "point_spacing": spacing,
        "residual_rms": rms,
        "residual_max": float(dist.max()) if n_in else 0.0,
        "spread_std": [float(x) for x in spread],
        "cross_section_radius": radius,
        "linearity_s1_over_s2": linearity,
        "direction_spread_deg": spread_ang,
        "line_source": "layered" if use_layered else "direct",
        "line": line,
        "direct_line": line_block(p0, d, xyz, inliers),
        "angle_direct_vs_layered_deg": (
            float(layered.get("angle_to_direct_deg"))
            if layered and layered.get("angle_to_direct_deg") is not None else None
        ),
        "segments": segments,
        "up": {
            "source": up_name,
            "description": up_desc,
            "vector": [float(x) for x in up],
            "angle_to_vertical_deg": ang_vert,
            "angle_to_ground_deg": ang_ground,
            "lean_direction": [float(x) for x in lean] if lean is not None else None,
        },
        "layered": _jsonify_layered(layered) if layered else None,
        "cylinder": _jsonify(cylinder) if cylinder else None,
    }
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(f"\n结果已写入 {args.json_out}")


if __name__ == "__main__":
    main()
