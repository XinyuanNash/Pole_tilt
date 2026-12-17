"""从电缆掩码反投影出多根三维导线(无对应关系的「1 自由度扫描」版)。

背景
----
上一版把导线的三维位置当成**二维网格**去扫(沿街方向 → 参数 (X_w, Z_w),
东西方向 → 参数 (Y_w, Z_w)),结果掉进了**退化最优解**:
沿街导线与相机运动方向平行,它的像在所有帧里几乎不动(只剩灭点),
于是扫描找到的是一根「在 300 m 外」的线 —— 像面残差很小,物理上却荒谬。

正确的做法:把方向固定,只扫**一个自由度**。

    锚点:某帧的某条 2D 线 ℓ  →  过相机中心 C 的反投影平面 Π
    方向 d(已知:沿街 = ±Y,跨越 = ±X)
    Π 里所有方向为 d 的直线 = 1 自由度族 { C + t·e + s·d },e = normalize(d × n)

    ⚠️ 关键事实:**这一族线在锚点帧里的像完全相同**(法向 ∝ e × d_cam,与 t 无关)。
       所以锚点帧**给不出 t 的信息**,t 只能靠**其它帧的视差**定。
       → 扫描必须跨多帧,而且要报「解是否锐利」(t 的不确定区间)。

    这也解释了为什么沿街导线难恢复:相机沿 Y 平移,而导线也沿 Y,
    两者的相对横向位姿几乎不变 → t 方向上的目标函数几乎是平的。

评分
----
对每个候选 t:在**每一帧**把候选线投影成像素直线,取它与该帧所有 2D 线的
沿线 RMS 残差里的最小值。

    hits(t) = #{帧 : 残差 ≤ tol_px}          ← 主分数(帧数优先)
    cost(t) = Σ_帧 min(残差, tol_px)          ← 次级(帧内残差越小越好)

⚠️ **不能用「各帧残差的中位数」当分数**:导线在很多帧里根本看不见
(或者被树挡住),那些帧的残差是几百上千 px,中位数会被它们主导,
极小值被冲掉。

用法
----
    python fit_cable_3d.py --cameras out_cable/cameras.json \
        --masks data/cabletest/cable_masks --json_out out_cable/wires.json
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
# 帧的 2D 直线
# ---------------------------------------------------------------------------
def build_frames(cams, mask_dir, frame_step, max_lines, tau_px, min_px,
                 merge_angle_deg, merge_gap_px, subsume_ratio, seed,
                 ransac_iters, max_score_pts):
    by_name = {c.get("img_name", ""): c for c in cams}
    names = sorted(
        f for f in os.listdir(mask_dir)
        if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp")
    )
    frames = []
    for fi, nm in enumerate(names):
        if fi % frame_step:
            continue
        cam = by_name.get(nm)
        if cam is None:
            continue
        m = flm.load_mask(os.path.join(mask_dir, nm), cam["width"], cam["height"])
        if m is None or m.sum() < min_px:
            continue
        lines = flm.frame_2d_lines(
            m, tau_px, max_lines, min_px, seed,
            merge_angle_deg, merge_gap_px, 400.0, subsume_ratio,
            ransac_iters, max_score_pts,
        )
        if not lines:
            continue
        frames.append({
            "cam": cam, "img_name": nm, "lines": lines,
            "used": np.zeros(len(lines), dtype=bool),
        })
    return frames


def cache_frames(frames, path):
    out = []
    for fr in frames:
        ls = []
        for l in fr["lines"]:
            e0, e1 = ml._line_ends(l)
            ls.append({
                "a": float(l["a"]), "b": float(l["b"]), "c": float(l["c"]),
                "n_px": int(l["n_px"]),
                "centroid": [float(l["centroid"][0]), float(l["centroid"][1])],
                "direction": [float(l["direction"][0]), float(l["direction"][1])],
                "length_px": float(l["length_px"]),
                "ends": [[float(e0[0]), float(e0[1])],
                         [float(e1[0]), float(e1[1])]],
            })
        out.append({"img_name": fr["img_name"], "lines": ls})
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"frames": out}, f)
    print(f"[缓存] 2D 直线 → {path}")


def load_cache(cams, path):
    by_name = {c.get("img_name", ""): c for c in cams}
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    frames = []
    for fr in data["frames"]:
        cam = by_name.get(fr["img_name"])
        if cam is None:
            continue
        lines = []
        for l in fr["lines"]:
            lines.append({
                "a": l["a"], "b": l["b"], "c": l["c"], "n_px": l["n_px"],
                "centroid": np.asarray(l["centroid"], dtype=np.float64),
                "direction": np.asarray(l["direction"], dtype=np.float64),
                "length_px": l["length_px"],
                "ends": np.asarray(l["ends"], dtype=np.float64),
            })
        frames.append({
            "cam": cam, "img_name": fr["img_name"], "lines": lines,
            "used": np.zeros(len(lines), dtype=bool),
        })
    return frames


def line_samples(l, n_samp):
    """2D 直线上的采样点 (n_samp,2),沿线的两端之间均匀分布。"""
    e0, e1 = ml._line_ends(l)
    s = np.linspace(0.0, 1.0, n_samp)[:, None]
    return e0[None, :] + s * (e1 - e0)[None, :]


# ---------------------------------------------------------------------------
# 几何
# ---------------------------------------------------------------------------
def _project_batch(base, d, cam):
    """一批候选基点 (G,3) + 方向 d → 归一化的像素直线系数 (G,3)。

    ⚠️ 行向量约定:`rotation` 是 **c2w**,所以 `p_cam = (xyz − C) @ R`。
    写成 `@ R.T` 就成了 R(xyz−C) —— 转置反了,方向误差可达 89°。
    """
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    va = (base - C[None, :]) @ R                          # (G,3) 相机系
    vb = R.T @ np.asarray(d, dtype=np.float64)
    n = np.cross(va, vb[None, :])                        # (G,3)
    nn = np.linalg.norm(n, axis=1)
    n = n / np.maximum(nn, 1e-12)[:, None]
    A = n[:, 0] / cam["fx"]
    B = n[:, 1] / cam["fy"]
    Cc = n[:, 2] - A * cam["cx"] - B * cam["cy"]
    s = np.hypot(A, B)
    ok = s > 1e-12
    inv = np.where(ok, 1.0 / np.maximum(s, 1e-12), 0.0)
    return np.stack([A * inv, B * inv, Cc * inv + np.where(ok, 0.0, 1e9)], axis=1)


def vp_of(d, cam):
    """世界方向 d 的**灭点**(像素坐标)。

    返回 ("fin", (u, v)) 或 ("inf", 方向向量) —— 当 d 几乎垂直于光轴时,
    灭点在无穷远,同一族平行线的像**互相平行**,方向向量就是像方向。
    """
    R = np.asarray(cam["rotation"], dtype=np.float64)
    dc = R.T @ np.asarray(d, dtype=np.float64)
    if abs(dc[2]) < 1e-6:
        v = np.array([cam["fx"] * dc[0], cam["fy"] * dc[1]])
        nv = float(np.linalg.norm(v))
        if nv < 1e-12:
            return ("inf", np.array([1.0, 0.0]))
        return ("inf", v / nv)
    u = cam["fx"] * dc[0] / dc[2] + cam["cx"]
    v = cam["fy"] * dc[1] / dc[2] + cam["cy"]
    return ("fin", (float(u), float(v)))


def family_of_line(l, cam, d, tol_px=25.0):
    """这条 2D 线属于方向 d 那一族吗?返回「到灭点的偏差」(px)。

    ⚠️ **不能拿「灭点相对图像原点的方向」跟线的方向比** —— 那样算出来的是
    原点→灭点的方位,不是线自身的方向,会差十几度(实测 22°)。
    正确判据:一族平行线的像**都过同一个灭点**,所以量「点到灭点的垂距」。

    - 灭点有限:垂距 = |a·u + b·v + c|(线的 (a,b) 已归一化 → 值就是像素垂距)
    - 灭点在无穷远(d ⊥ 光轴):一族的像互相平行 → 量方向差,并按线长换算成像素
    """
    kind, vp = vp_of(d, cam)
    if kind == "fin":
        u, v = vp
        return abs(float(l["a"] * u + l["b"] * v + l["c"]))
    # 灭点在无穷远:方向的法向分量 × 线长 = 整条线上相对平行的最大偏差
    dl = np.asarray(l["direction"], dtype=np.float64)
    nl = float(np.linalg.norm(dl))
    if nl < 1e-12:
        return 1e9
    perp = np.array([-vp[1], vp[0]])
    return abs(float(np.dot(dl / nl, perp))) * float(l["length_px"])


# ---------------------------------------------------------------------------
# 方向估计:让数据自己说出「这族线平行于哪个方向」
# ---------------------------------------------------------------------------
def vp_distance_obj(frames, d, tau=25.0):
    """目标函数:所有笔画到「方向 d 的灭点」的截断距离之和。

    同一族平行线的像**都过同一个灭点** → 灭点落在笔画上时距离为 0。
    所以最小化这个和 = 找到让最多笔画「互相平行」的那个方向。

    截断(tau)很重要:掩码里混着路面上的**电线阴影**、路面标线等非本族笔画,
    它们到灭点的距离很大,用截断损失就不会被它们牵着走。
    """
    tot = 0.0
    nin = 0
    for fr in frames:
        kind, vp = vp_of(d, fr["cam"])
        for l in fr["lines"]:
            if kind == "fin":
                dd = abs(float(l["a"] * vp[0] + l["b"] * vp[1] + l["c"]))
            else:
                dl = np.asarray(l["direction"], dtype=np.float64)
                nl = float(np.linalg.norm(dl))
                perp = np.array([-vp[1], vp[0]])
                dd = abs(float(np.dot(dl / max(nl, 1e-12), perp))) * float(l["length_px"])
            tot += min(dd, tau)
            nin += int(dd < tau)
    return tot, nin


def _tangent_basis(seed):
    """在单位球面上 seed 处造一组正交切基 (s, p, q)。"""
    s = np.asarray(seed, dtype=np.float64)
    s = s / max(np.linalg.norm(s), 1e-12)
    p = None
    for cand in (np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])):
        v = cand - np.dot(cand, s) * s
        if np.linalg.norm(v) > 1e-3:
            p = v / np.linalg.norm(v)
            break
    if p is None:                       # 退化:随便挑一个
        p = np.array([1.0, 0, 0])
    q = np.cross(s, p)
    return s, p, q


def estimate_direction(frames, seed, tau=25.0, span_deg=4.0, n=21):
    """在 seed 附近做网格 + 局部精修,求「最像一族平行线」的方向。

    返回 (d, n_inlier, obj_value) 或 None。
    """
    from scipy.optimize import minimize

    s, p, q = _tangent_basis(seed)

    def obj(x):
        d = s + x[0] * p + x[1] * q
        d = d / max(np.linalg.norm(d), 1e-12)
        return vp_distance_obj(frames, d, tau)[0]

    best = None
    for a in np.linspace(-span_deg, span_deg, n):
        for b in np.linspace(-span_deg, span_deg, n):
            x = np.radians([a, b])
            v = obj(x)
            if best is None or v < best[0]:
                best = (v, x)
    if best is None:
        return None
    r = minimize(obj, best[1], method="Nelder-Mead",
                 options={"xatol": 1e-5, "fatol": 1e-4, "maxiter": 600})
    d = s + r.x[0] * p + r.x[1] * q
    d = d / max(np.linalg.norm(d), 1e-12)
    val, nin = vp_distance_obj(frames, d, tau)
    return d, nin, val



# ---------------------------------------------------------------------------
# 参数自动化:换一个场景不该靠手调
#
# 只有三个参数真正「随场景变」:方向族种子、t 的搜索上界、深度容差。
# 其余(像素阈值、比例阈值)都是相机分辨率/统计量决定的,跨场景通用。
# 下面三条规则都只依赖**数据本身**,不含任何场景物理常数。
# ---------------------------------------------------------------------------

def trajectory_axis(cams):
    """相机轨迹的主方向(PCA 第一主轴)+ 轨迹尺度。"""
    P = np.array([np.asarray(c["position"], dtype=np.float64) for c in cams])
    cen = P.mean(axis=0)
    _U, S, Vt = np.linalg.svd(P - cen, full_matrices=False)
    return Vt[0], S, P, cen


def auto_dir_seeds(cams):
    """候选方向种子:轨迹主轴、它的水平法向、世界 X、世界 Y(去重)。

    依据:沿街的线就沿街走 —— 相机轨迹的主方向就是导线方向的一个**上界好的初值**。
    (cabletest 实测:轨迹主方向 (0.0334, 0.9994, −0.0024) 与拟合出的导线方向
     (0.0077, 0.9980, −0.0626) 只差 3.6°,差的那部分正是导线自身的下垂角。)
    """
    d0, _S, _P, _cen = trajectory_axis(cams)
    seeds = [("TRAJ", d0)]
    h = np.array([-d0[1], d0[0], 0.0])
    nh = float(np.linalg.norm(h))
    if nh > 1e-6:
        seeds.append(("TRAJ_X", h / nh))
    seeds.append(("X", np.array([1.0, 0.0, 0.0])))
    seeds.append(("Y", np.array([0.0, 1.0, 0.0])))
    out = []
    for nm, d in seeds:
        d = d / max(float(np.linalg.norm(d)), 1e-12)
        dup = False
        for _nm2, dd in out:
            if min(float(np.linalg.norm(d - dd)),
                   float(np.linalg.norm(d + dd))) < 1e-3:
                dup = True
                break
        if not dup:
            out.append((nm, d))
    return out


def auto_t_max(cams):
    """t_max 自动值 = max(50, 2×p99(相机到轨迹中位的距离) + 20) (m)。

    t 是「锚点相机 → 导线」的沿视线距离。场景的相关尺度由相机轨迹决定:
    轨迹越长,可能出现的导线越远。取 2×p99 再加 20 m 余量。
    """
    P = np.array([np.asarray(c["position"], dtype=np.float64) for c in cams])
    cen = np.median(P, axis=0)
    rad = np.linalg.norm(P - cen[None, :], axis=1)
    p99 = float(np.percentile(rad, 99))
    return max(50.0, 2.0 * p99 + 20.0), p99


def auto_depth_tol(tree_pts, max_sample=2000000, seed=0):
    """depth_tol 自动值 = max(0.10, 5×树点最近邻中位距) (m)。

    depth_tol 是「线比树深出多少就算在树后面」的容差,应该跟**树的采样密度**
    同量级:点云密 → 容差小。树点最近邻中位距就是点云密度(实测 cabletest 树
    0.0351 m → depth_tol = 0.18 m,与手调的 0.25 m 同量级)。

    ⚠️ **必须用全点云算**:抽样会把这个数**系统性放大**(实测同���树:
       全量 1.16 M → 0.035 m;抽 40 万 → 0.061 m;抽 20 万 → 0.084 m),
       因为抽样后每个点的最近邻变远。密度是「这份点云」的属性,抽样后就变了。
    """
    from scipy.spatial import cKDTree
    pts = np.asarray(tree_pts, dtype=np.float64)
    n = len(pts)
    if n > max_sample:
        rng = np.random.default_rng(seed)
        pts = pts[rng.choice(n, max_sample, replace=False)]
    kd = cKDTree(pts)
    d, _ = kd.query(pts, k=2)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]
    med = float(np.median(nn)) if len(nn) else 0.0
    return max(0.10, 5.0 * med), med


# ---------------------------------------------------------------------------
# 树深度:给「深度」提供标尺
# ---------------------------------------------------------------------------
class TreeDepth:
    """树点云在每帧、每条 2D 线的采样点处的**深度**(没有树 → inf)。

    为什么必须有它:沿街导线与相机运动方向平行,它的像在所有帧里几乎不动,
    纯几何**定不出深度** —— 扫描会找到「一根在 300 m 外的线」,像面残差很小,
    物理上却荒谬。而「线必须在树前面」这个物理事实直接否掉了那些远解:
    300 m 外的线一定在 20~60 m 外的树冠后面。
    """

    def __init__(self, pts, frames, samp_of, win_px=3.0, min_depth=0.3):
        from scipy.spatial import cKDTree
        self.rays = {}     # (fj, lj) → (S,3) 世界系射线方向
        self.depth = {}    # (fj, lj) → (S,) 树的深度
        for fj, fr in enumerate(frames):
            cam = fr["cam"]
            W, H = int(cam["width"]), int(cam["height"])
            u, v, z = project_pts(pts, cam)
            ok = (z > min_depth) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            uv = np.stack([u[ok], v[ok]], axis=1)
            zz = z[ok]
            kd = cKDTree(uv) if len(uv) else None
            R = np.asarray(cam["rotation"], dtype=np.float64)
            for lj in range(len(fr["lines"])):
                smp = samp_of[(fj, lj)]                       # (S,2)
                xn = (smp[:, 0] - cam["cx"]) / cam["fx"]
                yn = (smp[:, 1] - cam["cy"]) / cam["fy"]
                # 行向量约定:方向向量 p_cam=(x,y,1) → 世界方向 = (x,y,1) @ Rᵀ
                wdir = np.stack([xn, yn, np.ones(len(xn))], axis=1) @ R.T
                wdir = wdir / np.linalg.norm(wdir, axis=1)[:, None]
                self.rays[(fj, lj)] = wdir
                if kd is None:
                    self.depth[(fj, lj)] = np.full(len(smp), np.inf)
                    continue
                ds = np.full(len(smp), np.inf)
                for s in range(len(smp)):
                    nb = kd.query_ball_point(smp[s], win_px)
                    if nb:
                        ds[s] = float(np.min(zz[nb]))
                self.depth[(fj, lj)] = ds
            del kd, uv, zz

    def lambda_coeffs(self, fj, lj, C_a, e, d):
        """射线-导线交点的深度 λ(t) = λ0 + t·λ1(在该帧、该线的采样点上)。

        射线 C_j + λ·w,导线 {C_a + t·e + s·d};两者相交 → 解 2×2 最小二乘。
        λ 对 t 是**仿射**的(法方程的解对 b 线性),所以只需两个系数。
        """
        w = self.rays[(fj, lj)]                              # (S,3)
        dm = np.broadcast_to(-np.asarray(d, dtype=np.float64)[None, :], w.shape)
        A = np.stack([w, dm], axis=2)                       # (S,3,2)
        M = np.einsum("sik,sil->skl", A, A)                  # (S,2,2)
        tr = np.trace(M, axis1=1, axis2=2)
        good = tr > 1e-12
        M = M + 1e-12 * np.eye(2)[None]
        b0 = np.asarray(C_a, dtype=np.float64) - self._Cj(fj)
        rhs0 = np.einsum("sik,i->sk", A, b0)                 # (S,2)
        rhs1 = np.einsum("sik,i->sk", A, e)                  # (S,2)
        try:
            x0 = np.linalg.solve(M, rhs0[:, :, None])[:, :, 0]
            x1 = np.linalg.solve(M, rhs1[:, :, None])[:, :, 0]
        except np.linalg.LinAlgError:
            return None
        lam0 = np.where(good, x0[:, 0], np.inf)
        lam1 = np.where(good, x1[:, 0], 0.0)
        return lam0, lam1

    def _Cj(self, fj):
        return self._cams[fj]

    def set_cams(self, frames):
        self._cams = [np.asarray(f["cam"]["position"], dtype=np.float64) for f in frames]


def project_pts(pts, cam):
    """ENU 点 → (u, v, z)。行向量约定:p_cam = (p − C) @ R_c2w。"""
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    pc = (np.asarray(pts, dtype=np.float64) - C[None, :]) @ R
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = cam["fx"] * pc[:, 0] / zs + cam["cx"]
    v = cam["fy"] * pc[:, 1] / zs + cam["cy"]
    return u, v, z


# ---------------------------------------------------------------------------
# 1 自由度扫描
# ---------------------------------------------------------------------------
def vp_prune_masks(frames, d, samp_of, tol_px):
    """每个 (帧, 笔画) 有没有可能命中 —— 给 `scan_t` 用的**精确**剪枝。

    族里的每一条线方向都是 d ⇒ 它们的像**都过同一个灭点**。
    于是「这条笔画能不能被族里某条线对到」= 「过灭点的直线里,最优的那条
    能不能把笔画的采样点压到 tol_px 以内」。

    最优过灭点直线的残差下界:
      · 灭点有限:把采样点平移到以灭点为原点,Σ = mean(p·pᵀ)(2×2),
        则最优残差 = sqrt(λ_min(Σ))。
      · 灭点在无穷远(族里的线互相平行):最优残差 = 采样点在法向上的标准差。

    ⚠️ **不能用「笔画到灭点的垂距 δ」当判据**:δ 只在笔画与族线平行时
    才等于残差。实际上笔画常常**穿过**族线(实测 δ=18.3 px 的笔画残差只有
    6.7 px),按 δ 剪枝会把好帧整帧剪掉 —— 实测 8 根导线只剩 1 根。
    """
    masks = []
    for fj, fr in enumerate(frames):
        m = np.zeros(len(fr["lines"]), dtype=bool)
        kind, vp = vp_of(d, fr["cam"])
        if kind == "fin":
            u0, v0 = float(vp[0]), float(vp[1])
            for lj in range(len(fr["lines"])):
                p = samp_of[(fj, lj)] - np.array([u0, v0])
                a = float((p[:, 0] * p[:, 0]).mean())
                b = float((p[:, 0] * p[:, 1]).mean())
                c = float((p[:, 1] * p[:, 1]).mean())
                tr = a + c
                disc = max(tr * tr / 4.0 - (a * c - b * b), 0.0)
                lam_min = tr / 2.0 - np.sqrt(disc)
                m[lj] = np.sqrt(max(lam_min, 0.0)) <= tol_px
        else:
            n = np.array([-float(vp[1]), float(vp[0])])   # 垂直于灭点方向
            nn = float(np.linalg.norm(n))
            if nn < 1e-12:
                m[:] = True
            else:
                n = n / nn
                for lj in range(len(fr["lines"])):
                    s = samp_of[(fj, lj)] @ n
                    m[lj] = float(s.std()) <= tol_px
        masks.append(m)
    return masks


# ---------------------------------------------------------------------------
# 快速扫描:把「族线 × 笔画」的残差写成关于 t 的二次式
#
# 为什么能这么写:
#   族线 = {C_i + t·e + s·d},在某帧里
#       p_cam(t,s) = a0 + t·a1 + s·b     (a0=(C_i−C_j)@R, a1=e@R, b=Rᵀd)
#       像直线的法向 n(t) = p_cam(t,0) × b = n0 + t·n1
#   ⇒ 像素直线系数 (A,B,C) 都是 t 的一次函数;
#   ⇒ 笔画采样点的未归一化垂距 P(t) = P0 + t·P1 ⇒ 均方 = a + 2bt + ct²;
#   ⇒ 残差 = sqrt(a+2bt+ct²) / sqrt(q0+q1t+q2t²)  —— **一次算完所有 t**,
#      不再逐笔画、逐采样点地重复算(旧写法慢 ~10 倍)。
#
# 「线在树前面」的统计同样改成**区间计数**:
#   射线与导线的交点深度 λ(t) = λ0 + t·λ1 是 t 的仿射函数,于是
#   「λ>0」和「0<λ<D+tol」都是 t 上的**区间** ⇒ 差分数组一次统计完。
# ---------------------------------------------------------------------------
def build_fdata(frames, samp_of, tree=None):
    """把每帧的笔画样本、相机、树射线摆成规整数组,供**批量**扫描用。

    `fr["used"]` 被换成 fdata["used"] 的**视图** —— 于是 solve 里
    `fr["used"][lj] = True` 会自动同步到 fdata,不需要额外的同步代码。
    """
    F = len(frames)
    Lmax = max((len(f["lines"]) for f in frames), default=0)
    S = 0
    for fj, fr in enumerate(frames):
        if fr["lines"]:
            S = len(samp_of[(fj, 0)])
            break
    S = max(S, 1)
    smp = np.zeros((F, Lmax, S, 2))
    valid = np.zeros((F, Lmax), dtype=bool)
    used = np.zeros((F, Lmax), dtype=bool)
    for fj, fr in enumerate(frames):
        n = len(fr["lines"])
        for lj in range(n):
            smp[fj, lj] = samp_of[(fj, lj)]
            valid[fj, lj] = True
        fr["used"] = used[fj, :n]          # 视图:改了会同步
    R = np.stack([np.asarray(f["cam"]["rotation"], dtype=np.float64) for f in frames])
    C = np.stack([np.asarray(f["cam"]["position"], dtype=np.float64) for f in frames])
    fx = np.array([float(f["cam"]["fx"]) for f in frames])
    fy = np.array([float(f["cam"]["fy"]) for f in frames])
    cx = np.array([float(f["cam"]["cx"]) for f in frames])
    cy = np.array([float(f["cam"]["cy"]) for f in frames])
    rays = depth = has = None
    if tree is not None:
        rays = np.zeros((F, Lmax, S, 3))
        depth = np.full((F, Lmax, S), np.inf)
        for fj, fr in enumerate(frames):
            for lj in range(len(fr["lines"])):
                rays[fj, lj] = tree.rays[(fj, lj)]
                depth[fj, lj] = tree.depth[(fj, lj)]
        has = np.isfinite(depth)
    return {"smp": smp, "valid": valid, "used": used, "R": R, "C": C,
            "fx": fx, "fy": fy, "cx": cx, "cy": cy,
            "rays": rays, "depth": depth, "has": has, "Lmax": Lmax, "S": S}


def _affine_coeffs(fd, C_i, e, d):
    """每个相机:族线像素系数 (A,B,C) 关于 t 的仿射展开(见文件头推导)。"""
    R = fd["R"]
    C = fd["C"]
    a0 = np.einsum("fi,fij->fj", C_i[None, :] - C, R)      # (F,3)
    a1 = np.einsum("i,fij->fj", e, R)                      # (F,3)
    b = np.einsum("fji,j->fi", R, d)                       # (F,3) Rᵀd
    n0 = np.cross(a0, b)
    n1 = np.cross(a1, b)
    A0 = n0[:, 0] / fd["fx"]
    B0 = n0[:, 1] / fd["fy"]
    C0 = n0[:, 2] - A0 * fd["cx"] - B0 * fd["cy"]
    A1 = n1[:, 0] / fd["fx"]
    B1 = n1[:, 1] / fd["fy"]
    C1 = n1[:, 2] - A1 * fd["cx"] - B1 * fd["cy"]
    return A0, B0, C0, A1, B1, C1


def _stroke_quad(fd, A0, B0, C0, A1, B1, C1):
    """每个 (帧,笔画):残差 = sqrt(a+2bt+ct²) / sqrt(q0+q1t+q2t²) 的系数。"""
    smp = fd["smp"]
    P0 = (A0[:, None, None] * smp[..., 0] + B0[:, None, None] * smp[..., 1]
          + C0[:, None, None])
    P1 = (A1[:, None, None] * smp[..., 0] + B1[:, None, None] * smp[..., 1]
          + C1[:, None, None])
    a = (P0 * P0).mean(axis=2)
    b = (P0 * P1).mean(axis=2)
    c = (P1 * P1).mean(axis=2)
    q0 = A0 * A0 + B0 * B0
    q1 = 2.0 * (A0 * A1 + B0 * B1)
    q2 = A1 * A1 + B1 * B1
    return a, b, c, q0, q1, q2


def _interval_counts(ts, lo, hi):
    """统计每个 t 被多少个 (帧,笔画,采样点) 的**开区间** (lo,hi) 覆盖。

    lo/hi: (F,L,S) → 返回 (F,T) 的计数(差分数组 + 前缀和)。
    """
    F = lo.shape[0]
    T = len(ts)
    T1 = T + 1
    i0 = np.searchsorted(ts, lo, side="right")      # 第一个 > lo
    i1 = np.searchsorted(ts, hi, side="left")       # 第一个 >= hi
    base = (np.arange(F) * T1)[:, None, None]
    flat0 = (base + i0).ravel()
    flat1 = (base + i1).ravel()
    m = (i0 < i1).ravel()
    diff = np.bincount(flat0[m], minlength=F * T1).astype(np.int64)
    diff -= np.bincount(flat1[m], minlength=F * T1)
    return diff.reshape(F, T1).cumsum(axis=1)[:, :T]


def _tree_front(fd, C_i, e, d, ts, depth_tol, active):
    """「线在树前面」的统计:返回 (front_ok, front_has),形状 (F,T)。

    射线(帧 j 的笔画采样点方向 w)与导线 {C_i + t·e + s·d} 的交点深度
        λ(t) = λ0 + t·λ1        (λ 是 t 的仿射函数)
    「λ>0」= 采样点在线的前方 → t 落在某个区间;
    「0<λ<D+tol」= 线在树前面 → 另一个区间。
    两个区间都用差分数组统计 ⇒ 复杂度 O(L·S + T),而不是 O(T·L·S)。
    """
    rays = fd["rays"]
    F, Lmax, S = rays.shape[0], rays.shape[1], rays.shape[2]
    T = len(ts)
    A_ = np.stack([rays, np.broadcast_to(-d, rays.shape)], axis=3)   # (F,L,S,2,3)
    M = np.einsum("flsai,flsbi->flsab", A_, A_)
    tr = np.trace(M, axis1=3, axis2=4)
    good = tr > 1e-12
    M = M + 1e-12 * np.eye(2)[None, None, None, :, :]
    b0 = C_i[None, :] - fd["C"]
    rhs0 = np.einsum("flski,fi->flsk", A_, b0)
    rhs1 = np.einsum("flski,i->flsk", A_, e)
    try:
        x0 = np.linalg.solve(M, rhs0[..., None])[..., 0]
        x1 = np.linalg.solve(M, rhs1[..., None])[..., 0]
    except np.linalg.LinAlgError:
        z = np.zeros(F * Lmax * S, dtype=np.int64).reshape(F, Lmax, S)
        return z, z
    lam0 = np.where(good, x0[..., 0], np.inf)
    lam1 = np.where(good, x1[..., 0], 0.0)
    D = fd["depth"]
    has = fd["has"] & active[:, :, None]
    pos = lam1 > 0.0
    neg = lam1 < 0.0
    zero = ~(pos | neg)
    safe = np.where(pos | neg, lam1, 1.0)
    ta = -lam0 / safe                      # λ=0 的根
    tb = (D + depth_tol - lam0) / safe      # λ=D+tol 的根
    inf = np.inf
    # λ1=0 的情形:λ 恒定
    const_pos = has & zero & (lam0 > 0.0)
    const_ok = const_pos & (lam0 < D + depth_tol)
    lo_h = np.where(pos, ta, np.where(neg, -inf, np.where(const_pos, -inf, inf)))
    hi_h = np.where(pos, inf, np.where(neg, ta, np.where(const_pos, inf, -inf)))
    lo_o = np.where(pos, ta, np.where(neg, tb, np.where(const_ok, -inf, inf)))
    hi_o = np.where(pos, tb, np.where(neg, ta, np.where(const_ok, inf, -inf)))
    lo_h = np.where(has, lo_h, inf)
    hi_h = np.where(has, hi_h, -inf)
    lo_o = np.where(has, lo_o, inf)
    hi_o = np.where(has, hi_o, -inf)
    return _interval_counts(ts, lo_o, hi_o), _interval_counts(ts, lo_h, hi_h)


def scan_t(frames, ai, li, d, ts, samp_of, tol_px, need_frame_i=True,
            tree=None, depth_tol=0.25, prune=None, fdata=None):
    """在锚点 (帧 ai 的第 li 条 2D 线) 上扫参数 t。

    返回 dict:
        hits   (T,)  每帧都能对上的帧数
        cost   (T,)  Σ_帧 min(残差, tol)  ← **主分数,越小越好**
        front  (T,)  「线在树前面」的比例(有树深度的地方)
        res    (F, T) 逐帧最小残差
        mline  (F, T) 逐帧匹配到的 2D 线号(−1 = 没匹配上)

    `prune` 是 (F,L) 的布尔数组:该笔画**永远不可能**被族里任何线对到
    (见 `vp_prune_masks` 的证明)→ 直接跳过。剪掉它们**不改变** hits/cost:
    被剪的笔画残差恒 > tol_px,截断后对 cost 的贡献恒为 tol_px。
    """
    fr_i = frames[ai]
    l_i = fr_i["lines"][li]
    cam_i = fr_i["cam"]
    n_i, C_i = ml.backproject_plane(l_i["a"], l_i["b"], l_i["c"], cam_i)

    d = np.asarray(d, dtype=np.float64)
    e = np.cross(d, n_i)
    ne = float(np.linalg.norm(e))
    if ne < 1e-6:
        return None
    e = e / ne
    # ⚠️ **e 必须严格 ⊥ d**。锚点笔画的像并不精确过 d 的灭点(差几像素),
    #    于是 d × n 并不 ⊥ d,族里的线会「歪」一点点,锚点帧的像也对不上笔画。
    #    在 ⊥d 平面上重新正交化 → 族是真正的「平行于 d 的一族」。
    e = e - np.dot(e, d) * d
    ne = float(np.linalg.norm(e))
    if ne < 1e-6:
        return None
    e = e / ne
    R = np.asarray(cam_i["rotation"], dtype=np.float64)
    if float((e @ R)[2]) < 0:
        e = -e

    if fdata is None:
        fdata = build_fdata(frames, samp_of, tree)

    ts = np.asarray(ts, dtype=np.float64)
    T = len(ts)
    F = len(frames)
    ts2 = ts * ts

    A0, B0, C0, A1, B1, C1 = _affine_coeffs(fdata, C_i, e, d)
    a, b, c, q0, q1, q2 = _stroke_quad(fdata, A0, B0, C0, A1, B1, C1)

    # 只保留「未被用掉 + 通过剪枝」的笔画,并压缩成 Lc 列
    active = fdata["valid"] & ~fdata["used"]
    if prune is not None:
        active = active & prune
    Lc = int(active.sum(axis=1).max()) if F else 0
    if Lc > 0:
        comp = np.argsort(~active, axis=1, kind="stable")[:, :Lc]     # 压缩槽 → 原线号
        ok_slot = np.take_along_axis(active, comp, axis=1)
        ac = np.take_along_axis(a, comp, axis=1)
        bc = np.take_along_axis(b, comp, axis=1)
        cc = np.take_along_axis(c, comp, axis=1)
        num = (ac[:, None, :] + 2.0 * bc[:, None, :] * ts[None, :, None]
               + cc[:, None, :] * ts2[None, :, None])                  # (F,T,Lc)
        den = q0[:, None] + q1[:, None] * ts[None, :] + q2[:, None] * ts2[None, :]
        den = np.maximum(den, 0.0)
        r = np.sqrt(np.maximum(num, 0.0) / np.maximum(den, 1e-24)[:, :, None])
        r = np.where((den <= 1e-24)[:, :, None], np.inf, r)
        r = np.where(ok_slot[:, None, :], r, np.inf)
        j = np.argmin(r, axis=2)                                       # (F,T)
        best = np.take_along_axis(r, j[:, :, None], axis=2)[:, :, 0]
        bestl = np.take_along_axis(comp, j, axis=1)                    # (F,T) 原线号
    else:
        best = np.full((F, T), np.inf)
        bestl = np.full((F, T), -1, dtype=np.int32)
    fin = np.isfinite(best)
    res = np.where(fin, best, np.inf)
    mline = np.where(fin, bestl, -1).astype(np.int32)

    front_ok = np.zeros((F, T), dtype=np.int64)
    front_has = np.zeros((F, T), dtype=np.int64)
    if tree is not None:
        # ⚠️ 树统计用**全部**未用掉的笔画(不剪枝):front 是所有 (帧,笔画) 的
        #    **聚合**统计,少算一条的贡献就会改变比值。
        tree_active = fdata["valid"] & ~fdata["used"]
        front_ok, front_has = _tree_front(fdata, C_i, e, d, ts, depth_tol,
                                          tree_active)

    capped = np.minimum(res, tol_px)
    hits = (res <= tol_px).sum(axis=0)
    cost = capped.sum(axis=0)
    front = front_ok.sum(axis=0) / np.maximum(front_has.sum(axis=0), 1)
    return {"hits": hits, "cost": cost, "front": front, "res": res, "mline": mline,
            "e": e, "n_i": n_i, "C_i": C_i}


def refine_t(frames, ai, li, d, t0, samp_of, tol_px, rounds=5,
             half0=0.35, n=25, t_lo=0.05, t_hi=3000.0, tree=None,
             front_min=0.0, depth_tol=0.25, prune=None, fdata=None):
    """在 t0 附近做对数收缩精修。"""
    t = float(t0)
    best = None
    for r in range(rounds):
        half = half0 * (0.5 ** r)
        tt = np.exp(np.linspace(np.log(t) - half, np.log(t) + half, n))
        tt = tt[(tt >= t_lo) & (tt <= t_hi)]
        if len(tt) < 2:
            break
        sc = scan_t(frames, ai, li, d, tt, samp_of, tol_px, tree=tree,
                    depth_tol=depth_tol, prune=prune, fdata=fdata)
        if sc is None:
            return None
        ok = (sc["front"] >= front_min) if tree is not None else np.ones(len(tt), bool)
        score = np.where(ok, sc["hits"] * 1e4 - sc["cost"], -1e9)
        k = int(np.argmax(score))
        if score[k] <= -1e8:
            return best
        t = float(tt[k])
        best = (t, sc, k)
    return best


def t_uncertainty(frames, ai, li, d, t0, samp_of, tol_px, best_hits, span=0.6, n=41,
                  tree=None, depth_tol=0.25, prune=None, fdata=None):
    """最优 t 的不确定区间:在 log 跨度 ±span 内,命中数仍 = best_hits 的范围。

    区间太宽 = 解是**退化的**(比如导线平行于相机运动方向,视差信号太弱)。
    """
    tt = np.exp(np.linspace(np.log(t0) - span, np.log(t0) + span, n))
    sc = scan_t(frames, ai, li, d, tt, samp_of, tol_px, tree=tree,
                depth_tol=depth_tol, prune=prune, fdata=fdata)
    if sc is None:
        return None, None
    ok = sc["hits"] >= best_hits
    if not ok.any():
        return None, None
    idx = np.flatnonzero(ok)
    return float(tt[idx[0]]), float(tt[idx[-1]])


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def pad_masks(masks, fdata):
    """把每帧的布尔列表补齐成 (F, Lmax) 数组(和 fdata 的笔画布局一致)。"""
    F = len(masks)
    Lmax = fdata["Lmax"]
    out = np.zeros((F, Lmax), dtype=bool)
    for fj, m in enumerate(masks):
        out[fj, :len(m)] = m
    return out


def solve(frames, dirs, samp_of, args, tree=None, log=print, fdata=None):
    """迭代:找最好的锚点 → 出一根导线 → 把它用掉的 2D 线剔掉 → 再找。

    返回 list of wire dict。
    """
    if fdata is None:
        fdata = build_fdata(frames, samp_of, tree)
    # 每个方向族一份**精确**剪枝表:笔画能不能被这个族里的任何线对到。
    # 剪掉的笔画残差恒 > tol_px ⇒ hits/cost 不受影响(见 vp_prune_masks)。
    prune_by_dir = {}
    for dname, d in dirs:
        if getattr(args, "no_prune", False):
            # 回归用:关掉剪枝,用来验证「剪枝不改变结果」(V15)
            prune_by_dir[dname] = np.ones_like(fdata["valid"])
            log(f"[剪枝] 族 {dname}: **已关闭**(全保留 "
                f"{int(fdata['valid'].sum())} 条笔画)")
            continue
        prune_by_dir[dname] = pad_masks(
            vp_prune_masks(frames, d, samp_of, args.tol_px), fdata)
        log(f"[剪枝] 族 {dname}: 保留 "
            f"{int(prune_by_dir[dname].sum())}/{fdata['valid'].sum()} 条笔画")
    wires = []
    for it in range(args.max_wires):
        best = None
        for (ai, li) in _all_anchors(frames):
            fr = frames[ai]
            cam = fr["cam"]
            l = fr["lines"][li]
            for dname, d in dirs:
                ang = family_of_line(l, cam, d, args.dir_tol_px)
                if ang > args.dir_tol_px:
                    continue
                ts = _t_grid(args)
                sc = scan_t(frames, ai, li, d, ts, samp_of, args.tol_px,
                            tree=tree, depth_tol=args.depth_tol,
                            prune=prune_by_dir[dname], fdata=fdata)
                if sc is None:
                    continue
                ok = (sc["front"] >= args.front_min) if tree is not None \
                    else np.ones(len(ts), dtype=bool)
                score = np.where(ok, sc["hits"] * 1e4 - sc["cost"], -1e9)
                k = int(np.argmax(score))
                if best is None or score[k] > best["score"]:
                    best = {"score": float(score[k]), "ai": ai, "li": li,
                            "d": d, "dname": dname, "t": float(ts[k]),
                            "hits": int(sc["hits"][k]),
                            "cost": float(sc["cost"][k]),
                            "ang": ang}
        if best is None or best["hits"] < args.min_hits:
            break

        # 精修
        ref = refine_t(frames, best["ai"], best["li"], best["d"], best["t"],
                       samp_of, args.tol_px, rounds=args.refine_rounds,
                       half0=args.refine_half, tree=tree,
                       front_min=args.front_min, depth_tol=args.depth_tol,
                       prune=prune_by_dir[best["dname"]], fdata=fdata)
        if ref is None:
            break
        t, sc, k = ref
        hits = int(sc["hits"][k])
        if hits < args.min_hits:
            break

        # 最终位置
        fr_i = frames[best["ai"]]
        cam_i = fr_i["cam"]
        n_i, C_i = ml.backproject_plane(fr_i["lines"][best["li"]]["a"],
                                         fr_i["lines"][best["li"]]["b"],
                                         fr_i["lines"][best["li"]]["c"], cam_i)
        e = np.cross(best["d"], n_i)
        e = e / max(np.linalg.norm(e), 1e-12)
        # 与 scan_t 完全一致:e 必须在 ⊥d 平面上正交化
        dd = np.asarray(best["d"], dtype=np.float64)
        e = e - np.dot(e, dd) * dd
        e = e / max(np.linalg.norm(e), 1e-12)
        if float((e @ np.asarray(cam_i["rotation"], dtype=np.float64))[2]) < 0:
            e = -e
        p0 = C_i + t * e
        d = np.asarray(best["d"], dtype=np.float64)

        # 逐帧明细(把匹配上的那条 2D 线的系数一起带出去,
        # 净空计算要用它来定「导线被看到的那一段」)
        views = []
        for fj, fr in enumerate(frames):
            lj = int(sc["mline"][fj][k])
            if lj < 0 or sc["res"][fj][k] > args.tol_px:
                continue
            l = fr["lines"][lj]
            e0, e1 = ml._line_ends(l)
            views.append({"img_name": fr["img_name"], "line_idx": lj,
                          "n_px": int(l["n_px"]),
                          "length_px": float(l["length_px"]),
                          "reproj_px": float(sc["res"][fj][k]),
                          "line_abc": [float(l["a"]), float(l["b"]), float(l["c"])],
                          # 笔画的**像素范围**(两端点):净空计算必须用它把观测段截断。
                          # 只用无限直线的话,远处样本全都投影到灭点上、垂距仍然合格,
                          # 观测段会一路延伸到 190 m 深 —— 那不是「被看到的那一段」。
                          "ends": [[float(e0[0]), float(e0[1])],
                                   [float(e1[0]), float(e1[1])]]})

        # 不确定区间(退化检测)
        lo, hi = t_uncertainty(frames, best["ai"], best["li"], best["d"], t,
                               samp_of, args.tol_px, hits, tree=tree,
                               depth_tol=args.depth_tol,
                               prune=prune_by_dir[best["dname"]], fdata=fdata)
        t_width = None if lo is None else float(hi - lo)

        wire = {
            "id": len(wires),
            "family": best["dname"],
            "p0": [float(x) for x in p0],
            "direction": [float(x) for x in d],
            "param": {"t": t, "anchor": [best["ai"], best["li"]]},
            "views": views,
            "quality": {
                "n_views": len(views),
                "median_reproj_px": float(np.median([v["reproj_px"] for v in views]))
                if views else None,
                "max_reproj_px": float(max(v["reproj_px"] for v in views))
                if views else None,
                "dir_match_px": best["ang"],
                "t_uncertainty_m": t_width,
                "degenerate": bool(t_width is not None and t_width > args.degenerate_t_width),
                "status": "ok",
            },
        }
        wires.append(wire)
        log(f"  导线 {wire['id']} [{best['dname']}] 命中 {hits} 帧 "
            f"t={t:8.3f} 残差中位 {wire['quality']['median_reproj_px']} "
            f"t不确定 {t_width}")

        # 剔掉这一根用掉的 2D 线(同一根线的不同截断也算用掉)
        for fj, fr in enumerate(frames):
            lj = int(sc["mline"][fj][k])
            if lj >= 0 and sc["res"][fj][k] <= args.tol_px:
                fr["used"][lj] = True
    return wires


def _all_anchors(frames):
    for ai, fr in enumerate(frames):
        for li in range(len(fr["lines"])):
            if fr["used"][li]:
                continue
            yield (ai, li)


def _t_grid(args):
    return np.exp(np.linspace(np.log(args.t_min), np.log(args.t_max), args.n_t))


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="电缆掩码 → 多根三维导线")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--masks", required=True)
    ap.add_argument("--json_out", default=None)
    ap.add_argument("--cache_2d", default=None)
    ap.add_argument("--frame_step", type=int, default=1)
    ap.add_argument("--max_lines_per_frame", type=int, default=14)
    ap.add_argument("--tau_px", type=float, default=4.0)
    ap.add_argument("--min_px", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ransac_iters", type=int, default=6000)
    ap.add_argument("--max_score_pts", type=int, default=6000)
    # 合并默认关掉:平行导线在远处会 10 px 内被并成一根,跨帧一致性就毁了
    ap.add_argument("--merge_angle_deg", type=float, default=0.001)
    ap.add_argument("--merge_gap_px", type=float, default=0.001)
    ap.add_argument("--subsume_ratio", type=float, default=2.0)
    # 扫描
    ap.add_argument("--tol_px", type=float, default=10.0)
    ap.add_argument("--min_hits", type=int, default=4)
    ap.add_argument("--n_samp", type=int, default=8)
    ap.add_argument("--t_min", type=float, default=0.4)
    ap.add_argument("--t_max", default="400",
                    help="t 搜索上界(m);写 'auto' 则由相机轨迹尺度自动定")
    ap.add_argument("--n_t", type=int, default=900)
    ap.add_argument("--refine_rounds", type=int, default=5)
    ap.add_argument("--refine_half", type=float, default=0.5)
    ap.add_argument("--dir_tol_px", type=float, default=20.0,
                    help="2D 线到灭点的垂距上限(px):超过就不属于该方向族")
    ap.add_argument("--degenerate_t_width", type=float, default=3.0)
    ap.add_argument("--dirs", default="",
                    help="显式方向族,如 'NS=0,1,0;EW=1,0,0'")
    ap.add_argument("--estimate_dirs", default="",
                    help="从种子方向出发估计方向,如 'NS=0,1,0';写 'auto' 则"
                         "用相机轨迹主方向等候选自动选")
    ap.add_argument("--auto_dir_count", type=int, default=1,
                    help="auto 模式下保留几个方向族(按截断和从小到大)")
    ap.add_argument("--auto_dir_span_deg", type=float, default=8.0,
                    help="auto 模式的方向搜索张角(度):种子本身可能差几度")
    ap.add_argument("--vp_tau_px", type=float, default=25.0,
                    help="估计方向时,笔画到灭点的截断距离(px)")
    ap.add_argument("--dir_span_deg", type=float, default=4.0)
    ap.add_argument("--max_wires", type=int, default=12)
    ap.add_argument("--tree_ply", default=None,
                    help="树点云(PLY/npy):给「线在树前面」提供深度标尺")
    ap.add_argument("--front_min", type=float, default=0.9,
                    help="候选线满足「在树前面」的采样比例下限")
    ap.add_argument("--depth_tol", default="0.25",
                    help="深度容差(m):线比树深出这个量就算「在树后面」;"
                         "写 'auto' 则按树点密度自动定")
    ap.add_argument("--no_prune", action="store_true",
                    help="关闭灭点剪枝(仅用于回归验证:剪枝不应改变结果)")
    args = ap.parse_args()

    t0 = time.time()
    cams = flm.load_cameras(args.cameras)
    auto_info = {}

    # ---- 树点云(先读,自动参数要用它的密度) ----------------------------
    tree_pts = None
    if args.tree_ply:
        from pointcloud_io import read_ply_points
        xyz, _c, _p = read_ply_points(args.tree_ply)
        tree_pts = np.asarray(xyz, dtype=np.float64)
        print(f"[树] {len(tree_pts)} 点 ← {args.tree_ply}")

    # ---- 自动参数:depth_tol / t_max ------------------------------------
    dt = str(args.depth_tol).strip().lower()
    if dt == "auto":
        if tree_pts is None:
            print("[自动] depth_tol=auto 需要 --tree_ply,退回默认 0.25")
            args.depth_tol = 0.25
        else:
            val, med = auto_depth_tol(tree_pts)
            args.depth_tol = val
            auto_info["depth_tol"] = {"value": val, "tree_nn_median_m": med,
                                      "rule": "max(0.10, 5×树点最近邻中位距)"}
            print(f"[自动] depth_tol = {val:.3f} m(树点最近邻中位距 {med:.4f} m)")
    else:
        args.depth_tol = float(args.depth_tol)

    tm = str(args.t_max).strip().lower()
    if tm == "auto":
        val, p99 = auto_t_max(cams)
        args.t_max = val
        auto_info["t_max"] = {"value": val, "p99_cam_radius_m": p99,
                              "rule": "max(50, 2×p99(相机到轨迹中位距离)+20)"}
        print(f"[自动] t_max = {val:.1f} m(相机到轨迹中位 p99 = {p99:.1f} m)")
    else:
        args.t_max = float(args.t_max)

    if args.cache_2d and os.path.exists(args.cache_2d):
        frames = load_cache(cams, args.cache_2d)
        print(f"[2D] 从缓存读取 {len(frames)} 帧")
    else:
        frames = build_frames(cams, args.masks, args.frame_step,
                              args.max_lines_per_frame, args.tau_px, args.min_px,
                              args.merge_angle_deg, args.merge_gap_px,
                              args.subsume_ratio, args.seed,
                              args.ransac_iters, args.max_score_pts)
        print(f"[2D] {len(frames)} 帧有效,共 {sum(len(f['lines']) for f in frames)} 条 2D 直线")
        if args.cache_2d:
            cache_frames(frames, args.cache_2d)

    samp_of = {}
    for fj, fr in enumerate(frames):
        for lj, l in enumerate(fr["lines"]):
            samp_of[(fj, lj)] = line_samples(l, args.n_samp)

    dirs = []
    if args.dirs:
        for item in args.dirs.split(";"):
            item = item.strip()
            if not item:
                continue
            if "=" in item:
                nm, vec = item.split("=", 1)
            else:
                nm, vec = "D", item
            v = np.array([float(x) for x in vec.split(",")], dtype=np.float64)
            dirs.append((nm.strip(), v / np.linalg.norm(v)))
    if args.estimate_dirs:
        if args.estimate_dirs.strip().lower() == "auto":
            # 自动方向族:候选种子 → 各自估计 → 按「截断和」择优
            span = max(args.dir_span_deg, args.auto_dir_span_deg)
            cands = []
            n_lines_total = sum(len(f["lines"]) for f in frames)
            for nm, seed in auto_dir_seeds(cams):
                r = estimate_direction(frames, seed, tau=args.vp_tau_px,
                                       span_deg=span)
                if r is None:
                    print(f"[方向] {nm} 估计失败")
                    continue
                d, nin, val = r
                cands.append({"name": nm, "seed": seed, "d": d,
                              "n_inlier": int(nin), "obj": float(val)})
                print(f"[方向·候选] {nm}: seed={np.round(seed, 4)} → "
                      f"d={np.round(d, 6)} 族内笔画 {nin}/{n_lines_total} "
                      f"截断和 {val:.0f}")
            # 截断和最小者最好(等价于「让尽量多的笔画都过同一个灭点」)
            cands.sort(key=lambda c: c["obj"])
            for c in cands[:max(1, args.auto_dir_count)]:
                dirs.append((c["name"], c["d"]))
                print(f"[方向·采用] {c['name']} (截断和 {c['obj']:.0f})")
            auto_info["dirs"] = [{"name": c["name"], "seed": c["seed"].tolist(),
                                  "d": c["d"].tolist(),
                                  "n_inlier": c["n_inlier"],
                                  "obj": c["obj"]} for c in cands]
        else:
            for item in args.estimate_dirs.split(";"):
                item = item.strip()
                if not item:
                    continue
                if "=" in item:
                    nm, vec = item.split("=", 1)
                else:
                    nm, vec = "D", item
                seed = np.array([float(x) for x in vec.split(",")],
                                dtype=np.float64)
                seed = seed / np.linalg.norm(seed)
                r = estimate_direction(frames, seed, tau=args.vp_tau_px,
                                       span_deg=args.dir_span_deg)
                if r is None:
                    print(f"[方向] {nm} 估计失败")
                    continue
                d, nin, val = r
                print(f"[方向] {nm}: seed={np.round(seed, 4)} → d={np.round(d, 6)} "
                      f"族内笔画 {nin}/{sum(len(f['lines']) for f in frames)} "
                      f"截断和 {val:.0f}")
                dirs.append((nm.strip(), d))
    if not dirs:
        dirs = [("NS", np.array([0.0, 1.0, 0.0])),
                ("EW", np.array([1.0, 0.0, 0.0]))]

    tree = None
    if tree_pts is not None:
        tree = TreeDepth(tree_pts, frames, samp_of)
        tree.set_cams(frames)
        print(f"[树] {len(tree_pts)} 点 → 深度标尺就绪")

    print(f"[扫] 锚点 {sum(len(f['lines']) for f in frames)} 个,方向族 {len(dirs)}")
    fdata = build_fdata(frames, samp_of, tree)
    wires = solve(frames, dirs, samp_of, args, tree=tree, fdata=fdata)

    warnings = []
    for w in wires:
        if w["quality"]["degenerate"]:
            warnings.append(
                f"导线 {w['id']} [{w['family']}] 解退化:t 不确定区间 "
                f"{w['quality']['t_uncertainty_m']:.2f} m —— "
                f"该方向与相机运动方向近乎平行,视差太弱,位置不可信")

    print(f"[Done] {len(wires)} 根导线,用时 {time.time() - t0:.1f}s")
    for w in wires:
        q = w["quality"]
        print(f"  {w['id']:>2} [{w['family']}] 视角 {q['n_views']:>2} "
              f"残差中位 {q['median_reproj_px']} 最大 {q['max_reproj_px']} "
              f"p0=({w['p0'][0]:.2f},{w['p0'][1]:.2f},{w['p0'][2]:.2f})"
              + ("  ** 退化 **" if q["degenerate"] else ""))

    if args.json_out:
        payload = {
            "meta": {
                "unit": "meter", "frame": "ENU",
                "cameras": args.cameras, "masks": args.masks,
                "n_frames_used": len(frames),
                "n_2d_lines": int(sum(len(f["lines"]) for f in frames)),
                "n_wires": len(wires),
                "method": "1dof-anchor-scan",
                "params": vars(args),
                "auto_params": auto_info,
                "runtime_s": round(time.time() - t0, 2),
            },
            "wires": wires,
            "warnings": warnings,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=1)
        print(f"[Done] → {args.json_out}")


if __name__ == "__main__":
    main()
