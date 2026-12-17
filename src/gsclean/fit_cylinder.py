"""整体圆柱/锥台联合拟合(第二阶段):轴线位置 + 轴线方向 + 底部半径 + 半径沿高度的变化率。

为什么要做
----------
第一阶段(分层中位中心)给的是「每层截面的**近似**中心」—— 只看到杆身一侧表面时,
中位中心落在可见弧的弦中点上,系统性地偏离真实圆柱轴心。

第二阶段不再逐层估圆心,而是把整根杆塔当成一个近似圆柱/锥台,**整体联合求解**:

    杆塔中心轴线的位置
    杆塔中心轴线的方向
    杆塔底部半径 r0
    杆塔半径沿高度的变化率 k

对三维杆身表面点 Pi,最小化「它到轴线的径向距离 ρ」与「该高度处估计半径」之间的误差:

    ρi = ‖(Pi − c) − ((Pi − c)·d)d‖
    R(t) = r0 + k·t,   ti = (Pi − c)·d
    残差 = ρi − R(ti)

ρ 上用 Huber 损失(少数错点不会把结果拽跑)。优势是一层只有少量可见点时,
也能靠其他高度的点共同约束轴线,不需要每一层都拟合出完整圆形截面。

参数化(6 个自由参数)
--------------------
    d(α,β) = normalize(d0 + α·e1 + β·e2)    e1,e2 = cross_section_basis(d0),固定标架
    w      = a·e1 + b·e2                     轴心在截面平面内的偏移
    锚点 q = 点集质心(**固定**)
    ti     = (Pi − q − w)·d
    ρi     = ‖(Pi − q − w) − ti·d‖

锚点固定在质心上是为了消掉规范退化 (c, r0, k) → (c + λd, r0 − kλ, k):
沿轴平移轴线 + 相应改 r0,残差完全不变。那个方向不在上面的参数化里,所以自由度是对的。

先验
----
残差向量里额外追加「先验残差」:
    半径先验 (r0 − r_pr) / σ_r
    轴心先验 [a / σ_a, b / σ_a]

**实测提醒(data/test2 的 VGGT 杆塔,见 README 的 Pipeline 5):**
无先验时中心与半径是强耦合的:把半径钉在 ±10% 重拟合,轴心跟着挪 1.07% 的半径
(即半径每变 1%,轴心就跟着变 1.07%);自由档的轴心偏移可达 39% 半径,轴线摆 1.84°。
半径先验能**收紧这种纠缠**(偏移从 39% 半径降到 28%)但**钉不住中心**(轴线仍摆 0.93°);
真正钉住中心的是轴先验(偏移降到 0.0000006,摆动 0.59°)。所以本模块默认上报
「半径先验档」,同时**额外跑一档完全自由的拟合**只用来做耦合诊断 ——
让使用者知道这个半径/轴心到底可不可信。

耦合强度用**剖面法**测(radius_center_sensitivity):比的是世界系的向量差,
和截面基底、轴向符号都无关。不要用协方差里的「中心↔半径相关系数」——
那个数在 d → −d 时基底会翻掉一根轴,同一个拟合能从 +0.62 变成 −0.15,没有意义。
"""
from __future__ import annotations

import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from fit_line import angle_between, cross_section_basis  # noqa: E402


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------
def load_cameras_json(path):
    """读 cameras.json,兼容 list 和 {id: cam} 两种形态。

    行为和 clean_points.load_cameras(clean_points.py:70)一致。
    """
    with open(path, "r") as f:
        cams = json.load(f)
    if isinstance(cams, dict):
        cams = [cams[k] for k in sorted(cams, key=lambda x: int(x))]
    return cams


def radial_to_axis(pts, ax_p0, ax_d):
    """点到轴线的径向距离 ρ 和沿轴坐标 t。

    ρ = ‖(P − c) − ((P − c)·d)d‖,t = (P − c)·d。返回 (rho[N], t[N])。
    """
    pts = np.asarray(pts, dtype=np.float64)
    d = np.asarray(ax_d, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    rel = pts - np.asarray(ax_p0, dtype=np.float64)
    t = rel @ d
    rho = np.linalg.norm(rel - np.outer(t, d), axis=1)
    return rho, t


def pca_cross_section_radius(pts, axis):
    """点集在垂直于 axis 的平面上的「整体截面半径」(RMS 半径)。

    把 axis 方向的分量投影掉,剩下两个正交方向的标准差 σ1、σ2,
    半径 = hypot(σ1, σ2) —— 对均匀圆环恰好等于真实半径。
    (和 fit_line.tls_line_spread 的口径一致)
    """
    pts = np.asarray(pts, dtype=np.float64)
    d = np.asarray(axis, dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    e1, e2 = cross_section_basis(d)
    rel = pts - pts.mean(axis=0)
    perp = rel - np.outer(rel @ d, d)
    u = perp @ e1
    v = perp @ e2
    n = max(len(perp), 1)
    su = float(np.sqrt(float((u * u).sum()) / n))
    sv = float(np.sqrt(float((v * v).sum()) / n))
    return float(np.hypot(su, sv))


def layer_measured_radii(main_pts, slice_origin, slice_axis, layers):
    """每层的实测半径:该层点到该层中位中心(截面平面内)的径向距离中位。

    返回 (各层半径列表, 中位数)。空层直接跳过 —— **不能返回 nan**:
    实测原型就是被一个 nan 半径坑到初值越界直接报错。
    """
    main_pts = np.asarray(main_pts, dtype=np.float64)
    origin = np.asarray(slice_origin, dtype=np.float64)
    axis = np.asarray(slice_axis, dtype=np.float64)
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    e1, e2 = cross_section_basis(axis)
    s = (main_pts - origin) @ axis
    out = []
    for L in (layers or []):
        if not L.get("used"):
            continue
        c = L.get("center")
        tmin = L.get("t_min")
        tmax = L.get("t_max")
        if c is None or tmin is None or tmax is None:
            continue
        m = (s >= float(tmin) - 1e-12) & (s <= float(tmax) + 1e-12)
        P = main_pts[m]
        if len(P) == 0:
            continue
        rel = P - np.asarray(c, dtype=np.float64)
        uv = np.column_stack([rel @ e1, rel @ e2])
        r = float(np.median(np.linalg.norm(uv, axis=1)))
        if np.isfinite(r) and r > 0:
            out.append(r)
    med = float(np.median(out)) if out else None
    return out, med


# ---------------------------------------------------------------------------
# 联合拟合
# ---------------------------------------------------------------------------
def joint_cylinder_fit(
    pts,
    ax_p0,
    ax_d,
    r_prior=None,
    r_prior_sigma=None,
    axis_prior_sigma=None,
    loss="huber",
    f_scale_frac=0.3,
    init_r=None,
):
    """整体圆柱/锥台联合拟合。

    参数:
        pts              表面点 (N,3)
        ax_p0, ax_d      初值轴线(阶段一轴线);只用来定标架和方向,位置会被重新解
        r_prior          半径先验值(底半径);None = 不加半径先验
        r_prior_sigma    半径先验标准差(绝对值);None 或 <=0 = 不加
        axis_prior_sigma 轴心先验标准差(绝对值);None 或 <=0 = 不加
        loss             "huber" | "soft_l1" | "linear"
        f_scale_frac     f_scale = 该系数 × r0 初值
        init_r           半径初值;None = 用点集的 PCA 截面半径

    返回 dict(失败时 ok=False + reason)。
    """
    from scipy.optimize import least_squares

    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 6:
        return {"ok": False, "reason": f"点数太少({n}),拟合不了圆柱"}

    d0 = np.asarray(ax_d, dtype=np.float64)
    d0 = d0 / max(float(np.linalg.norm(d0)), 1e-12)
    e1, e2 = cross_section_basis(d0)
    q = pts.mean(axis=0)  # 锚点:固定在质心,消掉规范退化

    r_init = float(init_r) if init_r is not None and np.isfinite(init_r) and init_r > 0 else None
    if r_init is None:
        r_init = pca_cross_section_radius(pts, d0)
    if not np.isfinite(r_init) or r_init <= 0:
        return {"ok": False, "reason": "估不出初始半径"}

    use_r_prior = (
        r_prior is not None and np.isfinite(r_prior)
        and r_prior_sigma is not None and np.isfinite(r_prior_sigma) and r_prior_sigma > 0
    )
    use_a_prior = (
        axis_prior_sigma is not None and np.isfinite(axis_prior_sigma) and axis_prior_sigma > 0
    )

    def unpack(p):
        al, be, a, b, r0, k = p
        d = d0 + al * e1 + be * e2
        nd = float(np.linalg.norm(d))
        d = d / (nd if nd > 1e-12 else 1.0)
        return d, a, b, r0, k

    def residuals(p):
        d, a, b, r0, k = unpack(p)
        w = a * e1 + b * e2
        rel = pts - q - w
        t = rel @ d
        rho = np.linalg.norm(rel - np.outer(t, d), axis=1)
        out = rho - (r0 + k * t)
        extra = []
        if use_r_prior:
            extra.append((r0 - float(r_prior)) / float(r_prior_sigma))
        if use_a_prior:
            extra.append(a / float(axis_prior_sigma))
            extra.append(b / float(axis_prior_sigma))
        if extra:
            out = np.concatenate([out, np.asarray(extra, dtype=np.float64)])
        return out

    r0_init = float(r_prior) if use_r_prior else r_init
    p0 = np.array([0.0, 0.0, 0.0, 0.0, r0_init, 0.0])
    lo = np.array([-0.5, -0.5, -5.0 * r_init, -5.0 * r_init, 1e-6, -1.0])
    hi = np.array([0.5, 0.5, 5.0 * r_init, 5.0 * r_init, 5.0 * r_init, 1.0])
    p0 = np.clip(p0, lo, hi)

    f_scale = max(float(f_scale_frac) * r_init, 1e-12)
    try:
        fit = least_squares(
            residuals, p0, method="trf", loss=loss,
            f_scale=f_scale, bounds=(lo, hi), x_scale="jac",
        )
    except Exception as exc:  # 初值越界 / 数值发散 —— 报告,不往上抛
        return {"ok": False, "reason": f"联合拟合失败:{exc}"}

    d, a, b, r0, k = unpack(fit.x)
    w = a * e1 + b * e2

    # 原始残差(least_squares 在鲁棒损失下返回的是被改写过的残差,这里自己重算)
    rel = pts - q - w
    t = rel @ d
    rho = np.linalg.norm(rel - np.outer(t, d), axis=1)
    raw = rho - (r0 + k * t)

    # 协方差:和 fit_line.fit_circle_2d 同一套配方 pinv(JᵀJ)·(SSE/dof)
    J = fit.jac
    dof = max(1, J.shape[0] - J.shape[1])
    try:
        cov = np.linalg.pinv(J.T @ J) * (2.0 * float(fit.cost) / dof)
        se = np.sqrt(np.maximum(np.diag(cov), 0.0))
    except Exception:
        cov = None
        se = np.full(6, np.nan)

    if cov is not None:
        off_var = float(cov[2, 2] + cov[3, 3])
        offset_se = float(math.sqrt(max(off_var, 0.0)))
    else:
        offset_se = None

    qw = q + w
    ax_p0_new = qw - float(qw @ d) * d
    offset = float(math.hypot(a, b))
    k_se = float(se[5]) if np.isfinite(se[5]) else None
    if k_se and k_se > 0:
        sig = abs(float(k)) / k_se
    else:
        sig = None

    return {
        "ok": True,
        "reason": "",
        "axis_p0": [float(x) for x in ax_p0_new],
        "direction": [float(x) for x in d],
        "r0": float(r0),
        "k": float(k),
        "r0_se": float(se[4]) if np.isfinite(se[4]) else None,
        "k_se": k_se,
        "offset": offset,
        "offset_se": offset_se,
        "offset_ratio": float(offset / r0) if r0 > 0 else None,
        # 轴心相对锚点的世界系偏移向量(和基底无关,换基底/翻转轴向都不变)
        "offset_vec": [float(x) for x in w],
        # 锚点(数据质心)—— 和 offset_vec 一起可以把轴心位置放到世界系里比较
        "anchor": [float(x) for x in q],
        "taper_significance": sig,
        "angle_to_stage1_deg": float(angle_between(d, d0)),
        "rms": float(np.sqrt(np.mean(raw ** 2))),
        "rms_p95": float(np.percentile(np.abs(raw), 95)),
        "rms_max": float(np.abs(raw).max()),
        "n_points": int(n),
        "f_scale": float(f_scale),
        "loss": loss,
        "used_r_prior": bool(use_r_prior),
        "used_axis_prior": bool(use_a_prior),
        "residuals": raw,
    }


def radius_center_sensitivity(
    pts, ax_p0, ax_d, r0_hat, delta_rel=0.10, loss="huber", f_scale_frac=0.3,
    init_r=None,
):
    """半径↔轴心的耦合强度(剖面法,与轴向符号、与截面基底都无关)。

    做法:把底半径分别钉在 r0_hat·(1−δ) 和 r0_hat·(1+δ) 上各重拟合一次
    (其余参数全自由),比较两次拟合出来的**轴心位置**(世界系向量 w)。
    半径变了 Δr0,轴心跟着挪了 Δc → 耦合比 = Δc / Δr0。

    为什么不用协方差里的相关系数:
      corr(中心, 半径) 是在局部截面基底 (e1,e2) 上算的,而 cross_section_basis
      在 d → −d 时给出 e1 → −e1、e2 → +e2,所以同一个拟合,只因为轴向的符号
      约定不同,相关系数就能从 +0.62 变成 −0.15(实测)。这个数没有意义。
      剖面法只用世界系的向量差,与基底和符号都无关。

    返回 dict:
        ok, reason
        delta_r0_rel   半径的相对扰动 δ
        center_shift   两次拟合的轴心位移(世界系长度)
        shift_ratio    center_shift / (2δ·r0)  —— 半径每变 1%,轴心挪百分之几
        verdict        耦合强弱的判定
    """
    pts = np.asarray(pts, dtype=np.float64)
    r0_hat = float(r0_hat)
    if not np.isfinite(r0_hat) or r0_hat <= 0:
        return {"ok": False, "reason": "半径初值不合法"}
    if len(pts) < 6:
        return {"ok": False, "reason": "点数太少"}

    delta_rel = float(delta_rel)
    if not (0.0 < delta_rel < 0.9):
        return {"ok": False, "reason": f"相对扰动 δ={delta_rel} 不合理"}

    # 把半径钉死:先验 σ 取 δ 区间的 1%,等价于硬约束
    pin_sig = max(r0_hat * delta_rel * 0.01, 1e-12)
    outs = []
    for sign in (+1.0, -1.0):
        r_pin = r0_hat * (1.0 + sign * delta_rel)
        fit = joint_cylinder_fit(
            pts, ax_p0, ax_d, r_prior=r_pin, r_prior_sigma=pin_sig,
            loss=loss, f_scale_frac=f_scale_frac, init_r=init_r,
        )
        if not fit.get("ok"):
            return {"ok": False, "reason": f"剖面拟合失败:{fit.get('reason', '')}"}
        outs.append(fit)

    wp = np.asarray(outs[0]["offset_vec"], dtype=np.float64)
    wm = np.asarray(outs[1]["offset_vec"], dtype=np.float64)
    shift = float(np.linalg.norm(wp - wm))
    dr = 2.0 * delta_rel * r0_hat
    ratio = float(shift / dr) if dr > 0 else None

    if ratio is None:
        verdict = "未知"
    elif ratio >= 0.5:
        verdict = "强耦合"
    elif ratio >= 0.15:
        verdict = "有一定耦合"
    else:
        verdict = "耦合弱"

    return {
        "ok": True,
        "reason": "",
        "delta_r0_rel": delta_rel,
        "center_shift": shift,
        "shift_ratio": ratio,
        "verdict": verdict,
        "r0_low": float(outs[1]["r0"]),
        "r0_high": float(outs[0]["r0"]),
        "offset_low": float(outs[1]["offset"]),
        "offset_high": float(outs[0]["offset"]),
    }


# ---------------------------------------------------------------------------
# 截面形状诊断(圆 vs 椭圆)
# ---------------------------------------------------------------------------
def fit_cross_section_circle(uv, f_scale_frac=0.3):
    """截面圆拟合(诊断用)。返回 dict: center(2,), radius, rms, ok。"""
    from scipy.optimize import least_squares

    uv = np.asarray(uv, dtype=np.float64)
    if len(uv) < 3:
        return {"ok": False, "reason": "点太少"}
    c0 = np.median(uv, axis=0)
    r0 = float(np.median(np.linalg.norm(uv - c0, axis=1)))
    if not np.isfinite(r0) or r0 <= 0:
        return {"ok": False, "reason": "半径估不出来"}

    def res(p):
        return np.hypot(uv[:, 0] - p[0], uv[:, 1] - p[1]) - p[2]

    try:
        fit = least_squares(
            res, np.array([c0[0], c0[1], r0]), method="trf", loss="soft_l1",
            f_scale=max(f_scale_frac * r0, 1e-12), x_scale="jac",
        )
    except Exception as exc:
        return {"ok": False, "reason": f"圆拟合失败:{exc}"}
    rr = res(fit.x)
    return {
        "ok": True,
        "center": [float(fit.x[0]), float(fit.x[1])],
        "radius": float(fit.x[2]),
        "rms": float(np.sqrt(np.mean(rr ** 2))),
    }


def fit_cross_section_ellipse(uv, f_scale_frac=0.3, min_b=None):
    """截面椭圆拟合(诊断用):参数化 (cx, cy, a, b, θ)。

    残差 = (‖(X/a, Y/b)‖ − 1)·(a+b)/2,X/Y 是旋转到椭圆主轴后的坐标。

    min_b: 短半轴的下界。**必须给**,否则椭圆会塌缩成一条线(b→0)去拟合共线的点,
    报出荒唐的长短轴比(实测踩过:1.9e27)。给了下界还塌就说「截面不是闭合形状」。

    返回 dict: center(2,), a, b, axis_ratio, rotation_deg, rms, ok。
    """
    from scipy.optimize import least_squares

    uv = np.asarray(uv, dtype=np.float64)
    if len(uv) < 5:
        return {"ok": False, "reason": "点太少"}
    mu = uv.mean(axis=0)
    cov = np.cov((uv - mu).T)
    ev, evec = np.linalg.eigh(cov)
    order = np.argsort(ev)[::-1]
    ev = ev[order]
    evec = evec[:, order]
    th0 = float(np.arctan2(evec[1, 0], evec[0, 0]))
    a0 = float(2.0 * math.sqrt(max(float(ev[0]), 1e-30)))
    b0 = float(2.0 * math.sqrt(max(float(ev[1]), 1e-30)))
    if min_b is None or not np.isfinite(min_b) or min_b <= 0:
        min_b = 0.2 * max(a0, b0)

    def res(p):
        cx, cy, a, b, th = p
        ct, st = math.cos(th), math.sin(th)
        X = (uv[:, 0] - cx) * ct + (uv[:, 1] - cy) * st
        Y = -(uv[:, 0] - cx) * st + (uv[:, 1] - cy) * ct
        return (np.hypot(X / a, Y / b) - 1.0) * 0.5 * (a + b)

    p0 = np.array([mu[0], mu[1], max(a0, 1e-9), max(b0, min_b), th0])
    span = max(a0, b0, min_b) * 10.0
    try:
        fit = least_squares(
            res, p0, method="trf", loss="soft_l1",
            f_scale=max(f_scale_frac * 0.5 * (a0 + b0), 1e-12), x_scale="jac",
            bounds=(
                [mu[0] - span, mu[1] - span, 1e-9, min_b, -math.pi],
                [mu[0] + span, mu[1] + span, span, span, math.pi],
            ),
        )
    except Exception as exc:
        return {"ok": False, "reason": f"椭圆拟合失败:{exc}"}
    cx, cy, a, b, th = fit.x
    if b < 0.3 * a:
        # 短半轴还是塌了 → 截面根本不是闭合形状(多半是共线的点)
        return {
            "ok": False,
            "reason": f"椭圆拟合退化(短半轴 {b:.2e}),截面不是闭合形状",
            "a": float(a), "b": float(b),
        }
    rr = res(fit.x)
    return {
        "ok": True,
        "center": [float(cx), float(cy)],
        "a": float(a),
        "b": float(b),
        "axis_ratio": float(max(a, b) / max(min(a, b), 1e-30)),
        "rotation_deg": float(math.degrees(th)),
        "rms": float(np.sqrt(np.mean(rr ** 2))),
    }


# ---------------------------------------------------------------------------
# 多视角校验
# ---------------------------------------------------------------------------
def multiview_check(cameras, pts, ax_p0, ax_d, radius=None, z_near=0.1):
    """多视角校验。

    ① 相机方位角:把 (C − 轴上一点) 投到截面平面,算方位角 → 覆盖跨度 + 最大间隙(盲区)。
       这是「不同方位的观测够不够」的直接度量 —— 用户警告的「只看到一侧的窄弧」
       在这里就体现为方位角跨度小、盲区大。
    ② 视距/半径比:每个相机到轴线的垂距 ÷ 拟合半径。视距远 → 视差弱 → 中心定不死。
    ③ 可见视角数:每个点被几个相机看到(纯视锥判定,照 clean_points 的 in_view:
       z > z_near 且 0 ≤ u < w 且 0 ≤ v < h;不做遮挡判定)。

    返回 dict(带 identifiable 判定),cameras 为空时返回 None。
    """
    if not cameras:
        return None
    ax_p0 = np.asarray(ax_p0, dtype=np.float64)
    ax_d = np.asarray(ax_d, dtype=np.float64)
    ax_d = ax_d / max(float(np.linalg.norm(ax_d)), 1e-12)
    e1, e2 = cross_section_basis(ax_d)
    pts = np.asarray(pts, dtype=np.float64)

    # --- ① 方位角 + ② 视距 ---
    az = []
    dist = []
    usable = []
    skipped = 0
    for c in cameras:
        pos = c.get("position")
        if pos is None:
            skipped += 1
            continue
        v = np.asarray(pos, dtype=np.float64) - ax_p0
        az.append(float(math.degrees(math.atan2(float(v @ e2), float(v @ e1)))))
        dist.append(float(np.linalg.norm(v - float(v @ ax_d) * ax_d)))
        usable.append(c)

    span = None
    max_gap = None
    blind = None
    if az:
        a = np.sort(np.asarray(az, dtype=np.float64))
        gaps = np.diff(np.concatenate([a, [a[0] + 360.0]]))
        gi = int(np.argmax(gaps))
        max_gap = float(gaps[gi])
        span = 360.0 - max_gap
        blind = (float(a[gi]) + max_gap / 2.0) % 360.0
        if blind > 180.0:
            blind -= 360.0

    dor = None
    dor_med = None
    if radius and radius > 0 and dist:
        dor = [x / float(radius) for x in dist]
        dor_med = float(np.median(dor))

    # --- ③ 可见视角数 ---
    counts = np.zeros(len(pts), dtype=int)
    n_cam_used = 0
    for c in usable:
        try:
            R = np.asarray(c["rotation"], dtype=np.float64)
            C = np.asarray(c["position"], dtype=np.float64)
            fx = float(c["fx"])
            fy = float(c["fy"])
            w = int(c["width"])
            h = int(c["height"])
            cx = float(c.get("cx", w / 2.0))
            cy = float(c.get("cy", h / 2.0))
        except (KeyError, TypeError, ValueError):
            skipped += 1
            continue
        n_cam_used += 1
        p_c = (pts - C) @ R          # c2w 约定,和 clean_points._NumpyBackend.project 一致
        z = p_c[:, 2]
        z_safe = np.where(np.abs(z) < 1e-8, 1e-8, z)
        u = fx * p_c[:, 0] / z_safe + cx
        v = fy * p_c[:, 1] / z_safe + cy
        in_view = (z > z_near) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        counts += in_view.astype(int)

    hist = {
        "0": int((counts == 0).sum()),
        "1": int((counts == 1).sum()),
        "2": int((counts == 2).sum()),
        "3+": int((counts >= 3).sum()),
    }
    median_views = float(np.median(counts)) if len(counts) else 0.0

    # --- 判定 ---
    # 判「轴心能不能被数据定死」,主要看两件事:
    #   ① 相机方位覆盖够不够(有没有大片盲区)
    #   ② 视差够不够强(视距/半径比)
    # 视差弱的话,方位覆盖再好也定不住中心 —— 所以视差是**封顶**条件。
    reasons = []
    if span is None:
        grade = "未知"
        reasons.append("没有可用的相机")
    elif span < 150.0 or (max_gap is not None and max_gap > 150.0):
        grade = "差"
        reasons.append(f"相机方位角只覆盖 {span:.1f}°")
    elif span < 250.0 or (max_gap is not None and max_gap > 120.0):
        grade = "一般"
        reasons.append(f"相机方位角只覆盖 {span:.1f}°")
    else:
        grade = "良"
    if max_gap is not None and max_gap > 120.0:
        reasons.append(f"存在 {max_gap:.1f}° 的观测盲区")
    if dor_med is not None and dor_med > 30.0:
        reasons.append(f"视距/半径比中位 {dor_med:.0f},视差约束弱")
        if grade == "良":
            grade = "一般"
        if dor_med > 100.0 and grade == "一般":
            grade = "差"

    return {
        "n_cameras": int(len(cameras)),
        "n_cameras_used": int(n_cam_used),
        "n_cameras_skipped": int(skipped),
        "azimuth_span_deg": span,
        "max_gap_deg": max_gap,
        "blind_sector_center_deg": blind,
        "dist_over_radius": dor,
        "dist_over_radius_median": dor_med,
        "view_count_hist": hist,
        "view_count_median": median_views,
        "identifiable": grade,
        "reason": ";".join(reasons) if reasons else "相机方位覆盖充分",
    }


# ---------------------------------------------------------------------------
# 编排
# ---------------------------------------------------------------------------
def run_cylinder_stage(
    xyz,
    main_idx,
    ax_p0,
    ax_d,
    slice_origin=None,
    slice_axis=None,
    layers=None,
    cameras=None,
    radius_prior_mode="auto",
    radius_prior_sigma=0.5,
    axis_prior_sigma=0.0,
    loss="huber",
    f_scale_frac=0.3,
    mv_check=True,
):
    """第二阶段整体拟合的完整流程。

    流程:测各层实测半径 → 跑「上报档」和「诊断档(自由)」两档联合拟合
        → 截面形状诊断(圆 vs 椭圆)→ 多视角校验 → 汇总。

    参数:
        xyz                全部点 (N,3)
        main_idx           参与拟合的点(主体段)在 xyz 里的下标
        ax_p0, ax_d        阶段一轴线(初值 + 对照基准)
        slice_origin/axis  分层时用的切片坐标系(算各层实测半径要用)
        layers             分层明细(每层有 center / t_min / t_max / used)
        cameras            cameras.json 的内容(list);None = 不做多视角校验
        radius_prior_mode  "auto"(用各层实测半径的中位) | "none"(不加先验)
        radius_prior_sigma 半径先验标准差,单位是「半径的倍数」
        axis_prior_sigma   轴心先验标准差,单位是「半径的倍数」;0 = 不加
        loss               鲁棒损失
        f_scale_frac       f_scale = 该系数 × r0 初值
        mv_check           是否做多视角校验

    返回 dict(ok=False + reason 表示这一档没跑成)。
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    main_idx = np.asarray(main_idx, dtype=int)
    main_pts = xyz[main_idx]
    if len(main_pts) < 6:
        return {"ok": False, "reason": f"主体段点数太少({len(main_pts)}),拟合不了圆柱"}

    ax_d = np.asarray(ax_d, dtype=np.float64)
    ax_d = ax_d / max(float(np.linalg.norm(ax_d)), 1e-12)
    ax_p0 = np.asarray(ax_p0, dtype=np.float64)

    # --- 半径先验:各层实测半径的中位 ---
    per_layer = []
    med = None
    if layers and slice_origin is not None and slice_axis is not None:
        per_layer, med = layer_measured_radii(main_pts, slice_origin, slice_axis, layers)
    pca_r = pca_cross_section_radius(main_pts, ax_d)
    if radius_prior_mode == "auto":
        if med is not None and np.isfinite(med):
            r_pr = med
            prior_mode = "auto"
        else:
            r_pr = pca_r
            prior_mode = "pca"      # 各层都空 → 退回整体 PCA 截面半径
    else:
        r_pr = None
        prior_mode = "none"

    init_r = med if (med is not None and np.isfinite(med)) else pca_r

    # --- 两档联合拟合 ---
    reported = joint_cylinder_fit(
        main_pts, ax_p0, ax_d,
        r_prior=r_pr,
        r_prior_sigma=(float(radius_prior_sigma) * r_pr) if r_pr else None,
        axis_prior_sigma=(float(axis_prior_sigma) * r_pr) if (r_pr and axis_prior_sigma) else None,
        loss=loss, f_scale_frac=f_scale_frac, init_r=init_r,
    )
    free = joint_cylinder_fit(
        main_pts, ax_p0, ax_d,
        loss=loss, f_scale_frac=f_scale_frac, init_r=init_r,
    )
    # 不加半径先验时,上报档就是自由档
    if radius_prior_mode == "none":
        reported = free

    # --- 轴先验档(可选):展示「钉住中心」的效果 ---
    axis_fit = None
    if axis_prior_sigma and r_pr:
        axis_fit = joint_cylinder_fit(
            main_pts, ax_p0, ax_d,
            r_prior=r_pr, r_prior_sigma=float(radius_prior_sigma) * r_pr,
            axis_prior_sigma=float(axis_prior_sigma) * r_pr,
            loss=loss, f_scale_frac=f_scale_frac, init_r=init_r,
        )

    if not reported.get("ok"):
        return {"ok": False, "reason": reported.get("reason", "联合拟合失败")}

    r0 = float(reported["r0"])
    k = float(reported["k"])
    sig = reported.get("taper_significance")

    # --- 截面形状诊断(圆 vs 椭圆) ---
    e1, e2 = cross_section_basis(ax_d)
    org = main_pts.mean(axis=0)
    rel = main_pts - org
    uv = np.column_stack([rel @ e1, rel @ e2])
    circ = fit_cross_section_circle(uv)
    ell = fit_cross_section_ellipse(
        uv, min_b=(0.2 * circ["radius"] if circ.get("ok") else None)
    )
    cross = None
    if circ.get("ok"):
        # 截面点是不是共线:均匀圆环的 σ2/σ1 ≈ 1,共线时 ≈ 0
        # (比 0 说明根本不是杆的表面截面,是面/线)
        c_uv = np.cov(uv.T)
        ev_uv = np.linalg.eigvalsh(c_uv)[::-1]
        lineness = float(ev_uv[1] / ev_uv[0]) if ev_uv[0] > 0 else 0.0
        cross = {
            "circle_rms": circ["rms"],
            "circle_radius": circ["radius"],
            "circle_offset": float(np.hypot(circ["center"][0], circ["center"][1])),
            "section_likeness": lineness,
            "ellipse_rms": ell.get("rms") if ell.get("ok") else None,
            "axis_ratio": ell.get("axis_ratio") if ell.get("ok") else None,
            "ellipse_rotation_deg": ell.get("rotation_deg") if ell.get("ok") else None,
            "ellipse_note": None if ell.get("ok") else ell.get("reason"),
        }
        if ell.get("ok") and ell["rms"] > 0:
            cross["model_error_pct"] = float(
                abs(circ["rms"] - ell["rms"]) / circ["rms"] * 100.0
            )
        else:
            cross["model_error_pct"] = None
        # 各向异性:长短轴比偏离 1 的幅度(半轴相对圆的偏差 %)
        if ell.get("ok") and ell["axis_ratio"] > 0:
            cross["anisotropy_pct"] = float((ell["axis_ratio"] - 1.0) / 2.0 * 100.0)
        else:
            cross["anisotropy_pct"] = None

    # --- 多视角校验 ---
    mv = None
    if mv_check and cameras:
        mv = multiview_check(cameras, main_pts, reported["axis_p0"],
                             reported["direction"], radius=r0)

    # --- 汇总 ---
    # 耦合强度用**剖面法**测(半径钉在 ±10% 各拟一次,看轴心挪多远)。
    # 这里报的是**自由拟合(无先验)**那一档的量 —— 那才是「中心到底能不能被数据
    # 定死」的诊断量。上报档(带半径先验)的另存一个键。
    sens = None
    if free.get("ok"):
        sens = radius_center_sensitivity(
            main_pts, ax_p0, ax_d, float(free["r0"]),
            loss=loss, f_scale_frac=f_scale_frac, init_r=init_r,
        )
    coupling = {
        "center_shift_vs_radius": (
            {k: v for k, v in sens.items() if k != "residuals"} if sens else None
        ),
        "free_axis_swing_deg": free.get("angle_to_stage1_deg") if free.get("ok") else None,
        "free_offset": free.get("offset") if free.get("ok") else None,
        "free_offset_ratio": free.get("offset_ratio") if free.get("ok") else None,
        "free_r0": free.get("r0") if free.get("ok") else None,
        "free_r0_se": free.get("r0_se") if free.get("ok") else None,
        "free_k": free.get("k") if free.get("ok") else None,
        "free_k_se": free.get("k_se") if free.get("ok") else None,
        "free_rms": free.get("rms") if free.get("ok") else None,
        "prior_mode": prior_mode,
    }
    if axis_fit and axis_fit.get("ok"):
        coupling["axis_prior_offset"] = axis_fit.get("offset")
        coupling["axis_prior_axis_swing_deg"] = axis_fit.get("angle_to_stage1_deg")

    # --- 警告:点集不像一根均匀的杆时要明说,别让人把半径当真值 ---
    warnings = []
    rms = reported.get("rms")
    if rms is not None and r0 > 0 and rms > 0.3 * r0:
        warnings.append(
            f"径向残差 RMS 是半径的 {rms / r0 * 100:.0f}%,"
            "这个点集不像一根均匀的杆(多半混进了环境点),半径不可当真值"
        )
    if cross and cross.get("anisotropy_pct") is not None and cross["anisotropy_pct"] > 10.0:
        warnings.append(
            f"截面长短轴差 ~{cross['anisotropy_pct']:.0f}%,"
            "「圆柱」这个形状假设本身就不成立"
        )
    if cross and cross.get("section_likeness") is not None and cross["section_likeness"] < 0.1:
        warnings.append(
            "截面上的点几乎是共线的(σ2/σ1 = "
            f"{cross['section_likeness']:.3f}),这根本不是一根杆的表面截面"
            "(多半是面片或线状结构),半径和轴心都没有意义"
        )
    if mv and mv.get("identifiable") == "差":
        warnings.append("轴心可辨识性差(方位覆盖/视差不足),轴心位置只能当参考")
    if sens and sens.get("ok") and sens.get("verdict") == "强耦合":
        warnings.append(
            "半径↔轴心强耦合(半径每变 1%,轴心跟着挪 "
            f"{sens['shift_ratio']:.2f}% 半径):轴心位置基本由半径假设决定,"
            "不给半径先验就定不下来"
        )

    out = {
        "ok": True,
        "reason": "",
        "model": "frustum" if (sig is not None and sig >= 2.0) else "cylinder",
        "loss": loss,
        "f_scale": reported.get("f_scale"),
        "n_points": int(len(main_pts)),
        "warnings": warnings,
        "axis": {
            "p0": reported["axis_p0"],
            "direction": reported["direction"],
            "angle_to_stage1_deg": reported.get("angle_to_stage1_deg"),
            "offset": reported.get("offset"),
            "offset_ratio": reported.get("offset_ratio"),
            "offset_se": reported.get("offset_se"),
        },
        "radius": {
            "r0": r0,
            "r0_se": reported.get("r0_se"),
            "prior": {
                "mode": prior_mode,
                "value": r_pr,
                "sigma": (float(radius_prior_sigma) * r_pr) if r_pr else None,
            },
            "per_layer_measured": [float(x) for x in per_layer],
            "pca_cross_section_radius": float(pca_r),
        },
        "taper": {
            "k": k,
            "k_se": reported.get("k_se"),
            "significance": sig,
            "verdict": "frustum" if (sig is not None and sig >= 2.0) else "cylinder",
        },
        "residual": {
            "rms": reported.get("rms"),
            "p95": reported.get("rms_p95"),
            "max": reported.get("rms_max"),
            "n": int(len(main_pts)),
        },
        "coupling": coupling,
        "cross_section": cross,
        "multiview": mv,
    }
    return out
