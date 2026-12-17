"""掩码 → 三维直线 → 净空 的纯几何库(不做 IO)。

三条主线
--------
1. **2D**:一个掩码里有多根线 → `ransac_multi_lines` 迭代 RANSAC 拆成多条 2D 直线,
   `merge_collinear` 把同一根线的多截(被树挡住会断开)合并。
2. **3D**:一条图像直线反投影成**一个过相机中心的平面**,两个平面相交就是那条三维直线。
   - `backproject_plane`:像素直线 → 平面法向(⚠️ 转置方向,见下)
   - `line_from_planes`:N 个平面 → 直线(`A = U S Vᵀ` 的 V 列就是 R³ 正交基,
     `d = V[:,−1]` 是 `span{n_i}` 的正交补;SVD 本身就完成了正交基构造)
   - `project_line_to_image`:三维直线 → 像素直线(**解析式**,不采样)
   - `reprojection_error_px`:像素重投影误差(主质量指标;米制残差在 N≤3 时恒为 0,没用)
3. **净空**:`observed_segment` 限定导线**被看到的那一段**,再算到树点云的最短垂距;
   `occlusion_ratio` 判断导线是不是**钻进树冠里**(只看最近点距离会漏判)。

⚠️ **转置约定(最大的坑)**
   cameras.json 里 `rotation` 是 **c2w**(R_c2w),投影是 `p_cam = (xyz − C) @ R`。
   所以平面法向转到世界系是:
       n_world = R_c2w · n_cam = R_w2cᵀ · n_cam
   写成 `R_w2c @ n_cam`(把 R_c2w.T 再转置一次)会让方向误差最大到 **89°**。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fit_line  # noqa: E402  (tls_line / ransac_line / refine_line)


# ===========================================================================
# 1. 2D:一个掩码 → 多条直线
# ===========================================================================
def ransac_line_vec(pts, iters=6000, inlier_dist=4.0, seed=0,
                    max_score_pts=6000, chunk=128, dedup_px=10.0):
    """**向量化**的两点 RANSAC 直线拟合(比 fit_line.ransac_line 快约 40 倍)。

    返回 (p0, d, 内点数)。两阶段:
      1. 向量化的 RANSAC 随机采样,每块取本块最优,攒成一个**候选池**;
      2. 把候选池里彼此不同的线拿到**全部**点上重新打分,取最高分的。

    ⚠️ 两阶段不是为了快,是为了**判稳**:掩码里常有两根近乎平行的导线,
    内点数只差 1~2%,光看随机子集上的分数是**平手**,谁赢取决于随机种子 ——
    同一根线在不同帧就会落到不同的导线上,三维配对必然错。
    在全量点上重打分能把这种平手稳定地分开。
    (实测 frame_0144:子集打分差 1.5%,全量打分能稳定分出。)

    ⚠️ 迭代数不能省:掩码里一根线只占 7% 像素时,两点最小集命中该线的概率是
    0.07² ≈ 0.005,想 99% 命中需要 ~920 次迭代。实测 (400,6000) 在
    frame_0000 上找错了线(内点 7387 vs 正确的 9231,夹角 4.85°)。
    """
    pts = np.asarray(pts, dtype=np.float64)
    n = len(pts)
    if n < 2:
        raise ValueError("点数太少")
    rng = np.random.default_rng(seed)
    sub = pts[rng.choice(n, min(n, max_score_pts), replace=False)]
    pool = []          # [(p0, d, cnt_sub)]
    done = 0
    while done < iters:
        m = min(chunk, iters - done)
        done += m
        i = rng.integers(0, n, m)
        j = rng.integers(0, n, m)
        vx = pts[j, 0] - pts[i, 0]
        vy = pts[j, 1] - pts[i, 1]
        L = np.hypot(vx, vy)
        ok = L > 1e-9
        if not ok.any():
            continue
        inv = 1.0 / np.where(ok, L, 1.0)
        dx = vx * inv
        dy = vy * inv
        p0x = pts[i, 0]
        p0y = pts[i, 1]
        ex = sub[None, :, 0] - p0x[:, None]
        ey = sub[None, :, 1] - p0y[:, None]
        perp = np.abs(dx[:, None] * ey - dy[:, None] * ex)
        cnt = (perp <= inlier_dist).sum(axis=1)
        cnt[~ok] = -1
        k = int(np.argmax(cnt))
        pool.append((np.array([p0x[k], p0y[k]]), np.array([dx[k], dy[k]]),
                     int(cnt[k])))

    if not pool:
        raise ValueError("RANSAC 没能取到一条有效直线")

    # --- 候选池去重(方向差 < 1.5° 且垂距 < dedup_px 视为同一条线) ---
    uniq = []
    for p0, d, c in pool:
        same = False
        for q0, e, _c in uniq:
            ang = abs(float(d @ e))
            if ang > np.cos(np.deg2rad(1.5)):
                continue
            # 垂距:用 e 的法向量测 q0 到 e 的距离
            nx, ny = -e[1], e[0]
            if abs(nx * (p0[0] - q0[0]) + ny * (p0[1] - q0[1])) < dedup_px:
                same = True
                break
        if not same:
            uniq.append((p0, d, c))

    # --- 全量点重打分 ---
    best = None
    for p0, d, _c in uniq:
        nx, ny = -d[1], d[0]
        ex = pts[:, 0] - p0[0]
        ey = pts[:, 1] - p0[1]
        perp = np.abs(d[0] * ey - d[1] * ex)
        cnt_all = int((perp <= inlier_dist).sum())
        if best is None or cnt_all > best[2]:
            best = (p0, d, cnt_all)
    return best


def ransac_multi_lines(
    mask_bool,
    tau_px=4.0,
    max_lines=6,
    min_px=200,
    seed=0,
    ransac_iters=6000,
    max_score_pts=6000,
):
    """掩码 → 多条 2D 直线(迭代 RANSAC,每轮剔除上一轮的内点)。

    返回的每条线是 dict:
        a, b, c   像素直线 a·u + b·v + c = 0,且 hypot(a,b) = 1
        n_px      内点像素数
        pts       内点像素坐标 (N,2)
        centroid  内点质心 (u0, v0) —— 算重投影误差的取样点
        length_px 内点在主方向上的跨度
        direction 2D 方向向量(单位)

    为什么要迭代:掩码里同时有 4~5 根线,一次 RANSAC 只能拿内点最多的那根,
    剩下的必须剔掉内点后再找。**剔除要按法向算距离**(不是按方向向量),
    否则同一根线会被反复找到。
    """
    ys, xs = np.nonzero(mask_bool)
    if len(xs) < min_px:
        return []
    pts = np.stack([xs, ys], axis=1).astype(np.float64)
    alive = np.ones(len(pts), dtype=bool)
    lines = []

    for k in range(max_lines):
        idx_alive = np.where(alive)[0]
        P = pts[idx_alive]
        if len(P) < min_px:
            break
        try:
            p0, d, _cnt = ransac_line_vec(
                P, iters=ransac_iters, inlier_dist=tau_px, seed=seed + k,
                max_score_pts=max_score_pts,
            )
        except ValueError:
            break
        # 用内点做 TLS 精修(把粗 blob 的系统偏差压下去)
        p0, d, inl = fit_line.refine_line(P, p0, d, tau_px, iters=10)
        n_in = int(inl.sum())
        if n_in < min_px:
            break

        # 像素直线:法向 = 垂直于方向 d
        nrm = np.array([-d[1], d[0]])
        nrm = nrm / np.linalg.norm(nrm)
        c = -float(nrm @ p0)
        in_pts = P[inl]
        cen = in_pts.mean(axis=0)
        # 长度:内点在方向上的跨度
        proj = (in_pts - cen) @ d
        length = float(proj.max() - proj.min())

        lines.append(
            {
                "a": float(nrm[0]), "b": float(nrm[1]), "c": float(c),
                "n_px": n_in, "pts": in_pts, "centroid": cen,
                "length_px": length, "direction": d,
            }
        )
        alive[idx_alive[inl]] = False

    return lines


def _line_angle_deg(l1, l2):
    """两条像素直线的夹角(度),只看方向,不看位置。"""
    d1, d2 = l1["direction"], l2["direction"]
    c = abs(float(d1 @ d2))
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _line_offset_px(l1, l2):
    """两条像素直线的最大垂距(把 l2 的法向代入 l1 的内点)。"""
    d = np.abs(l2["a"] * l1["pts"][:, 0] + l2["b"] * l1["pts"][:, 1] + l2["c"])
    return float(d.max())


def drop_subsumed(lines, tau_px=4.0, overlap_ratio=0.8, min_px=200):
    """丢掉「被前面某条线吃掉了大部分」的残片线。

    为什么需要:迭代 RANSAC 每轮只剔除上一轮的**内点**。当一根线被树挡成两截、
    且两截的折中直线能同时覆盖它们时,第一轮就把两截都吃掉了;第二轮只剩下
    两截边缘的窄条,会被拟合成一条「残片线」—— 它的内点几乎全部落在第一条线的
    垂距 τ 内,是一条**重复线**,后面三维配对会把它当成另一根导线(制造假导线)。

    判据:line_j 的内点里,落在 line_i 垂距 τ 内的比例 > overlap_ratio → 判为残片。
    保留每条线**本身最长的**那条(被吞并方向是「短的被长的吞」)。
    """
    keep = list(range(len(lines)))
    # 按内点数降序处理:先让强的线去吞弱的
    order = sorted(keep, key=lambda i: -lines[i]["n_px"])
    dropped = set()
    for oi, i in enumerate(order):
        if i in dropped:
            continue
        for j in order[oi + 1:]:
            if j in dropped:
                continue
            d = np.abs(
                lines[i]["a"] * lines[j]["pts"][:, 0]
                + lines[i]["b"] * lines[j]["pts"][:, 1]
                + lines[i]["c"]
            )
            frac = float((d <= tau_px).mean())
            if frac >= overlap_ratio:
                dropped.add(j)
    return [lines[i] for i in keep if i not in dropped], sorted(dropped)


def _line_ends(l):
    """直线在图像上的两个端点(内点沿方向的最远两点)。

    如果 dict 里有 "ends"(从缓存里读出来的 2D 线),直接用它 —— 缓存不存
    内点像素数组,省很多磁盘。
    """
    if "ends" in l:
        e0, e1 = l["ends"]
        return np.asarray(e0, dtype=np.float64), np.asarray(e1, dtype=np.float64)
    cen = l["centroid"]
    d = l["direction"]
    pr = (l["pts"] - cen) @ d
    return cen + pr.min() * d, cen + pr.max() * d


def line_sample_points(l, n=48):
    """沿一条 2D 直线等距取 n 个点(用于「线 vs 线」的整体比较)。

    为什么不用质心:两条长直线只要在**质心附近相交**,质心处的垂距就是 0,
    可整体差上百像素 —— 用质心比对会把「完全不同的两根线」判成一致。
    沿整条线取点算 RMS 才是线到线的距离。
    """
    e0, e1 = _line_ends(l)
    t = np.linspace(0.0, 1.0, n)
    return e0[None, :] + t[:, None] * (e1 - e0)[None, :]


def _gap_geometry(l1, l2):
    """两段之间的「缺口」几何。

    返回 (gap_len_px, offset_px):
        gap_len  两段最近端点之间的距离
        offset   两段最近端点的**中点**到两条直线的垂距(取较大者)

    为什么用缺口而不是「整段最大垂距」:悬垂导线是**悬链线**,被树挡住后
    两截并不严格共线(实测夹角 2~3°),按整段垂距判会永远合并不了;
    而缺口处两截本该接在一起,中点的垂距很小。
    """
    e1 = _line_ends(l1)
    e2 = _line_ends(l2)
    best = None
    for p in e1:
        for q in e2:
            dist = float(np.linalg.norm(p - q))
            if best is None or dist < best[0]:
                best = (dist, p, q)
    gap_len, p, q = best
    mid = 0.5 * (p + q)
    off1 = abs(l1["a"] * mid[0] + l1["b"] * mid[1] + l1["c"])
    off2 = abs(l2["a"] * mid[0] + l2["b"] * mid[1] + l2["c"])
    return gap_len, float(max(off1, off2))


def merge_collinear(
    lines, angle_deg=8.0, gap_offset_px=10.0, max_gap_len_px=400.0, min_px=200
):
    """把「同一条线的多截」合并成一条(被树挡住会断成几截)。

    合并判据(三个都要满足):
        夹角 < angle_deg
        缺口长度 < max_gap_len_px   (两截是**相邻**的,不是两根不同的线)
        缺口处垂距 < gap_offset_px  (两截在缺口处确实接得上)

    ⚠️ `angle_deg` 不能给太小:导线是**悬链线**不是直线,被树挡住后两截在像面上的
    方向差实测能到 4~5°(图像上两截被同一条「折中线」部分覆盖,剩下的是另一截)。
    同理,`gap_offset_px` 是区分「同一根线的两截」和「两根并行的线」的关键:
    并行导线在像面上相距 5~50 px,缺口处垂距 ≈ 该间距的一半。

    返回合并后的列表(每条线的 pts 是所有被合并段的内点并集)。
    """
    out = [dict(l) for l in lines]
    changed = True
    while changed and len(out) > 1:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                if _line_angle_deg(a, b) > angle_deg:
                    continue
                gap_len, gap_off = _gap_geometry(a, b)
                if gap_len > max_gap_len_px or gap_off > gap_offset_px:
                    continue
                # 合并:内点取并集,再 TLS 重拟合
                pts = np.concatenate([a["pts"], b["pts"]], axis=0)
                if len(pts) < min_px:
                    continue
                c0, dd, _s = fit_line.tls_line(pts)
                nrm = np.array([-dd[1], dd[0]])
                nrm = nrm / np.linalg.norm(nrm)
                cc = -float(nrm @ c0)
                cen = pts.mean(axis=0)
                proj = (pts - cen) @ dd
                out[i] = {
                    "a": float(nrm[0]), "b": float(nrm[1]), "c": float(cc),
                    "n_px": int(len(pts)), "pts": pts, "centroid": cen,
                    "length_px": float(proj.max() - proj.min()),
                    "direction": dd,
                }
                out.pop(j)
                changed = True
                break
            if changed:
                break
    return out


# ===========================================================================
# 2. 图像直线 ↔ 三维直线
# ===========================================================================
def backproject_plane(a, b, c, cam):
    """像素直线 → 世界系的反投影平面。

    返回 (n, C):n 是单位法向,C 是相机中心。平面方程 n·(X − C) = 0,
    必然过相机中心(射线方向 (x_n,y_n,1) 满足 a·fx·x_n + b·fy·y_n + (a·cx+b·cy+c) = 0)。

    ⚠️ n = R_c2w @ n_cam(= R_w2cᵀ · n_cam)。转置反了方向误差会到 89°。
    """
    n_cam = np.array(
        [
            a * cam["fx"],
            b * cam["fy"],
            a * cam["cx"] + b * cam["cy"] + c,
        ],
        dtype=np.float64,
    )
    n_cam = n_cam / np.linalg.norm(n_cam)
    R = np.asarray(cam["rotation"], dtype=np.float64)  # c2w
    n = R @ n_cam
    n = n / np.linalg.norm(n)
    return n, np.asarray(cam["position"], dtype=np.float64)


def line_from_planes(items):
    """N 个反投影平面 → 三维直线。

    items: [(n, C), ...]
    返回 (p0, d, svals, cond):
        p0    直线上离世界原点最近的点(= pinv(A)·b 的最小范数解)
        d     单位方向(SVD 的最小右奇异向量 = span{n_i} 的正交补)
        svals 奇异值,降序
        cond  = σ₁/σ₂,**几何条件数**

    ⚠️ **cond 不能用 σ_max/σ_min(N≥3 时)**:
    一条直线的所有反投影平面都**包含这条线**,所以所有法向 n_i 都垂直于 d,
    即 A 的秩 ≤ 2 → σ_min ≡ 0 → cond 恒为 ∞。这不是数据的问题,是几何的必然。
    (N=2 时 s 只有 2 个元素,σ₁/σ₂ 恰好就是两平面交线的条件数,实测 1.4~1.6 好、
    ≥10 病态 —— 计划里那个「cond 1.4~1.6」测的就是 N=2。)
    所以:
        cond       = σ₁/σ₂        几何条件数(角度上多病态)
        straight   = σ₃/σ₁        **直线性**(N≥3 时)—— 真实导线是悬链线,
                                 这项不为 0,反映「直线模型」的误差,不是几何病态
    """
    A = np.array([n for n, _C in items], dtype=np.float64)
    b = np.array([n @ C for n, C in items], dtype=np.float64)
    p = np.linalg.pinv(A) @ b
    # ⚠️ 必须 full_matrices=True:N=2 时 A 是 2×3,full_matrices=False 只返回
    # 2×3 的 V,vt[-1] 是「第二小奇异向量」而不是零空间方向 → 方向完全错。
    _u, s, vt = np.linalg.svd(A, full_matrices=True)
    d = vt[-1]
    d = d / np.linalg.norm(d)
    s = np.asarray(s, dtype=np.float64)
    if len(s) >= 2 and s[1] > 1e-12:
        cond = float(s[0] / s[1])
    else:
        cond = float("inf")
    return p, d, s, cond


def straightness(svals):
    """σ₃/σ₁ —— 直线模型的误差(真实导线是悬链线,不会为 0)。"""
    s = np.asarray(svals, dtype=np.float64)
    if len(s) < 3 or s[0] <= 1e-12:
        return 0.0
    return float(s[2] / s[0])


def project_line_to_image(p0, d, cam):
    """三维直线 → 像素直线(解析式,不采样点)。

    针孔相机下,一条三维直线的像一定是图像直线(过相机中心与该直线的平面
    被投影成一条直线)。返回 (a, b, c),hypot(a,b)=1;退化时返回 None。
    """
    R = np.asarray(cam["rotation"], dtype=np.float64)  # c2w
    C = np.asarray(cam["position"], dtype=np.float64)
    va = R.T @ (np.asarray(p0, dtype=np.float64) - C)   # 相机系方向
    vb = R.T @ np.asarray(d, dtype=np.float64)
    n = np.cross(va, vb)
    nn = float(np.linalg.norm(n))
    if nn < 1e-12:
        return None
    n = n / nn
    A = n[0] / cam["fx"]
    B = n[1] / cam["fy"]
    Cc = n[2] - A * cam["cx"] - B * cam["cy"]
    s = np.hypot(A, B)
    if s < 1e-12:
        return None
    return float(A / s), float(B / s), float(Cc / s)


def reprojection_error_px(p0, d, views):
    """各视角的像素重投影误差(px)—— **主质量指标**。

    views: [(name, cam, obs_ab, obs_centroid), ...]
        obs_ab        该视角观测到的像素直线 (a,b,c)
        obs_centroid  该观测线的质心 (u0,v0),误差在这个点取样

    返回 [(name, err_px), ...]。

    ⚠️ 米制残差 |n_i·(p−C_i)| 在 N=2 时恒为 0、N=3 且法向独立时也恒为 0,
    **没有信息量**;N≥4 才有判别力。所以主指标只能是像素重投影误差。
    """
    out = []
    for name, cam, obs_ab, cen in views:
        pr = project_line_to_image(p0, d, cam)
        if pr is None:
            out.append((name, float("inf")))
            continue
        a, b, c = pr
        u0, v0 = float(cen[0]), float(cen[1])
        err = abs(a * u0 + b * v0 + c) / np.hypot(a, b)
        out.append((name, float(err)))
    return out


def foreshortening(d, cam):
    """|光轴 · d| —— 1 = 正对视轴(最病态),0 = 垂直视轴(最好)。"""
    R = np.asarray(cam["rotation"], dtype=np.float64)
    axis = R[:, 2]  # c2w 的第三列 = 相机光轴在世界系的方向
    return abs(float(axis @ np.asarray(d, dtype=np.float64)))


def point_line_perp_distance(pts, p0, d):
    """点到(过 p0、方向 d 的)直线的**垂距**。"""
    d = np.asarray(d, dtype=np.float64)
    d = d / np.linalg.norm(d)
    v = np.asarray(pts, dtype=np.float64) - np.asarray(p0, dtype=np.float64)
    perp = v - np.outer(v @ d, d)
    return np.linalg.norm(perp, axis=1)


def point_on_line_at_pixel(p0, d, cam, u, v):
    """三维直线上「投影像素最接近 (u,v)」的那个点。

    返回 (p_world, z):z 是该点的相机系深度(>0 才在相机前方)。

    推导:相机系里直线是 A + s·B,投影 u = fx·(A_x+s·B_x)/(A_z+s·B_z) + cx,
    对给定的 u 反解 s 即可(是精确的投影关系,不是近似)。
    """
    R = np.asarray(cam["rotation"], dtype=np.float64)   # c2w
    C = np.asarray(cam["position"], dtype=np.float64)
    A = (np.asarray(p0, dtype=np.float64) - C) @ R       # 相机系
    B = np.asarray(d, dtype=np.float64) @ R              # 相机系方向
    up = (float(u) - cam["cx"]) / cam["fx"]
    vp = (float(v) - cam["cy"]) / cam["fy"]
    den_u = up * B[2] - B[0]
    den_v = vp * B[2] - B[1]
    if abs(den_u) > 1e-12:
        s = (A[0] - up * A[2]) / den_u
    elif abs(den_v) > 1e-12:
        s = (A[1] - vp * A[2]) / den_v
    else:
        s = -(A @ B) / max(float(B @ B), 1e-12)
    z = float(A[2] + s * B[2])
    p = np.asarray(p0, dtype=np.float64) + s * np.asarray(d, dtype=np.float64)
    return p, z


def line_line_distance(p1, d1, p2, d2):
    """两条**空间直线**的最短距离(异面直线用叉积法)。

    返回 (dist, s1, s2):s1/s2 是最近点分别在两条线上的参数。
    """
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    d1 = np.asarray(d1, dtype=np.float64)
    d2 = np.asarray(d2, dtype=np.float64)
    d1 = d1 / np.linalg.norm(d1)
    d2 = d2 / np.linalg.norm(d2)
    w0 = p1 - p2
    a = float(d1 @ d1)
    b = float(d1 @ d2)
    c = float(d2 @ d2)
    dd = float(d1 @ w0)
    e = float(d2 @ w0)
    den = a * c - b * b
    if den < 1e-12:
        # 平行
        n = np.cross(d1, w0)
        nn = float(np.linalg.norm(n))
        dist = float(np.linalg.norm(w0 - (w0 @ d1) * d1))
        s1 = float(-(w0 @ d1))
        return dist, s1, 0.0
    s1 = (b * e - c * dd) / den
    s2 = (a * e - b * dd) / den
    q1 = p1 + s1 * d1
    q2 = p2 + s2 * d2
    return float(np.linalg.norm(q1 - q2)), s1, s2


# ===========================================================================
# 3. 观测段 / 净空 / 遮挡
# ===========================================================================
def dilate_mask(mask_bool, radius_px):
    """布尔掩码的方形膨胀(纯 numpy,不依赖 cv2)。"""
    m = np.asarray(mask_bool, dtype=bool)
    r = int(radius_px)
    if r <= 0:
        return m
    H, W = m.shape
    # 逐行/列做一维膨胀,再用累积和做二维(可分离)
    row = m.copy()
    for _ in range(r):
        row = row | np.roll(row, 1, axis=1) | np.roll(row, -1, axis=1)
    out = row.copy()
    for _ in range(r):
        out = out | np.roll(out, 1, axis=0) | np.roll(out, -1, axis=0)
    return out


def observed_segment(
    p0,
    d,
    cam,
    mask_bool,
    step=0.25,
    t_range=400.0,
    dilate_px=5,
    max_gap=3,
    z_near=0.5,
):
    """导线在某一帧里**被看到的那一段**(观测段)。

    沿直线以 `step` 米采样,保留投影落在(**膨胀 dilate_px 的)掩码**里的采样点,
    再取连续段(允许 ≤max_gap 个采样点的空隙)。

    ⚠️ **净空必须在观测段上算**。用无限延长线会得到假值:实测同一根线,
    观测段上的最近树点距离 0.68 m,而无限延长线给的是 0.002 m
    —— 延长线撞上了画面之外的树点。

    ⚠️ 投影约定:`rotation` 是 **c2w**,所以 `p_cam = (xyz − C) @ R`
    (和 clean_points.project_points 一致)。写成 `@ R.T` 会把旋转转置,
    观测段会落在完全错误的位置。

    返回 list of dict: {t0, t1, pts(3D), uv, z, length}
    """
    p0 = np.asarray(p0, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d = d / np.linalg.norm(d)
    H, W = mask_bool.shape

    ts = np.arange(-t_range, t_range + step, step)
    Wp = p0[None, :] + ts[:, None] * d[None, :]
    R = np.asarray(cam["rotation"], dtype=np.float64)
    C = np.asarray(cam["position"], dtype=np.float64)
    pc = (Wp - C) @ R          # ← c2w 行向量约定,不是 @ R.T
    z = pc[:, 2]
    zs = np.where(np.abs(z) < 1e-9, 1e-9, z)
    u = cam["fx"] * pc[:, 0] / zs + cam["cx"]
    v = cam["fy"] * pc[:, 1] / zs + cam["cy"]
    in_img = (z > z_near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not in_img.any():
        return []
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)
    m = dilate_mask(mask_bool, dilate_px)
    on = in_img & m[vi, ui]
    if not on.any():
        return []

    idx = np.where(on)[0]
    segs = []
    start = prev = idx[0]
    for i in idx[1:]:
        if i - prev > max_gap + 1:
            segs.append((start, prev))
            start = i
        prev = i
    segs.append((start, prev))

    out = []
    for a, b in segs:
        sl = slice(a, b + 1)
        out.append(
            {
                "t0": float(ts[a]), "t1": float(ts[b]),
                "pts": Wp[sl], "uv": np.stack([u[sl], v[sl]], axis=1),
                "z": z[sl], "length": float((b - a) * step),
            }
        )
    return out


def clearance_to_cloud(p0, d, seg_pts, tree_kdtree, tree_xyz=None):
    """观测段到树点云的最短垂距。

    对每个采样点找最近的树点,再算该树点到**直线的精确垂距**
    (不是到采样点的距离 —— 后者会把「沿着线方向拉开」也算进去)。

    返回 dict:
        min_perp_m   最小垂距
        at_pt        最近的树点坐标
        at_seg_idx   在观测段里的第几个采样点
        n_samples
    """
    p0 = np.asarray(p0, dtype=np.float64)
    d = np.asarray(d, dtype=np.float64)
    d = d / np.linalg.norm(d)
    seg_pts = np.asarray(seg_pts, dtype=np.float64)
    if len(seg_pts) == 0:
        return {"min_perp_m": float("nan"), "at_pt": None, "at_seg_idx": -1, "n_samples": 0}
    dist, idx = tree_kdtree.query(seg_pts, k=1)
    nearest = tree_xyz[idx]
    perp = point_line_perp_distance(nearest, p0, d)
    # 只保留「垂足落在观测段范围内」的树点
    s_along = (nearest - p0[None, :]) @ d
    t_lo = float((seg_pts[0] - p0) @ d)
    t_hi = float((seg_pts[-1] - p0) @ d)
    valid = (s_along >= min(t_lo, t_hi)) & (s_along <= max(t_lo, t_hi))
    if not valid.any():
        valid = np.ones(len(perp), dtype=bool)
    perp_v = np.where(valid, perp, np.inf)
    j = int(np.argmin(perp_v))
    return {
        "min_perp_m": float(perp_v[j]),
        "at_pt": nearest[j].tolist(),
        "at_seg_idx": j,
        "at_nn_dist_m": float(dist[j]),
        "n_samples": int(len(seg_pts)),
    }


def occlusion_ratio(seg, tree_pix_kdtree, tree_depths, depth_tol=0.15, win_px=6.0):
    """导线被树冠挡住的比例(判断「线穿过树」)。

    对观测段的每个采样点:在同一像素邻域(±win_px)里找树点,
    如果有比导线**更靠前**的树表面(depth_tol 容差),说明树挡在导线前面
    → 导线在树冠内部/后面 → 净空判 0。

    tree_pix_kdtree: 树点在图像上的 (u,v) KD-tree(只含该帧可见的树点)
    tree_depths:     与 KD-tree 索引对应的深度数组

    返回 (ratio, n_samples)
    """
    uv = seg["uv"]
    z = seg["z"]
    if len(uv) == 0:
        return 0.0, 0
    occ = np.zeros(len(uv), dtype=bool)
    for i in range(len(uv)):
        nb = tree_pix_kdtree.query_ball_point(uv[i], win_px)
        if not nb:
            continue
        if float(np.min(tree_depths[nb])) < z[i] - depth_tol:
            occ[i] = True
    return float(occ.mean()), int(len(uv))
