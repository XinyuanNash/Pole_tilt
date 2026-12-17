"""mask_line 的合成回归测试(V1 / V2 / V3)。

跑法:
    /home/hxy/3dgs/miniconda3/envs/3dgs/bin/python gsclean/regression/v01_mask_line.py

测的是**代数正确性**,不依赖任何数据:
    V1  两视角反投影 → 三维直线:方向/位置误差必须接近浮点精度;
        并且**转置写反时必须被测出来**(写成 R_w2c @ n_cam 会让方向误差到 89°)。
    V2  三维直线 → 解析像直线:与「采样点再 PCA 拟合」的结果必须一致。
    V3  多线 RANSAC:合成几条 2D 直线 → 必须被分别找出来,且共线的两截要合并。
"""
from __future__ import annotations

import os
import sys

import numpy as np

# 本文件在 gsclean/regression/ 下,被测模块在上一级 gsclean/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import mask_line as ml  # noqa: E402


def random_camera(rng, w=1920, h=1080, f=1200.0):
    """随机造一台针孔相机(cameras.json 的 schema:rotation 是 c2w)。"""
    # 随机朝向:绕 z 转 + 随机俯仰
    yaw = rng.uniform(-np.pi, np.pi)
    pitch = rng.uniform(-0.6, 0.6)
    Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    Ry = np.array([[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]])
    R_c2w = Rz @ Ry
    C = rng.uniform(-5, 5, size=3)
    return {
        "img_name": "synthetic.png", "width": w, "height": h,
        "rotation": R_c2w.tolist(), "position": C.tolist(),
        "fx": f, "fy": f, "cx": w / 2.0, "cy": h / 2.0,
    }


def sample_line_on_image(p0, d, cam, n=400, margin=0.3):
    """三维直线在一张图上的采样像素(用来模拟「掩码里的一根线」)。"""
    R = np.asarray(cam["rotation"])
    C = np.asarray(cam["position"])
    ts = np.linspace(-20, 20, 4000)
    Wp = p0[None, :] + ts[:, None] * d[None, :]
    # 投影约定和 clean_points.project_points 一致:p_cam = (p − C) @ R(R 是 c2w)
    pc = (Wp - C) @ R
    z = pc[:, 2]
    ok = z > 0.5
    if ok.sum() < 50:
        return None
    zs = z[ok]
    u = cam["fx"] * pc[ok, 0] / zs + cam["cx"]
    v = cam["fy"] * pc[ok, 1] / zs + cam["cy"]
    H, W = cam["height"], cam["width"]
    keep = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if keep.sum() < 50:
        return None
    u, v = u[keep], v[keep]
    # 在像素上均匀取 n 个
    sel = np.linspace(0, len(u) - 1, n).astype(int)
    return np.stack([u[sel], v[sel]], axis=1)


def pca_line_2d(pts):
    """对 2D 像素点做 PCA,返回像素直线 (a,b,c),hypot(a,b)=1。"""
    c = pts.mean(axis=0)
    _u, _s, vt = np.linalg.svd(pts - c, full_matrices=False)
    d = vt[0]
    n = np.array([-d[1], d[0]])
    n = n / np.linalg.norm(n)
    return float(n[0]), float(n[1]), float(-n @ c), d


def test_v1_two_view_resection(n_trials=300):
    print("=" * 70)
    print("V1  两视角反投影 → 三维直线(合成)")
    rng = np.random.default_rng(12345)
    ang_err, pos_err = [], []
    bad_transpose_ang = []
    for _ in range(n_trials):
        cams = [random_camera(rng) for _ in range(2)]
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        p0 = rng.uniform(-3, 3, size=3)
        obs = []
        for cam in cams:
            px = sample_line_on_image(p0, d, cam)
            if px is None:
                obs = None
                break
            a, b, c, _d = pca_line_2d(px)
            obs.append((a, b, c))
        if obs is None:
            continue
        items = [ml.backproject_plane(a, b, c, cams[i]) for i, (a, b, c) in enumerate(obs)]
        p, dd, _s, _cond = ml.line_from_planes(items)
        ang_err.append(np.degrees(np.arccos(np.clip(abs(float(dd @ d)), -1, 1))))
        # 位置误差:用**垂距**(p 是直线上离原点最近的点,和真值点 p0 差一个沿线分量)
        perp = p0 - p - np.dot(p0 - p, d) * d
        pos_err.append(float(np.linalg.norm(perp)))
        # 转置写反时的方向误差(应当很大,证明这个测试能抓到它)
        items_bad = []
        for i, (a, b, c) in enumerate(obs):
            n_cam = np.array([a * cams[i]["fx"], b * cams[i]["fy"],
                              a * cams[i]["cx"] + b * cams[i]["cy"] + c])
            n_cam /= np.linalg.norm(n_cam)
            R = np.asarray(cams[i]["rotation"])
            n_bad = R.T @ n_cam          # ← 错误写法:R_w2c @ n_cam
            n_bad /= np.linalg.norm(n_bad)
            items_bad.append((n_bad, np.asarray(cams[i]["position"])))
        p2, d2, _s2, _c2 = ml.line_from_planes(items_bad)
        bad_transpose_ang.append(np.degrees(np.arccos(np.clip(abs(float(d2 @ d)), -1, 1))))

    ang_err = np.array(ang_err)
    pos_err = np.array(pos_err)
    bad = np.array(bad_transpose_ang)
    print(f"  方向误差: 中位 {np.median(ang_err):.3e}°  p95 {np.percentile(ang_err, 95):.3e}°  最大 {ang_err.max():.3e}°")
    print(f"  位置误差: 中位 {np.median(pos_err):.3e}   最大 {pos_err.max():.3e}")
    print(f"  转置写反的方向误差: 中位 {np.median(bad):.1f}°  最大 {bad.max():.1f}°")
    assert ang_err.max() < 1e-3, f"方向误差过大: {ang_err.max()}"
    assert pos_err.max() < 1e-4, f"位置误差过大: {pos_err.max()}"
    assert np.median(bad) > 5.0, "转置写反居然没被测出来 —— 测试失效"
    print("  ✓ 通过")


def test_v2_analytic_projection(n_trials=200):
    print("=" * 70)
    print("V2  三维直线 → 解析像直线(合成)")
    rng = np.random.default_rng(999)
    ang_err, px_err = [], []
    for _ in range(n_trials):
        cam = random_camera(rng)
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        p0 = rng.uniform(-3, 3, size=3)
        px = sample_line_on_image(p0, d, cam)
        if px is None:
            continue
        _a, _b, _c, d2 = pca_line_2d(px)
        pr = ml.project_line_to_image(p0, d, cam)
        assert pr is not None
        a, b, c = pr
        # 和 PCA 拟合出来的 2D 直线比
        num = abs(a * px[:, 0] + b * px[:, 1] + c)
        px_err.append(float(num.max()))
        # 方向夹角:(a,b) 是法向,直线的方向是 (-b, a)
        ad = np.array([-b, a])
        cosv = abs(float(d2 @ ad)) / (np.linalg.norm(ad))
        ang_err.append(np.degrees(np.arccos(np.clip(cosv, -1, 1))))
    ang_err = np.array(ang_err)
    px_err = np.array(px_err)
    print(f"  夹角: 中位 {np.median(ang_err):.3e}°  最大 {ang_err.max():.3e}°")
    print(f"  像素偏差: 中位 {np.median(px_err):.3e} px  最大 {px_err.max():.3e} px")
    assert ang_err.max() < 1e-3, f"夹角误差过大: {ang_err.max()}"
    assert px_err.max() < 1e-3, f"像素偏差过大: {px_err.max()}"
    print("  ✓ 通过")


def _draw_segments(mask, segs, H, W, half=3):
    """往 mask 里画几条加粗的线段(模拟粗 blob)。"""
    for (p, q) in segs:
        t = np.linspace(0, 1, 200)
        pts = np.stack([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])], axis=1)
        for dy in range(-half, half + 1):
            for dx in range(-half, half + 1):
                v = np.round(pts + [dx, dy]).astype(int)
                mask[np.clip(v[:, 1], 0, H - 1), np.clip(v[:, 0], 0, W - 1)] = True


def test_v3_multi_line_ransac():
    print("=" * 70)
    print("V3  多线 RANSAC + 残片剔除 + 共线合并(合成)")
    H, W = 600, 800
    mask = np.zeros((H, W), dtype=bool)
    truths = []
    # 三根互不平行的线
    segs = [((100, 120), (700, 200)), ((100, 300), (700, 360)), ((120, 520), (680, 480))]
    for (p, q) in segs:
        t = np.linspace(0, 1, 400)
        pts = np.stack([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1])], axis=1)
        truths.append((pts[0], pts[-1]))
    _draw_segments(mask, segs, H, W)
    lines = ml.ransac_multi_lines(mask, tau_px=4.0, max_lines=6, min_px=200, seed=7)
    lines, dropped = ml.drop_subsumed(lines, tau_px=4.0, overlap_ratio=0.8)
    print(f"  找到 {len(lines)} 条线(真值 3 条,剔残片 {len(dropped)} 条):")
    for l in lines:
        print(f"    内点 {l['n_px']:6d} px  长度 {l['length_px']:6.1f} px  质心 {np.round(l['centroid'],1).tolist()}")
    assert len(lines) >= 3, f"至少要找出 3 条,实际 {len(lines)}"
    # 每条找到的线都要和某个真值线平行(法向夹角小)
    for l in lines:
        best = 99.0
        for (p, q) in truths:
            t = q - p
            t = t / np.linalg.norm(t)
            cosv = abs(float(l["direction"] @ t))
            best = min(best, np.degrees(np.arccos(np.clip(cosv, -1, 1))))
        assert best < 2.0, f"找到的线和任何真值线都不平行(夹角 {best:.2f}°)"
    print("  ✓ 通过")

    # ---- 同一根线断成两截(夹角 ~2.7°,缺口 ~100 px)→ 必须合并成一条 ----
    mask2 = np.zeros((H, W), dtype=bool)
    _draw_segments(mask2, [((100, 100), (400, 160)), ((500, 172), (700, 222))], H, W)
    raw = ml.ransac_multi_lines(mask2, tau_px=4.0, max_lines=6, min_px=150, seed=7)
    kept, _ = ml.drop_subsumed(raw, tau_px=4.0, overlap_ratio=0.8)
    merged = ml.merge_collinear(kept, angle_deg=8.0, gap_offset_px=10.0, max_gap_len_px=400.0, min_px=150)
    print(f"  同一根线断成两截: 原始 {len(raw)} 条 → 剔残片 {len(kept)} 条 → 合并后 {len(merged)} 条")
    assert len(merged) == 1, f"共线的两截应该合并成一条,实际 {len(merged)} 条"
    print("  ✓ 通过")

    # ---- 两根**并行**的线(相距 25 px)→ 必须保持两条,不能合并 ----
    mask3 = np.zeros((H, W), dtype=bool)
    _draw_segments(mask3, [((100, 100), (700, 180)), ((100, 125), (700, 205))], H, W)
    raw = ml.ransac_multi_lines(mask3, tau_px=4.0, max_lines=6, min_px=150, seed=7)
    kept, _ = ml.drop_subsumed(raw, tau_px=4.0, overlap_ratio=0.8)
    merged = ml.merge_collinear(kept, angle_deg=8.0, gap_offset_px=10.0, max_gap_len_px=400.0, min_px=150)
    print(f"  两根并行线(间距 25 px): 原始 {len(raw)} 条 → 剔残片 {len(kept)} 条 → 合并后 {len(merged)} 条")
    assert len(merged) == 2, f"两根并行的线不该合并,实际剩 {len(merged)} 条"
    print("  ✓ 通过")


def test_v4_observed_segment():
    print("=" * 70)
    print("V4  观测段(投影约定回归)")
    rng = np.random.default_rng(4242)
    cam = random_camera(rng, w=1920, h=1080, f=1200.0)
    d = rng.normal(size=3)
    d /= np.linalg.norm(d)
    p0 = rng.uniform(-3, 3, size=3)
    px = sample_line_on_image(p0, d, cam, n=3000)
    assert px is not None
    H, W = cam["height"], cam["width"]
    # 掩码 = 投影直线附近 3 px 的粗带
    mask = np.zeros((H, W), dtype=bool)
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            v = np.round(px + [dx, dy]).astype(int)
            mask[np.clip(v[:, 1], 0, H - 1), np.clip(v[:, 0], 0, W - 1)] = True

    segs = ml.observed_segment(p0, d, cam, mask, step=0.05, t_range=50.0, dilate_px=5)
    assert len(segs) >= 1, "观测段一个都没找到(投影约定或掩码对不上)"
    total = sum(s["length"] for s in segs)
    # 观测段的像素必须**贴回**原直线(最大偏离 ≤ 4 px)
    a, b, c = ml.project_line_to_image(p0, d, cam)
    dev = np.abs(a * px[:, 0] + b * px[:, 1] + c)
    print(f"  观测段 {len(segs)} 段,总长 {total:.2f} m")
    print(f"  原直线像素到观测直线的最大偏离: {dev.max():.3e} px")
    assert dev.max() < 1e-3, "解析像直线与采样像素不一致"
    # 观测段采样点投回图像后必须落在**膨胀后**的掩码里
    md = ml.dilate_mask(mask, 5)
    for s in segs:
        uu = s["uv"][:, 0]
        vv = s["uv"][:, 1]
        ii = np.clip(np.round(uu).astype(int), 0, W - 1)
        jj = np.clip(np.round(vv).astype(int), 0, H - 1)
        assert md[jj, ii].mean() > 0.999, "观测段采样点没落在膨胀后的掩码里"
    # 覆盖率:观测段应**恰好**等于「掩码覆盖的那一段」,既不能少,也不能外推
    R = np.asarray(cam["rotation"])
    C = np.asarray(cam["position"])
    ts = np.linspace(-50, 50, 80000)
    Wp = p0[None, :] + ts[:, None] * d[None, :]
    pc = (Wp - C) @ R
    zz = pc[:, 2]
    uu = cam["fx"] * pc[:, 0] / zz + cam["cx"]
    vv = cam["fy"] * pc[:, 1] / zz + cam["cy"]
    in_img = (zz > 0.5) & (uu >= 0) & (uu < W) & (vv >= 0) & (vv < H)
    ii = np.clip(np.round(uu).astype(int), 0, W - 1)
    jj = np.clip(np.round(vv).astype(int), 0, H - 1)
    on_mask = in_img & md[jj, ii]
    dt = 100.0 / 79999.0
    true_len = float(on_mask.sum() * dt)
    # 直线在画面里的总可见长度(用来证明观测段**没有**外推)
    full_len = float(in_img.sum() * dt)
    print(f"  掩码覆盖长度 {true_len:.2f} m,直线画面内总长 {full_len:.2f} m")
    assert abs(total - true_len) / max(true_len, 1e-9) < 0.25, (
        f"观测段长度 {total:.2f} m 与掩码覆盖长度 {true_len:.2f} m 不符"
    )
    assert total < 0.6 * full_len, "观测段外推到了掩码之外(延长线陷阱)"
    assert total > 0.5, f"观测段总长太短: {total}"
    print(f"  观测段长度 {total:.2f} m(未外推)✓")
    print("  ✓ 通过")


if __name__ == "__main__":
    test_v1_two_view_resection()
    test_v2_analytic_projection()
    test_v3_multi_line_ransac()
    test_v4_observed_segment()
    print("=" * 70)
    print("全部通过")
