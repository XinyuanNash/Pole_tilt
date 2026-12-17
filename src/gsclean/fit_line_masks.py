"""掩码 → 多根**三维导线**(masks → wires.json)。

为什么不用点云
--------------
3DGS 重建里**导线根本不存在**:在电缆掩码的像素上,重建出来的表面比导线深度
深 3.4~17.9 m,落在 ±0.1 m 内的占比 **0%**(那里填的是导线**后面**的树冠)。
所以导线侧必须走「掩码 + 多视角相机位姿」的反投影,树侧才走点云。

管线
----
```
每帧:  电缆掩码 → 迭代 RANSAC 多条 2D 直线 → 剔残片 → 合并共线段 → 按上下排序
配对:  (帧 i 的线 k, 帧 j 的线 l) → 两个反投影平面 → 三维直线(两视角交会)
验证:  把候选三维直线投影回**所有**帧,看能对上几帧(像素重投影误差 + 方向夹角)
聚类:  同方向 + 同位置(垂距 < 阈值)的候选 = 同一根物理导线
精化:  簇内所有视角 N 视角最小二乘 → 剔坏视角 → 留一法校验
```

关键判据
--------
- **像素重投影误差**是主指标(米制残差在 N≤3 时恒为 0,没有信息量);
- **cond(A)=σ_max/σ_min** 判几何病态;
- 配对错在几何上仍然有交线(能过 cond),**只有在第三个视角才暴露** ——
  所以「投影回所有帧」是必需的,不是可选的。

用法:
    python fit_line_masks.py \
        --cameras  out_cable/cameras.json \
        --masks    data/cabletest/cable_masks \
        --json_out out_cable/wires.json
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


# ---------------------------------------------------------------------------
# 读入
# ---------------------------------------------------------------------------
def load_cameras(path):
    """读 cameras.json → 相机列表(按 img_name 排序,保证帧序稳定)。"""
    with open(path, "r", encoding="utf-8") as f:
        cams = json.load(f)
    cams = sorted(cams, key=lambda c: c.get("img_name", ""))
    for c in cams:
        c["rotation"] = np.asarray(c["rotation"], dtype=np.float64)
        c["position"] = np.asarray(c["position"], dtype=np.float64)
    return cams


def load_mask(path, w, h):
    """读掩码 → bool 数组(尺寸对不上就最近邻缩放)。"""
    import cv2

    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[..., 0]
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    return img > 127


# ---------------------------------------------------------------------------
# 每帧的 2D 直线
# ---------------------------------------------------------------------------
def frame_2d_lines(mask_bool, tau_px, max_lines, min_px, seed,
                   merge_angle_deg, merge_gap_px, merge_gap_len, subsume_ratio,
                   ransac_iters=6000, max_score_pts=6000):
    """一个掩码 → 若干条 2D 直线(按上下顺序排)。

    顺序:用直线在**图像水平中线**处的 y 坐标排序 —— 平行导线在画面里
    上下顺序稳定,可以用来做「同一根线」的候选配对。

    ⚠️ `ransac_iters` / `max_score_pts` 只影响「**找线**」阶段:
    最终拟合是 `refine_line` 在**全部**掩码点上做的 TLS,精度不受影响。
    实测 frame_0144(12.7 万掩码点):(2000,20000) 用 1.58 s,(400,6000) 用 0.10 s,
    精修后夹角 < 0.01°。全量 207 帧因此从 ~10 min 降到 ~40 s。
    """
    raw = ml.ransac_multi_lines(mask_bool, tau_px=tau_px, max_lines=12,
                                min_px=min_px, seed=seed,
                                ransac_iters=ransac_iters,
                                max_score_pts=max_score_pts)
    if not raw:
        return []
    kept, _dropped = ml.drop_subsumed(raw, tau_px=tau_px,
                                       overlap_ratio=subsume_ratio)
    merged = ml.merge_collinear(kept, angle_deg=merge_angle_deg,
                                 gap_offset_px=merge_gap_px,
                                 max_gap_len_px=merge_gap_len,
                                 min_px=min_px)
    H, W = mask_bool.shape
    x_ref = W / 2.0
    for l in merged:
        # 直线方程 a·u + b·v + c = 0 → 在 u = x_ref 处的 v
        if abs(l["b"]) > 1e-9:
            l["y_ref"] = float(-(l["a"] * x_ref + l["c"]) / l["b"])
        else:
            l["y_ref"] = float(l["centroid"][1])
    merged.sort(key=lambda l: l["y_ref"])
    return merged[:max_lines]


# ---------------------------------------------------------------------------
# 候选三维直线 → 支持帧
# ---------------------------------------------------------------------------
def match_frame(p0, d, cam, samp, dirs):
    """把三维直线 (p0,d) 投影到某帧,看能不能对上该帧的某条 2D 直线。

    samp: (N, S, 2) 每条 2D 直线沿线等距取的 S 个采样点
    dirs: (N, 2)   每条线的方向向量

    返回 (line_idx, rms_px, ang_deg) 或 None。
    判据(两个都要满足):
        沿线 RMS 垂距 rms = sqrt(mean(|a·u+b·v+c|²)) < tol_px
        方向夹角 ang < max_angle_deg

    ⚠️ **必须沿线比,不能只比质心**:两条长直线只要在质心附近相交,质心处垂距
    就是 0,哪怕整体差上百像素。只比质心会把「完全不同的两根导线」判成一致 ——
    实测这么判出来的簇,留一法偏差 200~1200 px,全被判成错配。
    """
    pr = ml.project_line_to_image(p0, d, cam)
    if pr is None:
        return None
    a, b, c = pr
    dist = np.abs(a * samp[:, :, 0] + b * samp[:, :, 1] + c)      # (N,S)
    rms = np.sqrt((dist ** 2).mean(axis=1))
    d_proj = np.array([-b, a])
    angs = np.degrees(np.arccos(np.clip(np.abs(dirs @ d_proj), -1.0, 1.0)))
    rms = np.where(angs <= 30.0, rms, np.inf)
    j = int(np.argmin(rms))
    if not np.isfinite(rms[j]):
        return None
    return j, float(rms[j]), float(angs[j])


def verify_candidate(p0, d, frames, tol_px, max_angle_deg, z_near=0.5):
    """候选三维直线 → 支持它的帧列表。

    frames: [{cam, samp, dirs, lines, ...}]
    返回 [(frame_idx, line_idx, rms_px, ang_deg), ...]
    """
    out = []
    for fi, fr in enumerate(frames):
        m = match_frame(p0, d, fr["cam"], fr["samp"], fr["dirs"])
        if m is None:
            continue
        j, rms, ang = m
        if rms > tol_px or ang > max_angle_deg:
            continue
        # 深度检查:导线必须在相机前方(否则是「相机背后的线」的镜像投影)
        cen = fr["lines"][j]["centroid"]
        _p, z = ml.point_on_line_at_pixel(p0, d, fr["cam"], cen[0], cen[1])
        if z <= z_near:
            continue
        out.append((fi, j, rms, ang))
    return out


def fit_wire(views):
    """一组观测(每项 = (cam, (a,b,c)))→ (p0, d, cond, straight)。

    cond = σ₁/σ₂(几何条件数);straight = σ₃/σ₁(直线模型误差,悬链线不为 0)。
    """
    items = [ml.backproject_plane(a, b, c, cam) for cam, (a, b, c) in views]
    p0, d, s, cond = ml.line_from_planes(items)
    return p0, d, cond, ml.straightness(s)


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="电缆掩码 → 多根三维导线(wires.json)")
    ap.add_argument("--cameras", required=True, help="cameras.json(ENU 米制)")
    ap.add_argument("--masks", required=True, help="电缆掩码目录")
    ap.add_argument("--json_out", required=True, help="输出 wires.json")
    ap.add_argument("--min_views", type=int, default=3, help="一根导线至少被几帧支持")
    ap.add_argument("--max_lines_per_frame", type=int, default=6)
    ap.add_argument("--tau_px", type=float, default=4.0, help="2D RANSAC 内点阈值")
    ap.add_argument("--min_px", type=int, default=200, help="一条 2D 线的最少内点")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ransac_iters", type=int, default=6000, help="2D RANSAC 迭代数")
    ap.add_argument("--max_score_pts", type=int, default=6000, help="RANSAC 打分采样点数")
    ap.add_argument("--merge_angle_deg", type=float, default=8.0)
    ap.add_argument("--merge_gap_px", type=float, default=10.0)
    ap.add_argument("--merge_gap_len", type=float, default=400.0)
    ap.add_argument("--subsume_ratio", type=float, default=0.8)
    ap.add_argument("--line_samples", type=int, default=48, help="每条 2D 线的沿线采样点数")
    ap.add_argument("--match_tol_px", type=float, default=8.0, help="沿线 RMS 匹配容差(px)")
    ap.add_argument("--match_angle_deg", type=float, default=5.0, help="匹配方向容差")
    ap.add_argument("--cluster_angle_deg", type=float, default=2.0, help="聚类方向阈值")
    ap.add_argument("--cluster_dist", type=float, default=0.25, help="聚类垂距阈值(m)")
    ap.add_argument("--max_cond", type=float, default=5.0)
    ap.add_argument("--max_reproj_px", type=float, default=50.0, help="坏视角剔除阈值")
    ap.add_argument("--loo_tol_px", type=float, default=50.0, help="留一法阈值")
    ap.add_argument("--min_cluster_views", type=int, default=3)
    ap.add_argument("--max_wires", type=int, default=12)
    ap.add_argument(
        "--seed_offsets",
        default="1,2,3,5,8,13,21,34,55",
        help="种子配对用的帧偏移(逗号分隔)",
    )
    ap.add_argument("--frame_step", type=int, default=1, help="每隔几帧取一帧")
    ap.add_argument("--limit_frames", type=int, default=0, help=">0 时只取前 N 帧(调试)")
    args = ap.parse_args()

    t_start = time.time()
    cams = load_cameras(args.cameras)
    print(f"[相机] {len(cams)} 个,来自 {args.cameras}")

    # ---- 1. 每帧的 2D 直线 ----
    frames = []
    mask_dir = args.masks
    names = sorted(
        f for f in os.listdir(mask_dir)
        if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg", ".bmp")
    )
    by_name = {c.get("img_name", ""): c for c in cams}
    for fi, nm in enumerate(names):
        if fi % args.frame_step:
            continue
        cam = by_name.get(nm)
        if cam is None:
            continue
        m = load_mask(os.path.join(mask_dir, nm), cam["width"], cam["height"])
        if m is None or m.sum() < args.min_px:
            continue
        lines = frame_2d_lines(
            m, args.tau_px, args.max_lines_per_frame, args.min_px,
            args.seed, args.merge_angle_deg, args.merge_gap_px,
            args.merge_gap_len, args.subsume_ratio,
            args.ransac_iters, args.max_score_pts,
        )
        if not lines:
            continue
        frames.append(
            {
                "cam": cam,
                "img_name": nm,
                "lines": lines,
                "samp": np.stack([ml.line_sample_points(l, args.line_samples)
                                  for l in lines]),
                "dirs": np.array([l["direction"] for l in lines], dtype=np.float64),
            }
        )
    if args.limit_frames:
        frames = frames[: args.limit_frames]
    n_lines = sum(len(f["lines"]) for f in frames)
    print(
        f"[2D] {len(frames)} 帧有效,共 {n_lines} 条 2D 直线"
        f"(平均 {n_lines / max(1, len(frames)):.1f} 条/帧),用时 {time.time()-t_start:.1f}s"
    )

    # ---- 2. 种子配对 → 候选三维直线 ----
    offsets = [int(x) for x in args.seed_offsets.split(",") if x.strip()]
    n_f = len(frames)
    candidates = []
    n_pair = 0
    for i in range(n_f):
        for off in offsets:
            j = i + off
            if j >= n_f:
                continue
            for li in range(len(frames[i]["lines"])):
                for lj in range(len(frames[j]["lines"])):
                    n_pair += 1
                    ai = frames[i]["lines"][li]
                    aj = frames[j]["lines"][lj]
                    items = [
                        ml.backproject_plane(ai["a"], ai["b"], ai["c"], frames[i]["cam"]),
                        ml.backproject_plane(aj["a"], aj["b"], aj["c"], frames[j]["cam"]),
                    ]
                    p0, d, _s, cond = ml.line_from_planes(items)
                    if not np.isfinite(cond) or cond > args.max_cond:
                        continue
                    candidates.append((p0, d, cond))
    print(
        f"[配对] 试了 {n_pair} 对,cond 合格 {len(candidates)} 条候选,"
        f"用时 {time.time()-t_start:.1f}s"
    )

    # ---- 3. 验证(投影回所有帧)→ 支持帧数 ----
    verified = []
    for p0, d, cond in candidates:
        sup = verify_candidate(p0, d, frames, args.match_tol_px, args.match_angle_deg)
        if len(sup) >= args.min_views:
            verified.append((p0, d, cond, sup))
    verified.sort(key=lambda t: -len(t[3]))
    print(
        f"[验证] 支持帧数 ≥{args.min_views} 的候选 {len(verified)} 条,"
        f"用时 {time.time()-t_start:.1f}s"
    )

    # ---- 4. 聚类:同方向 + 同位置 = 同一根导线 ----
    clusters = []
    for p0, d, cond, sup in verified:
        hit = None
        for c in clusters:
            ang = np.degrees(np.arccos(np.clip(abs(float(c["d"] @ d)), -1, 1)))
            if ang > args.cluster_angle_deg:
                continue
            dist, _s1, _s2 = ml.line_line_distance(c["p0"], c["d"], p0, d)
            if dist <= args.cluster_dist:
                hit = c
                break
        if hit is None:
            if len(clusters) >= args.max_wires:
                continue
            clusters.append({"p0": p0, "d": d, "cond": cond, "sup": list(sup)})
        else:
            hit["sup"].extend(sup)
    print(f"[聚类] {len(clusters)} 簇导线")

    # ---- 5. 精化:N 视角最小二乘 → 剔坏视角 → 留一法 ----
    wires = []
    warnings = []
    for ci, c in enumerate(clusters):
        # 一帧只保留一条 2D 线(同一根线在一帧里只该有一条);取误差最小的那条
        best_by_frame = {}
        for fi, li, err, ang in c["sup"]:
            key = fi
            if key not in best_by_frame or err < best_by_frame[key][1]:
                best_by_frame[key] = (li, err)
        obs = [(frames[fi]["cam"], frames[fi]["lines"][li]["a"],
                frames[fi]["lines"][li]["b"], frames[fi]["lines"][li]["c"],
                fi, li, err)
               for fi, (li, err) in sorted(best_by_frame.items())]
        if len(obs) < args.min_cluster_views:
            warnings.append(f"簇 {ci}:支持帧只有 {len(obs)},少于 {args.min_cluster_views},丢弃")
            continue

        # --- 剔除坏视角 ---
        kept = list(obs)
        for _ in range(5):
            p0, d, cond, _st = fit_wire([(o[0], (o[1], o[2], o[3])) for o in kept])
            per = []
            for o in kept:
                cam, a, b, cc, fi, li, _e = o
                pr = ml.project_line_to_image(p0, d, cam)
                if pr is None:
                    per.append((float("inf"), fi))
                    continue
                smp = ml.line_sample_points(frames[fi]["lines"][li], args.line_samples)
                e = float(np.sqrt((((pr[0] * smp[:, 0] + pr[1] * smp[:, 1] + pr[2]) ** 2)
                                   .mean())))
                per.append((e, fi))
            worst = max(per, key=lambda t: t[0])
            if worst[0] <= args.max_reproj_px:
                break
            n_before = len(kept)
            kept = [o for o in kept if o[4] != worst[1]]
            if len(kept) == n_before:
                break
        if len(kept) < args.min_cluster_views:
            warnings.append(f"簇 {ci}:剔除坏视角后只剩 {len(kept)} 帧,丢弃")
            continue

        p0, d, cond, straight = fit_wire([(o[0], (o[1], o[2], o[3])) for o in kept])
        if not np.isfinite(cond) or cond > args.max_cond:
            warnings.append(f"簇 {ci}:cond={cond:.2f} 病态,丢弃")
            continue

        # --- 留一法:每留出一个视角重解,看它对留出帧的像素偏差 ---
        loo_err = 0.0
        for k in range(len(kept)):
            sub = kept[:k] + kept[k + 1:]
            if len(sub) < 2:
                continue
            p0k, dk, _ck, _st = fit_wire([(o[0], (o[1], o[2], o[3])) for o in sub])
            cam, a, b, cc, fi, li, _e = kept[k]
            pr = ml.project_line_to_image(p0k, dk, cam)
            if pr is None:
                loo_err = np.inf
                break
            smp = ml.line_sample_points(frames[fi]["lines"][li], args.line_samples)
            e = float(np.sqrt((((pr[0] * smp[:, 0] + pr[1] * smp[:, 1] + pr[2]) ** 2)
                               .mean())))
            loo_err = max(loo_err, e)
        if loo_err > args.loo_tol_px:
            warnings.append(
                f"簇 {ci}:留一法偏差 {loo_err:.1f} px(>{args.loo_tol_px}),判为错配,丢弃"
            )
            continue

        # --- 每帧的重投影误差(报告用) ---
        view_rows = []
        err_list = []
        for cam, a, b, cc, fi, li, _e in kept:
            pr = ml.project_line_to_image(p0, d, cam)
            smp = ml.line_sample_points(frames[fi]["lines"][li], args.line_samples)
            e = float(np.sqrt((((pr[0] * smp[:, 0] + pr[1] * smp[:, 1] + pr[2]) ** 2)
                               .mean())))
            err_list.append(e)
            view_rows.append(
                {
                    "img_name": frames[fi]["img_name"],
                    "n_px": int(frames[fi]["lines"][li]["n_px"]),
                    "reproj_px": round(e, 4),
                }
            )
        err_arr = np.array(err_list)
        fs = ml.foreshortening(d, kept[0][0])
        wires.append(
            {
                "id": len(wires),
                "p0": [float(x) for x in p0],
                "direction": [float(x) for x in d],
                "views": view_rows,
                "quality": {
                    "cond": round(float(cond), 4),
                    "n_views": len(kept),
                    "max_reproj_px": round(float(err_arr.max()), 4),
                    "median_reproj_px": round(float(np.median(err_arr)), 4),
                    "loo_max_px": round(float(loo_err), 4),
                    "straightness": round(float(straight), 6),
                    "foreshortening": round(float(fs), 4),
                    "status": "ok",
                },
            }
        )
        print(
            f"  导线 {len(wires)-1}: {len(kept)} 帧  cond={cond:.2f}  "
            f"直线性={straight:.2e}  "
            f"重投影 中位 {np.median(err_arr):.2f} / 最大 {err_arr.max():.2f} px  "
            f"留一 {loo_err:.2f} px"
        )

    if not wires:
        print("[!] 没有得到任何合格导线")
    for wmsg in warnings:
        print(f"[警告] {wmsg}")

    out = {
        "meta": {
            "unit": "meter",
            "frame": "ENU",
            "cameras": args.cameras,
            "masks": args.masks,
            "n_frames_used": len(frames),
            "n_2d_lines": n_lines,
            "n_pairs_tried": n_pair,
            "n_candidates_verified": len(verified),
            "n_wires": len(wires),
            "params": vars(args),
            "runtime_s": round(time.time() - t_start, 2),
        },
        "wires": wires,
        "warnings": warnings,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or ".", exist_ok=True)
    with open(args.json_out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[Done] {len(wires)} 根导线 → {args.json_out}(用时 {time.time()-t_start:.1f}s)")


if __name__ == "__main__":
    main()
