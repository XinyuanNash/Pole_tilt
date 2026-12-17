"""杆塔倾斜算法体检:点云路线 vs 掩码+位姿参照系。

    python pole_tilt_check.py --data data/polotest

四件事:
  ① 点云路线:fit_line.py 对杆点云跑三种「上方向」口径(第 1 帧相机 / 地面法向 / 手动)
  ② **不依赖深度的参照系**:只用掩码 + 相机位姿把杆的 3D 轴反投影出来
     (mask_line.backproject_plane + 平面求交 + 5 参数直接优化)
  ③ 点云自洽性:杆点云投回各帧,有多少落在杆的掩码里
  ④ 合成杆:造一根「正确重建的杆」喂给 fit_line.py,验证算法本身没毛病

为什么必须有 ②:点云路线测的是「VGGT 把杆重建成了什么」,而 ② 完全不看深度,
是独立裁判。另外掩码里往往有**多根杆**(polotest 就是),② 会先按「看得见
同一根杆」把帧分组,再联合拟合。
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys

import numpy as np
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import mask_line as ml                                    # noqa: E402
import fit_line as fl                                    # noqa: E402
from pointcloud_io import read_ply_points, write_ply_points  # noqa: E402


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def load_cameras(path):
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        data = data.get("cameras", list(data.values()))
    return {c["img_name"]: c for c in data}


def load_mask_bool(path, w, h):
    from PIL import Image
    im = Image.open(path).convert("L")
    if im.size != (w, h):
        im = im.resize((w, h))
    return np.array(im) > 127


def tilt_of(d, up):
    """d 与 up 的夹角(0° = 竖直)。"""
    u = np.asarray(up, float)
    u = u / max(np.linalg.norm(u), 1e-12)
    c = float(np.clip(abs(float(np.asarray(d, float) @ u)), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def proj_point(p, cam):
    """世界点 → 像素 (row-vector c2w 约定)。相机后方返回 None。"""
    R = np.asarray(cam["rotation"], float)
    C = np.asarray(cam["position"], float)
    q = (np.asarray(p, float) - C) @ R
    if q[2] <= 0:
        return None
    return (q[0] / q[2] * cam["fx"] + cam["cx"], q[1] / q[2] * cam["fy"] + cam["cy"])


def _line_angle_to_image_vertical(a, b, c):
    """像素直线 (a,b,c) 与图像**竖直轴**的锐角(°)(0° = 竖直,90° = 水平)。"""
    d2 = np.array([-b, a])
    ang = float(np.degrees(np.arctan2(abs(d2[0]), abs(d2[1]))))
    return min(ang, 180.0 - ang)


def _best_candidate(cands, p0, d, cam):
    """在一帧的候选笔画里挑「最贴近 3D 线投影」的那条,返回 (误差px, 笔画)。

    ⚠️ 误差必须按**整段**算(mask_line.line_sample_points + 到像直线的垂距 RMS),
    不能只在笔画质心取垂距:两条长直线只要在质心附近相交,质心处的垂距就是 0,
    可整体差上百像素 —— 「方向差 70°」的解会被当成完美内点(实测踩过:
    参照轴在两帧里成像是横的,和观测笔画差 70°,质心垂距却只有 5~8 px)。
    """
    pr = ml.project_line_to_image(p0, d, cam)
    if pr is None:
        return None
    a, b, c = pr
    best = None
    for l in cands:
        pts = ml.line_sample_points(l, 48)
        dd = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
        err = float(np.sqrt(np.mean(dd * dd)))
        if best is None or err < best[0]:
            best = (err, l)
    return best


def _cost_line5(params, obs, tau_px=None):
    """3D 直线 (p0, d) 在各帧的像素重投影误差平方和。params = [px,py,pz,dx,dy]。

    d 用 (dx, dy, sqrt(1-dx²-dy²)) 参数化(方向的正负对成像没影响)。
    tau_px 不为 None 时用**截断**代价:误差超过 τ 的帧只贡献常数,不拖动拟合。

    obs: [(cam, [笔画, ...]), ...] —— 每帧给全部候选笔画,取误差最小的一条。
    """
    p0 = np.asarray(params[:3], float)
    dx, dy = float(params[3]), float(params[4])
    s = 1.0 - dx * dx - dy * dy
    if s <= 1e-9:
        return 1e12
    d = np.array([dx, dy, math.sqrt(s)])
    tot = 0.0
    for cam, cands in obs:
        pr = ml.project_line_to_image(p0, d, cam)
        if pr is None:
            return 1e12
        a, b, c = pr
        e2 = None
        for l in cands:
            pts = ml.line_sample_points(l, 48)
            dd = np.abs(a * pts[:, 0] + b * pts[:, 1] + c)
            e = float(np.sqrt(np.mean(dd * dd))) ** 2
            e2 = e if e2 is None else min(e2, e)
        if e2 is None:
            return 1e12
        if tau_px is not None and e2 > tau_px ** 2:
            e2 = tau_px ** 2
        tot += e2
    return tot


def _dir_of(x):
    s = 1.0 - float(x[3]) ** 2 - float(x[4]) ** 2
    if s <= 1e-9:
        return np.array([0.0, 0.0, 1.0])
    d = np.array([float(x[3]), float(x[4]), math.sqrt(s)])
    return d / np.linalg.norm(d)


def _ground_hit(p0, d, gp0, gn):
    """3D 直线与地面的交点(电杆的杆脚)。"""
    num = -float(gn @ (np.asarray(p0, float) - np.asarray(gp0, float)))
    den = float(gn @ np.asarray(d, float))
    if abs(den) < 1e-9:
        return None
    return np.asarray(p0, float) + (num / den) * np.asarray(d, float)


# ---------------------------------------------------------------------------
# 参照系:掩码 + 位姿 → 杆的 3D 轴(不用深度)
# ---------------------------------------------------------------------------
def _stroke_family(l):
    """笔画按成像方向分类:vertical(像里竖直) / horizontal(像里水平) / other。

    电杆的杆身在像里竖直、横担在像里水平 —— 分族是为了**不要把横担当成杆**
    (两者都能拟合得很好,靠帧数分不出来,只能靠「谁落在地面上」)。
    """
    ang = _line_angle_to_image_vertical(l["a"], l["b"], l["c"])
    if ang < 30.0:
        return "vertical"
    if ang > 60.0:
        return "horizontal"
    return "other"


def pole_axis_from_masks(cams, mask_dir, min_px=400, inlier_px=15.0, refine_rounds=5,
                         seed=3, ground=None, max_seeds_per_frame=3):
    """只用掩码 + 位姿 → 杆的 3D 轴(按族分别给出)。返回 {族: 结果}。

    做法:
      ① 每帧掩码 → RANSAC 找 2D 笔画(全部保留,族靠成像方向分);
      ② 枚举「两帧 × 各一条同族笔画」→ 反投影平面求交 → 3D 直线(种子);
         种子先用**不优化的**打分粗筛(≥3 帧内点才留下),否则种子数爆炸;
      ③ 每个种子做 5 参数(3 位置 + 2 方向)直接优化,目标 = 各帧**整段**重投影
         误差的截断平方和,每轮按当前轴重挑笔画;
      ④ 评分 = (一致帧数, 内点误差和最小);
      ⑤ 若给了地面,再校验:轴与地面的交点(杆脚)应落在地面点云上 ——
         竖直族那根应该落在地面上,水平族(横担)不会。
    """
    frames = {}
    for nm, cam in cams.items():
        m = load_mask_bool(os.path.join(mask_dir, nm), int(cam["width"]), int(cam["height"]))
        if m.sum() < min_px:
            continue
        lines = ml.ransac_multi_lines(m, tau_px=4.0, max_lines=6, min_px=200, seed=seed)
        if not lines:
            continue
        lines, _ = ml.drop_subsumed(lines, tau_px=4.0, overlap_ratio=0.8)
        if lines:
            frames[nm] = lines
    names = sorted(frames)
    if len(names) < 2:
        return {}

    # --- 种子:同族的两帧笔画 → 3D 直线 ----------------------------------
    top = {nm: sorted(frames[nm], key=lambda l: -l["length_px"])[:max_seeds_per_frame]
           for nm in names}
    seeds = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ni, nj = names[i], names[j]
            for li in top[ni]:
                for lj in top[nj]:
                    if _stroke_family(li) != _stroke_family(lj):
                        continue
                    items = [ml.backproject_plane(li["a"], li["b"], li["c"], cams[ni]),
                             ml.backproject_plane(lj["a"], lj["b"], lj["c"], cams[nj])]
                    try:
                        p0, d, sv, cond = ml.line_from_planes(items)
                    except Exception:
                        continue
                    if not np.all(np.isfinite(d)) or float(np.linalg.norm(d)) < 1e-9:
                        continue
                    if float(cond) > 50.0:      # 两平面近乎平行 → 交线病态
                        continue
                    seeds.append((p0, d, _stroke_family(li)))

    # --- 种子粗筛:不打分直接优化的话种子太多 ----------------------------
    def _score_seed(p0, d):
        n = 0
        for nm in names:
            b = _best_candidate(frames[nm], p0, d, cams[nm])
            if b is not None and b[0] <= inlier_px:
                n += 1
        return n

    seeds = [s for s in seeds if _score_seed(s[0], s[1]) >= 3]
    if not seeds:
        return {}
    # 每个族只留内点最多的若干个种子(否则优化阶段太慢,而最优解一定在内点最多的那些里)
    by_fam = {}
    for s in seeds:
        by_fam.setdefault(s[2], []).append((_score_seed(s[0], s[1]), s))
    seeds = []
    for fam, lst in by_fam.items():
        lst.sort(key=lambda t: -t[0])
        seeds += [s for _n, s in lst[:12]]

    best = {}
    for p0, d, fam in seeds:
        x = np.array([p0[0], p0[1], p0[2], d[0], d[1]], float)
        for _ in range(refine_rounds):
            obs = [(cams[nm], frames[nm]) for nm in names]
            res = minimize(_cost_line5, x, args=(obs, inlier_px), method="Nelder-Mead",
                           options={"xatol": 1e-8, "fatol": 1e-8, "maxiter": 5000,
                                    "maxfev": 5000})
            if not np.isfinite(res.fun):
                break
            done = np.allclose(res.x, x, atol=1e-9)
            x = res.x
            if done:
                break
        p0_, d_ = x[:3], _dir_of(x)
        sel = {}
        for nm in names:
            b = _best_candidate(frames[nm], p0_, d_, cams[nm])
            if b is not None:
                sel[nm] = b
        inl = {nm: b for nm, b in sel.items() if b[0] <= inlier_px}
        score = (len(inl), -sum(b[0] ** 2 for b in inl.values()))
        if fam not in best or score > best[fam]["score"]:
            best[fam] = {"score": score, "p0": p0_, "d": d_, "sel": sel,
                         "frames": sorted(inl.keys())}

    # --- 组装每族的结果 --------------------------------------------------
    out = {}
    for fam, r in best.items():
        p0, d = r["p0"], r["d"]
        per_frame = {}
        for nm, (err, l) in r["sel"].items():
            per_frame[nm] = {
                "err_px": err,
                "foreshortening": ml.foreshortening(d, cams[nm]),
                "img_vert_deg": _line_angle_to_image_vertical(l["a"], l["b"], l["c"]),
                "length_px": l["length_px"],
                "n_px": l["n_px"],
            }
        rec = {"p0": p0, "d": d, "frames": r["frames"], "per_frame": per_frame,
               "n_frames": len(r["frames"])}
        if ground is not None:
            gp0, gn = ground
            hit = _ground_hit(p0, d, gp0, gn)
            rec["ground_hit"] = None if hit is None else [float(x) for x in hit]
        out[fam] = rec
    return out


# ---------------------------------------------------------------------------
# 点云自洽性:杆点云投回各帧,落在掩码里的比例
# ---------------------------------------------------------------------------
def cloud_mask_consistency(points, cams, mask_dir):
    out = {}
    for nm, cam in cams.items():
        m = load_mask_bool(os.path.join(mask_dir, nm), int(cam["width"]), int(cam["height"]))
        R = np.asarray(cam["rotation"], float)
        C = np.asarray(cam["position"], float)
        q = (points - C) @ R
        front = q[:, 2] > 1e-6
        u = q[:, 0] / np.where(q[:, 2] == 0, 1e-9, q[:, 2]) * cam["fx"] + cam["cx"]
        v = q[:, 1] / np.where(q[:, 2] == 0, 1e-9, q[:, 2]) * cam["fy"] + cam["cy"]
        iu = np.round(u).astype(int)
        iv = np.round(v).astype(int)
        ok = (front & (iu >= 0) & (iu < m.shape[1]) & (iv >= 0) & (iv < m.shape[0]))
        if not ok.any():
            out[nm] = {"n_front": 0, "n_in_mask": 0, "ratio": None}
            continue
        hit = m[iv[ok], iu[ok]]
        out[nm] = {"n_front": int(ok.sum()), "n_in_mask": int(hit.sum()),
                   "ratio": float(hit.mean())}
    return out


# ---------------------------------------------------------------------------
def camera_up_reliability(cams, gn):
    """每个相机的光轴与地面法向的夹角,以及「用相机 up 当重力方向」的误差。

    误差有个漂亮的闭式关系:
        angle(相机光轴, 竖直) = α  ⇒  angle(相机 up, 竖直) = 90° − α
    因为相机 up 和光轴垂直,而「竖直」在垂直于光轴的平面上的投影正好落在
    相机 up 的方向上(无 roll 时)。所以:
        相机几乎**平视**(α≈0)→ camera up ≈ 重力方向,可以用;
        相机**俯视**(α≈90°,即光轴朝下)→ camera up 是水平方向,差 90°,不能用。
    这是「--up camera0 为什么差 50 多度」的根因,必须报出来。
    """
    out = {}
    for nm, cam in cams.items():
        R = np.asarray(cam["rotation"], float)
        axis = R[:, 2]                      # c2w 第三列 = 光轴
        a = float(np.degrees(np.arccos(np.clip(abs(float(axis @ gn)), 0.0, 1.0))))
        up = -R[:, 1]
        out[nm] = {"axis_deg_to_vertical": a,
                   "up_deg_to_vertical": tilt_of(up, gn),
                   "optical_axis": [float(x) for x in axis]}
    return out


def run_fit_line(ply, out_json, up=None, ground_ply=None, cameras=None,
                 ground_inlier_dist=None, bootstrap=400):
    cmd = [sys.executable, os.path.join(HERE, "fit_line.py"), "--ply", ply,
           "--method", "layered", "--layer_count", "8",
           "--layer_mode", "height", "--layer_center", "median",
           "--layer_bootstrap", str(bootstrap), "--json_out", out_json]
    if up:
        cmd += ["--up", up]
    if ground_ply:
        cmd += ["--ground_ply", ground_ply]
    if ground_inlier_dist is not None:
        cmd += ["--ground_inlier_dist", str(ground_inlier_dist)]
    if cameras:
        cmd += ["--cameras_json", cameras]
    subprocess.run(cmd, check=True, capture_output=True)
    with open(out_json) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/polotest")
    ap.add_argument("--work", default="out_poletest")
    ap.add_argument("--ground_inlier_dist", type=float, default=None)
    args = ap.parse_args()

    data = os.path.abspath(args.data)
    work = os.path.abspath(args.work)
    os.makedirs(work, exist_ok=True)
    pole_dir = os.path.join(data, "pole")
    ground_dir = os.path.join(data, "ground")
    pole_ply = os.path.join(pole_dir, "final_cleaned.ply")
    ground_ply = os.path.join(ground_dir, "final_cleaned.ply")
    cams_json = os.path.join(pole_dir, "cameras.json")

    cams = load_cameras(cams_json)
    pole_pts, _, _ = read_ply_points(pole_ply)
    ground_pts, _, _ = read_ply_points(ground_ply)
    print(f"杆点云 {len(pole_pts)} 点 / 地面点云 {len(ground_pts)} 点 / {len(cams)} 帧")

    # ---- ① 点云路线:三种上方向口径 --------------------------------------
    print("[1/3] fit_line.py:三种上方向口径 ...")
    res = {}
    res["camera0"] = run_fit_line(pole_ply, os.path.join(work, "tilt_camera0.json"),
                                  up="camera0", cameras=cams_json)
    res["ground"] = run_fit_line(pole_ply, os.path.join(work, "tilt_ground.json"),
                                  ground_ply=ground_ply, cameras=cams_json,
                                  ground_inlier_dist=args.ground_inlier_dist)
    gp0, gn, gmask = fl.fit_plane(ground_pts, inlier_dist=args.ground_inlier_dist)
    if float(gn @ np.array([0.0, 0.0, 1.0])) < 0:
        gn = -gn
    res["manual"] = run_fit_line(pole_ply, os.path.join(work, "tilt_manual.json"),
                                 up=",".join(f"{x:.6f}" for x in gn), cameras=cams_json)

    # ---- ② 参照系(掩码+位姿,不用深度) -----------------------------------
    print("[2/3] 掩码+位姿(不用深度)→ 杆的 3D 轴 ...")
    ref_all = pole_axis_from_masks(cams, os.path.join(pole_dir, "masks"), ground=(gp0, gn))
    up_cam0 = -np.asarray(cams[list(cams)[0]]["rotation"])[:, 1]
    # 杆脚离地面点云多近?「谁才是杆」的唯一物理判据:杆脚必须落在地面上,
    # 横担的延长线交地面在几百米外。
    from scipy.spatial import cKDTree
    gtree = cKDTree(ground_pts)
    for fam, rec in ref_all.items():
        hit = rec.get("ground_hit")
        rec["ground_hit_dist_to_cloud"] = (
            None if hit is None else float(gtree.query(np.asarray(hit))[0]))
    # 选杆:**电杆立在地面上,与地面法向近似垂直**;横担与地面法向约 60°。
    # ⚠️ 不能用「杆脚离地面点云近」来判:地面点云很大(几十米),几乎任何穿过
    # 地面平面的直线都能在点云里找到落点,这个判据不区分(实测把横担选成了杆)。
    fam_key = None
    if ref_all:
        cands = [(f, r) for f, r in ref_all.items()
                 if tilt_of(r["d"], gn) < 45.0]
        if cands:
            fam_key = max(cands, key=lambda fr: fr[1]["n_frames"])[0]
    ref = ref_all.get(fam_key) if fam_key else None

    # ---- ③ 点云自洽性 + 合成杆验证 ---------------------------------------
    print("[3/3] 点云自洽性 + 合成杆验证 ...")
    consist = cloud_mask_consistency(pole_pts, cams, os.path.join(pole_dir, "masks"))
    syn = None
    if ref is not None:
        rng = np.random.default_rng(0)
        base = ref.get("ground_hit") or ref["p0"]
        p_ref = np.asarray(base, float)
        d_ref = ref["d"]
        e1 = np.cross(d_ref, [0.0, 0.0, 1.0]); e1 /= np.linalg.norm(e1)
        e2 = np.cross(d_ref, e1)
        t = rng.uniform(0.0, 0.45, 4000)
        th = rng.uniform(0.0, 2 * np.pi, 4000)
        rad = 0.008 * np.sqrt(rng.uniform(0.2, 1.0, 4000))
        pts = (p_ref + t[:, None] * d_ref
               + (rad * np.cos(th))[:, None] * e1
               + (rad * np.sin(th))[:, None] * e2)
        pts += rng.normal(0.0, 0.001, pts.shape)
        syn_ply = os.path.join(work, "synthetic_pole.ply")
        write_ply_points(syn_ply, pts)
        syn = {
            "ground": run_fit_line(syn_ply, os.path.join(work, "tilt_syn_ground.json"),
                                   up=",".join(f"{x:.6f}" for x in gn), cameras=cams_json),
            "camera0": run_fit_line(syn_ply, os.path.join(work, "tilt_syn_camera0.json"),
                                    up="camera0", cameras=cams_json),
        }

    # ---- 汇总 ------------------------------------------------------------
    report = {
        "data": data,
        "n_cameras": len(cams),
        "n_pole_points": int(len(pole_pts)),
        "n_ground_points": int(len(ground_pts)),
        "ground_normal": [float(x) for x in gn],
        "ground_inliers": int(gmask.sum()),
        "camera0_up": [float(x) for x in up_cam0],
        "camera_up_reliability": camera_up_reliability(cams, gn),
        "tilt": {k: {"angle_to_vertical_deg": v["up"]["angle_to_vertical_deg"],
                     "angle_to_ground_deg": v["up"]["angle_to_ground_deg"],
                     "source": v["up"]["source"],
                     "n_inliers": v.get("n_inliers"),
                     "inlier_ratio": v.get("inlier_ratio"),
                     "residual_rms": v.get("residual_rms"),
                     "bootstrap_deg": (v.get("layered", {}).get("line", {})
                                       .get("bootstrap", {}).get("angle_median_deg"))}
                 for k, v in res.items()},
        "cloud_mask_consistency": consist,
        "reference_families": {
            fam: {"direction": [float(x) for x in r["d"]],
                  "p0": [float(x) for x in r["p0"]],
                  "frames": r["frames"],
                  "per_frame": r["per_frame"],
                  "ground_hit": r.get("ground_hit"),
                  "ground_hit_dist_to_cloud": r.get("ground_hit_dist_to_cloud"),
                  "tilt_to_ground_deg": tilt_of(r["d"], gn),
                  "tilt_to_camera0_up_deg": tilt_of(r["d"], up_cam0)}
            for fam, r in ref_all.items()},
        "reference_pole_family": fam_key,
        "synthetic": {k: {"angle_to_vertical_deg": v["up"]["angle_to_vertical_deg"],
                          "angle_to_ground_deg": v["up"]["angle_to_ground_deg"]}
                      for k, v in (syn or {}).items()},
    }

    print("\n" + "=" * 78)
    print("杆塔倾斜体检:" + os.path.basename(data))
    print("=" * 78)
    print("上方向候选:")
    print(f"  camera0 上方向 = {np.round(up_cam0, 4)}   与地面法向夹角 {tilt_of(up_cam0, gn):.2f}°")
    print(f"  地面法向(拟合) = {np.round(gn, 4)}   地面内点 {int(gmask.sum())}/{len(ground_pts)}")
    rel = camera_up_reliability(cams, gn)
    print("  每帧:光轴离竖直多远(决定「相机 up 能不能当重力方向」)")
    for nm in sorted(rel):
        r = rel[nm]
        flag = "  ← camera up 不可用" if r["up_deg_to_vertical"] > 20 else ""
        print(f"    {nm:<16} 光轴离竖直 {r['axis_deg_to_vertical']:>5.1f}°   "
              f"相机up离竖直 {r['up_deg_to_vertical']:>5.1f}°{flag}")
    print()
    print(f"{'口径':<26}{'与竖直':>10}{'层线σ':>9}{'内点率':>9}{'与地面法向':>12}")
    for k, v in res.items():
        t = report["tilt"][k]
        print(f"  {k:<24}{t['angle_to_vertical_deg']:>8.2f}°"
              f"{(t['bootstrap_deg'] if t['bootstrap_deg'] is not None else float('nan')):>8.2f}°"
              f"{t['inlier_ratio'] * 100:>8.1f}%{tilt_of(v['line']['direction'], gn):>10.2f}°")
    if ref is not None:
        print(f"  {'【参照】掩码+位姿(无深度)':<22}{tilt_of(ref['d'], gn):>8.2f}°"
              f"{'-':>9}{'-':>9}{tilt_of(ref['d'], gn):>10.2f}°")
    print()
    print("  参照系按笔画族分别拟合(掩码里往往有杆 + 横担):")
    for fam, r in ref_all.items():
        tag = " ← 判定为杆" if fam == fam_key else ""
        print(f"    [{fam}] 一致帧 {r['frames']}  与地面法向 {tilt_of(r['d'], gn):.2f}°  "
              f"与相机0上方向 {tilt_of(r['d'], up_cam0):.2f}°{tag}")
        print(f"        杆脚(轴∩地面) = "
              f"{np.round(r['ground_hit'], 4) if r.get('ground_hit') is not None else None}"
              f"  离地面点云 {r.get('ground_hit_dist_to_cloud')}")
        for nm in sorted(r["per_frame"]):
            pf = r["per_frame"][nm]
            mark = "*" if pf["err_px"] <= 15.0 else " "
            print(f"        {mark}{nm:<16}整段误差 {pf['err_px']:>7.2f}px  "
                  f"笔画竖直 {pf['img_vert_deg']:>5.1f}°  前缩 {pf['foreshortening']:>5.2f}")
    print()
    print("  点云自洽性(杆点云投回各帧,落在杆掩码里的比例):")
    for nm in sorted(cams):
        c = consist[nm]
        print(f"    {nm:<16} 可见 {c['n_front']:>6d} 点   命中掩码 {c['n_in_mask']:>6d}"
              f"   {('%.1f%%' % (100 * c['ratio'])) if c['ratio'] is not None else '  -  '}")
    if syn:
        print()
        print("  合成杆(正确输入)上跑同一个算法:")
        for k, v in syn.items():
            print(f"    {k:<10} 与竖直 {v['up']['angle_to_vertical_deg']:>6.2f}°"
                  f"   与地面法向 {tilt_of(v['line']['direction'], gn):>6.2f}°")
        if ref is not None:
            print(f"    参照轴真值:与地面法向 {tilt_of(ref['d'], gn):.2f}°")
    print()
    with open(os.path.join(work, "report.json"), "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    print(f"报告已写入 {os.path.join(work, 'report.json')}")


if __name__ == "__main__":
    main()
