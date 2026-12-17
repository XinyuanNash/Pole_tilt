"""V24:外壳分量 与 线路线导线 的几何关系(为什么两条路线对不上)。

问题:两条路线给的净空差很多。是「外壳算错了」还是「外壳根本不是同一根线」?
查两件事:
  1) 每个外壳分量的轴线离最近的导线有多远?(外壳分量到底对应哪根线)
  2) 每根导线离外壳点云有多远?(导线是不是被埋在外壳里面)

用法:
    python v24_hull_vs_wires.py [wires.json] [clearance_hull.json] [hull.npz]
默认 /tmp/wires_all_new.json /tmp/clearance_hull.json /tmp/cable_hull_v4c.npz
"""
import json
import sys

import numpy as np
from scipy.spatial import cKDTree


def perp_to_line(p, p0, d):
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    v = np.asarray(p, float) - np.asarray(p0, float)
    return float(np.linalg.norm(v - (v @ d) * d))


W = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "/tmp/wires_all_new.json"))
H = json.load(open(sys.argv[2] if len(sys.argv) > 2 else "/tmp/clearance_hull.json"))
z = np.load(sys.argv[3] if len(sys.argv) > 3 else "/tmp/cable_hull_v4c.npz",
            allow_pickle=True)
pts, lab = z["pts"], z["label"]

wires = W["wires"]
comps = H["wires"]

# 主分量 = 点数最多的那个(它的 label 就是 hull 的 label 编号)
big_label = int(np.bincount(lab).argmax())

print("=== 1) 外壳分量 ↔ 最近的导线 ===")
for h in comps:
    hp = np.asarray(h["p0"], float)
    hd = np.asarray(h["direction"], float)
    best = None
    for w in wires:
        d = perp_to_line(hp, w["p0"], w["direction"])
        if best is None or d < best[0]:
            best = (d, w)
    d, w = best
    print(f"  分量 {h['id']:>5} ({h['clearance']['n_points']:>7} 点, 半径 "
          f"{h['clearance']['hull_radius_m']:.3f} m, {h['clearance']['status']:<8}) "
          f"→ 最近的导线 {w['id']:>2}: 轴线垂距 {d:.2f} m")

print("\n=== 2) 导线 → 外壳点云(含主分量)===")
kd = cKDTree(pts)
for w in wires:
    p0 = np.asarray(w["p0"], float)
    dvec = np.asarray(w["direction"], float)
    dvec = dvec / np.linalg.norm(dvec)
    ts = np.linspace(-3, 3, 13)
    seg = p0[None, :] + ts[:, None] * dvec[None, :]
    dist, idx = kd.query(seg, k=1)
    near_idx = idx[np.abs(dist - dist.min()) < 0.5]
    frac_big = float(np.mean(lab[near_idx] == big_label)) if len(near_idx) else 0.0
    print(f"  导线 {w['id']:>2}: 到外壳点云最近 {dist.min():.3f} m, "
          f"中位 {np.median(dist):.3f} m, 最大 {dist.max():.3f} m "
          f"(最近那圈点落在主分量里: {frac_big:.0%})")

print(f"\n=== 3) 主分量(label {big_label})有多大、多粗 ===")
sel = pts[lab == big_label]
cen = sel.mean(0)
_u, s, vt = np.linalg.svd(sel - cen, full_matrices=False)
print(f"  {len(sel)} 点,PCA 展布 {np.round(s/np.sqrt(len(sel)),3)} m, "
      f"轴 {np.round(vt[0],4)}")
for zc in (-1, -2, -3, -4, -6, -10, -14):
    m = np.abs(sel[:, 2] - zc) < 0.5
    if m.sum() > 30:
        print(f"    z={zc:>3} m: {m.sum():>7} 点, x {sel[m][:,0].min():6.2f}..{sel[m][:,0].max():5.2f}, "
              f"y {sel[m][:,1].min():7.2f}..{sel[m][:,1].max():6.2f}")
