"""V18/V19:两条路线(线路线 vs 点云路线)逐根导线对比。

线路线  = fit_cable_3d.py + cable_clearance.py --wires
          (方向族 + 1 自由度扫描 → 一根 3D 直线 → 观测段 → 点-段距离)
点云路线 = cable_hull.py + cable_clearance.py --hull_points
          (掩码 → 多视角一致的合成点云 → 点-点距离)

V18:逐根导线两条路线的净空之差 < 0.15 m,或 status 相同
V19:穿过树的导线(partial/embedded)两条路线都判 0

用法:
    python v18_routes.py [线路线.json] [点云路线.json]
默认 /tmp/clearance_all.json /tmp/clearance_hull.json
"""
import json
import sys

import numpy as np


def load(p):
    return json.load(open(p))


def seg_dist(p, A, B):
    """点到线段 AB 的距离。"""
    AB = B - A
    den = float(AB @ AB)
    if den < 1e-12:
        return float(np.linalg.norm(np.asarray(p) - A))
    s = float((np.asarray(p) - A) @ AB) / den
    s = min(max(s, 0.0), 1.0)
    return float(np.linalg.norm(np.asarray(p) - (A + s * AB)))


LINE = load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/clearance_all.json")
HULL = load(sys.argv[2] if len(sys.argv) > 2 else "/tmp/clearance_hull.json")

lw = LINE["wires"]
hw = HULL["wires"]
print(f"线路线: {len(lw)} 根导线   点云路线: {len(hw)} 个外壳分量")
print(f"点云路线汇总: {json.dumps(HULL['summary'], ensure_ascii=False)}")

n_deg = sum(1 for h in hw if h.get("quality", {}).get("degenerate"))
print(f"外壳退化分量: {n_deg}/{len(hw)}\n")

# --- 匹配:线路线的每根导线 → 最近的外壳分量轴线 ----------------------
used = set()
pairs = []
for w in lw:
    p0 = np.asarray(w["p0"], float)
    best = None
    for j, h in enumerate(hw):
        if j in used:
            continue
        A = np.asarray(h["p0"], float)
        B = A + np.asarray(h["direction"], float) * h["clearance"]["hull_length_m"]
        d = seg_dist(p0, A, B)
        if best is None or d < best[0]:
            best = (d, j)
    if best is None:
        continue
    used.add(best[1])
    pairs.append((w, hw[best[1]], best[0]))

n_ok = n_same = 0
n_zero_both = 0
print(f"{'导线':>4} {'线路线':<9} {'值':>8} | {'外壳':<9} {'值':>8} {'下界':>8} "
      f"{'半径':>6} {'形状':<6} {'匹配距':>7}")
for w, h, dm in pairs:
    c1 = w["clearance"]
    c2 = h["clearance"]
    v1 = c1["value_m"]
    v2 = c2["value_m"]
    same = (c1["status"] == c2["status"])
    n_same += int(same)
    if v1 is not None and v2 is not None:
        diff = abs(v1 - v2)
        if diff < 0.15:
            n_ok += 1
    if (c1["status"] in ("partial", "embedded")
            and c2["status"] in ("partial", "embedded")
            and c1["value_m"] == 0.0 and c2["value_m"] == 0.0):
        n_zero_both += 1
    print(f"{w['id']:>4} {c1['status']:<9} {str(v1):>8} | {c2['status']:<9} "
          f"{str(v2):>8} {str(c2['hull_lower_bound_m']):>8} "
          f"{c2['hull_radius_m']:>6.2f} {str(h['quality']['shape']):<6} "
          f"{dm:>7.2f}")

n_diff = [(w, h) for w, h, _ in pairs
          if w["clearance"]["value_m"] is not None
          and h["clearance"]["value_m"] is not None
          and abs(w["clearance"]["value_m"] - h["clearance"]["value_m"]) >= 0.15]
print(f"\nV18 净空一致(<0.15 m 或 status 相同): "
      f"值一致 {n_ok},status 相同 {n_same},共 {len(pairs)} 根")
print(f"V19 两条路线都判 0(partial/embedded): {n_zero_both}/{len(pairs)}")
print(f"差异 ≥0.15 m 的导线: {[w['id'] for w, h in n_diff]}")
for w, h in n_diff:
    print(f"   导线 {w['id']}: 线路线 {w['clearance']['value_m']} "
          f"({w['clearance']['status']}) vs 外壳 {h['clearance']['value_m']} "
          f"({h['clearance']['status']}) 下界 {h['clearance']['hull_lower_bound_m']} "
          f"半径 {h['clearance']['hull_radius_m']:.2f} m")

sys.exit(0)
