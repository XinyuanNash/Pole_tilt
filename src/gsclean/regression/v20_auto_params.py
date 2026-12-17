"""V20:自动参数 vs 手调基线 —— 比的是**几何上的线**,不是下标。

为什么不能逐字段比:同一根物理线会被检出两次(基线 wire0 与 wire4 相距
0.12 m —— 相机运动与线平行,视差弱,深度本来就不确定)。哪一根先被抽走
取决于打分,而打分取决于 t 网格的分辨率(自动 t_max=94 m 的网格比手调 400 m
的**更细**,于是 argmax 落在另一个几乎等价的解上)。所以「下标顺序」会变,
但「几何上的线集合」不应该变 —— 这才是要看的东西。

用法:
    python v20_auto_params.py [基线.json 全自动.json 只t_max.json 只depth_tol.json]
默认 /tmp/wires_v6.json /tmp/wires_v6_auto.json /tmp/wires_v6_tauto.json /tmp/wires_v6_dauto.json
"""
import json
import sys

import numpy as np


def load(p):
    return json.load(open(p))


def perp_dist(p, p0, d):
    d = np.asarray(d, float)
    d = d / np.linalg.norm(d)
    v = np.asarray(p, float) - np.asarray(p0, float)
    along = float(v @ d)
    return float(np.linalg.norm(v - along * d)), along


def compare(a_path, b_path, label):
    A, B = load(a_path), load(b_path)
    wa, wb = A["wires"], B["wires"]
    print(f"\n--- {label} ---")
    print(f"  A: {len(wa)} 根   B: {len(wb)} 根")
    used = set()
    n_ok = 0
    worst_perp = 0.0
    worst_along = 0.0
    for i, a in enumerate(wa):
        pa, da = a["p0"], a["direction"]
        best = None
        for j, b in enumerate(wb):
            if j in used:
                continue
            perp, along = perp_dist(pa, b["p0"], b["direction"])
            score = perp + 0.02 * abs(along)      # 垂距为主,沿线偏移只作次要项
            if best is None or score < best[0]:
                best = (score, j, perp, along, b)
        if best is None:
            print(f"  导线 {i}: B 里没有候选")
            continue
        _s, j, perp, along, b = best
        used.add(j)
        qa, qb = a["quality"], b["quality"]
        ra = qa.get("median_reproj_px")
        rb = qb.get("median_reproj_px")
        dres = abs(ra - rb) if (ra is not None and rb is not None) else None
        flag = "✅" if perp < 0.15 else ("⚠️ " if perp < 0.5 else "❌")
        if perp < 0.15:
            n_ok += 1
        worst_perp = max(worst_perp, perp)
        worst_along = max(worst_along, abs(along))
        print(f"  {flag} A{i:>2} ↔ B{j:>2}: 垂距 {perp:7.3f} m  沿线偏移 "
              f"{along:+7.2f} m  残差中位 {ra:.3f} → {rb:.3f} "
              f"(Δ{dres:.3f} px)  视角 {qa.get('n_views')} → {qb.get('n_views')}")
    print(f"  ⇒ 垂距 <0.15 m 的匹配: {n_ok}/{len(wa)}"
          f"  (最大垂距 {worst_perp:.3f} m,最大沿线偏移 {worst_along:.2f} m)")
    return n_ok == len(wa)


base = sys.argv[1] if len(sys.argv) > 1 else "/tmp/wires_v6.json"
auto = sys.argv[2] if len(sys.argv) > 2 else "/tmp/wires_v6_auto.json"
tauto = sys.argv[3] if len(sys.argv) > 3 else "/tmp/wires_v6_tauto.json"
dauto = sys.argv[4] if len(sys.argv) > 4 else "/tmp/wires_v6_dauto.json"

print("=== V20:自动参数 vs 手调基线 ===")
r1 = compare(base, auto,
             "手调(NS, t_max=400, depth_tol=0.25) → 全自动(TRAJ, t_max=auto, depth_tol=auto)")
r2 = compare(base, tauto, "手调 → 只开 t_max auto")
r3 = compare(base, dauto, "手调 → 只开 depth_tol auto")

print("\n=== 结论 ===")
print(f"  只开 depth_tol auto 几何一致: {'✅' if r3 else '❌'}")
print(f"  t_max auto 几何一致:        {'✅' if r2 else '❌'}")
print(f"  全自动几何一致:              {'✅' if r1 else '❌'}")
sys.exit(0 if (r1 and r2 and r3) else 1)
