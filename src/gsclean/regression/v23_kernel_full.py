"""V23:207 帧全量 —— 新内核 vs 旧内核(独立对照)。

旧内核那次的输出(慢内核跑出来的)与新内核跑出来的输出应当给出同样的
12 根导线:p0 / direction / t 逐位一致,残差一致(相对差 <1e-6),
并且新内核快一个数量级。

用法:
    python v23_kernel_full.py [旧内核.json] [新内核.json]
默认 /tmp/wires_all_raw.json /tmp/wires_all_new.json
"""
import json
import math
import sys


def load(p):
    return json.load(open(p))


def cmp_wires(x, y, label):
    wx, wy = x["wires"], y["wires"]
    if len(wx) != len(wy):
        print(f"❌ {label}: 导线条数不同 {len(wx)} vs {len(wy)}")
        return False
    ok = True
    worst = {"p0": 0.0, "dir": 0.0, "res": 0.0, "t": 0.0}
    for i, (a, b) in enumerate(zip(wx, wy)):
        if a.get("id") != b.get("id"):
            print(f"  ✗ {label} 导线{i} id 不同")
            ok = False
        pa, pb = a.get("p0"), b.get("p0")
        if pa and pb:
            d = math.dist(pa, pb)
            worst["p0"] = max(worst["p0"], d)
            if d > 1e-6:
                print(f"  ✗ {label} 导线{i} p0 差 {d:.3e} m: {pa} vs {pb}")
                ok = False
        da, db = a.get("direction"), b.get("direction")
        if da and db:
            d = math.dist(da, db)
            worst["dir"] = max(worst["dir"], d)
            if d > 1e-9:
                print(f"  ✗ {label} 导线{i} direction 差 {d:.3e}")
                ok = False
        ta = (a.get("param") or {}).get("t")
        tb = (b.get("param") or {}).get("t")
        if ta is not None and tb is not None:
            worst["t"] = max(worst["t"], abs(ta - tb))
            if abs(ta - tb) > 1e-6:
                print(f"  ✗ {label} 导线{i} t 差 {abs(ta-tb):.3e}: {ta} vs {tb}")
                ok = False
        qa, qb = a.get("quality", {}), b.get("quality", {})
        for k in ("n_views", "median_reproj_px", "max_reproj_px"):
            va, vb = qa.get(k), qb.get(k)
            if va is None or vb is None:
                if va != vb:
                    print(f"  ✗ {label} 导线{i} {k}: {va} vs {vb}")
                    ok = False
                continue
            rel = abs(va - vb) / max(abs(va), 1e-9)
            worst["res"] = max(worst["res"], rel)
            if rel > 1e-6:
                print(f"  ✗ {label} 导线{i} {k}: {va} vs {vb} (相对差 {rel:.2e})")
                ok = False
        # 逐视角
        va, vb = a.get("views") or [], b.get("views") or []
        if len(va) != len(vb):
            print(f"  ✗ {label} 导线{i} 视角数 {len(va)} vs {len(vb)}")
            ok = False
        else:
            for p, q in zip(va, vb):
                if p.get("img_name") != q.get("img_name"):
                    print(f"  ✗ {label} 导线{i} 视角名不同")
                    ok = False
                    break
                if abs(p.get("reproj_px", 0) - q.get("reproj_px", 0)) > 1e-6:
                    print(f"  ✗ {label} 导线{i} {p.get('img_name')} 残差 "
                          f"{p.get('reproj_px')} vs {q.get('reproj_px')}")
                    ok = False
                    break
    print(("✅ " if ok else "❌ ") + f"{label}: {len(wx)} 根导线一致 "
          f"(p0 最大差 {worst['p0']:.2e} m,方向 {worst['dir']:.2e}, "
          f"t {worst['t']:.2e} m,残差相对差 {worst['res']:.2e})")
    return ok


A = load(sys.argv[1] if len(sys.argv) > 1 else "/tmp/wires_all_raw.json")
B = load(sys.argv[2] if len(sys.argv) > 2 else "/tmp/wires_all_new.json")

print("=== V23:207 帧全量,新内核 vs 旧内核(独立对照)===")
r = cmp_wires(A, B, "旧内核 → 新内核")
ra = A["meta"]["runtime_s"]
rb = B["meta"]["runtime_s"]
print(f"  用时: 旧 {ra:.0f} s → 新 {rb:.0f} s  (加速 {ra/max(rb,1e-9):.1f}×)")
print(f"  帧数 {A['meta']['n_frames_used']} / {B['meta']['n_frames_used']}, "
      f"2D 笔画 {A['meta']['n_2d_lines']} / {B['meta']['n_2d_lines']}")
sys.exit(0 if r else 1)
