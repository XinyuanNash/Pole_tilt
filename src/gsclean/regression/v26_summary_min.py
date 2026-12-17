"""V26:汇总的最小净空**必须**把「穿过树」的 0 算进去。

坑:如果只在 status=="free" 的线里取最小值,一根扎进树冠的线(净空 0)会被跳过,
汇总就会报出「0.0125 m,还有间隙」这种**误导性**的数。
所以 summary 必须同时给出:
    min_clearance_m       = 场景最小净空(所有有数值的线,含 0)
    min_free_clearance_m  = 只算没穿树的线(诊断用)

用法:
    python v26_summary_min.py [clearance.json]
默认 /tmp/clearance_all.json
"""
import json
import sys

p = sys.argv[1] if len(sys.argv) > 1 else "/tmp/clearance_all.json"
d = json.load(open(p))
wires = d["wires"]
s = d["summary"]

vals = [w["clearance"]["value_m"] for w in wires
        if w["clearance"]["value_m"] is not None]
free = [w["clearance"]["value_m"] for w in wires
        if w["clearance"]["status"] == "free"
        and w["clearance"]["value_m"] is not None]
n_touch = sum(1 for w in wires
               if w["clearance"]["status"] in ("partial", "embedded"))

print(f"=== V26:汇总最小净空的口径 ===")
print(f"  文件: {p}")
print(f"  导线 {s['n_wires']} 根: embedded={s['n_embedded']} "
      f"partial={s['n_partial']} free={s['n_free']} unknown={s['n_unknown']}")
print(f"  穿过树的线: {n_touch}")
print(f"  summary.min_clearance_m      = {s.get('min_clearance_m')}"
      f"   (应为 {min(vals) if vals else None})")
print(f"  summary.min_free_clearance_m = {s.get('min_free_clearance_m')}"
      f"   (应为 {min(free) if free else None})")

ok = True
if vals and s.get("min_clearance_m") != min(vals):
    print("  ❌ min_clearance_m 没有把穿树的 0 算进去")
    ok = False
if (free and s.get("min_free_clearance_m") != min(free)) or \
        (not free and s.get("min_free_clearance_m") is not None):
    print("  ❌ min_free_clearance_m 与 free 线对不上")
    ok = False
if n_touch and s.get("min_clearance_m") != 0.0:
    print("  ⚠️  有线穿过树,但 min_clearance_m 不为 0 —— 汇总口径错了")
    ok = False
if n_touch == 0 and s.get("min_clearance_m") == 0.0:
    print("  ⚠️  没有线穿树,min_clearance_m 却是 0")
    ok = False

print(("✅ " if ok else "❌ ") + "V26")
sys.exit(0 if ok else 1)
