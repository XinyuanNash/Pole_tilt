#!/usr/bin/env bash
# 回归脚本:把 V13~V24 的检查跑一遍(能自动生成的就自动生成)。
#
#   bash regression/run_all.sh            # 全跑(207 帧那条线约 10 分钟)
#   bash regression/run_all.sh quick      # 只跑 26 帧那几项(约 3 分钟)
#
# 环境变量:
#   PY   python 解释器(默认用 3dgs 环境)
#   OUT  产物目录(默认 /tmp/gsclean_reg)
set -euo pipefail

PY="${PY:-/home/hxy/3dgs/miniconda3/envs/3dgs/bin/python}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
cd "$ROOT"

OUT="${OUT:-/tmp/gsclean_reg}"
mkdir -p "$OUT"

CAM=out_cable/cameras.json
MASKS=data/cabletest/cable_masks
TREE=out_cable/tree/first_cleaned.ply
CACHE_ALL="$OUT/lines_all.json"      # 207 帧的 2D 笔画缓存
CACHE_26="$OUT/lines_f8.json"        # 每 8 帧取一帧(26 帧)的缓存

echo "=== 0) 数据是否齐全 ==="
for f in "$CAM" "$TREE"; do
    [ -e "$f" ] || { echo "缺少 $f —— 先跑 colmap_enu / clean_gs"; exit 1; }
done
ls "$MASKS" >/dev/null

echo "=== 0b) V1~V4:mask_line 代数正确性(纯合成,几秒) ==="
$PY regression/v01_mask_line.py

echo "=== 1) 26 帧基线(手调参数) ==="
$PY fit_cable_3d.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --frame_step 8 --cache_2d "$CACHE_26" \
    --estimate_dirs "NS=0,1,0" --t_max 400 --depth_tol 0.25 \
    --json_out "$OUT/wires_v6.json"

echo "=== 2) 26 帧 全自动 / 只 t_max / 只 depth_tol ==="
$PY fit_cable_3d.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --frame_step 8 --cache_2d "$CACHE_26" \
    --estimate_dirs auto --t_max auto --depth_tol auto \
    --json_out "$OUT/wires_v6_auto.json"
$PY fit_cable_3d.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --frame_step 8 --cache_2d "$CACHE_26" \
    --estimate_dirs "NS=0,1,0" --t_max auto --depth_tol 0.25 \
    --json_out "$OUT/wires_v6_tauto.json"
$PY fit_cable_3d.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --frame_step 8 --cache_2d "$CACHE_26" \
    --estimate_dirs "NS=0,1,0" --t_max 400 --depth_tol auto \
    --json_out "$OUT/wires_v6_dauto.json"

echo "=== 3) V20:自动参数 vs 手调(几何一致?) ==="
$PY regression/v20_auto_params.py "$OUT/wires_v6.json" "$OUT/wires_v6_auto.json" \
    "$OUT/wires_v6_tauto.json" "$OUT/wires_v6_dauto.json"

if [ "${1:-full}" = "quick" ]; then
    echo "=== quick 模式:到此为止 ==="
    exit 0
fi

echo "=== 4) 207 帧全量(新内核,约 9 分钟) ==="
$PY fit_cable_3d.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --cache_2d "$CACHE_ALL" \
    --estimate_dirs "NS=0,1,0" --t_max 400 --depth_tol 0.25 \
    --json_out "$OUT/wires_all_new.json"

echo "=== 4b) 207 帧全量(全自动参数,再约 9 分钟) ==="
$PY fit_cable_3d.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --cache_2d "$CACHE_ALL" \
    --estimate_dirs auto --t_max auto --depth_tol auto \
    --json_out "$OUT/wires_all_auto.json"

echo "=== 4c) V20/V25:手调 vs 全自动(207 帧) ==="
$PY regression/v20_auto_params.py "$OUT/wires_all_new.json" \
    "$OUT/wires_all_auto.json" "$OUT/wires_all_auto.json" "$OUT/wires_all_auto.json" \
    || echo "  (自动参数与手调基线不完全一致 —— 见 README「Automatic parameters」)"

echo "=== 5) 净空(线路线) ==="
$PY cable_clearance.py --wires "$OUT/wires_all_new.json" --tree_ply "$TREE" \
    --cameras "$CAM" --cable_masks "$MASKS" --json_out "$OUT/clearance_all.json"

echo "=== 5b) V26:汇总的最小净空口径(必须把穿树的 0 算进去) ==="
$PY regression/v26_summary_min.py "$OUT/clearance_all.json"

echo "=== 6) 视觉外壳(路线 B) ==="
$PY cable_hull.py --cameras "$CAM" --masks "$MASKS" --tree_ply "$TREE" \
    --cache_2d "$CACHE_ALL" --out "$OUT/cable_hull.npz" \
    --json_out "$OUT/cable_hull.json"

echo "=== 7) 净空(点云路线) ==="
$PY cable_clearance.py --hull_points "$OUT/cable_hull.npz" --tree_ply "$TREE" \
    --cameras "$CAM" --cable_masks "$MASKS" --json_out "$OUT/clearance_hull.json"

echo "=== 8) V18/V19:两条路线对比 ==="
$PY regression/v18_routes.py "$OUT/clearance_all.json" "$OUT/clearance_hull.json"

echo "=== 9) V24:外壳分量 ↔ 导线 ==="
$PY regression/v24_hull_vs_wires.py "$OUT/wires_all_new.json" \
    "$OUT/clearance_hull.json" "$OUT/cable_hull.npz"

if [ -e "$OUT/wires_all_raw.json" ]; then
    REF="$OUT/wires_all_raw.json"
elif [ -e /tmp/wires_all_raw.json ]; then
    REF=/tmp/wires_all_raw.json
else
    REF=""
fi
if [ -n "$REF" ]; then
    echo "=== 10) V23:新内核 vs 旧内核(207 帧) ==="
    $PY regression/v23_kernel_full.py "$REF" "$OUT/wires_all_new.json"
else
    echo "=== 10) V23 跳过:没有旧内核的对照产物 ==="
    echo "     (旧内核已经被重写掉了,仓库里没有旧实现;这个对照只能靠当初留下的"
    echo "      wires_all_raw.json。要重跑 V23,把它放到 $OUT/ 即可)"
fi

echo
echo "全部跑完,产物在 $OUT"
