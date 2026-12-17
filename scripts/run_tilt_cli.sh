#!/usr/bin/env bash
# =============================================================================
# 在 Tilt 容器里跑一次完整的杆塔倾斜角计算。
#
#   SAM3 词表分割 → VGGT 出点云 → pole/ground 两套点云清洗 → 地面定上方向 → 倾斜角
#
# 用法(容器内):
#   bash /tilt/scripts/run_tilt_cli.sh [图片目录] [输出目录] [置信度]
#
#   图片目录   不给就自动找:
#                /tilt/data/pole1/images      (compose 挂了 ../data 的容器)
#                /tilt/src/data/images        (放在 bind mount 里的)
#                当前目录下唯一的 images/ 子目录
#   输出目录   不给就落在 <输出根>/cli-<时间戳>:
#                /tilt/work/tilt_jobs/...     (容器内)
#                宿主机 Tilt/work/tilt_jobs/... (同一份,挂载过去的)
#   置信度     默认 0.15(SAM3 Gradio Advanced 面板的值)
#
# 例:
#   bash /tilt/scripts/run_tilt_cli.sh /tilt/src/data/images /tilt/src/data/output
#   bash /tilt/scripts/run_tilt_cli.sh                      # 全自动找
# =============================================================================
set -euo pipefail

TILT_SRC=${TILT_SRC:-/tilt/src}

# ── 找代码 ────────────────────────────────────────────────────────────────
if [[ ! -d "$TILT_SRC/tilt_api" ]]; then
    for cand in /tilt/src "$PWD" "$(dirname "$(dirname "$(readlink -f "$0")")")/src"; do
        if [[ -d "$cand/tilt_api" ]]; then
            TILT_SRC=$(cd "$cand" && pwd)
            break
        fi
    done
fi
if [[ ! -d "$TILT_SRC/tilt_api" ]]; then
    echo "[tilt] 错误:找不到 tilt_api 包(设 TILT_SRC 指向含 tilt_api/ 的目录)" >&2
    exit 3
fi
export PYTHONPATH="$TILT_SRC:${PYTHONPATH:-}"
cd "$TILT_SRC"

# ── 找词表 ────────────────────────────────────────────────────────────────
find_vocab() {   # $1 = 词表文件名
    local f="$1"
    for cand in \
        "/tilt/wordlists/$f" \
        "$TILT_SRC/wordlists/$f" \
        "$(dirname "$TILT_SRC")/$f" ; do
        if [[ -f "$cand" ]]; then
            echo "$cand"
            return 0
        fi
    done
    return 1
}

POLE_VOCAB=$(find_vocab "Utility Pole.txt") || {
    echo "[tilt] 错误:找不到 pole 词表 'Utility Pole.txt'" >&2
    echo "        查这几个位置:/tilt/wordlists/ $TILT_SRC/wordlists/ $(dirname "$TILT_SRC")/" >&2
    exit 3
}
GROUND_VOCAB=$(find_vocab "ground.txt") || {
    echo "[tilt] 错误:找不到 ground 词表 'ground.txt'" >&2
    exit 3
}

# ── 找输入目录 ────────────────────────────────────────────────────────────
IMAGES_DIR=${1:-}
if [[ -z "$IMAGES_DIR" ]]; then
    for cand in /tilt/data/pole1/images "$TILT_SRC/data/images" "$PWD/images"; do
        if [[ -d "$cand" ]]; then
            IMAGES_DIR="$cand"
            break
        fi
    done
fi
if [[ -z "$IMAGES_DIR" || ! -d "$IMAGES_DIR" ]]; then
    echo "[tilt] 错误:图片目录不存在:${IMAGES_DIR:-<没给>}" >&2
    echo "        用法:bash $0 <图片目录> [输出目录]" >&2
    exit 3
fi

OUT_DIR=${2:-}
if [[ -z "$OUT_DIR" ]]; then
    OUT_ROOT=${TILT_JOBS_ROOT:-/tilt/work/tilt_jobs}
    if [[ ! -d "$OUT_ROOT" ]]; then
        OUT_ROOT="$TILT_SRC/../work/tilt_jobs"
    fi
    mkdir -p "$OUT_ROOT"
    OUT_DIR="$OUT_ROOT/cli-$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "$OUT_DIR"

CONF=${3:-0.15}

# ── 跑 ────────────────────────────────────────────────────────────────────
echo "[tilt] 代码      : $TILT_SRC"
echo "[tilt] pole 词表 : $POLE_VOCAB"
echo "[tilt] ground 词表: $GROUND_VOCAB"
echo "[tilt] 输入图片  : $IMAGES_DIR"
echo "[tilt] 输出目录  : $OUT_DIR"
echo "[tilt] 置信度    : $CONF"
echo

python -m tilt_api.cli \
    --images_dir "$IMAGES_DIR" \
    --out "$OUT_DIR" \
    --confidence "$CONF" \
    --pole_vocab "$POLE_VOCAB" \
    --ground_vocab "$GROUND_VOCAB"

# ── 从结果文件里把角度摘出来 ─────────────────────────────────────────────
# result.json 已按用户口径精简成「只有一个 tilt_block」;全量在 result_full.json。
# 两个文件都按「有就用、没有就退」的方式读,**任何缺字段都不会 traceback** ——
# 旧版脚本烤在镜像里、和宿主机的新代码对不上时,最坏情况也只是少打几行。
RESULT_JSON="$OUT_DIR/result_full.json"
[[ -f "$RESULT_JSON" ]] || RESULT_JSON="$OUT_DIR/result.json"
if [[ -f "$RESULT_JSON" ]]; then
    python - "$RESULT_JSON" <<'PY'
import json, re, sys

path = sys.argv[1]
try:
    with open(path, encoding="utf-8") as fh:
        r = json.load(fh)
except Exception as exc:
    print(f"(读 {path} 失败: {exc})")
    sys.exit(0)

# 精简版里 tilt_block 在顶层;全量版在 fit_line 下面
blk = (r.get("tilt_block")
       or (r.get("fit_line") or {}).get("tilt_block") or "")


def _num(pattern):
    m = re.search(pattern, blk)
    return float(m.group(1)) if m else None


# 优先用结果里的数值字段;没有(精简版)就从 tilt_block 的文本里解析
tilt = r.get("tilt_deg")
if tilt is None:
    tilt = _num(r"与地平面夹角\s*:\s*([0-9.]+)°")
vert = r.get("angle_to_vertical_deg")
if vert is None:
    vert = _num(r"与竖直方向夹角\s*:\s*([0-9.]+)°")

print()
print("=" * 46)
# 倾斜角 = **杆塔与地平面的夹角**(90° = 完全竖直),即 fit_line 的「与地平面夹角」。
if tilt is not None:
    print(f"倾斜角 = {float(tilt):.4f}°  (杆塔与地平面的夹角,90° = 完全竖直)")
else:
    print("倾斜角 = (没取到)")
if vert is not None:
    print(f"杆塔与竖直方向夹角 = {float(vert):.4f}°  (0° = 完全竖直,是倾斜角的补角)")
print()
# 最终结果:原样输出 fit_line 的「--- 倾斜角 ---」段
print(blk.strip() or "(没有取到「--- 倾斜角 ---」段)")
print()
q = r.get("quality") or {}
st = q.get("up_stability") or {}
if st.get("sigma_deg") is not None:
    print(f"上方向稳定性: σ={st['sigma_deg']:.4f}°  p95={st.get('p95_deg', 0):.4f}°")
if r.get("elapsed_sec") is not None:
    print(f"耗时 = {r['elapsed_sec']} s")
print("=" * 46)
PY
fi
