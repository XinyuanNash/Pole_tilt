#!/usr/bin/env bash
# =============================================================================
# Tilt 容器环境自检:三部分(VGGT-Ω / SAM3 / gsclean)是否都可用。
#
#   bash /tilt/scripts/verify_env.sh          # 轻量(不加载大模型)
#   bash /tilt/scripts/verify_env.sh --full   # 额外真的把 SAM3 权重load 起来
# =============================================================================
set -uo pipefail

FULL=${1:-}

TILT_SRC=${TILT_SRC:-/tilt/src}
if [[ ! -d "$TILT_SRC/gsclean" || ! -d "$TILT_SRC/sam3" || ! -d "$TILT_SRC/vggt" ]]; then
    echo "[tilt] 错误:没有挂载 $TILT_SRC —— 本镜像是纯环境镜像,代码和权重在宿主机上。"
    cat >&2 <<'EOF'

    docker run --rm --gpus all --ipc=host \
      -v /path/to/pole-tilt/src:/tilt/src \
      -v /path/to/pole-tilt/work:/tilt/work \
      tilt:v1 verify

EOF
    exit 3
fi

# 所有小节都把结果打到 stdout,这里统一 tee 到临时文件,
# 结尾按 "FAIL" / "import     :" 计数,避免出现「汇总 PASS=0 但其实全通」的假象。
LOG=$(mktemp -t tilt-verify.XXXXXX)
trap 'rm -f "$LOG"' EXIT
exec > >(tee "$LOG") 2>&1

echo "=== 1. 基础运行时 ==="
python -V 2>&1 | sed 's/^/  /'
python - <<'PY' 2>&1 | sed 's/^/  /'
import torch, numpy
print("torch      :", torch.__version__, "| cuda", torch.version.cuda,
      "| available:", torch.cuda.is_available(),
      "| devices:", torch.cuda.device_count())
if torch.cuda.is_available():
    print("gpu[0]     :", torch.cuda.get_device_name(0))
print("numpy      :", numpy.__version__)
PY

echo
echo "=== 2. VGGT-Ω ==="
python - <<'PY' 2>&1 | sed 's/^/  /'
import os, sys
root = os.environ.get("VGGT_ROOT", "/tilt/src/vggt/vggt-omega")
if root not in sys.path:
    sys.path.insert(0, root)
try:
    from vggt_omega.models import VGGTOmega
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera
    print("import     : vggt_omega OK")
except Exception as e:
    print("import FAIL:", e)
ck = os.environ.get("VGGT_CHECKPOINT", os.path.join(root, "weight", "vggt_omega_1b_512.pt"))
print("checkpoint :", ck, "exists=", os.path.isfile(ck),
      "size=%.2fG" % (os.path.getsize(ck) / 1e9) if os.path.isfile(ck) else "")
PY

echo
echo "=== 3. SAM3 ==="
python - <<'PY' 2>&1 | sed 's/^/  /'
import os, sys
pkg = os.environ.get("SAM3_PKG_PATH", "/tilt/src/sam3")
if pkg not in sys.path:
    sys.path.insert(0, pkg)
try:
    import sam3
    print("import     : sam3 OK", getattr(sam3, "__version__", ""))
except Exception as e:
    print("import FAIL:", e)
ck = os.environ.get("SAM3_CHECKPOINT", os.path.join(pkg, "facebook/sam3/sam3.pt"))
print("checkpoint :", ck, "exists=", os.path.isfile(ck),
      "size=%.2fG" % (os.path.getsize(ck) / 1e9) if os.path.isfile(ck) else "")
bpe = os.environ.get("SAM3_BPE", os.path.join(pkg, "sam3/assets/bpe_simple_vocab_16e6.txt.gz"))
print("bpe        :", bpe, "exists=", os.path.isfile(bpe))
print("兼容软链   : /sam3_xy/sam3_xy/sam3 ->", os.path.realpath("/sam3_xy/sam3_xy/sam3"))
PY

echo
echo "=== 4. gsclean(杆塔倾斜) ==="
cd "${GSCLEAN_HOME:-/tilt/src/gsclean}" 2>/dev/null || cd /tilt/src/gsclean
python - <<'PY' 2>&1 | sed 's/^/  /'
import os, sys
here = os.getcwd()
if here not in sys.path:
    sys.path.insert(0, here)
for mod in ("clean_points", "pointcloud_io", "vggt_npz_source", "fit_line", "mask_line"):
    try:
        __import__(mod)
        print(f"import     : {mod} OK")
    except Exception as e:
        print(f"import FAIL: {mod}: {e}")
for pkg in ("plyfile", "open3d", "cv2", "scipy", "sklearn", "tqdm"):
    try:
        m = __import__(pkg)
        print(f"依赖       : {pkg} OK", getattr(m, "__version__", ""))
    except Exception as e:
        print(f"依赖 缺   : {pkg}: {e}")
PY

echo
echo "=== 5. 服务端口 ==="
python - <<'PY' 2>&1 | sed 's/^/  /'
for mod in ("fastapi", "uvicorn"):
    try:
        m = __import__(mod)
        print(f"{mod:11s}: {getattr(m, '__version__', '?')}")
    except Exception as e:
        print(f"{mod:11s}: 缺失 {e}")
PY

if [[ "$FULL" == "--full" ]]; then
    echo
    echo "=== 6. 全量:真的把 SAM3 权重加载到 GPU ==="
    python - <<'PY' 2>&1 | tail -20 | sed 's/^/  /'
import os, sys
pkg = os.environ.get("SAM3_PKG_PATH", "/tilt/src/sam3")
sys.path.insert(0, pkg)
sys.path.insert(0, os.path.join(pkg, "sam3API"))
try:
    from models import load_models
    load_models()
    print("SAM3 权重加载 OK")
except Exception as e:
    print("SAM3 权重加载 FAIL:", type(e).__name__, e)
    sys.exit(1)
PY
fi

echo
echo "=== 汇总 ==="
NF=$(grep -c 'FAIL' "$LOG" || true)
NR=$(grep -cE '^ *(import|依赖|checkpoint|bpe) +:' "$LOG" || true)
echo "  自检项 $NR,失败 $NF"
[[ "$NF" -eq 0 ]]
