#!/usr/bin/env bash
# =============================================================================
# Tilt 容器入口。
#
# 用法(docker run ... <mode>):
#   shell        交互式 bash(默认)
#   sam3         启动 SAM3 FastAPI 服务 (uvicorn sam3_fastapi:app, :8001)
#   sam3-gradio  启动 SAM3 Gradio UI   (python app.py,            :7860)
#   gsclean      启动 gsclean FastAPI   (uvicorn api.app:app,      :8112)
#   tilt-api     启动倾斜角 API        (uvicorn tilt_api.app:app, :8012)
#   tilt-worker  启动倾斜角 MQ worker  (python -m tilt_api.worker)
#   vggt         跑一次 VGGT-Ω 推理 → predictions.npz
#                (用法: vggt <images_dir> <out_dir> [--image-resolution 512])
#   verify       跑环境自检脚本
#   <其它>       当作命令直接执行
#
# ⚠️ 本镜像是**纯环境镜像**:代码和权重在宿主机 Tilt/src/,必须挂载到 /tilt/src。
#    不挂载时下面会给出明确提示,而不是报一堆 import 错。
# =============================================================================
set -euo pipefail

TILT_SRC=${TILT_SRC:-/tilt/src}

# tilt_api 是 /tilt/src 下的一个包,得让 /tilt/src 本身在 PYTHONPATH 里
# (镜像里原本只放了 sam3 / vggt-omega / sam3API 三个子目录)。
export PYTHONPATH="${TILT_SRC}:${PYTHONPATH:-}"

# 兼容路径:sam3API 里有写死的 /sam3_xy/sam3_xy/sam3/... ,用软链接兜住,
# 这样即使宿主机把 /tilt/src 覆盖挂载,原始代码一行都不用改。
mkdir -p /sam3_xy/sam3_xy
ln -sfn "$TILT_SRC/sam3" /sam3_xy/sam3_xy/sam3
ln -sfn "$TILT_SRC/vggt" /vggt
ln -sfn "$TILT_SRC/gsclean" /gsclean
mkdir -p /tilt/work

# 挂载检查
MOUNT_HINT='
本镜像是纯环境镜像,代码和权重不在镜像里,需要挂载宿主机的 Tilt/src:

    docker run --rm -it --gpus all --ipc=host \
      -v /path/to/pole-tilt/src:/tilt/src \
      -v /path/to/pole-tilt/work:/tilt/work \
      tilt:v1 <mode>

或者直接用 compose(已经配好挂载):
    cd /path/to/pole-tilt/docker && docker-compose up -d
'
need_src() {
    if [[ ! -d "$TILT_SRC/gsclean" || ! -d "$TILT_SRC/sam3" || ! -d "$TILT_SRC/vggt" ]]; then
        echo "[tilt] 错误:没有挂载 $TILT_SRC" >&2
        echo "$MOUNT_HINT" >&2
        exit 3
    fi
}

MODE=${1:-shell}
shift || true

case "$MODE" in
    shell|bash|sh)
        [[ -d "$TILT_SRC/gsclean" ]] || echo "[tilt] 提示:未挂载 $TILT_SRC,容器里只有环境"$'\n'"$MOUNT_HINT" >&2
        exec bash "$@"
        ;;
    sam3)
        need_src
        cd "$TILT_SRC/sam3/sam3API"
        exec uvicorn sam3_fastapi:app --host 0.0.0.0 --port "${SAM3_PORT:-8001}"
        ;;
    sam3-gradio)
        need_src
        cd "$TILT_SRC/sam3/sam3API"
        # app.py 默认绑 8004,但 compose 把 7860 映射出来了 —— 对齐成 7860
        export GRADIO_SERVER_PORT="${GRADIO_SERVER_PORT:-7860}"
        exec python app.py
        ;;
    gsclean)
        need_src
        cd "$TILT_SRC/gsclean"
        exec uvicorn api.app:app --host 0.0.0.0 --port "${GSCLEAN_PORT:-8112}"
        ;;
    tilt-api)
        need_src
        cd "$TILT_SRC"
        exec uvicorn tilt_api.app:app --host 0.0.0.0 --port "${TILT_API_PORT:-8012}"
        ;;
    tilt-worker)
        # 杆塔倾斜角 MQ worker:消费算法平台的任务队列,结果投回结果队列。
        # 配置(Redis/RabbitMQ)由平台挂在 /etc/algorithm/config.yaml。
        need_src
        cd "$TILT_SRC"
        exec python -m tilt_api.worker
        ;;
    vggt)
        need_src
        cd "$TILT_SRC/vggt/vggt-omega"
        # run_vggt_npz.py 是**客户端**:真正的推理在常驻的 vggt_server.py 里
        # (权重只加载一次,见 Tilt/README.md §6.7.1)。想绕开服务跑一次加 --in-process。
        exec python /tilt/scripts/run_vggt_npz.py "$@"
        ;;
    verify)
        exec bash /tilt/scripts/verify_env.sh
        ;;
    *)
        exec "$MODE" "$@"
        ;;
esac
