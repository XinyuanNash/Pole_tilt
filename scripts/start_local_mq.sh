#!/usr/bin/env bash
# =============================================================================
# 起一套本地 Redis + RabbitMQ,给 scripts/mq_smoke_test.py 做真 MQ 端到端测试用。
#
#   bash scripts/start_local_mq.sh              # 自动挑一种方式
#   bash scripts/start_local_mq.sh --docker     # 强制用 docker
#   bash scripts/start_local_mq.sh --apt        # 强制用 apt(要 sudo)
#   bash scripts/start_local_mq.sh --print-only # 只打印怎么起,不动手
#
# 起好之后:
#   1) 起 worker(另开一个终端):
#        cd docker && docker-compose up -d tilt-worker
#      (或者直接起交付镜像 hxy-tilt:1.0.0,见 README §6.11.5)
#   2) 跑冒烟测试:
#        docker run --rm --network host \
#          -v .../Tilt/src:/tilt/src -v .../Tilt/scripts:/tilt/scripts \
#          -v .../Tilt/vendor/algorithm_sdk:/tilt/sdk/algorithm_sdk:ro \
#          -v .../Tilt/data:/tilt/data:ro \
#          -v .../Tilt/docker/algorithm.config.local.yaml:/etc/algorithm/config.yaml:ro \
#          tilt:v1-sdk python /tilt/scripts/mq_smoke_test.py
#
# ⚠️ 用**本地**队列名(algorithm_platform.task.pole_tilt_selftest),
#    千万别拿生产队列跑 —— 这个脚本会往队列里投任务。
# =============================================================================
set -euo pipefail

TILT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REDIS_PORT=${REDIS_PORT:-6379}
MQ_PORT=${MQ_PORT:-5672}
MGMT_PORT=${MGMT_PORT:-15672}
MODE=auto
PRINT_ONLY=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --docker)     MODE=docker; shift ;;
        --apt)        MODE=apt; shift ;;
        --print-only) PRINT_ONLY=1; shift ;;
        -h|--help)    sed -n '2,30p' "$0"; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[警告] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[错误] %s\033[0m\n' "$*" >&2; exit 1; }

CFG="$TILT_ROOT/docker/algorithm.config.local.yaml"

write_config() {
    cat > "$CFG" <<EOF
# 本地测试用的配置(由 scripts/start_local_mq.sh 生成)
# ⚠️ 队列名是**专用的测试队列**,别拿去连生产。
redis:
  host: "127.0.0.1"
  port: $REDIS_PORT
  password: null
  db: 0
  socket_timeout: 10

rabbitmq:
  host: "127.0.0.1"
  port: $MQ_PORT
  username: "guest"
  password: "guest"
  virtual_host: "/"
  task_queue: "algorithm_platform.task.pole_tilt_selftest"
  result_queue: "algorithm_platform.task.pole_tilt_selftest.result"
  consumer_tag: "pole_tilt_selftest_worker_01"
  heartbeat: 60
  socket_timeout: 10
  operation_timeout: 30
  publish_timeout: 10

runtime:
  container_name: "pole_tilt_selftest_01"
  health_ttl: 5
  stale_after: 60
EOF
    say "配置已写: $CFG"
}

if (( PRINT_ONLY )); then
    cat <<'EOF'
起本地 broker 的办法(挑一种):

  # A. docker(要能拉镜像)
  docker run -d --name tilt-test-redis -p 6379:6379 redis:7
  docker run -d --name tilt-test-rabbit -p 5672:5672 -p 15672:15672 \
      rabbitmq:3-management
  # 管理界面:http://127.0.0.1:15672  (guest/guest)

  # B. apt(要 sudo;redis 轻,rabbitmq 会带 erlang ~100MB)
  sudo apt-get install -y redis-server rabbitmq-server
  sudo service redis-server start
  sudo service rabbitmq-server start

  # C. 用现成的(开发环境/平台):改 docker/algorithm.config.local.yaml 里的 host

EOF
    exit 0
fi

# ── 挑方式 ────────────────────────────────────────────────────────────────
have_docker() { command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; }
have_sudo()   { sudo -n true >/dev/null 2>&1; }

if [[ "$MODE" == "auto" ]]; then
    if have_docker; then MODE=docker; else MODE=apt; fi
fi

case "$MODE" in
docker)
    have_docker || die "docker 不可用(或者没权限连 daemon)。改用 --apt,或者 --print-only 看别的办法。"
    say "用 docker 起 broker"
    # 镜像拉不到就明说,别装死
    for img in redis:7 rabbitmq:3-management; do
        if ! docker image inspect "$img" >/dev/null 2>&1; then
            say "拉 $img"
            docker pull "$img" || die "拉不动 $img —— 这台机器大概连不上 registry,改用 --apt 或指向现成的 broker"
        fi
    done
    docker rm -f tilt-test-redis tilt-test-rabbit >/dev/null 2>&1 || true
    docker run -d --name tilt-test-redis -p "$REDIS_PORT:6379" redis:7
    docker run -d --name tilt-test-rabbit -p "$MQ_PORT:5672" -p "$MGMT_PORT:15672" \
        rabbitmq:3-management
    say "等 broker 起来"
    for _ in $(seq 1 60); do
        if docker exec tilt-test-redis redis-cli ping 2>/dev/null | grep -q PONG; then break; fi
        sleep 2
    done
    for _ in $(seq 1 60); do
        if docker exec tilt-test-rabbit rabbitmq-diagnostics -q ping 2>/dev/null | grep -q Ping; then break; fi
        sleep 2
    done
    ;;
apt)
    have_sudo || die "apt 方式要 sudo 密码,这条命令是非交互的,跑不了。改用 --print-only 里的办法,或者 sudo -v 先授权。"
    say "用 apt 起 broker"
    sudo apt-get install -y redis-server rabbitmq-server
    sudo service redis-server start
    sudo service rabbitmq-server start
    ;;
*)
    die "未知模式: $MODE"
    ;;

esac

write_config

cat <<EOF

下一步:
  1) 起 worker:
       cd $TILT_ROOT/docker && docker-compose up -d tilt-worker
     (compose 要把 config 指向本地这份:把 docker-compose.yml 里 tilt-worker 的
      volumes 加上 - ./algorithm.config.local.yaml:/etc/algorithm/config.yaml:ro)

  2) 跑冒烟测试:
       docker run --rm --network host \\
         -v $TILT_ROOT/src:/tilt/src \\
         -v $TILT_ROOT/scripts:/tilt/scripts \\
         -v $TILT_ROOT/vendor/algorithm_sdk:/tilt/sdk/algorithm_sdk:ro \\
         -v $TILT_ROOT/data:/tilt/data:ro \\
         -v $CFG:/etc/algorithm/config.yaml:ro \\
         tilt:v1-sdk python /tilt/scripts/mq_smoke_test.py --expect-deg 4.54

  3) 收摊:
       docker rm -f tilt-test-redis tilt-test-rabbit
EOF
