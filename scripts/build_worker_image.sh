#!/usr/bin/env bash
# =============================================================================
# 构建交付给算法平台的杆塔倾斜角 worker 镜像。
#
#   用法:
#     bash scripts/build_worker_image.sh                 # 默认 hxy-tilt:1.0.0
#     bash scripts/build_worker_image.sh --tag hxy-tilt:1.0.1
#     bash scripts/build_worker_image.sh --dry-run       # 只打印要做什么
#
# ── 为什么要有这个脚本(而不是直接 docker build)──────────────────────────────
# 1) worker 镜像要把 src/(8.3G 代码+权重)烤进镜像,但仓库根目录的 .dockerignore
#    排除掉了 src/(tilt:v1 是「纯环境镜像」,靠运行时 bind mount)。
# 2) docker 的 legacy builder(**本机 docker 24.0.2 只有这个,没装 buildx**)
#    只认「构建上下文根目录」的 .dockerignore,无视 <dockerfile>.dockerignore。
#
# 解法:**用另一个目录当构建上下文**,不去动仓库里的 .dockerignore。
#   上下文目录默认 <Tilt 的上一级>/.tilt-worker-ctx,里面是:
#       src/ scripts/ vendor/ docker/ README.md MANIFEST.md   ← 全部**硬链接**
#       Dockerfile                ← docker/Dockerfile.worker 的副本
#       .dockerignore            ← docker/Dockerfile.worker.dockerignore 的副本
#   硬链接(`cp -al`)不占额外磁盘(8.3G 的 src 只多几个 inode),
#   也**不改仓库里的任何文件**。软链接不行 —— docker 打包上下文时不跟随软链接,
#   镜像里会变成断链。
#
# ⚠️ 上下文目录是**派生物**,可以随时删。脚本不删它(删目录这种动作留给人做),
#    每次构建都用 `cp -al` 覆盖一遍;如果担心残留旧文件,删掉重建即可:
#        rm -rf ../.tilt-worker-ctx
# =============================================================================
set -euo pipefail

TILT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TILT_ROOT"

TAG="hxy-tilt:1.0.0"
DOCKERFILE="docker/Dockerfile.worker"
IGNORE_FILE="docker/Dockerfile.worker.dockerignore"
# 上下文目录必须和 Tilt/ 同一块盘(硬链接要求),默认放在 Tilt 的上一级。
CTX="${TILT_WORKER_CTX:-$(dirname "$TILT_ROOT")/.tilt-worker-ctx}"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tag)        TAG="$2"; shift 2 ;;
        --dockerfile) DOCKERFILE="$2"; shift 2 ;;
        --ctx)        CTX="$2"; shift 2 ;;
        --dry-run)    DRY_RUN=1; shift ;;
        -h|--help)    sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "未知参数: $1" >&2; exit 2 ;;
    esac
done

say()  { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[1;33m[警告] %s\033[0m\n' "$*"; }
die()  { printf '\033[1;31m[错误] %s\033[0m\n' "$*" >&2; exit 1; }

[[ -f "$DOCKERFILE" ]]  || die "找不到 $DOCKERFILE"
[[ -f "$IGNORE_FILE" ]] || die "找不到 $IGNORE_FILE"

# ── 磁盘 ────────────────────────────────────────────────────────────────────
# 镜像约 28G,构建上下文约 8.3G,得先看看 docker root 放不放得下。
DOCKER_ROOT=$(docker info --format '{{.DockerRootDir}}' 2>/dev/null || echo /var/lib/docker)
AVAIL_GB=$(df -BG --output=avail "$DOCKER_ROOT" 2>/dev/null | tail -1 | tr -dc '0-9')
[[ -n "$AVAIL_GB" ]] || AVAIL_GB=0
say "docker root: $DOCKER_ROOT(可用 ${AVAIL_GB}G)"
if (( AVAIL_GB < 45 )); then
    die "磁盘不够:至少要 45G(镜像 28G + 上下文 8.3G + 临时层),只剩 ${AVAIL_GB}G"
fi

# ── SDK 是不是最新的 ───────────────────────────────────────────────────────
# vendor/algorithm_sdk 是拷进镜像的,改了 SDK 本体忘了同步,镜像里就是旧代码。
if [[ -x "$TILT_ROOT/scripts/sync_sdk.sh" ]]; then
    say "同步 algorithm_sdk → vendor/"
    bash "$TILT_ROOT/scripts/sync_sdk.sh" >/dev/null || die "sync_sdk.sh 失败"
    printf '  vendor/algorithm_sdk 版本: %s\n' "$(cat "$TILT_ROOT/vendor/algorithm_sdk/VERSION" 2>/dev/null || echo '?')"
fi

# ── 组装构建上下文(硬链接,不改仓库里的任何文件)────────────────────────────
say "准备构建上下文: $CTX"
if [[ "$CTX" == "$TILT_ROOT" ]]; then
    die "上下文目录不能就是 Tilt/ 本身(那会撞上仓库里的 .dockerignore)"
fi
mkdir -p "$CTX"

# 把一个目录**硬链接**到上下文里。`cp -al` 不占额外磁盘。
#
# ⚠️ 必须带 `--remove-destination`:源文件被改写后 inode 会变,而上下文里
#    还留着指向**旧 inode** 的硬链接,`cp -al` 会报「文件已存在」直接失败
#    (或者更糟:老文件留在上下文里,镜像烤进的是旧代码)。
# src/ 下面要逐个子目录拷:src/data 是 root 拥有的历史测试产物,
# 硬链接会被内核拒(protected_hardlinks),而且它本来也不进镜像。
link_tree() {
    local src="$1" dst="$2" name item
    mkdir -p "$dst"
    while IFS= read -r -d '' item; do
        name="${item#./}"
        if [[ -d "$src/$name" ]]; then
            mkdir -p "$dst/$name"
            cp -al --remove-destination "$src/$name/." "$dst/$name/"
        else
            cp -al --remove-destination "$src/$name" "$dst/$name"
        fi
    done < <(cd "$src" && find . -mindepth 1 -maxdepth 1 -print0)
}

mkdir -p "$CTX/src"
while IFS= read -r -d '' item; do
    name="${item#./}"
    if [[ "$name" == "data" ]]; then
        warn "跳过 src/data(root 拥有的历史测试产物,6.1G,本来也不进镜像)"
        continue
    fi
    if [[ -d "$TILT_ROOT/src/$name" ]]; then
        mkdir -p "$CTX/src/$name"
        cp -al --remove-destination "$TILT_ROOT/src/$name/." "$CTX/src/$name/"
    else
        cp -al --remove-destination "$TILT_ROOT/src/$name" "$CTX/src/$name"
    fi
done < <(cd "$TILT_ROOT/src" && find . -mindepth 1 -maxdepth 1 -print0)

for entry in scripts vendor docker; do
    [[ -e "$TILT_ROOT/$entry" ]] || continue
    link_tree "$TILT_ROOT/$entry" "$CTX/$entry"
done
for file in README.md MANIFEST.md; do
    [[ -f "$TILT_ROOT/$file" ]] && cp -al --remove-destination "$TILT_ROOT/$file" "$CTX/$file"
done
cp "$TILT_ROOT/$DOCKERFILE" "$CTX/Dockerfile"
cp "$TILT_ROOT/$IGNORE_FILE" "$CTX/.dockerignore"
printf '  上下文大小(硬链接,实际占用≈0): %s\n' "$(du -sh "$CTX" 2>/dev/null | cut -f1)"

if (( DRY_RUN )); then
    say "dry-run"
    echo "  docker build -f $CTX/Dockerfile -t $TAG $CTX"
    exit 0
fi

say "开始构建(COPY src/ 那一步最慢,8.3G)"
docker build -f "$CTX/Dockerfile" -t "$TAG" "$CTX"

say "构建完成: $TAG"
docker images "$TAG" --format '  {{.Repository}}:{{.Tag}}  {{.Size}}'

cat <<'EOF'

下一步:
  1) 导出给平台:
       docker save hxy-tilt:1.0.0 | zstd -T0 -o hxy-tilt-1.0.0.tar.zst
     (平台侧: zstd -d < hxy-tilt-1.0.0.tar.zst | docker load)
  2) 平台侧挂 config.yaml 启动:
       docker run -d --gpus all --ipc=host \
         -v /etc/algorithm/config.yaml:/etc/algorithm/config.yaml:ro \
         -v /var/log/algorithm:/var/log/algorithm \
         -v /tilt/work:/tilt/work \
         hxy-tilt:1.0.0
  3) 本机自测(不接 MQ,只验镜像自包含):
       docker run --rm --gpus all --entrypoint python hxy-tilt:1.0.0 \
         -c "import sys; sys.path[:0]=['/tilt/src','/tilt/sdk']; \
import tilt_api.worker; print('OK')"
EOF
