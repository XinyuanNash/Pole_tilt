#!/usr/bin/env bash
# =============================================================================
# 清理 legacy builder 留下的 <none> 中间镜像(孤儿)。
#
# 背景:本机 docker 24.0.2 **没有 buildx 组件**,只能用 legacy builder。
# legacy builder 每执行一条 Dockerfile 指令就生成一个带 parent 的中间镜像,
# 构建结束后这些中间镜像不会被回收 —— 18 步的 Dockerfile × 每次构建 = 一堆 <none>。
#
# 删除范围(默认):**只删 Tilt 自己的构建中间镜像**,也就是
#   打了 `org.opencontainers.image.title=tilt-pipeline` 标签、且不在任何
#   `tilt:*` tag 祖先链上的 <none> 镜像。
#   别人的镜像(无该标签)一律不碰。
#
# 保护集:
#   * 所有 `tilt:*` tag 镜像的祖先链(含它们自己)—— 删了工作镜像就废
#   * 所有其它带 tag 的镜像
#   * 正在运行的容器所用镜像
#
# 删除顺序:从叶子往根删(最新的先删),且**不用 -f**,
# 避免 moby 的 `rmi -f` 连带删掉子镜像。
#
# 用法:
#   bash scripts/cleanup_intermediates.sh --dry-run   # 只列出将删哪些
#   bash scripts/cleanup_intermediates.sh             # 真删
#   bash scripts/cleanup_intermediates.sh --all       # 连别人(无 tilt 标签)的孤儿也删
# =============================================================================
set -euo pipefail

DRY=0
ALL=0
for a in "$@"; do
    case "$a" in
        --dry-run) DRY=1 ;;
        --all)     ALL=1 ;;
        -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
        *) echo "未知参数: $a" >&2; exit 2 ;;
    esac
done

LABEL_KEY="org.opencontainers.image.title"
LABEL_VAL="tilt-pipeline"

df_before=$(df -h / | awk 'NR==2{print $4}')

# --- 1. 保护集:所有 tilt:* tag 镜像的祖先链 ---
mapfile -t KEEP < <(python3 - <<'PY'
import subprocess, json
def insp(i):
    out = subprocess.run(["docker","inspect",i],capture_output=True,text=True).stdout
    return json.loads(out)[0]
def ancestors(start):
    cur = start
    while cur:
        d = insp(cur)
        yield d["Id"].replace("sha256:","")
        cur = d.get("Parent")
tags = subprocess.run(
    ["docker","images","--format","{{.Repository}}:{{.Tag}}"],
    capture_output=True,text=True).stdout.split()
for t in tags:
    if t.startswith("tilt:"):
        yield_ = ancestors(t)
        for x in yield_:
            print(x)
PY
)
# 去重
mapfile -t KEEP < <(printf '%s\n' "${KEEP[@]}" | sort -u)

is_protected() {
    # docker images 给的是 12 位短 ID,保护集里是 64 位完整 ID → 用前缀比
    local id=$1 k
    for k in "${KEEP[@]}"; do
        [[ "$id" == "$k" || "$k" == "$id"* ]] && return 0
    done
    return 1
}

# --- 2. 候选:所有 <none> 且不在保护集 ---
#     默认只留 tilt 标签的;--all 才把别人的也纳入。
CAND=()
SKIP_OTHER=0
while read -r id title; do
    [[ -z "$id" ]] && continue
    is_protected "$id" && continue
    if [[ "$title" != "$LABEL_VAL" && $ALL -eq 0 ]]; then
        SKIP_OTHER=$((SKIP_OTHER+1))
        continue
    fi
    CAND+=("$id")
done < <(docker images -a --format '{{.ID}} {{.Repository}}' \
           | awk '$2=="<none>"{print $1}' \
           | while read -r i; do
                 t=$(docker inspect -f '{{with .Config.Labels}}{{index . "org.opencontainers.image.title"}}{{end}}' "$i" 2>/dev/null || true)
                 echo "$i ${t:-}"
             done)

echo "保护集(tilt:* 祖先链): ${#KEEP[@]} 层"
echo "候选中间镜像           : ${#CAND[@]} 个"
[[ $SKIP_OTHER -gt 0 && $ALL -eq 0 ]] && echo "跳过(非 tilt 标签,别人的): $SKIP_OTHER 个  ← 加 --all 才删"
if [[ ${#CAND[@]} -eq 0 ]]; then
    echo "没有可清理的中间镜像。"; exit 0
fi

# --- 3. 按创建时间倒序(叶子优先)删除 ---
for id in $(for i in "${CAND[@]}"; do
                echo "$(docker inspect -f '{{.Created}}' "$i" 2>/dev/null | cut -d. -f1) $i"
            done | sort -r | awk '{print $2}'); do
    if [[ $DRY -eq 1 ]]; then
        size=$(docker inspect -f '{{.Size}}' "$id" 2>/dev/null)
        echo "  将删: $id  (虚拟大小 $((size/1000000000))G)"
    else
        if out=$(docker rmi "$id" 2>&1); then
            echo "  已删: $id"
        else
            echo "  跳过: $id —— $(echo "$out" | tail -1)"
        fi
    fi
done

df_after=$(df -h / | awk 'NR==2{print $4}')
echo
echo "/ 可用空间: $df_before  ->  $df_after"
[[ $DRY -eq 1 ]] && echo "(dry-run,什么都没删)"
exit 0
