#!/usr/bin/env bash
# =============================================================================
# 把 algorithm-sdk 的源码复制到 Tilt/vendor/algorithm_sdk/。
#
# 为什么:worker 镜像要**自包含**(平台自己起容器,只挂 config.yaml,不挂 Tilt/src),
# 而 algorithm_sdk 是纯 Python 包(约 110KB),直接拷进镜像 + 上 PYTHONPATH 就行,
# 不用 pip 装(省掉 hatchling 构建那一步)。
#
# 硬性约束:
#   * SDK 源目录一律只读 —— 绝不修改源里的任何文件。
#   * 幂等,可重复执行。**改了 SDK 记得重跑这个脚本**,否则镜像里还是旧代码。
#
# 用法: bash scripts/sync_sdk.sh [--dry-run]
# =============================================================================
set -euo pipefail

# algorithm-sdk 是算法平台内部提供的 SDK,不在本仓库里(见 THIRD_PARTY.md)。
# 把它的源码放在本仓库旁边的 algorithm-sdk/ 下,或用 SRC_ROOT 覆盖。
SRC_ROOT=${SRC_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/../algorithm-sdk"}
TILT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SDK_SRC="$SRC_ROOT/src/algorithm_sdk"
# 注意:vendor/ 里还有一份 vendored plyfile.py,**不要**把 vendor/ 整个加进 PYTHONPATH ——
# 那份 plyfile 会盖掉 site-packages 里装好的版本。
# 镜像里把 SDK 单独 COPY 到 /tilt/sdk/algorithm_sdk,PYTHONPATH 只加 /tilt/sdk。
DST="$TILT_ROOT/vendor/algorithm_sdk"

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1
RSYNC_OPTS=(-rlptD --no-owner --no-group --info=stats1)
[[ $DRY_RUN -eq 1 ]] && RSYNC_OPTS+=(--dry-run)

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

[[ -d "$SDK_SRC" ]] || { echo "SDK 源目录不存在: $SDK_SRC" >&2; exit 1; }

say "algorithm-sdk -> vendor/algorithm_sdk"
mkdir -p "$TILT_ROOT/vendor"

# **不用 --delete**:目标目录里的旧文件不会被清掉。真要清干净就手动
#     rm -rf vendor/algorithm_sdk && bash scripts/sync_sdk.sh
# (SDK 是个小包,删文件的场景极少,不值得为它做整目录删除。)
rsync "${RSYNC_OPTS[@]}" \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    "$SDK_SRC/" "$DST/"

# 记一下版本,排查「镜像里的 SDK 是哪一版」时用
grep -m1 '^version' "$SRC_ROOT/pyproject.toml" \
    | sed 's/^version *= *//' | tr -d '"' > "$DST/VERSION" || true

say "完成:"
cat "$DST/VERSION" 2>/dev/null | sed 's/^/  algorithm-sdk /' || true
du -sh "$DST" 2>/dev/null || true
