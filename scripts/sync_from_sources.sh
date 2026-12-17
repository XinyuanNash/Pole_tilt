#!/usr/bin/env bash
# =============================================================================
# 把三部分(VGGT / SAM3 / 3DGS 杆塔倾斜 gsclean)的原始代码与权重复制到 Tilt/。
#
# 硬性约束:
#   * 源目录一律只读 —— 绝不修改、绝不删除源里的任何文件。
#   * 复制用 rsync,不改权限、不改属主(源里有 root 拥有的文件,非 root 无法 chown)。
#   * 可重复执行(幂等),用于「源更新后重新同步」。
#
# 排除项(结果/中间产物/大测试集,理由见 MANIFEST.md):
#   * __pycache__、*.pyc
#   * sam3API/output/        (9.1G 历史推理结果)
#   * vggt-omega/demo_outputs/ (586M 演示输出)
#   * vggt/colmap_out/、vggt/demo_src_images/  (运行产物)
#   * gsclean/out/、gsclean/out_cable/          (运行产物)
#   * gsclean/data/cabletest/ (2.6G)、gsclean/data/testbiandianzhan/ (750M) 大测试集
#
# 用法: bash scripts/sync_from_sources.sh [--dry-run]
# =============================================================================
set -euo pipefail

# 上游三个仓库放在哪:SRC_ROOT/sam3、SRC_ROOT/vggt、SRC_ROOT/gsclean。
# 默认取本仓库旁边的 upstream/ 目录(下载地址见 THIRD_PARTY.md)。
SRC_ROOT=${SRC_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/../upstream"}
TILT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SAM3_SRC="$SRC_ROOT/sam3"
VGGT_SRC="$SRC_ROOT/vggt"
GSCLEAN_SRC="$SRC_ROOT/gsclean"

DRY_RUN=0
[[ "${1:-}" == "--dry-run" ]] && DRY_RUN=1
RSYNC_OPTS=(-rlptD --no-owner --no-group --info=stats1)
[[ $DRY_RUN -eq 1 ]] && RSYNC_OPTS+=(--dry-run)

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

for d in "$SAM3_SRC" "$VGGT_SRC" "$GSCLEAN_SRC"; do
    [[ -d "$d" ]] || { echo "源目录不存在: $d" >&2; exit 1; }
done

mkdir -p "$TILT_ROOT/src" "$TILT_ROOT/weights" "$TILT_ROOT/work"

# -----------------------------------------------------------------------------
say "1/4  SAM3  ->  src/sam3"
#   保留仓库 .git(有 fork 的本地改动),保留 sam3API 代码与 facebook/sam3 权重。
rsync "${RSYNC_OPTS[@]}" \
    --exclude='/sam3API/output/' \
    --exclude='/sam3API/__pycache__/' \
    --exclude='/sam3/__pycache__/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='/facebook/sam3/.git/' \
    "$SAM3_SRC/" "$TILT_ROOT/src/sam3/"

# -----------------------------------------------------------------------------
say "2/4  VGGT  ->  src/vggt"
#   保留 vggt-omega 权重(weight/vggt_omega_1b_512.pt)与 tools/。
rsync "${RSYNC_OPTS[@]}" \
    --exclude='/colmap_out/' \
    --exclude='/demo_src_images/' \
    --exclude='/vggt-omega/demo_outputs/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    "$VGGT_SRC/" "$TILT_ROOT/src/vggt/"

# -----------------------------------------------------------------------------
say "3/4  gsclean(杆塔倾斜)  ->  src/gsclean"
rsync "${RSYNC_OPTS[@]}" \
    --exclude='/out/' \
    --exclude='/out_cable/' \
    --exclude='/data/cabletest/' \
    --exclude='/data/testbiandianzhan/' \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    "$GSCLEAN_SRC/" "$TILT_ROOT/src/gsclean/"

# -----------------------------------------------------------------------------
say "4/4  权重索引 ->  weights/ (符号链接,指向真实文件,避免重复占用磁盘)"
mkdir -p "$TILT_ROOT/weights/vggt" "$TILT_ROOT/weights/sam3"
ln -sfn ../../src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt \
        "$TILT_ROOT/weights/vggt/vggt_omega_1b_512.pt"
ln -sfn ../../src/sam3/facebook/sam3/sam3.pt \
        "$TILT_ROOT/weights/sam3/sam3.pt"

cat > "$TILT_ROOT/weights/LAYOUT.md" <<'EOF'
# 权重实际存放位置

| 权重 | 真实路径(容器内同样是这个相对位置) |
| --- | --- |
| VGGT-Ω 1B/512 | `src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt` |
| SAM3 checkpoint | `src/sam3/facebook/sam3/sam3.pt` |

上面这两个文件是**符号链接**,指向 `src/` 下的真实文件,避免 8GB 权重被复制两遍。
容器内环境变量已指向同一位置:

    VGGT_CHECKPOINT=/tilt/src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt
    SAM3_CHECKPOINT=/tilt/src/sam3/facebook/sam3/sam3.pt
EOF

say "完成。Tilt 目录大小:"
du -sh "$TILT_ROOT/src"/* "$TILT_ROOT/weights" 2>/dev/null || true
du -sh "$TILT_ROOT"
