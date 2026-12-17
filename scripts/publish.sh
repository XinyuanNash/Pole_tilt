#!/usr/bin/env bash
# =============================================================================
# 把 Tilt/ 的代码同步到 **GitHub 仓库 XinyuanNash/Pole_tilt** 的本地工作副本。
#
# 为什么要有这个脚本:
#   * Tilt/ 是**开发目录**,里面有 26G 不能进版本库的东西(运行产物 work/、
#     真实现场照片 src/data/、上游大测试集 gsclean/data/、7.8G 权重),
#     还有两个**嵌套的 .git**(src/sam3/.git、src/vggt/vggt-omega/.git)。
#   * 直接在 Tilt/ 里 git init 的话,嵌套 .git 会被 git 当成 submodule,
#     上游代码就只剩一个 commit 指针,内容进不去。
#   * 所以:Tilt/ 保持原样,单独一个目录当**发布副本**,由本脚本从 Tilt/ 生成。
#     嵌套 .git 在拷贝时直接排除,不用动 Tilt/ 里的任何东西。
#
# 同步内容:
#   * 代码、脚本、docker、词表、测试图(data/)
#   * Tilt/README.md(工程日志)→ 发布副本的 docs/ENGINEERING-LOG.md
#   * 发布副本自己的 README.md / LICENSE / THIRD_PARTY.md / requirements.txt
#     **不动**(那是发布副本的门面文件,单独维护)
#
# 脱敏(只改发布副本,不改 Tilt/):
#   * 本机绝对路径 → 占位符
#   * 内部镜像仓库地址 → 占位符
#
# 用法:
#   bash scripts/publish.sh            # 同步 + 脱敏
#   bash scripts/publish.sh --dry-run  # 只看会拷什么
#   PUBLISH_DIR=/path/to/dir bash scripts/publish.sh
#
# 之后:
#   cd "$PUBLISH_DIR" && git add -A && git commit -m "..." && git push
# =============================================================================
set -euo pipefail

TILT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
_parent="$(cd "$TILT_ROOT/.." && pwd)"
MARKER=".publish-target"

# 发布副本默认是 Tilt/ 的同级目录,名字跟着 GitHub 仓库走(Pole_tilt / pole-tilt),
# 用标记文件认,不写死。
if [[ -n "${PUBLISH_DIR:-}" ]]; then
    DST="$PUBLISH_DIR"
elif [[ -f "$_parent/Pole_tilt/$MARKER" ]]; then
    DST="$_parent/Pole_tilt"
else
    DST="$_parent/pole-tilt"
fi

DRY_RUN=0
PRUNE=0
for a in "$@"; do
    case "$a" in
        --dry-run) DRY_RUN=1 ;;
        --prune)   PRUNE=1 ;;   # 删掉目标里源已经没有了的多余文件
        *) echo "未知参数:$a" >&2; exit 2 ;;
    esac
done

say() { printf '\n\033[1;34m==> %s\033[0m\n' "$*"; }

# ---------------------------------------------------------------------------
say "源:Tilt/      →   目标:$DST"

if [[ "$DRY_RUN" -eq 0 ]]; then
    [[ -f "$DST/$MARKER" ]] || {
        echo "目标目录不是发布副本(缺 $DST/$MARKER),拒绝覆盖。" >&2
        echo "确认要在这里发布就: touch $DST/$MARKER" >&2
        exit 1
    }
    mkdir -p "$DST"
fi

# ---------------------------------------------------------------------------
# 1) 拷代码
#
# 排除的东西:
#   .git*                根仓库 + 两个嵌套仓库(上游的 .git 里是 clone 来的历史)
#   work/                运行产物(11G)
#   src/data/            真实现场照片 + 历史推理结果(15G)
#   src/gsclean/data/    上游大测试集(567M)
#   src/gsclean/out*/    清洗运行产物
#   src/vggt/vggt-omega/weight/   VGGT 权重(4.3G)
#   src/sam3/facebook/sam3/sam3.pt  SAM3 权重(3.3G)
#   weights/             权重符号链接
#   vendor/algorithm_sdk/  平台内部 SDK(见 THIRD_PARTY.md)
#   README.md            发布副本的门面,单独维护,不覆盖
#   LICENSE / THIRD_PARTY.md / requirements.txt / .gitignore   同上
# ---------------------------------------------------------------------------
RSYNC_EXCLUDES=(
    --exclude='.git'
    --exclude='.git.upstream'
    --exclude='/work/'
    --exclude='/src/data/'
    --exclude='/src/gsclean/data/'
    --exclude='/src/gsclean/out/'
    --exclude='/src/gsclean/out_cable/'
    --exclude='/src/vggt/vggt-omega/weight/'
    --exclude='/src/vggt/vggt-omega/demo_outputs/'
    --exclude='/src/sam3/facebook/sam3/sam3.pt'
    --exclude='/src/sam3/facebook/sam3/model.safetensors'
    --exclude='/src/sam3/sam3API/output/'
    --exclude='/weights/'
    --exclude='/vendor/algorithm_sdk/'
    --exclude='__pycache__/'
    --exclude='*.pyc'
    --exclude='*.egg-info/'
    --exclude='/README.md'
    --exclude='/LICENSE'
    --exclude='/THIRD_PARTY.md'
    --exclude='/requirements.txt'
    --exclude='/.gitignore'
    --exclude="/$MARKER"
)

if [[ "$DRY_RUN" -eq 1 ]]; then
    say "dry-run:rsync -a --dry-run ..."
    rsync -a --dry-run --itemize-changes "${RSYNC_EXCLUDES[@]}" "$TILT_ROOT/" "$DST/" | head -40
    exit 0
fi

say "1/3  拷代码"
RSYNC_OPTS=(-a)
[[ "$PRUNE" -eq 1 ]] && RSYNC_OPTS+=(--delete)
rsync "${RSYNC_OPTS[@]}" "${RSYNC_EXCLUDES[@]}" "$TILT_ROOT/" "$DST/"

# ---------------------------------------------------------------------------
# 2) 工程日志 → docs/ENGINEERING-LOG.md
# ---------------------------------------------------------------------------
say "2/3  工程日志 → docs/ENGINEERING-LOG.md"
mkdir -p "$DST/docs"
{
    cat <<'EOF'
<!--
  这是**原开发环境**的工程日志(Tilt/README.md),内容原样搬过来,
  只把里面的本机绝对路径换成了占位符(`/path/to/...`),
  容器名、内部端口、镜像地址仍是当时的开发机环境。
  公开仓库里以 [README.md](../README.md) 为准。

  章节速查:§6.2 API 端点 / §6.7 帧序契约 / §6.7.1 VGGT 常驻服务 /
            §6.9 精度误差 / §6.11 MQ worker / §7 已知耦合与坑
-->

EOF
    cat "$TILT_ROOT/README.md"
} > "$DST/docs/ENGINEERING-LOG.md"

# MANIFEST 也带一段说明:公开副本里 .git 已排除、data/ 大夹具没跟过来
if [[ -f "$TILT_ROOT/MANIFEST.md" ]]; then
    {
        cat <<'EOF'
<!--
  这是**原开发环境**里 Tilt/ 目录的来源映射(哪些文件从哪来、哪些没复制)。
  公开仓库里 `src/sam3`、`src/vggt`、`src/gsclean` 是**随仓库附带的代码副本**
  (不含权重、不含大测试集),上游地址与许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。
  与开发机的差别:
    * 上游仓库的 `.git/`(clone 来的历史)在公开副本里**没有**,所以没法 `git diff` 上游;
      需要比对时自己 clone 一份上游,或看 [THIRD_PARTY.md](THIRD_PARTY.md) 里的地址。
    * `src/gsclean/data/` 下的大测试集(cabletest / testbiandianzhan)**没有**跟过来。
    * 本机绝对路径已换成 `/path/to/...` 占位符。
-->

EOF
        cat "$TILT_ROOT/MANIFEST.md"
    } > "$DST/MANIFEST.md"
fi

# ---------------------------------------------------------------------------
# 3) 脱敏:只改发布副本
# ---------------------------------------------------------------------------
say "3/3  脱敏(本机路径 / 内部镜像地址)"
python3 - "$DST" <<'PYEOF'
import pathlib
import re
import sys

dst = pathlib.Path(sys.argv[1])

# (正则, 替换) —— 只碰发布副本
RULES = [
    # 本机绝对路径
    (re.compile(r"/path/to/Tilt"), "/path/to/Tilt"),
    (re.compile(r"/path/to"), "/path/to"),
    # 内部镜像仓库地址
    (re.compile(r"10\.168\.1\.118:8090/71-images/sam3@sha256:[0-9a-f]+"),
     "your-registry/sam3-base:22.04"),
    (re.compile(r"10\.168\.1\.118:8090/\S+"), "your-registry/sam3-base:22.04"),
    # 同步脚本的 SRC_ROOT 默认值:改成相对路径,解析出来跟本机原值一致
    # (SRC_ROOT 的父目录就是 Tilt/ 的父目录,里面就是 sam3_xy/ vggt/ 3dgs/)
    (re.compile(r"SRC_ROOT=\$\{SRC_ROOT:-/path/to\}"),
     'SRC_ROOT=${SRC_ROOT:-"$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.."}'),
]

# 只对 Dockerfile 生效的规则:Dockerfile 的 BASE_IMAGE 补上
# "公开仓库请换成你自己的镜像"提示(文档里的同一段文字不要动)
DOCKERFILE_RULES = [
    (re.compile(r"^ARG BASE_IMAGE=your-registry/sam3-base:22\.04$", re.M),
     "# 基础镜像:带 SAM3 运行时依赖(CUDA 12.8 + Python 3.12.1 + torch 2.9.1+cu128)的镜像。\n"
     "# 公开仓库里请换成你自己的等价镜像(见 THIRD_PARTY.md)。\n"
     "ARG BASE_IMAGE=your-registry/sam3-base:22.04"),
]

TEXT_SUFFIX = {".py", ".sh", ".md", ".yaml", ".yml", ".txt", ".toml", ".cfg",
               ".ini", ".json", ".dockerfile", ".example"}

changed = []
for p in dst.rglob("*"):
    if not p.is_file() or ".git/" in str(p):
        continue
    if p.suffix.lower() not in TEXT_SUFFIX and p.name not in (
            "Dockerfile", "Dockerfile.worker", "Dockerfile.tilt",
            "Dockerfile.sdk", "Dockerfile.test", ".dockerignore"):
        continue
    try:
        txt = p.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        continue
    new = txt
    for pat, rep in RULES:
        new = pat.sub(rep, new)
    if p.name.startswith("Dockerfile") and "公开仓库里请换成你自己的等价镜像" not in new:
        for pat, rep in DOCKERFILE_RULES:
            new = pat.sub(rep, new)
    if new != txt:
        p.write_text(new, encoding="utf-8")
        changed.append(str(p.relative_to(dst)))

for c in sorted(changed):
    print(f"    {c}")
print(f"  脱敏了 {len(changed)} 个文件")
PYEOF

# ---------------------------------------------------------------------------
say "完成。发布副本:"
du -sh "$DST" 2>/dev/null || true
echo
echo "  下一步:"
echo "    cd $DST && git add -A && git commit -m '...' && git push"
