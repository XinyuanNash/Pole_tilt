"""tilt_api 的配置:路径 + SAM3 参数默认值。

路径默认按**容器里**写(``/tilt/src``、``/tilt/work``、``/tilt/wordlists``),
但在宿主机直接跑 CLI 时自动回退到仓库内的对应位置 —— 这样同一份代码
在容器内外都能用,不用改。

SAM3 的四个参数取自用户给的 SAM3 Gradio「Advanced」面板截图:

    Confidence threshold 0.15
    Min area fraction    0.0008
    Max area fraction    0.88
    Min visible pixels   80

``min_visible_fraction`` 截图里没有,保持 ``pipeline.segment_vocabulary_folder``
自己的默认值 0.00015。
"""

from __future__ import annotations

import os
from pathlib import Path

# ── 仓库根:本文件在 <repo>/src/tilt_api/config.py ────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def _first_existing(*candidates: str) -> str:
    """返回第一个真实存在的路径,都不存在就返回第一个(让报错信息指向它)。"""
    for c in candidates:
        if c and Path(c).exists():
            return c
    return candidates[0]


# ── 代码目录 ───────────────────────────────────────────────────────────────
TILT_SRC = os.environ.get("TILT_SRC") or _first_existing(
    "/tilt/src", str(REPO_ROOT / "src")
)
SAM3_API_DIR = os.environ.get("TILT_SAM3_API_DIR") or os.path.join(
    TILT_SRC, "sam3", "sam3API"
)
GSCLEAN_DIR = os.environ.get("TILT_GSCLEAN_DIR") or os.path.join(TILT_SRC, "gsclean")
VGGT_ROOT = os.environ.get("VGGT_ROOT") or os.path.join(TILT_SRC, "vggt", "vggt-omega")
VGGT_SCRIPT = os.environ.get("TILT_VGGT_SCRIPT") or _first_existing(
    "/tilt/scripts/run_vggt_npz.py", str(REPO_ROOT / "scripts" / "run_vggt_npz.py")
)

# ── 运行产物 ───────────────────────────────────────────────────────────────
JOBS_ROOT = os.environ.get("TILT_JOBS_ROOT") or _first_existing(
    "/tilt/work", str(REPO_ROOT / "work")
)
JOBS_ROOT = os.path.join(JOBS_ROOT, "tilt_jobs")

# ── 词表 ───────────────────────────────────────────────────────────────────
# 查找顺序:
#   1) 环境变量(TILT_POLE_VOCAB / TILT_GROUND_VOCAB)
#   2) /tilt/wordlists/      —— compose 里挂进来的
#   3) <repo>/src/wordlists/ —— 跟着 bind mount 走,**任何** Tilt 容器都能看见
#      (老镜像里 scripts/ 是烤进去的,不一定有最新的脚本,所以词表放在 src 下最稳)
#   4) <repo>/               —— 宿主机上直接跑
POLE_VOCAB = os.environ.get("TILT_POLE_VOCAB") or _first_existing(
    "/tilt/wordlists/Utility Pole.txt",
    str(REPO_ROOT / "src" / "wordlists" / "Utility Pole.txt"),
    str(REPO_ROOT / "Utility Pole.txt"),
)
GROUND_VOCAB = os.environ.get("TILT_GROUND_VOCAB") or _first_existing(
    "/tilt/wordlists/ground.txt",
    str(REPO_ROOT / "src" / "wordlists" / "ground.txt"),
    str(REPO_ROOT / "ground.txt"),
)

# ── SAM3 参数(用户截图)────────────────────────────────────────────────────
SAM3_CONFIDENCE = 0.15
SAM3_MIN_AREA_FRACTION = 0.0008
SAM3_MAX_AREA_FRACTION = 0.88
SAM3_MIN_VISIBLE_PIXELS = 80
SAM3_MIN_VISIBLE_FRACTION = 0.00015

# ── fit_line 参数(与 work/run_pole_tilt.sh 里产出 4.32° 的那套一致)────────
FIT_LAYER_COUNT = 8
FIT_LAYER_MODE = "height"
FIT_LAYER_CENTER = "median"
FIT_LAYER_BOOTSTRAP = 400

# 地面平面拟合的内点阈值。**和 3dgs/gsclean 的手工流程保持一致**:
#     python fit_line.py --ply X.ply --ground_ply ground.ply --ground_inlier_dist 0.02
# 传 null(API 显式给 null / CLI 传 --ground_inlier_dist none)= fit_line 自动阈值
# (3× 中位最近邻距离)。
FIT_GROUND_INLIER_DIST = 0.02

# ── VGGT 预处理几何(复现 npz 的画布,用来把内参换算回原图)────────────────
# 必须和 scripts/run_vggt_npz.py 跑 VGGT 时的设置一致:
#   image_resolution=512, patch_size=16(tools.load_fn.load_and_preprocess_images
#   的默认值),mode="balanced"(各帧长宽比不同时会 pad 到同一画布)。
NPZ_IMAGE_RESOLUTION = int(os.environ.get("TILT_NPZ_IMAGE_RESOLUTION", "512"))
NPZ_PATCH_SIZE = int(os.environ.get("TILT_NPZ_PATCH_SIZE", "16"))

# ── 服务 ───────────────────────────────────────────────────────────────────
TILT_API_PORT = int(os.environ.get("TILT_API_PORT", "8012"))

# 内存里保留多少个 job,以及过期 job 的产物目录要不要一起删。
# ⚠️ 每个 job 目录约 **200MB**(predictions.npz 就 94MB,两个点云 ~10MB),
#    留着不删会无界增长 —— /data3 只剩 31G(99% 已用),所以默认连目录一起删。
#    想留着归档就把 TILT_MAX_JOBS_DISK 设成 0,自己定期清理。
MAX_JOBS_KEPT = int(os.environ.get("TILT_MAX_JOBS_KEPT", "10"))
MAX_JOBS_DISK = os.environ.get("TILT_MAX_JOBS_DISK", "1") not in ("0", "false", "False")

# ── 上传(POST /api/tilt/jobs)──────────────────────────────────────────────
# 允许的扩展名:和 SAM3 的 segment_vocabulary_folder 一致
# (sam3API/pipeline.py 里 _collect_image_paths 的 image_exts)。
UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
# **文件夹**:浏览器不能直接上传目录,所以支持两种方式 ——
#   1) 把文件夹打包成 zip 上传(会解开,取里面的图片);
#   2) 用浏览器的「选择文件夹」(webkitdirectory),文件名里带相对路径,
#      服务端按这个路径还原目录结构。
UPLOAD_ZIP_EXTS = {".zip"}
MAX_UPLOAD_FILES = int(os.environ.get("TILT_MAX_UPLOAD_FILES", "200"))
MAX_UPLOAD_BYTES = int(os.environ.get("TILT_MAX_UPLOAD_MB", "512")) * 1024 * 1024
# **上传的图片张数必须落在 5~7 张之间**,否则直接 400,**不进管线**
# (跑一条管线要好几分钟,张数不对就别占 GPU 了)。
# 只管**上传**这条路;走服务器端目录(images_dir)不受这个限制。
MIN_UPLOAD_IMAGES = int(os.environ.get("TILT_MIN_UPLOAD_IMAGES", "5"))
MAX_UPLOAD_IMAGES = int(os.environ.get("TILT_MAX_UPLOAD_IMAGES", "7"))
# 解压后的总大小上限(防 zip 炸弹);解压出来的文件数也算进 MAX_UPLOAD_FILES。
MAX_UPLOAD_UNZIPPED_BYTES = (
    int(os.environ.get("TILT_MAX_UPLOAD_UNZIPPED_MB", "2048")) * 1024 * 1024
)
