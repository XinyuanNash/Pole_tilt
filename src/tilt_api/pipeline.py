"""四步管线:SAM3 词表分割 → VGGT npz → run_cleaning_points ×2 → fit_line。

用户的原始需求是三步:

    ① 输入图片文件夹,按词表做 SAM3 分割,分别建 pole / ground 两个文件夹
       (词表 /tilt/Utility Pole.txt 和 /tilt/ground.txt)
    ② 用两个文件夹里的 masks + 原图,分别跑 run_cleaning_points,得到各自的点云
    ③ 用 fit_line,按「地面点云定上方向」的方式算偏移角度,输出杆塔倾斜角

这里多了一步 **②′ VGGT**:`run_cleaning_points` 需要 `predictions.npz`
(VGGT 的深度 + 位姿)才能出点云,所以分割之后必须先跑一次 VGGT。
这是补上的一步,不是改流程。

一条链路上最容易错的是**帧序**,这里钉死成:

    SAM3 输出的 images/frame_XXXX.png  ← 掩码同名,帧号 = 输入排序后的位置
        │
        ├─ VGGT 在这个目录上跑 → npz 帧序 = sorted(glob(images/*))
        └─ run_cleaning_points 也传这个目录 → list_images = sorted(listdir)

两者同序,所以 npz 帧 s ↔ 掩码 frame_000s.png 严格 1:1。
"""

from __future__ import annotations

import importlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from . import config
from . import vggt_geom


# ── 错误码(给后端程序判断用的,别只看 message)────────────────────────────
# 语义:code = 机器可读的分类,step = 失败在管线第几步,message = 人话。
ERR_INPUT_INVALID = "input_invalid"        # 输入目录/词表不存在
ERR_SAM3_FAILED = "sam3_failed"            # SAM3 自己抛了异常
ERR_MASK_EMPTY = "mask_empty"              # 分割结果为空 / 掩码全空(词表没命中)
ERR_VGGT_FAILED = "vggt_failed"            # VGGT 没匹配上 / npz 不对
ERR_POINT_CLOUD_MISSING = "pointcloud_missing"   # 该出的点云文件没出来
ERR_POINT_CLOUD_EMPTY = "pointcloud_empty"       # 点云文件在,但一个点都没有
ERR_CLEAN_FAILED = "clean_failed"          # run_cleaning_points 失败
ERR_FIT_LINE_FAILED = "fit_line_failed"    # fit_line 失败 / 拟合不出上方向
ERR_INTERNAL = "internal_error"            # 没预料到的异常


class PipelineError(RuntimeError):
    """管线某一步失败。

    * `step`     —— 失败在第几步(sam3_pole / vggt / clean_pole / fit_line …)
    * `code`     —— 机器可读的错误分类(见上面的 ERR_* 常量)
    * `log_path` —— 那一步的日志
    * `detail`   —— 附加信息(dict),给后端程序用
    """

    def __init__(self, step: str, message: str, log_path: Optional[str] = None,
                 code: str = "pipeline_failed", detail: Optional[dict] = None):
        super().__init__(message)
        self.step = step
        self.log_path = log_path
        self.code = code
        self.detail = detail or {}

    def to_dict(self) -> dict:
        """统一的错误体(API 直接返回这个)。"""
        return {
            "code": self.code,
            "step": self.step,
            "message": str(self),
            "log_path": self.log_path,
            "detail": self.detail,
        }


@dataclass
class TiltParams:
    """一次请求的全部可调项。除 images_dir 外都有默认值,可逐项覆盖。"""

    images_dir: str = ""

    # SAM3(用户截图)
    confidence: float = config.SAM3_CONFIDENCE
    min_area_fraction: float = config.SAM3_MIN_AREA_FRACTION
    max_area_fraction: float = config.SAM3_MAX_AREA_FRACTION
    min_visible_pixels: int = config.SAM3_MIN_VISIBLE_PIXELS
    min_visible_fraction: float = config.SAM3_MIN_VISIBLE_FRACTION

    # 词表
    pole_vocab: str = config.POLE_VOCAB
    ground_vocab: str = config.GROUND_VOCAB

    # fit_line
    layer_count: int = config.FIT_LAYER_COUNT
    layer_bootstrap: int = config.FIT_LAYER_BOOTSTRAP

    # fit_line 的内点阈值。
    # 地面那个**默认 0.02**,和 3dgs/gsclean 的手工流程一致:
    #     python fit_line.py --ply X.ply --ground_ply ground.ply --ground_inlier_dist 0.02
    # 传 null = 不给这个参数 = fit_line 自己按 3× 中位最近邻距离自动定。
    # ⚠️ 0.02 是**绝对**阈值,VGGT 世界系尺度是任意的,换一批图含义会变
    #   (实测同一份点云:自动阈值 0.01219 → 4.32°,给 0.02 → 4.04°)。
    ground_inlier_dist: Optional[float] = config.FIT_GROUND_INLIER_DIST
    # 杆点云的内点阈值:默认不传 = fit_line 自动(3× 中位最近邻距离),与 gsclean 一致。
    pole_inlier_dist: Optional[float] = None

    # 复用已有的 npz(给了就跳过 VGGT 推理)
    vggt_npz: Optional[str] = None

    # 复用已有的分割结果:目录里要有 masks/ 和 images/,给了就跳过这一侧的 SAM3。
    # 用途:已经有掩码了只想重算点云/角度,以及做 A/B 对照实验
    # (换一套掩码、换一份 npz,看结果差多少)。
    pole_seg_dir: Optional[str] = None
    ground_seg_dir: Optional[str] = None


# ─────────────────────────────────────────────────────────────────────────────
# SAM3 的导入
#
# sam3API 里用的是**平铺**导入(`import utils`、`from models import ...`),
# 所以要把 sam3API 目录本身塞进 sys.path,模块名就是 models / vocab / pipeline。
# 注意别和本包自己的 tilt_api.pipeline 混淆 —— 这里只在函数里 import 一次,
# 并校验 __file__ 确实落在 sam3API 目录里,防止 sys.modules 里已经有个同名的
# `pipeline` 模块把咱们骗了。
# ─────────────────────────────────────────────────────────────────────────────
_SAM3_MODULES: dict = {}


def _import_sam3():
    if _SAM3_MODULES:
        return _SAM3_MODULES["models"], _SAM3_MODULES["vocab"], _SAM3_MODULES["pipeline"]

    api_dir = str(config.SAM3_API_DIR)
    if not os.path.isdir(api_dir):
        raise PipelineError(
            "setup", f"找不到 SAM3 代码目录 {api_dir}(容器里应挂在 /tilt/src/sam3/sam3API)",
            code=ERR_INTERNAL,
        )
    if api_dir not in sys.path:
        sys.path.insert(0, api_dir)

    models = importlib.import_module("models")
    vocab = importlib.import_module("vocab")
    pipeline = importlib.import_module("pipeline")

    for mod, name in ((models, "models"), (vocab, "vocab"), (pipeline, "pipeline")):
        got = getattr(mod, "__file__", "") or ""
        if not os.path.abspath(got).startswith(os.path.abspath(api_dir)):
            raise PipelineError(
                "setup",
                f"import {name} 拿到的不是 sam3API 里的那个(拿到 {got}),"
                f"sys.path 里可能有同名的第三方模块",
                code=ERR_INTERNAL,
            )

    _SAM3_MODULES.update(models=models, vocab=vocab, pipeline=pipeline)
    return models, vocab, pipeline


# ─────────────────────────────────────────────────────────────────────────────
# 子进程
# ─────────────────────────────────────────────────────────────────────────────
def _run_cmd(cmd, cwd: str, log_path: str, step: str, extra_env=None,
             code: str = "command_failed") -> float:
    """跑一个子进程,stdout/stderr 全写进 log_path。返回耗时(秒)。

    非零退出码 → PipelineError,带上日志路径,便于排查。
    """
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)
    t0 = time.time()
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write("$ " + " ".join(str(c) for c in cmd) + "\n\n")
        fh.flush()
        proc = subprocess.run(
            [str(c) for c in cmd],
            cwd=cwd,
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
        )
    if proc.returncode != 0:
        raise PipelineError(
            step,
            f"命令失败(退出码 {proc.returncode}):{' '.join(str(c) for c in cmd)}",
            log_path,
            code=code,
        )
    return time.time() - t0


def _ply_point_count(path: Path) -> int:
    """从 PLY 头里读顶点数;读不出来返回 -1(表示「不知道」)。

    只读文件头几 KB,不把整个点云读进内存。
    """
    try:
        with open(path, "rb") as fh:
            header = b""
            for _ in range(200):          # 头一般只有几十行,200 行足够
                line = fh.readline()
                if not line:
                    break
                header += line
                if line.strip() == b"end_header":
                    break
            for line in header.decode("ascii", "replace").splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[0] == "element" and parts[1] == "vertex":
                    return int(parts[2])
    except Exception:
        return -1
    return -1


def _check_vggt_npz(npz_path: Path, images_dir: Path, log_path: str) -> dict:
    """检查 VGGT 出的 npz 是不是「真的匹配上了」。

    VGGT 匹配不到时**不会报错**:可能给出一个字段齐全但内容全废的 npz
    (点云全是 NaN、相机全挤在原点、帧数和图片对不上)。
    这里把这种情况判成 `vggt_failed`,不让它一路滑到 fit_line 才炸。

    返回一段统计信息(帧数、点数),塞进 steps 里方便排查。
    """
    import numpy as np

    need = ("extrinsic", "intrinsic", "depth_conf", "images",
            "world_points_from_depth")
    try:
        with np.load(npz_path) as z:
            keys = set(z.files)
            missing = [k for k in need if k not in keys]
            if missing:
                raise PipelineError(
                    "vggt",
                    f"npz 里缺少字段 {missing}(VGGT 没匹配上 / 推理没跑完)",
                    log_path, code=ERR_VGGT_FAILED,
                    detail={"missing_keys": missing, "npz": str(npz_path)},
                )
            extrinsic = np.asarray(z["extrinsic"])
            world = np.asarray(z["world_points_from_depth"])
            conf = np.asarray(z["depth_conf"])
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(
            "vggt", f"npz 读不出来(VGGT 没匹配上?): {exc}", log_path,
            code=ERR_VGGT_FAILED, detail={"npz": str(npz_path)},
        ) from exc

    n_frames = len(extrinsic)
    n_images = len([e for e in os.listdir(images_dir)
                    if not e.startswith(".")])
    if n_images and n_frames != n_images:
        raise PipelineError(
            "vggt",
            f"npz 有 {n_frames} 帧,图片有 {n_images} 张,对不上(VGGT 没匹配上)",
            log_path, code=ERR_VGGT_FAILED,
            detail={"npz_frames": n_frames, "image_count": n_images},
        )

    # 点云:必须全是有限值,而且不能塌成一个点
    flat = world.reshape(-1, world.shape[-1]) if world.ndim >= 2 else world.reshape(1, -1)
    finite_mask = np.isfinite(flat).all(axis=1)
    n_finite = int(finite_mask.sum())
    if flat.size == 0 or n_finite == 0:
        raise PipelineError(
            "vggt", "VGGT 输出的点云全是 NaN/Inf(没有匹配上)", log_path,
            code=ERR_VGGT_FAILED,
            detail={"world_shape": list(world.shape)},
        )
    pts = flat[finite_mask]
    extent = float(np.ptp(pts, axis=0).max()) if pts.size else 0.0
    if extent <= 0.0:
        raise PipelineError(
            "vggt", "VGGT 输出的点云退化(所有点重合,没有匹配上)", log_path,
            code=ERR_VGGT_FAILED,
            detail={"extent": extent},
        )

    # 置信度:全 0 = 一个像素都没匹配上
    if conf.size and float(np.max(conf)) <= 0.0:
        raise PipelineError(
            "vggt", "VGGT 的深度置信度全是 0(没有匹配上)", log_path,
            code=ERR_VGGT_FAILED,
        )

    return {"frames": n_frames, "points": int(flat.shape[0]),
            "finite_points": n_finite, "extent": round(extent, 6)}


# ─────────────────────────────────────────────────────────────────────────────
# ① SAM3 词表分割
# ─────────────────────────────────────────────────────────────────────────────
def _segment(vocab_path: str, images_dir: str, out_dir: str, params: TiltParams,
             report: Callable) -> float:
    models, vocab, pipeline = _import_sam3()

    if not os.path.isfile(vocab_path):
        raise PipelineError("sam3", f"词表文件不存在: {vocab_path}",
                            code=ERR_INPUT_INVALID)
    prompts = vocab.read_prompts(vocab_path)
    report(f"词表 {os.path.basename(vocab_path)} → {prompts}", 0.0)

    models.load_models()  # 进程级单例;第一次约 2 分钟

    def _cb(frac: float, msg: str) -> None:
        report(msg, frac)

    t0 = time.time()
    pipeline.segment_vocabulary_folder(
        [images_dir],
        prompts,
        confidence=params.confidence,
        min_area_fraction=params.min_area_fraction,
        max_area_fraction=params.max_area_fraction,
        min_visible_pixels=params.min_visible_pixels,
        min_visible_fraction=params.min_visible_fraction,
        output_dir=out_dir,
        progress_cb=_cb,
    )
    return time.time() - t0


def _reuse_seg(src: str, dst: Path) -> int:
    """把已有的分割结果(masks/ + images/)拷进 job 目录,跳过这一侧的 SAM3。

    拷贝而不是软链:job 目录自洽,事后归档/下载单个 job 时不会缺东西。
    """
    src = Path(src)
    masks, images = src / "masks", src / "images"
    if not masks.is_dir() or not images.is_dir():
        raise PipelineError(
            "sam3", f"复用的分割目录里要同时有 masks/ 和 images/: {src}",
            code=ERR_INPUT_INVALID,
        )
    for sub in ("masks", "images"):
        d = dst / sub
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(src / sub, d)
    return _count_frames(dst / "masks")


# ─────────────────────────────────────────────────────────────────────────────
# ④ 之后的补充几何:地面平面 + 杆的几何量
# ─────────────────────────────────────────────────────────────────────────────
def _vggt_cameras(npz_path: Path, images_dir: Path):
    """按 VGGT 的真实预处理流程重算每帧的相机内参。

    返回 (cameras, info)。cameras 的格式和 gsclean 的 cameras.json 一致,
    可以直接喂给 run_cleaning_points --cameras_json 和 fit_line --cameras_json。

    为什么要自己算:gsclean 的 `vggt_npz_source.scale_intrinsics()` 漏掉了
    balanced 模式的画布补边,而且所有帧共用第 1 帧的分辨率。
    竖图(长宽比 > 1)要左右补边,主点会偏掉 (canvas_w - target_w)/2 × ax
    —— 1280×1707 的竖图上约 206 px。掩码选点就会选到杆旁边的桌面,
    「杆点云」变成一张躺在地上的平板,倾斜角变成 80°~90°。
    """
    if str(config.GSCLEAN_DIR) not in sys.path:
        sys.path.insert(0, str(config.GSCLEAN_DIR))
    from PIL import Image

    import vggt_npz_source as vns

    npz = vns.load_npz(str(npz_path))
    names = vns.list_images(str(images_dir))
    if len(names) != len(npz["extrinsic"]):
        raise PipelineError(
            "cameras",
            f"图片目录有 {len(names)} 个文件,npz 有 {len(npz['extrinsic'])} 帧,对不上",
            code=ERR_VGGT_FAILED,
        )
    sizes = []
    for name in names:
        with Image.open(images_dir / name) as im:
            sizes.append(im.size)

    cams, info = vggt_geom.build_cameras(
        npz, names=names, sizes=sizes,
        image_resolution=config.NPZ_IMAGE_RESOLUTION,
        patch_size=config.NPZ_PATCH_SIZE,
    )
    if not info.get("canvas_matches_npz"):
        raise PipelineError(
            "cameras",
            f"重算的画布尺寸 {info.get('canvas')} 和 npz 里的 {info.get('npz_canvas')} "
            f"对不上 —— 这个 npz 是不是用别的 image_resolution / patch_size / mode 跑的?"
            f"(当前按 {config.NPZ_IMAGE_RESOLUTION}/{config.NPZ_PATCH_SIZE} 复现)",
            code=ERR_VGGT_FAILED,
        )
    info["per_frame"] = [
        {
            "img_name": c["img_name"],
            "width": c["width"], "height": c["height"],
            "fx": round(c["fx"], 3), "fy": round(c["fy"], 3),
            "cx": round(c["cx"], 3), "cy": round(c["cy"], 3),
            "pad_l": info["frames"][i]["pad_l"],
            "pad_t": info["frames"][i]["pad_t"],
            "target": [info["frames"][i]["target_w"], info["frames"][i]["target_h"]],
        }
        for i, c in enumerate(cams)
    ]
    return cams, info


def _ground_plane(ground_ply: str, inlier_dist: Optional[float] = None,
                  up_hint=None):
    """把地面点云再拟一次平面,拿到 (法向, 偏移)。

    fit_line 的 JSON 里只给了地面**法向**,没给平面的位置。这里补上偏移,
    顺便能报出「地面法向拟合用了多少内点」。

    ⚠️ `inlier_dist` 必须和 fit_line 实际用的那个一致(默认 0.02),
    否则这里报的法向和倾斜角用的法向对不上。

    ⚠️ 法向的**正负号**:`fit_line.parse_up()` 用的是「翻到 +Z 半空间」,
    这里**照抄它的规则**,好让 `normal` 和 fit_line 的 `up.vector` 逐位相同。
    (在 VGGT 世界系里 +Z 是相机前方不是天顶,那条规则给出的「上」常常是朝下的;
    但 fit_line 会把杆轴符号对齐到上方向,**打印的角度永远是锐角**,符号不影响数值。)
    另外附一个 `normal_camera_up`:按相机姿态定号的「物理上方向」,只作参考。

    ⚠️ 注意:**不要**用「杆轴与地面平面的交点」当杆脚。杆是竖在地面上的,
    杆轴几乎与地面法向平行(这正是倾斜角很小的原因),两者接近平行时交点
    是病态的 —— 偏移算错一点点,交点就会跑到杆的另一头去。杆脚取拟合轴的
    **最低可见端点**更稳。
    """
    try:
        if str(config.GSCLEAN_DIR) not in sys.path:
            sys.path.insert(0, str(config.GSCLEAN_DIR))
        import numpy as np

        import fit_line as fl

        xyz = fl.load_points(ground_ply)
        spacing = float(fl.median_nn_distance(xyz))
        auto_dist = 3.0 * spacing
        used = auto_dist if inlier_dist is None else float(inlier_dist)
        p0_g, n, mask = fl.fit_plane(xyz, inlier_dist=used)
        n = np.asarray(n, dtype=float)
        # 和 fit_line.parse_up 完全一致:法向强制翻到 +Z 半空间
        if float(n @ np.array([0.0, 0.0, 1.0])) < 0:
            n = -n
        orientation = "z_half_space"
        cam_up = None
        if up_hint is not None:
            cam_up = vggt_geom.orient_up(n, up_hint)
        info = {
            "normal": [float(x) for x in n],
            "offset": float(n @ np.asarray(p0_g, dtype=float)),
            "inliers": int(np.count_nonzero(mask)),
            "n_points": int(len(xyz)),
            # 阈值口径:自动 = 3× 中位最近邻距离;显式给值 = 用给的
            # (VGGT 世界系尺度是任意的,同一个 0.02 在不同场景不是一回事)
            "point_spacing": spacing,
            "inlier_dist_auto": auto_dist,
            "inlier_dist_used": used,
            "inlier_dist_source": "auto" if inlier_dist is None else "explicit",
            "orientation": orientation,
            # 按相机姿态定号的「物理上方向」(只参考:不影响角度大小)
            "normal_camera_up": [float(x) for x in cam_up] if cam_up else None,
            "stability": _ground_normal_stability(xyz[mask], n),
        }
        return info
    except Exception as exc:  # 补充几何算不出来不影响主结果
        print(f"[tilt_api] 地面平面拟合失败(不影响倾斜角): {exc}", file=sys.stderr)
        return None


def _ground_threshold_sensitivity(ground_ply: str, axis, candidates, up_hint=None) -> list:
    """换几个地面内点阈值,上方向和倾斜角各是多少。

    这是「同一份点云,只改 --ground_inlier_dist 会差多少」的量化表。
    ⚠️ VGGT 世界系的尺度是**任意的**,所以「0.02」这种绝对阈值只在
    某个场景尺度下才有意义 —— 表里的自动行(auto = 3× 中位最近邻距离)
    才是跨场景可比的。
    """
    try:
        if str(config.GSCLEAN_DIR) not in sys.path:
            sys.path.insert(0, str(config.GSCLEAN_DIR))
        import numpy as np

        import fit_line as fl

        xyz = fl.load_points(ground_ply)
        spacing = float(fl.median_nn_distance(xyz))
        a = np.asarray(axis, dtype=float)
        rows = []
        for label, thr in candidates:
            used = 3.0 * spacing if thr is None else float(thr)
            _p0, n, mask = fl.fit_plane(xyz, inlier_dist=used)
            n = np.asarray(n, dtype=float)
            # 和 fit_line.parse_up 一致:法向强制翻到 +Z 半空间
            if float(n @ np.array([0.0, 0.0, 1.0])) < 0:
                n = -n
            # fit_line 会把杆轴符号对齐到上方向,打印的永远是锐角 ⇒ 这里取绝对值
            cos = abs(max(-1.0, min(1.0, float(a @ n))))
            ang_vert = float(math.degrees(math.acos(cos)))
            rows.append({
                "label": label,
                "inlier_dist": used,
                "n_inliers": int(np.count_nonzero(mask)),
                "inlier_ratio": float(np.count_nonzero(mask)) / max(1, len(xyz)),
                "normal": [float(x) for x in n],
                # 与地平面法向(竖直)的夹角,0° = 竖直
                "angle_to_vertical_deg": ang_vert,
                # 倾斜角 = 与地平面的夹角,90° = 竖直(补角)
                "tilt_deg": 90.0 - ang_vert,
            })
        return rows
    except Exception as exc:
        print(f"[tilt_api] 地面阈值敏感性算不出来(不影响倾斜角): {exc}", file=sys.stderr)
        return []


def _tilt_block(report: str) -> str:
    """从 fit_line 的 stdout 里原样抠出「--- 倾斜角 ---」那一段。

    这段就是**最终结果**:上方向来源、上方向 u、与竖直方向夹角、与地平面夹角、
    倾斜方向、直接拟合对照。CLI 和 run_tilt_cli.sh 直接打印它,不再自己拼。
    """
    if not report:
        return ""
    lines = report.splitlines()
    head = "--- 倾斜角 ---"
    start = None
    for i, line in enumerate(lines):
        if line.strip() == head:
            start = i
            break
    if start is None:
        return ""
    out = [head]
    for line in lines[start + 1:]:
        if line.startswith("--- "):        # 下一段(直线方程)开始,收工
            break
        out.append(line)
    while out and not out[-1].strip():
        out.pop()
    return "\n".join(out)


def _tilt_block_min(block: str) -> str:
    """「--- 倾斜角 ---」段里**只留「与竖直方向夹角」那一行**。

    用户口径(2026-12-01):`result.json` 里只保留 `tilt_block`,
    且块内只留这一个数 —— 其余行(上方向来源 / u / 与地平面夹角 /
    倾斜方向 / 直接拟合对照)全删。
    """
    if not block:
        return ""
    lines = block.splitlines()
    out = []
    if lines and lines[0].strip() == "--- 倾斜角 ---":
        out.append(lines[0])
    # 「直接拟合对照」那一行写的是「与竖直 3.77°」,不含「与竖直方向夹角」,
    # 所以只认带「与竖直方向夹角」的整行,不会误伤。
    out += [ln for ln in lines[1:] if "与竖直方向夹角" in ln]
    return "\n".join(out)


def _minimal_result(result: dict) -> dict:
    """`result.json` 的内容:只有一个 `tilt_block`,块内只有「与竖直方向夹角」。

    全量结果另存 `result_full.json`(API 的 `?detail=full` 就是内存里那个 dict)。
    """
    block = ((result.get("fit_line") or {}).get("tilt_block") or "")
    return {"tilt_block": _tilt_block_min(block)}


def _reprojection_check(mask_dir: str, cameras_json: str, ply: str) -> dict:
    """把点云投回各帧的掩码,看命中率 —— **重建质量的自检**。

    做法:对第 k 帧,把点云里所有点用第 k 帧的相机(位姿+内参)投影到图像上,
    看落点是不是还在第 k 帧的**那一侧掩码**里。

    这个数能同时抓住两类问题:
    1. **帧序错位**:npz 的第 k 帧其实对应另一张照片 ⇒ 投影落在别的物体上。
    2. **深度本身坏**:VGGT 把细杆的深度搞错 ⇒ 点投不回掩码区域。

    正常重建下,一个点至少会在它被看到的那些帧里投中掩码 ⇒
    各帧命中率之和 ≈ 点数 × 平均可见帧数。
    """
    try:
        import numpy as np
        from PIL import Image

        if str(config.GSCLEAN_DIR) not in sys.path:
            sys.path.insert(0, str(config.GSCLEAN_DIR))
        import fit_line as fl

        with open(cameras_json, "r", encoding="utf-8") as fh:
            cams = json.load(fh)
        xyz = fl.load_points(ply)
        if len(xyz) < 3:
            return {}
        P = np.asarray(xyz, dtype=float)

        rows = []
        for cam in cams:
            name = cam.get("img_name", "")
            mp = Path(mask_dir) / name
            if not mp.is_file():
                # 掩码叫 frame_XXXX.png,相机叫 xxx.jpg → 按顺序配
                continue
            with Image.open(mp) as im:
                m = np.asarray(im.convert("L")) > 0
            if not m.any():
                continue
            R = np.asarray(cam["rotation"], dtype=float)
            C = np.asarray(cam["position"], dtype=float)
            d = P - C
            # 世界 → 相机:c = R^T · d
            xc = R[0, 0] * d[:, 0] + R[1, 0] * d[:, 1] + R[2, 0] * d[:, 2]
            yc = R[0, 1] * d[:, 0] + R[1, 1] * d[:, 1] + R[2, 1] * d[:, 2]
            zc = R[0, 2] * d[:, 0] + R[1, 2] * d[:, 1] + R[2, 2] * d[:, 2]
            ok = zc > 1e-9
            u = np.round(cam["fx"] * xc / np.where(ok, zc, 1.0) + cam["cx"]).astype(int)
            v = np.round(cam["fy"] * yc / np.where(ok, zc, 1.0) + cam["cy"]).astype(int)
            inb = ok & (u >= 0) & (u < m.shape[1]) & (v >= 0) & (v < m.shape[0])
            hit = np.zeros(len(P), dtype=bool)
            hit[inb] = m[v[inb], u[inb]]
            rows.append({
                "img_name": name,
                "in_frame_ratio": float(inb.mean()),
                "in_mask_ratio": float(hit.sum()) / max(1, len(P)),
            })
        if not rows:
            return {}
        return {
            "n_points": int(len(P)),
            "per_frame": rows,
            # 命中率之和:正常情况下 ≥ 1(一帧都投不中就是彻底错位)
            "sum_in_mask_ratio": float(sum(r["in_mask_ratio"] for r in rows)),
            "min_in_mask_ratio": float(min(r["in_mask_ratio"] for r in rows)),
            "mean_in_mask_ratio": float(sum(r["in_mask_ratio"] for r in rows)) / len(rows),
        }
    except Exception as exc:
        print(f"[tilt_api] 重投影自检失败(不影响倾斜角): {exc}", file=sys.stderr)
        return {}


def _ground_normal_stability(inliers, normal, n_boot: int = 200,
                             max_pts: int = 20000, seed: int = 0) -> dict:
    """地面法向的**采样稳定性**(度)。

    做法:对平面内点做自助重采样 → 最小二乘重新拟合 → 看新法向偏离原法向多少度。

    ⚠️ 这个数只反映「同一份点云上,拟合本身有多稳」,**不包含**「换一次 VGGT
    推理,深度图变了」带来的系统性差异 —— 实测那一项能到 ~1°,比这里大一个量级。
    两项都要看:本项小 ⇒ 拟合没问题,误差在深度图上游。
    """
    try:
        import numpy as np

        pts = np.asarray(inliers, dtype=float)
        if len(pts) < 30:
            return {}
        rng = np.random.default_rng(seed)
        if len(pts) > max_pts:
            pts = pts[rng.choice(len(pts), max_pts, replace=False)]
        m = len(pts)
        ref = np.asarray(normal, dtype=float)
        angs = []
        for _ in range(n_boot):
            s = pts[rng.choice(m, m, replace=True)]
            c = s.mean(axis=0)
            _u, _sv, vt = np.linalg.svd(s - c, full_matrices=False)
            nv = vt[2]
            if float(nv @ ref) < 0:
                nv = -nv
            cos = max(-1.0, min(1.0, float(nv @ ref)))
            angs.append(math.degrees(math.acos(cos)))
        a = np.asarray(angs)
        return {
            "sigma_deg": float(a.std()),
            "p05_deg": float(np.percentile(a, 5)),
            "p95_deg": float(np.percentile(a, 95)),
            "n_bootstrap": n_boot,
            "n_points_used": int(m),
        }
    except Exception as exc:
        print(f"[tilt_api] 地面法向稳定性估计失败(不影响倾斜角): {exc}", file=sys.stderr)
        return {}


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────
def run_pipeline(params: TiltParams, out_dir: str,
                 progress_cb: Optional[Callable] = None) -> dict:
    """跑完整条管线,返回摘要 dict。

    progress_cb(step, frac, detail) —— frac 是该步内部的进度(0~1)。
    任一步失败 → 抛 PipelineError(带 step 和日志路径),**不会**返回一个假角度。
    """
    t_start = time.time()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    steps: list = []

    def report(step: str, detail: str, frac: float = 0.0) -> None:
        if progress_cb:
            try:
                progress_cb(step, frac, detail)
            except Exception:
                pass

    def done(name: str, seconds: float, **extra) -> None:
        steps.append({"name": name, "seconds": round(seconds, 2), **extra})

    images_dir = str(params.images_dir or "")
    both_reused = bool(params.pole_seg_dir) and bool(params.ground_seg_dir)
    if not both_reused and not os.path.isdir(images_dir):
        raise PipelineError("setup", f"输入目录不存在: {images_dir}",
                            code=ERR_INPUT_INVALID)

    # ── ① SAM3 词表分割(pole / ground 两套)────────────────────────────────
    seg_root = out / "seg"
    seg_pole = seg_root / "pole"
    seg_ground = seg_root / "ground"

    for name, vocab_path, seg_dir, reuse in (
        ("sam3_pole", params.pole_vocab, seg_pole, params.pole_seg_dir),
        ("sam3_ground", params.ground_vocab, seg_ground, params.ground_seg_dir),
    ):
        if reuse:
            report(name, f"复用已有分割结果 {reuse}", 1.0)
            n = _reuse_seg(reuse, seg_dir)
            done(name, 0.0, reused=True, source=str(reuse), frames=n)
            continue
        report(name, "读词表、加载模型", 0.0)
        try:
            t = _segment(vocab_path, images_dir, str(seg_dir), params,
                         lambda d, f, _n=name: report(_n, d, f))
        except PipelineError:
            raise
        except Exception as exc:
            # SAM3 抛的错(如"目录里没有图片")要带上是 pole 还是 ground 这一步
            raise PipelineError(name, f"SAM3 分割失败: {exc}",
                                code=ERR_SAM3_FAILED,
                                detail={"side": name,
                                        "exception": f"{type(exc).__name__}: {exc}"},
                                ) from exc
        done(name, t, prompts=_read_prompts(vocab_path),
             frames=_count_frames(seg_dir / "masks"))

    n_pole = _count_frames(seg_pole / "masks")
    n_ground = _count_frames(seg_ground / "masks")
    if n_pole == 0 or n_ground == 0:
        raise PipelineError(
            "sam3",
            f"分割结果为空(pole {n_pole} 帧 / ground {n_ground} 帧),"
            f"检查词表和 SAM3 参数",
            code=ERR_MASK_EMPTY,
        )

    # 掩码是不是「全空」——词表写错(比如写成图里根本不存在的词)时,
    # SAM3 不会报错,只会给出 0 像素的掩码,后面一直到 fit_line 才炸。
    # 这里提前拦下来,并把命中率报出来。
    for name, seg_dir, vocab_path in (
        ("sam3_pole", seg_pole, params.pole_vocab),
        ("sam3_ground", seg_ground, params.ground_vocab),
    ):
        cov = _mask_coverage(seg_dir / "masks")
        if cov["frames"] == 0:
            continue
        if cov["nonzero_frames"] == 0:
            prompts = _read_prompts(vocab_path)
            raise PipelineError(
                name,
                f"掩码全空:词表 {prompts} 在这批图里一个像素都没命中"
                f"(SAM3 不会报错,只会给空掩码)。"
                f"确认词表里的词在这批图上确实存在",
                str(seg_dir / "metadata.json"),
                code=ERR_MASK_EMPTY,
                detail={"side": name, "prompts": prompts,
                        "frames": cov["frames"],
                        "nonzero_frames": cov["nonzero_frames"]},
            )
    if n_pole != n_ground:
        raise PipelineError(
            "sam3", f"pole({n_pole} 帧)与 ground({n_ground} 帧)帧数对不上",
            code=ERR_SAM3_FAILED,
        )

    # ── ② VGGT npz ────────────────────────────────────────────────────────
    # 必须喂 SAM3 的 images/ 目录:那里的 PNG 已 EXIF 转正,且文件名就是规范帧序。
    npz_path = out / "predictions.npz"
    if params.vggt_npz:
        report("vggt", f"复用已有 npz {params.vggt_npz}", 1.0)
        if not os.path.isfile(params.vggt_npz):
            raise PipelineError("vggt", f"指定的 npz 不存在: {params.vggt_npz}",
                                code=ERR_VGGT_FAILED)
        shutil.copyfile(params.vggt_npz, npz_path)
        t = 0.0
        done("vggt", t, reused=True, path=str(npz_path))
    else:
        report("vggt", "VGGT-Ω 推理中", 0.0)
        vggt_out = out / "vggt"
        t = _run_cmd(
            [sys.executable, config.VGGT_SCRIPT, str(seg_pole / "images"), str(vggt_out)],
            cwd=os.path.dirname(config.VGGT_SCRIPT) or ".",
            log_path=str(logs / "02_vggt.log"),
            step="vggt",
            extra_env={"VGGT_ROOT": config.VGGT_ROOT},
            code=ERR_VGGT_FAILED,
        )
        produced = vggt_out / "predictions.npz"
        if not produced.is_file():
            raise PipelineError("vggt", "VGGT 没有产出 predictions.npz",
                                str(logs / "02_vggt.log"),
                                code=ERR_POINT_CLOUD_MISSING)
        produced.replace(npz_path)
        done("vggt", t, path=str(npz_path))

    # npz 是不是「真的匹配上了」:字段齐不齐、帧数对不对、点云是不是全 NaN。
    # VGGT 匹配不到时不会报错,只会给出一个内容全废的 npz —— 这里直接判失败。
    npz_info = _check_vggt_npz(npz_path, seg_pole / "images",
                               str(logs / "02_vggt.log"))
    steps[-1].update(npz_info)
    report("vggt", f"npz 校验通过({npz_info.get('frames')} 帧)", 1.0)

    # ── ③ 相机几何(补边感知)──────────────────────────────────────────────
    # gsclean 的 scale_intrinsics() 漏了 VGGT 画布的补边、而且所有帧套第 1 帧
    # 的分辨率 → 竖图的主点会偏掉两百多像素,掩码选点会选到杆旁边的桌面。
    # 这里按 load_fn.py 的真实流程重算一份 cameras.json,后面用它重跑选点。
    report("cameras", "按 VGGT 画布重算相机内参", 0.0)
    t = time.time()
    cams, geom_info = _vggt_cameras(npz_path, seg_pole / "images")
    up_hint = vggt_geom.camera_up_hint(cams)
    t_cams = time.time() - t
    done("cameras", t_cams, canvas=geom_info.get("canvas"),
         up_hint=[round(x, 4) for x in up_hint])

    # ── ④ run_cleaning_points ×2 ──────────────────────────────────────────
    # 每侧跑两次:
    #   1) --vggt_npz :由 npz 出点云(vggt_points.ply)+ gsclean 自己的 cameras.json
    #   2) --points + 我们算好的 cameras.json:用**正确**的内参重做掩码选点
    clean_pole = out / "clean" / "pole"
    clean_ground = out / "clean" / "ground"
    for name, seg, clean in (
        ("clean_pole", seg_pole, clean_pole),
        ("clean_ground", seg_ground, clean_ground),
    ):
        report(name, "清洗点云中", 0.0)
        t = _run_cmd(
            [
                sys.executable, "run_cleaning_points.py",
                "--vggt_npz", str(npz_path),
                "--mask_input", str(seg / "masks"),
                "--images_dir", str(seg / "images"),
                "--output_dir", str(clean),
            ],
            cwd=str(config.GSCLEAN_DIR),
            log_path=str(logs / f"03_{name}.log"),
            step=name,
            code=ERR_CLEAN_FAILED,
        )
        if not (clean / "final_cleaned.ply").is_file():
            raise PipelineError(name, "清洗没有产出 final_cleaned.ply",
                                str(logs / f"03_{name}.log"),
                                code=ERR_POINT_CLOUD_MISSING)
        # 用正确的内参重做选点
        raw_cams = clean / "cameras.json"
        if raw_cams.is_file():
            shutil.copyfile(raw_cams, clean / "cameras_gsclean_raw.json")
        with open(clean / "cameras.json", "w", encoding="utf-8") as fh:
            json.dump(cams, fh, indent=2, ensure_ascii=False)
        t2 = _run_cmd(
            [
                sys.executable, "run_cleaning_points.py",
                "--points", str(clean / "vggt_points.ply"),
                "--cameras_json", str(clean / "cameras.json"),
                "--mask_input", str(seg / "masks"),
                "--output_dir", str(clean),
            ],
            cwd=str(config.GSCLEAN_DIR),
            log_path=str(logs / f"03b_{name}.log"),
            step=name,
            code=ERR_CLEAN_FAILED,
        )
        if not (clean / "final_cleaned.ply").is_file():
            raise PipelineError(name, "重选点没有产出 final_cleaned.ply",
                                str(logs / f"03b_{name}.log"),
                                code=ERR_POINT_CLOUD_MISSING)
        # 点云文件在,但一个点都没有 ⇒ 等于没匹配上,必须报错,不能拿它去算角度
        n_pts = _ply_point_count(clean / "final_cleaned.ply")
        if n_pts == 0:
            raise PipelineError(
                name,
                f"点云是空的({clean / 'final_cleaned.ply'} 里 0 个点)—— "
                f"掩码没选中任何像素,或 VGGT 没匹配上",
                str(logs / f"03b_{name}.log"),
                code=ERR_POINT_CLOUD_EMPTY,
                detail={"side": name, "ply": str(clean / "final_cleaned.ply")},
            )
        done(name, t + t2, out=str(clean), points=n_pts)

    # ── ⑤ fit_line:用地面点云定「上方向」────────────────────────────────
    # 和 3dgs/gsclean 的手工流程**逐字一致**:
    #     python fit_line.py --ply X.ply --ground_ply ground.ply --ground_inlier_dist 0.02
    # 上方向 = 地面点云拟合出的平面法向(fit_line.parse_up 自己拟平面),
    # 阈值用同一个 --ground_inlier_dist。
    report("fit_line", "拟合杆轴 + 地面定上方向", 0.0)
    ground_ply = clean_ground / "final_cleaned.ply"
    ground_info = _ground_plane(
        str(ground_ply), params.ground_inlier_dist, up_hint
    )
    if not ground_info:
        raise PipelineError(
            "fit_line",
            "地面点云拟合不出平面,定不了上方向",
            str(logs / "03b_clean_ground.log"),
            code=ERR_FIT_LINE_FAILED,
        )
    tilt_json = out / "tilt.json"
    fit_cmd = [
        sys.executable, "fit_line.py",
        "--ply", str(clean_pole / "final_cleaned.ply"),
        "--ground_ply", str(ground_ply),
        "--cameras_json", str(clean_pole / "cameras.json"),
        "--method", "layered",
        "--layer_count", str(params.layer_count),
        "--layer_mode", config.FIT_LAYER_MODE,
        "--layer_center", config.FIT_LAYER_CENTER,
        "--layer_bootstrap", str(params.layer_bootstrap),
        "--json_out", str(tilt_json),
    ]
    # 地面平面拟合的内点阈值:默认 0.02(和手工命令一致);null = 不给 = fit_line 自动
    if params.ground_inlier_dist is not None:
        fit_cmd += ["--ground_inlier_dist", str(params.ground_inlier_dist)]
    # 杆点云的内点阈值:不传 = fit_line 自己按 3× 中位最近邻距离自动定
    if params.pole_inlier_dist is not None:
        fit_cmd += ["--inlier_dist", str(params.pole_inlier_dist)]
    t = _run_cmd(
        fit_cmd,
        cwd=str(config.GSCLEAN_DIR),
        log_path=str(logs / "04_fit_line.log"),
        step="fit_line",
        code=ERR_FIT_LINE_FAILED,
    )
    if not tilt_json.is_file():
        raise PipelineError("fit_line", "fit_line 没有产出 JSON",
                            str(logs / "04_fit_line.log"),
                            code=ERR_FIT_LINE_FAILED)
    done("fit_line", t, json_out=str(tilt_json))

    with open(tilt_json, "r", encoding="utf-8") as fh:
        tj = json.load(fh)

    # fit_line 的完整报告(命令 + stdout),和手工跑 fit_line.py 看到的一模一样
    fit_log = logs / "04_fit_line.log"
    try:
        fit_report = fit_log.read_text(encoding="utf-8")
    except OSError:
        fit_report = ""

    result = _summarize(
        tj,
        out=out,
        params=params,
        steps=steps,
        elapsed=time.time() - t_start,
        ground_ply=str(clean_ground / "final_cleaned.ply"),
        up_hint=up_hint,
        geom_info=geom_info,
        fit_cmd=" ".join(str(c) for c in fit_cmd),
        fit_report=fit_report,
        fit_log=str(fit_log),
    )
    with open(out / "result.json", "w", encoding="utf-8") as fh:
        json.dump(_minimal_result(result), fh, indent=2, ensure_ascii=False)
    # 全量结果另存一份:result.json 按用户口径已经精简到只剩 tilt_block。
    with open(out / "result_full.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    return result


# ─────────────────────────────────────────────────────────────────────────────
# 小工具
# ─────────────────────────────────────────────────────────────────────────────
def _read_prompts(path: str):
    try:
        if str(config.SAM3_API_DIR) not in sys.path:
            sys.path.insert(0, str(config.SAM3_API_DIR))
        import vocab

        return vocab.read_prompts(path)
    except Exception:
        return None


def _count_frames(masks_dir: Path) -> int:
    if not masks_dir.is_dir():
        return 0
    return len([p for p in masks_dir.glob("frame_*.png")])


def _mask_coverage(masks_dir: Path) -> dict:
    """掩码命中率:有几帧非空、平均非空像素占比。

    用来在早期发现「词表写错 → SAM3 给出全空掩码」这种情况。
    """
    try:
        from PIL import Image
    except Exception:
        return {"frames": 0, "nonzero_frames": 0, "mean_nonzero_fraction": None}

    files = sorted(masks_dir.glob("frame_*.png")) if masks_dir.is_dir() else []
    if not files:
        return {"frames": 0, "nonzero_frames": 0, "mean_nonzero_fraction": None}
    nonzero = 0
    fracs = []
    for p in files:
        try:
            with Image.open(p) as im:
                a = im.convert("L")
                w, h = a.size
                nz = sum(1 for v in a.getdata() if v > 0)
        except Exception:
            continue
        if nz > 0:
            nonzero += 1
        fracs.append(nz / float(max(1, w * h)))
    return {
        "frames": len(files),
        "nonzero_frames": nonzero,
        "mean_nonzero_fraction": (sum(fracs) / len(fracs)) if fracs else None,
    }


def _summarize(tj: dict, out: Path, params: TiltParams, steps: list,
               elapsed: float, ground_ply: str,
               up_hint=None, geom_info: Optional[dict] = None,
               fit_cmd: str = "", fit_report: str = "",
               fit_log: str = "") -> dict:
    """从 fit_line 的 JSON 里抽出一份适合当 API 返回体的摘要。"""
    up = tj.get("up") or {}
    line = tj.get("line") or {}
    layered = tj.get("layered") or {}
    lline = layered.get("line") or {}
    cylinder = tj.get("cylinder") or {}

    # 两个角:
    #   ang_vert = 杆轴与「上方向」(= 地面平面法向)的夹角,0° = 完全竖直
    #   ang_gnd  = 杆轴与「地平面本身」的夹角,90° = 完全竖直   ← **倾斜角按这个口径输出**
    # 用户口径(2026-11-27):「倾斜角是与地平面的夹角」。
    ang_vert = up.get("angle_to_vertical_deg")
    ang_gnd = up.get("angle_to_ground_deg")
    if ang_vert is None or ang_gnd is None:
        raise PipelineError(
            "fit_line",
            "fit_line 的结果里没有 up.angle_to_vertical_deg / up.angle_to_ground_deg",
            fit_log or None,
            code=ERR_FIT_LINE_FAILED,
        )
    tilt = ang_gnd

    # 端点按「沿上方向的高度」排序:高的那端是杆顶。
    endpoints = line.get("endpoints") or []
    up_vec = up.get("vector") or [0.0, 0.0, 1.0]
    if len(endpoints) == 2:
        dots = [sum(a * b for a, b in zip(p, up_vec)) for p in endpoints]
        base_end, top_end = (endpoints[0], endpoints[1]) if dots[0] <= dots[1] else (endpoints[1], endpoints[0])
    else:
        base_end = top_end = None

    geometry: dict = {"base_end": base_end, "top_end": top_end}
    ground = _ground_plane(ground_ply, params.ground_inlier_dist, up_hint)
    if ground is not None:
        geometry["ground_plane"] = ground
    if geom_info:
        geometry["cameras"] = {
            "canvas": geom_info.get("canvas"),
            "npz_canvas": geom_info.get("npz_canvas"),
            "per_frame": geom_info.get("per_frame"),
            "up_hint": [round(x, 6) for x in (up_hint or [])],
            "note": "内参按 VGGT 画布补边换算(gsclean 的 scale_intrinsics 漏了补边)",
        }

    if base_end is not None and top_end is not None:
        # 竖直方向 = 地面法向(这个点云的世界 XY 不是水平面)。
        # 杆长 = 两端点距离;顶端水平偏移 = Δ 去掉沿竖直方向的分量。
        delta = [a - b for a, b in zip(top_end, base_end)]
        height = sum(c * c for c in delta) ** 0.5
        along = sum(a * b for a, b in zip(delta, up_vec))
        perp = [d - along * u for d, u in zip(delta, up_vec)]
        top_offset = sum(c * c for c in perp) ** 0.5
        geometry["height"] = height
        geometry["top_offset"] = top_offset
        geometry["top_offset_ratio"] = (top_offset / height) if height > 1e-9 else None
        # 自洽性:tan(倾角) 应该 ≈ top_offset / 沿竖直的高度
        # 注意:这是「与竖直(地平面法向)的夹角」口径(0° = 竖直);
        #       与地平面本身的夹角(90° = 竖直)是它的补角,见 tilt_to_ground_plane_deg。
        geometry["tilt_from_geometry_deg"] = (
            math.degrees(math.atan2(top_offset, abs(along))) if abs(along) > 1e-9 else None
        )
        if geometry["tilt_from_geometry_deg"] is not None:
            geometry["tilt_to_ground_plane_deg"] = 90.0 - geometry["tilt_from_geometry_deg"]

    boot = lline.get("bootstrap") or {}
    up_stab = (ground or {}).get("stability") or {}

    # 重建自检:点云投回各帧掩码的命中率(抓帧序错位 / 深度坏)
    reproj = _reprojection_check(
        str(out / "seg" / "pole" / "masks"),
        str(out / "clean" / "pole" / "cameras.json"),
        str(out / "clean" / "pole" / "final_cleaned.ply"),
    )

    # 地面内点阈值的敏感性:同一份点云,换 --ground_inlier_dist 会差多少
    axis = line.get("direction")
    sens = []
    if axis:
        sens = _ground_threshold_sensitivity(
            ground_ply, axis,
            [("auto", None), ("0.005", 0.005), ("0.01", 0.01),
             ("0.02", 0.02), ("0.03", 0.03), ("0.05", 0.05)],
            up_hint=up_hint,
        )

    result = {
        "tilt_deg": tilt,
        "tilt_source": "fit_line / up.angle_to_ground_deg",
        # 口径写死,免得和 fit_line 报告里的另一个角搞混:
        #   tilt_deg           = 杆轴与**地平面本身**的夹角,90° = 完全竖直(用户口径)
        #   angle_to_vertical_deg = 杆轴与**地平面法向(上方向)**的夹角,0° = 完全竖直
        # 两者互为补角(和 = 90°)。fit_line 报告里分别叫「与地平面夹角」和「与竖直方向夹角」。
        "tilt_deg_definition": (
            "杆轴与地平面(本身)的夹角;90° = 完全竖直,0° = 完全躺倒。"
            "= fit_line 的「与地平面夹角」;与地平面法向的夹角见 angle_to_vertical_deg(补角)"
        ),
        "angle_to_vertical_deg": ang_vert,
        "angle_to_ground_plane_deg": ang_gnd,
        "up": {
            "source": "ground_plane",
            "description": (
                "地面点云拟合的平面法向 —— 和 3dgs/gsclean 的手工流程一致:"
                "fit_line --ground_ply <地面点云> --ground_inlier_dist "
                f"{params.ground_inlier_dist if params.ground_inlier_dist is not None else 'auto'}。"
                "法向的正负号由 fit_line 的「翻到 +Z 半空间」规则定(VGGT 世界系 +Z 是相机前方,"
                "不是天顶);fit_line 会把杆轴符号对齐到上方向,打印的角度永远是锐角,"
                "所以这个符号不影响角度数值。"
            ),
            "fit_line_source": up.get("source"),
            "vector": up.get("vector"),
            "angle_to_ground_deg": up.get("angle_to_ground_deg"),
            "lean_direction": up.get("lean_direction"),
            "orientation": (ground or {}).get("orientation"),
            # 按相机姿态定号的「物理上方向」(只参考,不影响角度数值)
            "normal_camera_up": (ground or {}).get("normal_camera_up"),
            "up_hint": [round(x, 6) for x in (up_hint or [])],
            # 地面平面 RANSAC 的阈值口径(自动还是显式、实际值多少)
            "ground_inlier_dist_used": (ground or {}).get("inlier_dist_used"),
            "ground_inlier_dist_auto": (ground or {}).get("inlier_dist_auto"),
            "ground_inlier_dist_source": (ground or {}).get("inlier_dist_source"),
            "ground_point_spacing": (ground or {}).get("point_spacing"),
            # 换阈值 → 上方向和倾斜角各是多少
            "sensitivity": sens,
        },
        "quality": {
            "n_points": tj.get("n_points"),
            "n_inliers": tj.get("n_inliers"),
            "inlier_ratio": tj.get("inlier_ratio"),
            "residual_rms": tj.get("residual_rms"),
            "cross_section_radius": tj.get("cross_section_radius"),
            "linearity_s1_over_s2": tj.get("linearity_s1_over_s2"),
            "direction_spread_deg": tj.get("direction_spread_deg"),
            "line_source": tj.get("line_source"),
            "angle_direct_vs_layered_deg": tj.get("angle_direct_vs_layered_deg"),
            # 注意:这是**杆轴方向**的离散度,不是倾斜角本身的置信区间
            "axis_stability": {
                "loo_max_deg": lline.get("loo_max_deg"),
                "bootstrap": {
                    "n": boot.get("n"),
                    "angle_median_deg": boot.get("angle_median_deg"),
                    "angle_p05_deg": boot.get("angle_p05_deg"),
                    "angle_p95_deg": boot.get("angle_p95_deg"),
                },
            },
            # 上方向(地面法向)的采样稳定性 —— 倾斜角 = 杆轴与上方向的夹角,
            # 上方向抖 σ,角度就抖 σ。实测这一项比杆轴那项大得多。
            "up_stability": up_stab,
            # 重建自检:点云投回各帧掩码的命中率
            "reprojection": reproj,
            # 保守的倾斜角不确定度(只算上方向这一项,不含 VGGT 换次推理的深度差)
            "tilt_uncertainty_deg": up_stab.get("p95_deg"),
        },
        "geometry": geometry,
        "cylinder": {
            "ok": cylinder.get("ok"),
            "radius_r0": (cylinder.get("radius") or {}).get("r0"),
            "taper_k": (cylinder.get("taper") or {}).get("k"),
            "axis_offset": (cylinder.get("axis") or {}).get("offset"),
            "axis_offset_ratio": (cylinder.get("axis") or {}).get("offset_ratio"),
            "warnings": cylinder.get("warnings") or [],
        },
        # fit_line 的完整报告:命令 + stdout,和手工跑 fit_line.py 看到的一致
        "fit_line": {
            "cmd": fit_cmd,
            "report": fit_report,
            "tilt_block": _tilt_block(fit_report),
            "log": fit_log,
            "json": str(out / "tilt.json"),
            # 报告里那几个关键数字,单独列出来方便程序读
            "up_source": up.get("source"),
            "up_vector": up.get("vector"),
            "angle_to_vertical_deg": up.get("angle_to_vertical_deg"),
            "angle_to_ground_deg": up.get("angle_to_ground_deg"),
            "lean_direction": up.get("lean_direction"),
            "p0": line.get("p0"),
            "direction": line.get("direction"),
            "endpoints": line.get("endpoints"),
            "n_points": tj.get("n_points"),
            "n_inliers": tj.get("n_inliers"),
            "inlier_ratio": tj.get("inlier_ratio"),
            "residual_rms": tj.get("residual_rms"),
            "line_source": tj.get("line_source"),
            "warnings": (cylinder.get("warnings") or []),
        },
        "params": {
            "images_dir": params.images_dir,
            "confidence": params.confidence,
            "min_area_fraction": params.min_area_fraction,
            "max_area_fraction": params.max_area_fraction,
            "min_visible_pixels": params.min_visible_pixels,
            "min_visible_fraction": params.min_visible_fraction,
            "pole_vocab": params.pole_vocab,
            "ground_vocab": params.ground_vocab,
            "vggt_npz": params.vggt_npz,
            "pole_seg_dir": params.pole_seg_dir,
            "ground_seg_dir": params.ground_seg_dir,
            "ground_inlier_dist": params.ground_inlier_dist,
            "pole_inlier_dist": params.pole_inlier_dist,
        },
        "steps": steps,
        "elapsed_sec": round(elapsed, 2),
        "artifacts": {
            "job_dir": str(out),
            "tilt_json": str(out / "tilt.json"),
            "result_json": str(out / "result.json"),
            "result_full_json": str(out / "result_full.json"),
            "predictions_npz": str(out / "predictions.npz"),
            "pole_ply": str(out / "clean" / "pole" / "final_cleaned.ply"),
            "ground_ply": str(out / "clean" / "ground" / "final_cleaned.ply"),
            "seg_pole": str(out / "seg" / "pole"),
            "seg_ground": str(out / "seg" / "ground"),
            "logs": str(out / "logs"),
        },
    }
    return result
