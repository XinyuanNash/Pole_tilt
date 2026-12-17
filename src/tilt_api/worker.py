"""杆塔倾斜角 MQ worker:消费 SDK 任务 → 取多帧图 → 跑倾斜管线 → 回传结果。

这个模块是**算法侧和平台侧的唯一接口**。它不实现任何倾斜算法 ——
整条管线(SAM3 词表分割 → VGGT → 洗点云 ×2 → `fit_line --ground_ply` 定上方向)
复用 `tilt_api.pipeline.run_pipeline()`,和 HTTP 版 `/api/tilt` 走的是同一份代码、
同一套参数、同一个 `result` 字段。

一条任务 = 一组图 = 一个结果:

    平台 → Redis 存 N 张 NPY(BGR uint8) → MQ 下发任务
      images.current_images = ["img:req:obj:0", "img:req:obj:1", ...]
    worker → 取图 → 落成 frame_%04d.png → 跑管线 → 取 tilt_block
    worker → MQ 结果队列
      {"task_id": "...", "status": "SUCCESS", "latency_ms": 145231.5, "error": "",
       "data": {"type": "region", "results": [
         {"label": "tilt", "confidence": 0.0, "shape": "polygon", "items": [],
          "attributes": {"tilt_block": "4.54"}}]}}

结果项按平台的约定来:固定 `shape=polygon` + `items=[]`(这条结果没有几何信息),
业务值放在 `attributes` 里。`tilt_block` 是「与竖直方向夹角」的数值文本 —— 和
HTTP API 的 `result.tilt_block` 是同一个数,只是这里不带单位和口径说明
(口径写在镜像契约 `contract.labels[].attributes` 的描述里)。

⚠️ **词表**:容器里 `TILT_POLE_VOCAB` / `TILT_GROUND_VOCAB` 指向的是用户改过的那两份
(`silver stick` / `sponge`),在杆塔照片上掩码像素为 0,跑不出角度。所以 worker
**不**用 `config.POLE_VOCAB` / `config.GROUND_VOCAB`,而是显式用 `src/wordlists` 下
这两份(`Utility pole` / `ground`+`land`+`floor`)。词表文件本身一个字都没改,
只是选哪一份。可用 `TILT_WORKER_POLE_VOCAB` / `TILT_WORKER_GROUND_VOCAB` 或
任务 `params` 覆盖。
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from algorithm_sdk.base import BaseAlgorithm
from algorithm_sdk.schema import Task

from . import config
from .jobs import brief_result
from .pipeline import PipelineError, TiltParams, run_pipeline

# ── 词表(见模块头部的说明)──────────────────────────────────────────────────
POLE_VOCAB = os.environ.get("TILT_WORKER_POLE_VOCAB") or config._first_existing(
    "/tilt/src/wordlists/pole_utility.txt",
    str(config.REPO_ROOT / "src" / "wordlists" / "pole_utility.txt"),
)
GROUND_VOCAB = os.environ.get("TILT_WORKER_GROUND_VOCAB") or config._first_existing(
    "/tilt/src/wordlists/ground_default.txt",
    str(config.REPO_ROOT / "src" / "wordlists" / "ground_default.txt"),
)

# ── 产物目录 ───────────────────────────────────────────────────────────────
# 和 HTTP 版的 job 目录分开:worker 的目录里多一层 sdk_jobs/,互不干扰。
WORK_ROOT = os.environ.get("TILT_WORKER_ROOT") or os.path.join(config.JOBS_ROOT, "sdk_jobs")
# 磁盘只剩 31G(/data3 99% 已用),每个 job 约 200MB,必须限量。
MAX_JOBS_KEPT = int(os.environ.get("TILT_WORKER_MAX_JOBS", "10"))

# ── 张数闸门 ───────────────────────────────────────────────────────────────
# 和 HTTP 版 /api/tilt/jobs 的上传闸门**同一个口径:5~7 张**
# (那边是入队前 400,这边是信封 FAILED)。
# MIN_IMAGES: 硬拦,少于这个数直接失败,平台侧从 error 里看到原因。
# MAX_IMAGES: 硬拦,多于这个数也失败(帧太多,一次推理的时间成本太高)。
#              设 0 = 不限上限。
MIN_IMAGES = int(os.environ.get("TILT_WORKER_MIN_IMAGES", "5"))
MAX_IMAGES = int(os.environ.get("TILT_WORKER_MAX_IMAGES", "7"))

# 任务 params 里可以逐项覆盖的管线参数(白名单,和 app.py::TiltRequest.to_params 一致)
_OVERRIDABLE = (
    "confidence", "min_area_fraction", "max_area_fraction",
    "min_visible_pixels", "min_visible_fraction",
    "pole_vocab", "ground_vocab",
    "layer_count", "layer_bootstrap",
    "ground_inlier_dist", "pole_inlier_dist",
)

# Redis key 末尾的序号:img:{requestId}:{objectId}:{imageIndex}
_INDEX_RE = re.compile(r":(\d+)$")

# ── 结果项 ─────────────────────────────────────────────────────────────────
# 平台按 label 认这条结果:label 必须落在平台下发的 type_list 里,也要和镜像
# 契约 contract.labels 的 label_en 一致(改了要跟平台同步)。
RESULT_LABEL = os.environ.get("TILT_WORKER_LABEL") or "tilt"
# 倾斜角是几何量,没有分类置信度 —— 按平台的惯例填 0。
RESULT_CONFIDENCE = 0.0
# 「  与竖直方向夹角: 4.54°   (0° = 完全竖直)」里的数值。
_TILT_VALUE_RE = re.compile(r"与竖直方向夹角:\s*([0-9]+(?:\.[0-9]+)?)\s*°")


def tilt_value(block: str) -> str:
    """从「--- 倾斜角 ---」块里取出「与竖直方向夹角」的数值文本。

    那一行的原文是 `  与竖直方向夹角: 4.54°   (0° = 完全竖直)`,这里只抠出
    `4.54` —— 平台的 attributes 放标量值,口径说明写在镜像契约里。
    """
    match = _TILT_VALUE_RE.search(block or "")
    if not match:
        raise ValueError("倾斜角块里没有「与竖直方向夹角」这一行")
    return match.group(1)


def result_item(label: str, block: str) -> dict[str, Any]:
    """平台约定的结果项:label + confidence + shape + items + attributes。

    这条结果没有几何信息(倾斜角是一个数),所以固定 `shape=polygon`、
    `items=[]`,业务值放在 `attributes` 里。
    """
    return {
        "label": label,
        "confidence": RESULT_CONFIDENCE,
        "shape": "polygon",
        "items": [],
        "attributes": {"tilt_block": tilt_value(block)},
    }


def _sort_by_index(keys: list[str]) -> list[str]:
    """按 Redis key 末尾的序号排序;只要有一个 key 解析不出序号,就保持原序。"""
    parsed = []
    for key in keys:
        m = _INDEX_RE.search(key)
        parsed.append(int(m.group(1)) if m else None)
    if not all(p is not None for p in parsed):
        return list(keys)
    return [k for _, k in sorted(zip(parsed, keys), key=lambda pair: pair[0])]


def _safe_name(task_id: str) -> str:
    """把 task_id 变成一个能当目录名的字符串(去掉 : 等字符,加一段哈希防撞名)。"""
    clean = re.sub(r"[^A-Za-z0-9_.-]", "_", task_id)[:80]
    digest = hashlib.sha1(task_id.encode("utf-8")).hexdigest()[:10]
    return f"{clean}-{digest}"


class TiltWorker(BaseAlgorithm):
    """杆塔倾斜角 worker。一条任务 = 一组图 = 一个倾斜角。"""

    # 结果载荷的类型标识,出现在 data.type。
    data_type = "region"

    def prepare(self) -> None:
        """后台线程预热 SAM3(首次约 2 分钟),免得第一个任务干等。"""
        def warm() -> None:
            try:
                from .pipeline import _import_sam3
                models, _vocab, _pipeline = _import_sam3()
                models.load_models()
            except Exception:
                self.logger.exception("SAM3 预热失败")

        threading.Thread(target=warm, name="tilt-worker-warmup", daemon=True).start()
        # VGGT 常驻服务并行预热(约 35s):权重只加载一次,以后每个任务省 ~26s。
        threading.Thread(target=self._warm_vggt, name="tilt-worker-vggt-warmup",
                         daemon=True).start()

    def _warm_vggt(self) -> None:
        """拉起 VGGT 常驻服务。起不来也不影响 —— 客户端第一次推理时会自动再拉。"""
        try:
            subprocess.run(
                [sys.executable, config.VGGT_SCRIPT, "--warmup"],
                env={**os.environ, "VGGT_ROOT": config.VGGT_ROOT},
                timeout=600,
                check=False,
            )
        except Exception:
            self.logger.exception("VGGT 常驻服务预热失败")

    # ── 主流程 ──────────────────────────────────────────────────────────────
    def process(self, task: Task) -> list[dict[str, Any]]:
        keys = self._image_keys(task)
        if not keys:
            raise ValueError(
                "任务没有图片:images 里既没有 current_images,current_image 也是空的")
        # 张数闸门:在**取图之前**就拦(不白拉 Redis),失败原因直接进信封的 error。
        n_keys = len(keys)
        if n_keys < MIN_IMAGES:
            raise ValueError(
                f"任务只有 {n_keys} 张图,杆塔倾斜算法至少要 {MIN_IMAGES} 张"
                f"(点云路线靠多帧约束,帧数太少重建不可靠)")
        if MAX_IMAGES and n_keys > MAX_IMAGES:
            raise ValueError(
                f"任务有 {n_keys} 张图,杆塔倾斜算法最多接受 {MAX_IMAGES} 张"
                f"(帧数太多,一次推理的时间成本太高)")

        job_dir = Path(WORK_ROOT) / _safe_name(task.task_id)
        images_dir = job_dir / "images"
        out_dir = job_dir / "out"
        try:
            self._write_frames(keys, images_dir)
            params = self._build_params(task, images_dir)
            try:
                result = run_pipeline(params, str(out_dir))
            except PipelineError as exc:
                # SDK 的信封里 error 只有一个字符串,把步名和错误分类也带上。
                raise RuntimeError(f"{exc.step} 失败[{exc.code}]: {exc}") from exc

            brief = brief_result(result)
            if not brief or not brief.get("tilt_block"):
                raise RuntimeError("管线跑完了但没拿到倾斜角")
            return [result_item(self._label(task), brief["tilt_block"])]
        finally:
            # 产物 200MB/条,不删会把 /data3 撑爆。只留结果和日志。
            self._cleanup(job_dir, out_dir)
            self._prune_jobs()

    # ── 结果项的 label ──────────────────────────────────────────────────────
    def _label(self, task: Task) -> str:
        """结果项的 label:必须是平台下发的 `type_list` 里的一个。

        默认用契约里登记的 `tilt`。平台那边还没换成新标签注册时,`type_list`
        里只有旧标签 —— 那就退回平台给的那个:报一个平台没订阅的 label,
        结果会被平台丢掉。
        """
        type_list = list(task.type_list or [])
        if RESULT_LABEL in type_list or not type_list:
            return RESULT_LABEL
        if len(type_list) == 1:
            self.logger.warning(
                "平台下发的 type_list=%s 里没有 %s,结果项 label 改用 %s",
                type_list, RESULT_LABEL, type_list[0])
            return type_list[0]
        return RESULT_LABEL

    @staticmethod
    def _image_keys(task: Task) -> list[str]:
        """取出这次任务的图片 Redis key(多图优先,单图兜底)。"""
        images = task.images
        keys: list[str] = []
        raw = images.get("current_images")
        if isinstance(raw, list):
            keys = [k for k in raw if k]
        elif isinstance(raw, str) and raw:
            keys = [raw]
        if not keys:
            single = images.get("current_image")
            if isinstance(single, str) and single:
                keys = [single]
        return _sort_by_index(keys)

    def _write_frames(self, keys: list[str], images_dir: Path) -> None:
        """从 Redis 取图,落成 images/frame_%04d.png。

        ⚠️ 这个目录里**只能有图片**:`gsclean` 的 `list_images` = `sorted(listdir)`
        不按扩展名过滤,多一个文件就 abort。
        ⚠️ 平台存的是 BGR,`cv2.imwrite` 收的也是 BGR,直接写就对,不用转 RGB。
        """
        shutil.rmtree(images_dir, ignore_errors=True)
        images_dir.mkdir(parents=True, exist_ok=True)

        arrays = self.image_client.get_many(keys)
        for i, (key, arr) in enumerate(zip(keys, arrays)):
            if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"图片 {key} 不是 (H,W,3) 三通道数组")
            if arr.dtype != np.uint8:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
            if not cv2.imwrite(str(images_dir / f"frame_{i:04d}.png"), arr):
                raise ValueError(f"图片 {key} 写盘失败")

        if MIN_IMAGES and len(arrays) < MIN_IMAGES:
            # 理论上 process() 已经在取图前拦住了;这里是兜底
            # (比如有人把 TILT_WORKER_MIN_IMAGES 设成 0 之外的怪值)。
            self.logger.warning("任务只有 %d 帧,点云重建质量可能不理想", len(arrays))

    # ── 参数 ────────────────────────────────────────────────────────────────
    @staticmethod
    def _build_params(task: Task, images_dir: Path) -> TiltParams:
        params = TiltParams(
            images_dir=str(images_dir),
            pole_vocab=POLE_VOCAB,
            ground_vocab=GROUND_VOCAB,
        )
        for name in _OVERRIDABLE:
            val = task.params.get(name)
            if val is not None:
                setattr(params, name, val)
        if task.params.get("ground_inlier_dist_auto"):
            params.ground_inlier_dist = None
        return params

    # ── 清理 ────────────────────────────────────────────────────────────────
    @staticmethod
    def _cleanup(job_dir: Path, out_dir: Path) -> None:
        """删掉重物(掩码/点云/npz ≈ 200MB),只留 result.json / tilt.json / logs/。"""
        for name in ("seg", "clean"):
            shutil.rmtree(out_dir / name, ignore_errors=True)
        try:
            (out_dir / "predictions.npz").unlink()
        except OSError:
            pass
        shutil.rmtree(job_dir / "images", ignore_errors=True)

    @staticmethod
    def _prune_jobs() -> None:
        """job 目录限量,最老的删掉。"""
        root = Path(WORK_ROOT)
        if not root.is_dir():
            return
        dirs = sorted(
            (d for d in root.iterdir() if d.is_dir()),
            key=lambda d: d.stat().st_mtime,
        )
        for old in dirs[:-MAX_JOBS_KEPT] if MAX_JOBS_KEPT > 0 else []:
            shutil.rmtree(old, ignore_errors=True)


def main() -> None:
    """worker 入口。配置从 /etc/algorithm/config.yaml 读(平台挂载)。"""
    TiltWorker().run()


if __name__ == "__main__":
    main()
