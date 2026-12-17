"""job 表 + 调度。

**一次只跑一个 job**,两个原因:

1. SAM3 的 processor 是进程级共享单例,`vocab.per_image_run` 会写它的
   confidence 阈值(`vocab.py:99`)—— 并发跑会互相踩阈值,结果不可复现;
2. 两个 job 同时跑会同时占显存(SAM3 3.45G + VGGT 4.58G),容易 OOM。

所以:一个 `ThreadPoolExecutor(max_workers=1)` 排队,外面再罩一把
`GPU_LOCK`(同步端点 `/api/tilt` 也要抢这把锁,免得它和后台 job 撞车)。
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from . import config
from .pipeline import PipelineError, TiltParams, _tilt_block_min, run_pipeline

# 整条管线的互斥锁(同步端点和后台 job 共用)
GPU_LOCK = threading.Lock()


def brief_result(result: Optional[dict]) -> Optional[dict]:
    """把完整结果压成**给后端用的精简版**。

    用户口径(2026-12-01):最终输出的 JSON **只剩一个 `tilt_block`**,
    块里只有「与竖直方向夹角」那一行 —— 和落盘的 `result.json` 同一个形式:

        {"tilt_block": "--- 倾斜角 ---\\n  与竖直方向夹角: 4.04°   (0° = 完全竖直)"}

    诊断用的东西(两个角度的数值、报告原文、敏感性表、稳定性、重投影自检……)
    只在 `detail=full` 时给。
    """
    if not result:
        return None
    block = ((result.get("fit_line") or {}).get("tilt_block") or "")
    return {"tilt_block": _tilt_block_min(block)}


@dataclass
class Job:
    job_id: str
    params: TiltParams
    out_dir: str
    status: str = "queued"           # queued / running / done / failed
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    progress: dict = field(default_factory=lambda: {"step": "queued", "detail": "排队中", "frac": 0.0})
    result: Optional[dict] = None
    error: Optional[dict] = None

    def to_dict(self, detail: str = "summary") -> dict:
        """`detail="summary"`(默认)给精简结果,`detail="full"` 给全量摘要。"""
        d = {
            "job_id": self.job_id,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "elapsed_sec": round((self.finished_at or time.time()) - self.created_at, 2),
            "progress": self.progress,
            "out_dir": self.out_dir,
        }
        if self.result is not None:
            d["result"] = (self.result if detail == "full"
                           else brief_result(self.result))
        if self.error is not None:
            d["error"] = self.error
        return d


class JobStore:
    def __init__(self, root: Optional[str] = None, max_workers: int = 1):
        self.root = Path(root or config.JOBS_ROOT)
        self.root.mkdir(parents=True, exist_ok=True)
        self._jobs: dict = {}
        self._order: list = []
        self._pending_delete: set = set()
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=max_workers,
                                        thread_name_prefix="tilt-job")

    # ── 提交 / 查询 ───────────────────────────────────────────────────────
    def submit(self, params: TiltParams, prepare=None) -> Job:
        """提交一个 job。

        `prepare(job)` 在入队**之前**同步调用一次(上传端点用它把上传的
        图片先落到 job 目录里,并把 `params.images_dir` 指过去)。
        prepare 抛异常 → 这个 job 不会进 job 表,半截目录也清掉。
        """
        job_id = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
        out_dir = self.root / job_id
        job = Job(job_id=job_id, params=params, out_dir=str(out_dir))
        if prepare is not None:
            try:
                prepare(job)
            except Exception:
                shutil.rmtree(out_dir, ignore_errors=True)
                raise
        with self._lock:
            self._jobs[job_id] = job
            self._order.append(job_id)
            expired = self._trim()
        # 磁盘清理放在锁外:每个 job 目录 ~200MB(npz 就 94MB),不删的话
        # 在 /data3 这种只剩几十 G 的卷上会无界增长。
        self._purge(expired)
        self._pool.submit(self._run, job)
        return job

    def get(self, job_id: str) -> Optional[Job]:
        with self._lock:
            return self._jobs.get(job_id)

    def wait(self, job_id: str, timeout: float) -> Optional[Job]:
        """等一个 job 跑完(最多 timeout 秒);没等到就返回当前状态。

        后端不想自己写轮询循环时用这个:`?wait=300` 一次调用就能拿到结果。
        """
        if timeout <= 0:
            return self.get(job_id)
        deadline = time.time() + timeout
        while True:
            job = self.get(job_id)
            if job is None or job.status in ("done", "failed"):
                return job
            if time.time() >= deadline:
                return job
            time.sleep(0.4)

    def list(self) -> list:
        with self._lock:
            return [self._jobs[j].to_dict() for j in reversed(self._order)]

    def _trim(self) -> list:
        """从内存表里摘掉最老的 job,返回它们的产物目录(待删)。"""
        expired = []
        while len(self._order) > config.MAX_JOBS_KEPT:
            old = self._order.pop(0)
            job = self._jobs.pop(old, None)
            if job is not None:
                expired.append(job)
        return expired

    def _purge(self, jobs: list) -> None:
        """删掉过期 job 的产物目录。

        还在跑/排队的先记下来,等它跑完再删 —— 否则那个目录就永远漏在盘上了。
        """
        if not config.MAX_JOBS_DISK:
            return
        for job in jobs:
            if job.status in ("queued", "running"):
                with self._lock:
                    self._pending_delete.add(job.job_id)
                continue
            self._delete_dir(job)

    def _delete_dir(self, job: Job) -> None:
        try:
            shutil.rmtree(job.out_dir, ignore_errors=True)
        except Exception as exc:  # 删不掉不算错,只是占着盘
            print(f"[tilt_api] 清理旧 job 目录失败 {job.out_dir}: {exc}",
                  file=sys.stderr)

    # ── 真正跑 ───────────────────────────────────────────────────────────
    def _run(self, job: Job) -> None:
        with self._lock:
            job.status = "running"
            job.started_at = time.time()
        job.progress = {"step": "start", "detail": "开始", "frac": 0.0}

        def _cb(step: str, frac: float, detail: str) -> None:
            job.progress = {"step": step, "detail": detail, "frac": round(float(frac), 3)}

        try:
            with GPU_LOCK:
                result = run_pipeline(job.params, job.out_dir, progress_cb=_cb)
            job.result = result
            job.status = "done"
            job.progress = {"step": "done", "detail": "完成", "frac": 1.0}
        except PipelineError as exc:
            job.status = "failed"
            # 统一的错误体:code(机器可读)/ step / message / log_path / detail
            job.error = exc.to_dict()
        except Exception as exc:  # 未预期的异常
            job.status = "failed"
            job.error = {
                "code": "internal_error",
                "step": "unknown",
                "message": f"{type(exc).__name__}: {exc}",
                "log_path": None,
                "detail": {"traceback": traceback.format_exc()},
            }
        finally:
            if job.error is not None:
                # API 给后端只回一句错误信息;结构化的这份落盘,方便事后排查
                try:
                    with open(Path(job.out_dir) / "error.json", "w",
                              encoding="utf-8") as fh:
                        json.dump(job.error, fh, indent=2, ensure_ascii=False)
                except OSError:
                    pass
            with self._lock:
                job.finished_at = time.time()
                evicted = job.job_id in self._pending_delete
                self._pending_delete.discard(job.job_id)
            # 这个 job 在跑的过程中被挤出内存表了 → 产物目录一并清掉
            if evicted and config.MAX_JOBS_DISK:
                self._delete_dir(job)


_STORE: Optional[JobStore] = None
_STORE_LOCK = threading.Lock()


def get_store() -> JobStore:
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = JobStore()
        return _STORE
