"""杆塔倾斜角 API(FastAPI)。

    POST /api/tilt/jobs            提交任务(推荐)。**目录和上传是同一个入口**
    GET  /api/tilt/jobs/{job_id}   查状态 / 进度 / 结果(?wait=N 可以等它跑完)
    GET  /api/tilt/jobs            列历史任务
    GET  /api/tilt/jobs/{id}/artifacts/{path}   下载产物
    POST /api/tilt                 同步跑完直接返回(十几分钟,客户端要设长超时)
    GET  /api/health               健康检查(SAM3 模型是否预热好)

**提交任务有两种输入,走的是同一条流程**:

    application/json       {"images_dir": "/tilt/data/pole1/images", "wait_seconds": 600}
    multipart/form-data    files=@a.jpg,@b.jpg,…        (按拍摄顺序排)

不管哪种,最终都是「把图片放到一个目录 → 跑同一条管线 → 出倾斜角」,
**上传完自动进管线**,不用再调第二个接口。

multipart 里也可以传**整个文件夹**:
    - `files=@pole1.zip` —— 打包好的 zip,服务端解开取里面的图片;
    - `files=@pole1/images/frame_0000.png` —— 文件名带相对路径
      (浏览器「选择文件夹」就是这种),服务端按路径还原目录结构。
里面的图片会被**拉平重命名**成 `frame_0000.<ext>` …(下游只认文件名序),
并按相对路径排序(和服务器端目录模式同口径)。

⚠️ **上传的图片张数必须在 5~7 张之间**(可env 调):少了或多了直接 **400**,
**不进管线**(job 都不会建)。这条只管上传;走服务器端目录(`images_dir`)不受限。

返回体分两种:
    detail=summary(默认)—— result 里只有一个 tilt_block,块内只有「与竖直方向夹角」那一行
                          (和落盘的 result.json 同一个形式)
    detail=full           —— 整个结果 dict:两个角度的数值、fit_line 报告原文、
                          敏感性表、稳定性、重投影自检等诊断字段

**错误约定(给后端程序用)**:
    任何错误响应**就一句话**:
        {"detail": "<错误信息>"}
    后端不用解析结构、不用认错误码 —— 把 `detail` 拿去显示/记日志就行。
    HTTP 状态码:
        202 —— 提交成功,还在跑(自己轮询 GET /api/tilt/jobs/{id})
        200 —— 提交成功,已经在等待窗口内跑完
        400 —— 请求本身不合法(图片张数不对、目录不存在…)
        404 —— 没有这个 job / 没有这个文件
        413 —— 上传超上限(文件数 / 大小)
        422 —— 查询/请求参数不合法
        500 —— **管线跑失败了**(SAM3 报错、掩码全空、VGGT 没匹配上、点云为空…)
    轮询接口 `GET /api/tilt/jobs/{id}` **永远返回 200**(它是状态查询),
    要看 `status` 字段:done / failed / queued / running;
    它里面的 `error` 仍是结构化的(code/step/log_path),方便排查。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from . import config
from .inputs import move_into_job, parse_request, stage_uploads
from .jobs import Job, brief_result, get_store
from .pipeline import TiltParams

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("tilt_api")

# ── SAM3 预热状态 ──────────────────────────────────────────────────────────
_MODEL_STATE = {"ready": False, "error": None, "loading": False}


def _warmup() -> None:
    """后台预热 SAM3 模型(约 2 分钟)。

    放后台线程是为了**让端口立刻 bind**,不用等模型加载完才起服务;
    `/api/health` 用 models_ready 告诉调用方准备好了没。
    """
    # VGGT 常驻服务并行预热:它要读 4.58 GB 的权重(约 35s),不占 SAM3 的时间。
    threading.Thread(target=_warmup_vggt, name="tilt-vggt-warmup",
                     daemon=True).start()
    _MODEL_STATE["loading"] = True
    try:
        from .pipeline import _import_sam3

        models, _vocab, _pipeline = _import_sam3()
        models.load_models()
        _MODEL_STATE["ready"] = True
        logger.info("SAM3 模型预热完成")
    except Exception as exc:
        _MODEL_STATE["error"] = f"{type(exc).__name__}: {exc}"
        logger.error("SAM3 模型预热失败: %s", exc)
    finally:
        _MODEL_STATE["loading"] = False


def _warmup_vggt() -> None:
    """预热 VGGT 常驻服务(加载一次权重,约 35s)。

    VGGT 以前是每个任务起一个子进程、重新读一遍 4.58 GB 的 checkpoint(约 21s);
    现在权重常驻,只有第一次要付这个钱。起不来也不影响 —— 客户端会在第一次
    推理时自动再拉一次。
    """
    try:
        subprocess.run(
            [sys.executable, config.VGGT_SCRIPT, "--warmup"],
            env={**os.environ, "VGGT_ROOT": config.VGGT_ROOT},
            timeout=600,
            check=False,
        )
    except Exception:
        logger.exception("VGGT 常驻服务预热失败")


@asynccontextmanager
async def lifespan(app: FastAPI):
    threading.Thread(target=_warmup, name="tilt-warmup", daemon=True).start()
    yield


app = FastAPI(
    title="Tilt 杆塔倾斜角 API",
    description="图片目录 → SAM3 词表分割 → 点云清洗 → 地面定上方向 → 倾斜角",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── 错误返回 ───────────────────────────────────────────────────────────────
# **给后端的错误响应就一句话**:{"detail": "<错误信息>"}。
# 后端不用解析结构、不用认错误码 —— 把 detail 拿去显示/记日志就行。
# (诊断用的结构化信息还在:轮询接口 GET /api/tilt/jobs/{id} 的 error 字段,
#  以及每个 job 目录下的 error.json。)
def _error_message(detail) -> str:
    """从 HTTPException.detail 里取出「一句话错误信息」。"""
    if isinstance(detail, dict):
        return str(detail.get("message") or json.dumps(detail, ensure_ascii=False))
    return str(detail)


@app.exception_handler(HTTPException)
async def _http_exception_handler(request: Request, exc: HTTPException):
    """所有 HTTPException → {"detail": "<错误信息>"}。"""
    return JSONResponse(
        status_code=exc.status_code,
        content={"detail": _error_message(exc.detail)},
        headers=getattr(exc, "headers", None),
    )


@app.exception_handler(RequestValidationError)
async def _validation_exception_handler(request: Request, exc: RequestValidationError):
    """请求体字段类型不对 → 422,也是一句话(把出错的字段带上)。"""
    parts = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", []))
        parts.append(f"{loc}: {err.get('msg')}")
    msg = "请求参数不合法" + (":" + "; ".join(parts) if parts else "")
    return JSONResponse(status_code=422, content={"detail": msg})


@app.exception_handler(Exception)
async def _unhandled_exception_handler(request: Request, exc: Exception):
    """兜底:没预料到的异常也别漏成一段纯文本。"""
    logger.exception("未处理的异常: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
    )


def _failed_payload(job: Job, detail: str = "summary") -> dict:
    """job 跑失败了 → 只回一句错误信息。"""
    raw = job.error or {}
    return {"detail": str(raw.get("message") or "管线失败")}


# ── 请求模型 ───────────────────────────────────────────────────────────────
class TiltRequest(BaseModel):
    """请求体。只有 images_dir 必填,其余都是「不填就用默认值」的覆盖项。"""

    images_dir: str = ""
    # SAM3
    confidence: Optional[float] = None
    min_area_fraction: Optional[float] = None
    max_area_fraction: Optional[float] = None
    min_visible_pixels: Optional[int] = None
    min_visible_fraction: Optional[float] = None
    # 词表
    pole_vocab: Optional[str] = None
    ground_vocab: Optional[str] = None
    # fit_line
    layer_count: Optional[int] = None
    layer_bootstrap: Optional[int] = None
    # 内点阈值。地面那个**默认 0.02**,和 3dgs/gsclean 的手工流程一致:
    #     fit_line --ply X.ply --ground_ply ground.ply --ground_inlier_dist 0.02
    # 想要 fit_line 的自动阈值(3× 中位最近邻距离)就置 ground_inlier_dist_auto=true。
    ground_inlier_dist: Optional[float] = None
    ground_inlier_dist_auto: bool = False
    pole_inlier_dist: Optional[float] = None
    # 复用已有 npz(给了就跳过 VGGT 推理)
    vggt_npz: Optional[str] = None
    # 复用已有分割结果(给了就跳过这一侧的 SAM3;目录里要有 masks/ 和 images/)
    pole_seg_dir: Optional[str] = None
    ground_seg_dir: Optional[str] = None
    # 提交后最多等这么久(秒)再返回;不给 = 立刻返回 job_id 自己轮询。
    # 一条 8 图的管线实测 60~270 s,建议给 600。
    wait_seconds: Optional[float] = None

    def to_params(self) -> TiltParams:
        p = TiltParams(images_dir=self.images_dir)
        for name in (
            "confidence", "min_area_fraction", "max_area_fraction",
            "min_visible_pixels", "min_visible_fraction",
            "pole_vocab", "ground_vocab",
            "layer_count", "layer_bootstrap", "vggt_npz",
            "pole_seg_dir", "ground_seg_dir",
            "ground_inlier_dist", "pole_inlier_dist",
        ):
            val = getattr(self, name)
            if val is not None:
                setattr(p, name, val)
        if self.ground_inlier_dist_auto:
            p.ground_inlier_dist = None
        return p


# TiltRequest 的字段名(用来把 multipart 的表单字段筛出来)
_REQ_FIELDS = set(getattr(TiltRequest, "model_fields", None)
                   or getattr(TiltRequest, "__fields__", {}))


def _check_inputs(params: TiltParams, files=()) -> None:
    """两边都给了已有分割结果时,images_dir 可以不给;有上传文件时也可以不给。"""
    if params.pole_seg_dir and params.ground_seg_dir:
        return
    if files:
        return
    if not os.path.isdir(params.images_dir or ""):
        raise HTTPException(
            status_code=400,
            detail={
                "code": "input_invalid",
                "step": "setup",
                "message": (f"输入目录不存在: {params.images_dir}"
                            f"(也可以直接把图片 multipart 上传到这个接口)"),
            },
        )


async def _submit(params: TiltParams, files=()) -> tuple:
    """把请求变成一个 job:有上传文件就先落到 job 目录,然后入队跑管线。

    返回 `(job, info)`;`info` 是这次上传的统计(几张图、什么模式)。

    上传的图片(散图 / zip / 整个文件夹)都被拉平重命名成 `frame_%04d.<ext>`
    搬进 `<job目录>/uploads/`,那个目录直接当成 `images_dir` ——
    **上传完自动进管线**,和目录版走的是同一段代码。

    ⚠️ **张数闸门**:上传的图片必须落在
    `config.MIN_UPLOAD_IMAGES ~ config.MAX_UPLOAD_IMAGES`(默认 5~7 张)之间,
    否则**在入队之前**就 400 —— job 根本不会建,更不会进管线
    (跑一条管线要好几分钟,张数不对就别占 GPU)。
    """
    store = get_store()
    if not files:
        return await run_in_threadpool(store.submit, params), {}

    staging, info = await stage_uploads(files)

    n_images = int(info.get("uploaded_images", 0))
    if not (config.MIN_UPLOAD_IMAGES <= n_images <= config.MAX_UPLOAD_IMAGES):
        shutil.rmtree(staging, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail={
                "code": "image_count_invalid",
                "step": "upload",
                "message": (f"上传了 {n_images} 张图片,这个接口只接受 "
                            f"{config.MIN_UPLOAD_IMAGES}~{config.MAX_UPLOAD_IMAGES} 张"
                            f"(少于 {config.MIN_UPLOAD_IMAGES} 张或多于 "
                            f"{config.MAX_UPLOAD_IMAGES} 张都不进杆塔倾斜算法的 pipeline)"),
                "detail": {"uploaded_images": n_images,
                           "min": config.MIN_UPLOAD_IMAGES,
                           "max": config.MAX_UPLOAD_IMAGES},
            },
        )

    def _prepare(job: Job) -> None:
        params.images_dir = move_into_job(staging, job.out_dir)

    try:
        job = await run_in_threadpool(store.submit, params, _prepare)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return job, info


def _wait_done(job_id: str) -> Job:
    """阻塞等一个 job 跑完(在线程里跑,别占着事件循环)。"""
    store = get_store()
    while True:
        cur = store.get(job_id)
        if cur is not None and cur.status in ("done", "failed"):
            return cur
        time.sleep(1.0)


# ── OpenAPI 里的请求体说明(两种输入方式)────────────────────────────────────
_FIELDS_SCHEMA = {
    "images_dir": {"type": "string", "description": "服务器端图片目录"},
    "wait_seconds": {"type": "number",
                     "description": "提交后最多等它跑多少秒再返回(建议 600)"},
    "pole_vocab": {"type": "string", "description": "pole 词表(服务器端文件路径)"},
    "ground_vocab": {"type": "string", "description": "ground 词表(服务器端文件路径)"},
    "confidence": {"type": "number"},
    "min_area_fraction": {"type": "number"},
    "max_area_fraction": {"type": "number"},
    "min_visible_pixels": {"type": "integer"},
    "min_visible_fraction": {"type": "number"},
    "layer_count": {"type": "integer"},
    "layer_bootstrap": {"type": "integer"},
    "ground_inlier_dist": {"type": "number",
                           "description": "地面内点阈值(默认 0.02)"},
    "ground_inlier_dist_auto": {"type": "boolean",
                                "description": "true = 用 fit_line 的自动阈值"},
    "pole_inlier_dist": {"type": "number"},
    "vggt_npz": {"type": "string"},
    "pole_seg_dir": {"type": "string"},
    "ground_seg_dir": {"type": "string"},
}

# 错误响应体:就一个 detail(错误信息)
_ERROR_SCHEMA = {
    "type": "object",
    "properties": {
        "detail": {"type": "string", "description": "错误信息(直接拿去显示/记日志)"},
    },
    "required": ["detail"],
}


_SUBMIT_OPENAPI = {
    "requestBody": {
        "required": True,
        "content": {
            "application/json": {
                "schema": {"type": "object", "properties": _FIELDS_SCHEMA},
            },
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        **{
                            k: ({"type": "string", "format": "binary"}
                                if k == "files" else v)
                            for k, v in _FIELDS_SCHEMA.items()
                        },
                        "files": {"type": "array",
                                  "items": {"type": "string", "format": "binary"},
                                  "description": (
                                      "图片文件(**按拍摄顺序排**);也可以传 **zip**"
                                      "(整个文件夹打包)或带相对路径的文件名"
                                      "(浏览器「选择文件夹」发过来的)—— "
                                      "里面的图片会被收集起来按路径排序。"
                                      f"⚠️ 图片张数必须在 {config.MIN_UPLOAD_IMAGES}~"
                                      f"{config.MAX_UPLOAD_IMAGES} 张之间,"
                                      "少了或多了直接 400,不进管线"),
                        },
                    },
                    "required": ["files"],
                },
            },
        },
    },
    "responses": {
        "202": {"description": "已提交,还在跑(轮询 GET /api/tilt/jobs/{job_id})"},
        "200": {"description": "已提交,且在等待窗口内跑完了"},
        "400": {
            "description": "请求不合法(图片张数不对 / 输入目录不存在)",
            "content": {"application/json": {"schema": _ERROR_SCHEMA}},
        },
        "500": {
            "description": "**管线跑失败了**:SAM3 报错、掩码全空、"
                           "VGGT 没匹配上、点云为空……detail 里是错误信息",
            "content": {"application/json": {"schema": _ERROR_SCHEMA}},
        },
    },
}


# ── 端点 ───────────────────────────────────────────────────────────────────
@app.get("/api/health")
def health():
    gpu = None
    try:
        import torch

        if torch.cuda.is_available():
            idx = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            gpu = {
                "visible_devices": idx,
                "device_count": torch.cuda.device_count(),
                "name": torch.cuda.get_device_name(0),
            }
    except Exception:
        gpu = None

    return {
        "status": "ok",
        "models_ready": _MODEL_STATE["ready"],
        "models_loading": _MODEL_STATE["loading"],
        "models_error": _MODEL_STATE["error"],
        "gpu": gpu,
        "jobs_root": str(get_store().root),
        "wordlists": {
            "pole": {"path": config.POLE_VOCAB, "exists": os.path.isfile(config.POLE_VOCAB)},
            "ground": {"path": config.GROUND_VOCAB, "exists": os.path.isfile(config.GROUND_VOCAB)},
        },
        "defaults": {
            "confidence": config.SAM3_CONFIDENCE,
            "min_area_fraction": config.SAM3_MIN_AREA_FRACTION,
            "max_area_fraction": config.SAM3_MAX_AREA_FRACTION,
            "min_visible_pixels": config.SAM3_MIN_VISIBLE_PIXELS,
            "min_visible_fraction": config.SAM3_MIN_VISIBLE_FRACTION,
        },
    }


@app.post("/api/tilt/jobs", status_code=202, openapi_extra=_SUBMIT_OPENAPI)
async def submit_job(
    request: Request,
    detail: str = Query("summary", pattern="^(summary|full)$"),
):
    """提交一次倾斜角计算。

    **两种输入,同一个流程**:

    * `application/json` —— 服务器端目录:
      `{"images_dir": "/tilt/data/pole1/images", "wait_seconds": 600}`
    * `multipart/form-data` —— 直接上传图片:
      `files=@a.jpg,@b.jpg,…`(按拍摄顺序;可选 `wait_seconds` 等同名表单字段)

    两种都会**自动进管线**:图片放到一个目录 → SAM3 → VGGT → 清洗 ×2 → fit_line → 倾斜角。

    带上 `wait_seconds` 可以**顺便等它跑完**:在等待窗口内跑完就直接
    把结果一起返回(200),没跑完仍然返回 202 + job_id,后端自己接着轮询。

    **管线失败 → 500**,响应体就一句 `{"detail": "<错误信息>"}`,
    **不会**把失败当成功返回。
    """
    values, files = await parse_request(request)
    req = TiltRequest(**{k: v for k, v in values.items() if k in _REQ_FIELDS})
    params = req.to_params()
    _check_inputs(params, files)

    job, info = await _submit(params, files)
    wait = req.wait_seconds or 0.0
    if wait > 0:
        job = get_store().wait(job.job_id, wait) or job
    if job.status == "failed":
        payload = _failed_payload(job, detail)
        return JSONResponse(status_code=500, content=payload)
    payload = job.to_dict(detail=detail)
    payload["poll"] = f"/api/tilt/jobs/{job.job_id}"
    if files:
        payload["uploaded_files"] = len(files)
    payload.update(info)
    if job.status == "done":
        return JSONResponse(status_code=200, content=payload)
    return JSONResponse(status_code=202, content=payload)


@app.post("/api/tilt/jobs/upload", status_code=202, include_in_schema=False)
async def submit_job_upload(
    request: Request,
    detail: str = Query("summary", pattern="^(summary|full)$"),
):
    """`/api/tilt/jobs/upload` 的兼容别名 —— 和上面那个**完全同一个流程**。

    保留只是为了老的调用方不用改;新代码直接用 `POST /api/tilt/jobs`。
    """
    return await submit_job(request, detail)


@app.get("/api/tilt/jobs")
def list_jobs():
    return {"jobs": get_store().list()}


@app.get("/api/tilt/jobs/{job_id}")
def get_job(
    job_id: str,
    wait: float = Query(0.0, ge=0.0, le=3600.0,
                        description="最多等它跑多少秒再返回(0 = 立刻返回当前状态)"),
    detail: str = Query("summary", pattern="^(summary|full)$"),
):
    """查状态 / 进度 / 结果。

    `wait=300` = 这个请求阻塞着等它跑完(最多 300 s),后端就不用自己写轮询循环。

    ⚠️ **这个接口永远返回 200**(它是状态查询):成没成都看 `status` 字段
    (`queued` / `running` / `done` / `failed`)。失败了 `error` 里有
    `code` / `step` / `message` / `log_path`,但 HTTP 码还是 200。
    """
    store = get_store()
    job = store.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"code": "not_found",
                                                    "message": f"没有这个 job: {job_id}"})
    if wait > 0 and job.status in ("queued", "running"):
        job = store.wait(job_id, wait) or job
    return job.to_dict(detail=detail)


@app.get("/api/tilt/jobs/{job_id}/artifacts/{artifact_path:path}")
def get_artifact(job_id: str, artifact_path: str):
    """下载 job 目录下的产物(点云 / JSON / overlay 图)。"""
    job = get_store().get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail={"code": "not_found",
                                                    "message": f"没有这个 job: {job_id}"})

    root = Path(job.out_dir).resolve()
    target = (root / artifact_path).resolve()
    # 越界检查:必须还在 job 目录里
    if not str(target).startswith(str(root) + os.sep):
        raise HTTPException(status_code=400, detail={"code": "path_escape",
                                                    "message": "路径越界"})
    if not target.is_file():
        raise HTTPException(status_code=404, detail={"code": "not_found",
                                                    "message": f"没有这个文件: {artifact_path}"})
    return FileResponse(path=str(target), filename=target.name)


@app.post("/api/tilt", openapi_extra=_SUBMIT_OPENAPI)
async def tilt_sync(
    request: Request,
    detail: str = Query("summary", pattern="^(summary|full)$"),
):
    """同步跑完整条管线,直接返回结果(十几分钟,客户端要设长超时)。

    和 `POST /api/tilt/jobs` 一样支持两种输入(目录 / multipart 上传)。
    失败 → **500**,响应体就一句:`{"detail": "<错误信息>"}`。
    """
    values, files = await parse_request(request)
    req = TiltRequest(**{k: v for k, v in values.items() if k in _REQ_FIELDS})
    params = req.to_params()
    _check_inputs(params, files)

    job, _info = await _submit(params, files)
    logger.info("同步请求 → job %s", job.job_id)

    cur = await run_in_threadpool(_wait_done, job.job_id)
    if cur.status == "failed":
        return JSONResponse(status_code=500, content=_failed_payload(cur, detail))
    return cur.result if detail == "full" else brief_result(cur.result)
