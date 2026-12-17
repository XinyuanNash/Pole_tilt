"""请求解析:**两种输入方式,同一份流程**。

    application/json       {"images_dir": "/tilt/data/pole1/images", "wait_seconds": 600}
    multipart/form-data    files=@a.jpg,@b.jpg,…      (+ 同名的表单字段做覆盖)

两种方式最后都只是**把图片放到一个目录**,然后交给**同一条管线**
(SAM3 词表分割 → VGGT → 清洗 ×2 → fit_line → 倾斜角)——
**上传完自动进管线**,不需要再调一次别的接口。

**上传图片 / 上传文件夹**
浏览器不能直接上传目录,所以文件夹有两种传法,都支持:

    1) 打包成 zip      files=@pole1.zip
       → 服务端解压,递归收集里面的图片
    2) 「选择文件夹」  files=@pole1/images/frame_0000.png …
       (文件名里带相对路径,Chrome/Edge 的 webkitdirectory 就是这样发的)
       → 服务端按这个路径还原目录结构

收集到的图片**拉平重命名**成 `frame_0000.<ext>` / `frame_0001.<ext>` …:
下游 `sorted(listdir)` 是按**文件名**排的(SAM3 的 `_collect_image_paths`、
gsclean 的 `vggt_npz_source.list_images`),原名 `IMG_1234.jpg` 排序 ≠ 拍摄顺序;
而且 `list_images` 不递归也不按扩展名过滤,**images_dir 里只能有图片**。

**帧序怎么定**
* 散图(文件名里没有目录、也没有 zip)—— **按 multipart 里的先后顺序**,
  也就是后端把图片排好的拍摄顺序(和现在的约定一致)。
* 文件夹 / zip —— **按相对路径排序**,和服务器端目录模式下
  `sorted(listdir)` 的口径一致。
"""

from __future__ import annotations

import json
import os
import shutil
import uuid
import zipfile
from pathlib import Path

from fastapi import HTTPException, Request
from starlette.datastructures import UploadFile as StarletteUploadFile

from . import config

_CHUNK = 1 << 20          # 1MB
IMAGE_EXTS = config.UPLOAD_EXTS
ZIP_EXTS = config.UPLOAD_ZIP_EXTS


def _is_upload(obj) -> bool:
    """判断 multipart 的一个值是不是上传的文件。

    ⚠️ 不能用 `fastapi.UploadFile` 做 isinstance 判断:`fastapi.datastructures.UploadFile`
    是 **starlette** 那个类的**子类**,而 `request.form()` 解析出来的是 starlette 的实例
    —— `isinstance(x, fastapi.UploadFile)` 是 **False**,文件会被当成普通字段丢掉
    (踩过:上传请求返回 400「输入目录不存在」)。
    """
    if isinstance(obj, StarletteUploadFile):
        return True
    # 兜底:表单里普通字段是 str,文件有 filename/read
    return hasattr(obj, "filename") and hasattr(obj, "read")


async def parse_request(request: Request) -> tuple:
    """把请求体解析成 `(values, files)`。

    * `values` —— 普通字段(images_dir / wait_seconds / 词表 / 阈值…)。
      JSON 路径是原样 dict;multipart 路径是**字符串**,由 pydantic 负责转类型。
    * `files` —— 上传的文件(multipart 才有,否则是空列表)。
      字段名不挑(约定叫 `files`),**所有**上传文件按它们在请求体里出现的
      先后顺序收下 —— 那就是帧序 = 拍摄顺序。
    """
    ctype = (request.headers.get("content-type") or "").lower()
    if "multipart/form-data" in ctype:
        form = await request.form()
        values = {}
        files = []
        for key, val in form.multi_items():
            if _is_upload(val):
                files.append(val)
            elif isinstance(val, str):
                values[key] = val
        return values, files

    raw = await request.body()
    if not raw:
        return {}, []
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail={"code": "invalid_request",
                                            "message": f"请求体不是合法 JSON: {exc}"})
    if not isinstance(data, dict):
        raise HTTPException(status_code=400, detail={"code": "invalid_request",
                                            "message": "请求体必须是一个 JSON 对象"})
    return dict(data), []


# ── 文件夹 / zip ───────────────────────────────────────────────────────────
def _safe_relpath(name: str) -> str:
    """把上传文件名变成一个**安全的相对路径**。

    去掉盘符、绝对路径、`..`、隐藏文件;`\\` 统一成 `/`。
    """
    name = (name or "").replace("\\", "/")
    parts = []
    for seg in name.split("/"):
        seg = seg.strip()
        if not seg or seg in (".", ".."):
            continue
        if ":" in seg:              # "C:" 盘符
            seg = seg.split(":", 1)[-1]
        if not seg or seg.startswith("."):
            continue
        parts.append(seg)
    return "/".join(parts)


def _extract_zip(zpath: Path, dest: Path, budget: list, counter: list) -> None:
    """解压一个 zip 到 `dest`(防 zip-slip、防解压炸弹)。"""
    dest.mkdir(parents=True, exist_ok=True)
    root = str(dest.resolve())
    with zipfile.ZipFile(zpath) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            rel = _safe_relpath(info.filename)
            if not rel:
                continue
            target = dest / rel
            # zip-slip:解压后必须还在 dest 里面
            if not str(target.resolve()).startswith(root + os.sep):
                continue
            counter[0] += 1
            if counter[0] > config.MAX_UPLOAD_FILES:
                raise HTTPException(
                    status_code=413,
                    detail={"code": "upload_too_large",
                       "message": f"解压后的文件数超过上限 {config.MAX_UPLOAD_FILES}"},
                )
            budget[0] += info.file_size
            if budget[0] > config.MAX_UPLOAD_UNZIPPED_BYTES:
                raise HTTPException(
                    status_code=413,
                    detail={"code": "upload_too_large",
                       "message": (f"解压后的总大小超过 "
                                  f"{config.MAX_UPLOAD_UNZIPPED_BYTES // 1024 // 1024} MB")},
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out, _CHUNK)


def _collect_images(root: Path) -> list:
    """递归收集 `root` 下的图片,返回 [(相对路径, 绝对路径)]。

    排序键是**路径分量**(逐段比),和 `sorted(listdir)` 的字符串序一致。
    """
    found = []
    if not root.exists():
        return found
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in IMAGE_EXTS:
            continue
        found.append((p.relative_to(root).as_posix(), p))
    return found


async def stage_uploads(files: list) -> tuple:
    """把上传内容落盘,返回 `(暂存根目录, info)`。

    暂存目录长这样:

        <staging>/orig/raw/…   上传的原始文件(保留相对路径;zip 原件也在)
        <staging>/orig/zip/…   zip 解压出来的内容
        <staging>/frames/…     拉平重命名后的图片(= 之后当 images_dir)

    `info` 里有这次上传的统计(几张图、走的哪种模式、帧序怎么定的)。

    出错时整个暂存目录清掉,不留半截文件。
    """
    if not files:
        raise HTTPException(status_code=400, detail={"code": "upload_invalid",
                                            "message": "一个文件都没传"})
    if len(files) > config.MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=413,
            detail={"code": "upload_too_large",
                       "message": f"文件数 {len(files)} 超过上限 {config.MAX_UPLOAD_FILES}"},
        )

    staging = Path(config.JOBS_ROOT) / "_upload_tmp" / uuid.uuid4().hex
    raw = staging / "orig" / "raw"
    zips = staging / "orig" / "zip"
    frames = staging / "frames"
    for d in (raw, zips, frames):
        d.mkdir(parents=True, exist_ok=True)

    budget = [0]          # 上传字节
    unzipped = [0]        # 解压字节
    counter = [0]         # 解压出来的文件数
    loose = []            # [(相对路径, 路径)] 按**写入顺序**(= multipart 顺序)
    n_zip = 0
    has_dir_component = False

    try:
        for f in files:
            rel = _safe_relpath(f.filename or "")
            if not rel:
                raise HTTPException(status_code=400,
                                    detail={"code": "upload_invalid",
                                            "message": f"文件名不合法: {f.filename!r}"})
            if "/" in rel:
                has_dir_component = True
            dest = raw / rel
            dest.parent.mkdir(parents=True, exist_ok=True)

            written = 0
            with open(dest, "wb") as out:
                while True:
                    chunk = await f.read(_CHUNK)
                    if not chunk:
                        break
                    written += len(chunk)
                    budget[0] += len(chunk)
                    if budget[0] > config.MAX_UPLOAD_BYTES:
                        raise HTTPException(
                            status_code=413,
                            detail={"code": "upload_too_large",
                       "message": (f"上传总大小超过 "
                                  f"{config.MAX_UPLOAD_BYTES // 1024 // 1024} MB")},
                        )
                    out.write(chunk)
            if written == 0:
                raise HTTPException(status_code=400, detail={"code": "upload_invalid",
                                            "message": f"空文件: {f.filename!r}"})

            ext = os.path.splitext(rel)[1].lower()
            if ext in ZIP_EXTS:
                # 文件夹的第一种传法:打包成 zip
                n_zip += 1
                try:
                    # 用序号当目录名,免得和 zip 内部的顶层目录重名(pole1/pole1/…)
                    _extract_zip(dest, zips / str(n_zip - 1), unzipped, counter)
                except zipfile.BadZipFile:
                    raise HTTPException(status_code=400,
                                        detail={"code": "upload_invalid",
                                        "message": f"不是合法的 zip: {f.filename!r}"})
            elif ext in IMAGE_EXTS:
                loose.append((rel, dest))

        # ── 收集图片,定帧序 ───────────────────────────────────────────────
        zipped = _collect_images(zips)
        folder_mode = bool(n_zip) or has_dir_component
        if folder_mode:
            # 文件夹 / zip:按相对路径排,和服务器端目录模式的 sorted(listdir) 同口径
            loose.sort(key=lambda kv: kv[0].split("/"))
            zipped.sort(key=lambda kv: kv[0].split("/"))
        images = loose + zipped

        if not images:
            raise HTTPException(
                status_code=400,
                detail={"code": "upload_invalid",
                        "message": (f"上传的内容里没有图片"
                                   f"(支持 {', '.join(sorted(IMAGE_EXTS))}"
                                   f"{', ' + ', '.join(sorted(ZIP_EXTS)) if ZIP_EXTS else ''})")},
            )

        # ── 拉平重命名成 frame_%04d.<ext> ─────────────────────────────────
        for idx, (_rel, path) in enumerate(images):
            ext = path.suffix.lower() or ".jpg"
            dest = frames / f"frame_{idx:04d}{ext}"
            try:
                os.link(path, dest)          # 硬链接:不占额外磁盘
            except OSError:
                shutil.copyfile(path, dest)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    mode = "zip" if n_zip else ("folder" if has_dir_component else "files")
    info = {
        "uploaded_images": len(images),
        "upload_mode": mode,
        "frame_order": "path" if folder_mode else "upload",
    }
    return staging, info


def move_into_job(staging: Path, job_out_dir: str) -> str:
    """把暂存目录搬进 job 目录,返回新的 `images_dir`。

        <job>/uploads/       拉平后的图片(= images_dir,只含图片)
        <job>/uploads_orig/  上传的原始内容(原名 + 目录树;zip 已解开)
    """
    job = Path(job_out_dir)
    job.mkdir(parents=True, exist_ok=True)
    frames_dest = job / "uploads"
    orig_dest = job / "uploads_orig"
    shutil.move(str(staging / "frames"), str(frames_dest))
    shutil.move(str(staging / "orig"), str(orig_dest))
    shutil.rmtree(staging, ignore_errors=True)
    return str(frames_dest)
