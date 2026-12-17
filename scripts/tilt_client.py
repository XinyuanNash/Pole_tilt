#!/usr/bin/env python3
"""后端调 `tilt-api` 的小客户端(**只用标准库**,不依赖 requests)。

    # 提交 + 等它跑完(最多等 600 s)
    python3 tilt_client.py --images-dir /tilt/data/pole1/images

    # 只看最终结果(默认就是精简版)
    python3 tilt_client.py --images-dir ... --wait 600
    → {"tilt_block": "--- 倾斜角 ---\n  与竖直方向夹角: 39.49°   (0° = 完全竖直)"}

    # 要全量诊断信息
    python3 tilt_client.py --images-dir ... --detail full

    # 额外参数(比如复用 npz / 换词表)
    python3 tilt_client.py --images-dir ... \
        --extra '{"vggt_npz": "/tilt/work/ref/predictions.npz"}'

    # **上传**图片(不走服务器端目录);顺序 = 拍摄顺序
    # 和目录版是**同一个接口**(POST /api/tilt/jobs),上传完自动进管线
    # ⚠️ 上传的张数必须落在 5~7 张,少了或多了服务端直接 400
    python3 tilt_client.py --upload a.jpg b.jpg c.jpg --wait 600

    # **上传整个文件夹**(里面的图片按相对路径发,服务端按路径排序)
    python3 tilt_client.py --upload /path/to/pole1/images --wait 600

也可以直接当库用:

    from tilt_client import TiltClient
    c = TiltClient("http://127.0.0.1:8012")
    job = c.submit("/tilt/data/pole1/images", wait_seconds=600)
    print(job["result"]["tilt_block"])
    job = c.upload(["a.jpg", "b.jpg"], wait_seconds=600)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import uuid


class TiltClientError(RuntimeError):
    pass


def _multipart_body(fields: dict, files: list) -> tuple:
    """拼一个 multipart/form-data 的请求体。返回 (bytes, content_type)。

    `files` 里每一项是 (filename, data_bytes)。
    """
    boundary = "----tiltapi" + uuid.uuid4().hex
    out = bytearray()
    for key, val in fields.items():
        if val is None:
            continue
        out += f"--{boundary}\r\n".encode()
        out += f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode()
        out += str(val).encode("utf-8") + b"\r\n"
    for filename, data in files:
        out += f"--{boundary}\r\n".encode()
        out += (f'Content-Disposition: form-data; name="files"; '
                f'filename="{filename}"\r\n').encode("utf-8")
        out += b"Content-Type: application/octet-stream\r\n\r\n"
        out += data + b"\r\n"
    out += f"--{boundary}--\r\n".encode()
    return bytes(out), f"multipart/form-data; boundary={boundary}"



class TiltClient:
    def __init__(self, base: str = "http://127.0.0.1:8012", timeout: float = 900.0):
        self.base = base.rstrip("/")
        self.timeout = timeout

    # ── 底层 HTTP ────────────────────────────────────────────────────────
    def _request(self, method: str, path: str, payload=None, timeout=None, raw=None):
        url = f"{self.base}{path}"
        data = None
        headers = {"Accept": "application/json"}
        if raw is not None:
            data, ctype = raw
            headers["Content-Type"] = ctype
        elif payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                body = resp.read().decode("utf-8")
                return resp.status, (json.loads(body) if body else {})
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", "replace")
            # API 的错误响应就是 {"detail": "<错误信息>"}
            try:
                detail = json.loads(body).get("detail", body)
            except Exception:
                detail = body
            raise TiltClientError(f"HTTP {exc.code} {url}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise TiltClientError(f"连不上 {url}: {exc.reason}") from exc

    # ── 接口 ────────────────────────────────────────────────────────────
    def health(self) -> dict:
        return self._request("GET", "/api/health")[1]

    def submit(self, images_dir: str, wait_seconds: float = 0.0,
               detail: str = "summary", extra: dict | None = None) -> dict:
        """提交一次计算。wait_seconds > 0 时会在这个窗口内等它跑完。"""
        payload = {"images_dir": images_dir}
        if wait_seconds > 0:
            payload["wait_seconds"] = wait_seconds
        if extra:
            payload.update(extra)
        _status, body = self._request(
            "POST", f"/api/tilt/jobs?detail={detail}", payload, timeout=wait_seconds + 60
        )
        return body

    def get(self, job_id: str, wait: float = 0.0, detail: str = "summary") -> dict:
        q = f"?wait={wait}&detail={detail}" if wait else f"?detail={detail}"
        return self._request("GET", f"/api/tilt/jobs/{job_id}{q}",
                             timeout=(wait + 60) if wait else self.timeout)[1]

    def run(self, images_dir: str, wait: float = 600.0, detail: str = "summary",
            extra: dict | None = None, poll: float = 2.0) -> dict:
        """提交 + 轮询到跑完,返回最终 job 字典。

        先用 `wait_seconds` 让服务端自己等一轮(省掉大部分往返);
        还没跑完就退回客户端轮询。
        """
        job = self.submit(images_dir, wait_seconds=wait, detail=detail, extra=extra)
        deadline = time.time() + wait
        while job.get("status") in ("queued", "running"):
            if time.time() >= deadline:
                break
            time.sleep(poll)
            job = self.get(job["job_id"], wait=min(poll * 10, max(1.0, deadline - time.time())),
                            detail=detail)
        return job

    # ── 上传 ──────────────────────────────────────────────────────────────
    def upload(self, files, wait_seconds: float = 0.0, detail: str = "summary",
               extra: dict | None = None) -> dict:
        """上传图片 / 文件夹(不走服务器端目录)。**顺序 = 拍摄顺序**。

        走的是**同一个入口** `POST /api/tilt/jobs`(multipart)—— 上传完自动进管线,
        和目录版是同一条流程;`/api/tilt/jobs/upload` 只是它的兼容别名。

        `files` 里每一项可以是:
          * 一个**图片**路径 —— 按列表顺序发,那就是帧序;
          * 一个**目录** —— 里面的文件按相对路径发过去(=「上传文件夹」,
            服务端按路径排序;非图片文件会被忽略);
          * (路径, 显示名) 二元组。
        """
        fields = {}
        if wait_seconds > 0:
            fields["wait_seconds"] = wait_seconds
        if extra:
            fields.update({k: v for k, v in extra.items() if v is not None})
        parts = []
        for item in files:
            path, name = item if isinstance(item, (tuple, list)) else (item, None)
            if os.path.isdir(path):
                base = os.path.dirname(os.path.abspath(path))
                for root, dirs, names in os.walk(path):
                    dirs.sort()
                    names.sort()
                    for fname in names:
                        full = os.path.join(root, fname)
                        if not os.path.isfile(full):
                            continue
                        rel = os.path.relpath(full, base).replace(os.sep, "/")
                        with open(full, "rb") as fh:
                            parts.append((rel, fh.read()))
                continue
            name = name or os.path.basename(path)
            with open(path, "rb") as fh:
                parts.append((name, fh.read()))
        body, ctype = _multipart_body(fields, parts)
        return self._request("POST", f"/api/tilt/jobs?detail={detail}",
                             raw=(body, ctype),
                             timeout=(wait_seconds + 600) if wait_seconds else 900)[1]

    def run_upload(self, files, wait: float = 600.0, detail: str = "summary",
                   extra: dict | None = None, poll: float = 2.0) -> dict:
        """上传 + 等它跑完(同 `run`,只是把图片 multipart 上传过去)。"""
        job = self.upload(files, wait_seconds=wait, detail=detail, extra=extra)
        deadline = time.time() + wait
        while job.get("status") in ("queued", "running"):
            if time.time() >= deadline:
                break
            time.sleep(poll)
            job = self.get(job["job_id"], wait=min(poll * 10, max(1.0, deadline - time.time())),
                            detail=detail)
        return job


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="调用 tilt-api 算杆塔倾斜角")
    ap.add_argument("--base", default="http://127.0.0.1:8012", help="tilt-api 的地址")
    ap.add_argument("--images-dir", help="服务器端图片目录")
    ap.add_argument("--upload", nargs="+", metavar="IMG",
                    help="上传这些图片(按拍摄顺序排)或整个目录;和 --images-dir 二选一")
    ap.add_argument("--wait", type=float, default=600.0, help="最多等多少秒(默认 600)")
    ap.add_argument("--detail", choices=["summary", "full"], default="summary",
                    help="summary(默认)= 只要倾斜角和竖直方向夹角;full = 全量诊断")
    ap.add_argument("--extra", default=None, help='额外请求参数(JSON 字符串)')
    ap.add_argument("--poll", type=float, default=2.0, help="客户端轮询间隔(秒)")
    args = ap.parse_args(argv)

    if bool(args.images_dir) == bool(args.upload):
        ap.error("--images-dir 和 --upload 必须给且只能给一个")

    extra = json.loads(args.extra) if args.extra else None
    client = TiltClient(args.base)
    try:
        if args.upload:
            job = client.run_upload(args.upload, wait=args.wait, detail=args.detail,
                                    extra=extra, poll=args.poll)
        else:
            job = client.run(args.images_dir, wait=args.wait, detail=args.detail,
                             extra=extra, poll=args.poll)
    except TiltClientError as exc:
        print(f"[tilt_client] {exc}", file=sys.stderr)
        return 1

    print(json.dumps(job, indent=2, ensure_ascii=False))
    if job.get("status") == "failed":
        err = job.get("error") or {}
        print(f"[tilt_client] 失败({err.get('code')})于第 {err.get('step')} 步: "
              f"{err.get('message')}", file=sys.stderr)
        return 2
    if job.get("status") in ("queued", "running"):
        print(f"[tilt_client] 还没跑完,job_id={job.get('job_id')},"
              f"接着轮询 GET /api/tilt/jobs/{job.get('job_id')}",
              file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
