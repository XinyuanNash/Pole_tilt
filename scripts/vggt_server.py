#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VGGT-Ω 常驻服务:权重加载一次,反复收图推理。

以前每个任务都由 `pipeline.py` 起一个 `run_vggt_npz.py` 子进程,于是每个任务都要
重新读 4.58 GB 的 checkpoint、重新把 1.14B 参数搬到 GPU —— 实测 ~21s,而整个
"vggt" 步骤才 28.27s(真正推理只有 4~5s)。现在权重只加载一次,后续任务只付
推理的时间。

**协议**(UNIX socket,一行 JSON 请求 → 一行 JSON 响应):

请求:
```json
{"images_dir": "/tilt/work/.../images", "out_npz": "/.../predictions.npz",
 "image_resolution": 512, "mode": "balanced", "checkpoint": null}
```
响应:
```json
{"ok": true, "log": ["[vggt] 输入 8 张图,..."], "npz": "...", "keys": [...]}
{"ok": false, "error": "RuntimeError: ..."}
```

**生命周期**
- 启动先抢 `<socket>.lock` 独占锁(非阻塞):抢不到说明已经有服务了 → 直接退出;
- **权重加载完才 bind socket** → 客户端 connect() 成功 = 服务就绪;
- 空闲超过 `--idle-timeout`(默认 1800s)自动退出,把显存还回去;
- 收到 SIGTERM/SIGINT → 删掉 socket 文件再退。

手动跑:
```bash
python /tilt/scripts/vggt_server.py --socket /tmp/vggt.sock
python /tilt/scripts/vggt_server.py --once <images_dir> <out_dir>   # 跑一次就退
```
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vggt_core  # noqa: E402

DEFAULT_IDLE_TIMEOUT = float(os.environ.get("TILT_VGGT_IDLE_TIMEOUT", "1800"))
MAX_REQUEST_BYTES = 4 * 1024 * 1024


def _log(msg: str) -> None:
    print(f"[vggt-server {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def acquire_lock(socket_path: str):
    """抢存活锁。抢不到 → 已经有服务在跑(或者正在起来)。"""
    path = vggt_core.lock_path(socket_path)
    fd = vggt_core.try_lock(path)
    if fd is None:
        return None
    return fd


def handle_request(conn, model, default_ckpt, default_res, default_mode) -> bool:
    """收一个请求 → 推理 → 回一个响应。异常不致命,服务继续。

    返回 True = 真的推理了一次(False = 只是有人连上来探活)。
    """
    try:
        data = b""
        while len(data) < MAX_REQUEST_BYTES:
            chunk = conn.recv(65536)
            if not chunk:
                break
            data += chunk
        if not data.strip():
            # 只是连上来看看服务在不在(--warmup 干的事),不是推理请求:
            # 安静地收下就关掉,别在日志里刷屏。
            conn.close()
            return False
        req = json.loads(data.decode("utf-8"))
        log: list[str] = []
        result = vggt_core.predict(
            images_dir=req["images_dir"],
            out_npz=req["out_npz"],
            image_resolution=int(req.get("image_resolution") or default_res),
            mode=req.get("mode") or default_mode,
            checkpoint=req.get("checkpoint") or default_ckpt,
            model=model,
            log=log,
        )
        resp = {"ok": True, "log": log, "npz": result["npz"], "keys": result["keys"]}
    except Exception as exc:  # noqa: BLE001 —— 任何失败都要回给客户端
        _log(f"请求失败: {type(exc).__name__}: {exc}")
        resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        conn.sendall((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
    except OSError as exc:
        _log(f"回响应失败: {exc}")
    finally:
        conn.close()
    return True


def serve(socket_path: str, checkpoint: str, image_resolution: int, mode: str,
          idle_timeout: float) -> int:
    lock_fd = acquire_lock(socket_path)
    if lock_fd is None:
        _log(f"已经有服务在跑(socket={socket_path}),退出")
        return 0

    t0 = time.time()
    _log(f"加载权重 checkpoint={checkpoint} …")
    model = vggt_core.load_model(checkpoint)
    _log(f"权重就绪,耗时 {time.time() - t0:.1f}s")

    if os.path.exists(socket_path):
        # 有服务在跑的话我们拿不到锁,所以这个残留 socket 一定是死的
        os.unlink(socket_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(socket_path)
    os.chmod(socket_path, 0o666)
    srv.listen(8)
    srv.settimeout(1.0)
    _log(f"就绪:socket={socket_path}(空闲 {idle_timeout:.0f}s 后自动退出)")

    def _bye(*_args):
        _log("收到退出信号")
        try:
            srv.close()
        finally:
            try:
                os.unlink(socket_path)
            except OSError:
                pass
            os._exit(0)

    signal.signal(signal.SIGTERM, _bye)
    signal.signal(signal.SIGINT, _bye)

    last = time.monotonic()
    while True:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            if idle_timeout > 0 and time.monotonic() - last > idle_timeout:
                _log(f"空闲超时({idle_timeout:.0f}s),退出")
                break
            continue
        except OSError:
            break
        last = time.monotonic()
        t1 = time.time()
        if handle_request(conn, model, checkpoint, image_resolution, mode):
            _log(f"一次推理 {time.time() - t1:.1f}s")

    try:
        srv.close()
        os.unlink(socket_path)
    except OSError:
        pass
    os.close(lock_fd)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="VGGT-Ω 常驻推理服务")
    ap.add_argument("--socket", default=None, help="UNIX socket 路径")
    ap.add_argument("--checkpoint", default=vggt_core.DEFAULT_CHECKPOINT)
    ap.add_argument("--image-resolution", type=int, default=512)
    ap.add_argument("--mode", default="balanced", choices=["balanced", "max_size"])
    ap.add_argument("--idle-timeout", type=float, default=DEFAULT_IDLE_TIMEOUT,
                    help="空闲多少秒后退出并释放显存(0 = 不退)")
    ap.add_argument("--once", nargs=2, metavar=("IMAGES_DIR", "OUT_DIR"),
                    help="不常驻,跑一次就退(调试用)")
    args = ap.parse_args()

    if args.once:
        images_dir, out_dir = args.once
        out_npz = os.path.join(out_dir, "predictions.npz")
        result = vggt_core.predict(
            images_dir=images_dir,
            out_npz=out_npz,
            image_resolution=args.image_resolution,
            mode=args.mode,
            checkpoint=args.checkpoint,
        )
        for line in result["log"]:
            print(line)
        return 0

    socket_path = args.socket or vggt_core.default_socket_path()
    return serve(socket_path, args.checkpoint, args.image_resolution, args.mode,
                 args.idle_timeout)


if __name__ == "__main__":
    raise SystemExit(main())
