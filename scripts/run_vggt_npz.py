#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VGGT-Ω 推理入口:images_dir -> predictions.npz(客户端)

这是 Tilt 新增的编排脚本,**没有改动** `src/vggt/vggt-omega/` 下的任何原始代码。
推理逻辑严格照抄 `demo_gradio.py` 的 `load_model()` / `run_model()`:

    - 同样的 `load_and_preprocess_images(mode="balanced", image_resolution=512)`
    - 同样的 `encoding_to_camera()` 求 extrinsic / intrinsic
    - 同样的 "shape[0]==1 就去掉 batch 维" 的 npz 存法
    - 同样的 `unproject_depth_map_to_point_map()` 反投影出 world_points_from_depth

**现在它只是个客户端**:真正的推理在常驻的 `vggt_server.py` 里,权重只加载一次。
以前这个脚本每次都被当成一次性进程跑,每个任务都要重新读 4.58 GB 的 checkpoint、
重新把 1.14B 参数搬到 GPU(实测 ~21s);现在这一步只付一次。
连不上服务时会**自动拉起**一个,拉不起来就退回本地推理(行为和以前一样)。

产物 `predictions.npz` 就是 gsclean 的 `--vggt_npz` 输入:

    python /tilt/src/gsclean/run_cleaning_points.py \
        --vggt_npz <out_dir>/predictions.npz \
        --mask_input <masks_dir> \
        --images_dir <images_dir>

用法:
    python run_vggt_npz.py <images_dir> <out_dir> \
        [--image-resolution 512] [--checkpoint <path>] [--mode balanced|max_size]
        [--out-npz <path>] [--in-process]
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import vggt_core  # noqa: E402

IMAGE_EXTS = vggt_core.IMAGE_EXTS
VGGT_ROOT = vggt_core.VGGT_ROOT

DEFAULT_SERVER_TIMEOUT = float(os.environ.get("TILT_VGGT_TIMEOUT", "900"))


# ─────────────────────────────────────────────────────────────────────────────
# 常驻服务
# ─────────────────────────────────────────────────────────────────────────────
def _spawn_server(socket_path: str):
    """拉起一个常驻服务(后台)。返回 (proc, 日志路径)。"""
    server = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "vggt_server.py"
    )
    env = dict(os.environ)
    env["TILT_VGGT_SOCKET"] = socket_path
    log_path = vggt_core.server_log_path(socket_path)
    with open(log_path, "ab", buffering=0) as fh:
        fh.write(
            f"--- 拉起常驻服务 {time.strftime('%Y-%m-%d %H:%M:%S')} ---\n".encode()
        )
        proc = subprocess.Popen(
            [sys.executable, server, "--socket", socket_path],
            stdout=fh,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=os.path.dirname(server) or ".",
            start_new_session=True,   # 脱离客户端的进程组,客户端退了它还活着
        )
    return proc, log_path


def _wait_for_server(socket_path: str, timeout: float, proc=None):
    """等服务可以连上。返回 socket 或 None。"""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        sock = vggt_core.connect(socket_path, timeout=5.0)
        if sock is not None:
            return sock
        if proc is not None and proc.poll() is not None:
            # 我们起的那个退了 —— 可能是有另一个服务正顶着,那就继续等
            fd = vggt_core.try_lock(vggt_core.lock_path(socket_path))
            if fd is None:
                continue
            os.close(fd)
            return None
        time.sleep(0.3)
    return None


def _ensure_server(socket_path: str, timeout: float):
    """确保常驻服务在跑,并返回连上的 socket(连不上返回 None)。

    服务没在跑时:抢一下存活锁 —— 抢得到 = 没人跑,拉起一个;抢不到 = 有服务
    正在起来,等着就行。
    """
    sock = vggt_core.connect(socket_path)
    if sock is not None:
        return sock
    fd = vggt_core.try_lock(vggt_core.lock_path(socket_path))
    if fd is not None:
        os.close(fd)
        proc, log_path = _spawn_server(socket_path)
        print(f"[vggt] 常驻服务未启动,已拉起(日志 {log_path})")
    else:
        print("[vggt] 等常驻服务就绪 …")
        proc = None
    return _wait_for_server(socket_path, timeout, proc)


def _request(sock, payload: dict, timeout: float) -> dict:
    sock.settimeout(timeout)
    sock.sendall((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
    sock.shutdown(socket.SHUT_WR)      # 让服务知道请求发完了
    chunks = []
    while True:
        chunk = sock.recv(65536)
        if not chunk:
            break
        chunks.append(chunk)
    sock.close()
    return json.loads(b"".join(chunks).decode("utf-8"))


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description="VGGT-Ω 推理 → predictions.npz")
    ap.add_argument("images_dir", nargs="?", help="输入图片目录(直接放图,不要子目录)")
    ap.add_argument("out_dir", nargs="?", help="输出目录,会写 <out_dir>/predictions.npz")
    ap.add_argument("--image-resolution", type=int, default=512)
    ap.add_argument(
        "--mode", default="balanced", choices=["balanced", "max_size"]
    )
    ap.add_argument(
        "--checkpoint",
        default=os.environ.get(
            "VGGT_CHECKPOINT",
            os.path.join(VGGT_ROOT, "weight", "vggt_omega_1b_512.pt"),
        ),
    )
    ap.add_argument(
        "--out-npz", default=None, help="直接指定 npz 输出路径(覆盖 out_dir/predictions.npz)"
    )
    ap.add_argument(
        "--in-process", action="store_true",
        help="不连常驻服务,本地跑一次(调试用)",
    )
    ap.add_argument(
        "--server-timeout", type=float, default=DEFAULT_SERVER_TIMEOUT,
        help="等常驻服务就绪 / 等推理结果的超时秒数",
    )
    ap.add_argument(
        "--warmup", action="store_true",
        help="只确保常驻服务在跑(不推理),给 API/worker 启动时预调用",
    )
    args = ap.parse_args()

    socket_path = vggt_core.default_socket_path()

    if args.warmup:
        sock = _ensure_server(socket_path, args.server_timeout)
        if sock is None:
            print("[vggt] 常驻服务没起来", file=sys.stderr)
            return 1
        sock.close()
        print(f"[vggt] 常驻服务就绪:socket={socket_path}")
        return 0

    if not args.images_dir or not args.out_dir:
        ap.error("需要 images_dir 和 out_dir(或用 --warmup)")

    if not os.path.isdir(args.images_dir):
        print(f"[vggt] 图片目录不存在: {args.images_dir}", file=sys.stderr)
        return 2

    image_names = vggt_core.list_images(args.images_dir)
    if not image_names:
        print(f"[vggt] 目录里没有图片: {args.images_dir}", file=sys.stderr)
        return 2
    # 「输入 N 张图」这行由服务端打(本地兜底时由 vggt_core 打),避免重复。

    out_npz = args.out_npz or os.path.join(args.out_dir, "predictions.npz")
    payload = {
        "images_dir": args.images_dir,
        "out_npz": out_npz,
        "image_resolution": args.image_resolution,
        "mode": args.mode,
        "checkpoint": args.checkpoint,
    }

    # ── 走常驻服务 ────────────────────────────────────────────────────────
    if not args.in_process:
        sock = _ensure_server(socket_path, args.server_timeout)
        if sock is not None:
            try:
                resp = _request(sock, payload, args.server_timeout)
            except (OSError, ValueError) as exc:
                resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            if resp.get("ok"):
                for line in resp.get("log") or []:
                    print(line)
                return 0
            print(f"[vggt] 常驻服务报错: {resp.get('error')}", file=sys.stderr)
            return 1
        print("[vggt] 常驻服务连不上,退回本地推理", file=sys.stderr)

    # ── 本地推理(兜底 / --in-process)──────────────────────────────────────
    result = vggt_core.predict(
        images_dir=args.images_dir,
        out_npz=out_npz,
        image_resolution=args.image_resolution,
        mode=args.mode,
        checkpoint=args.checkpoint,
    )
    for line in result["log"]:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
