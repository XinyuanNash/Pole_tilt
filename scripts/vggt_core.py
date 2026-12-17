#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""VGGT-Ω 推理核心(images_dir → predictions.npz)+ 常驻服务/客户端的公共件。

**为什么拆成三个文件**

| 文件 | 角色 | 每个任务的成本 |
| --- | --- | --- |
| `vggt_core.py` | 推理逻辑(这里) | —— |
| `vggt_server.py` | 常驻进程:加载一次权重,反复收图推理 | 0(常驻) |
| `run_vggt_npz.py` | 客户端:把目录交给服务,拿回 npz | ~50ms |

原来 `run_vggt_npz.py` 每次都被 `pipeline.py` 当子进程起一遍,于是每个任务都要
重新 `torch.load` 4.58 GB 的 checkpoint、重新把 1.14B 参数搬到 GPU —— 实测 ~21s,
而整个 "vggt" 步骤才 28.27s(真正推理只有 4~5s)。现在权重只加载一次。

**重量级 import(torch / numpy / vggt_omega)全在函数里**:客户端进程要几十毫秒
就起来,不能背着 torch 的 import 开销。

推理逻辑是从原 `run_vggt_npz.py` **一字不差**搬过来的(照抄官方
`demo_gradio.py` 的 `load_model()` / `run_model()`),数值口径不变。
"""
from __future__ import annotations

import glob
import hashlib
import os
import socket
import sys
import tempfile

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
VGGT_ROOT = os.environ.get("VGGT_ROOT", "/tilt/src/vggt/vggt-omega")
DEFAULT_CHECKPOINT = os.path.join(VGGT_ROOT, "weight", "vggt_omega_1b_512.pt")


# ─────────────────────────────────────────────────────────────────────────────
# 公共路径
# ─────────────────────────────────────────────────────────────────────────────
def list_images(images_dir: str) -> list[str]:
    """目录里的图片(按文件名排序)—— gsclean 的 list_images 也按 sorted(listdir)。"""
    return sorted(
        p
        for p in glob.glob(os.path.join(images_dir, "*"))
        if os.path.splitext(p)[1].lower() in IMAGE_EXTS
    )


def default_socket_path() -> str:
    """服务 socket 的路径。

    - `TILT_VGGT_SOCKET` 优先;
    - 否则按 (uid, CUDA_VISIBLE_DEVICES) 生成 —— 同一张卡上的 API/worker 共用一个
      服务,不同容器(/tmp 不共享)自然各起各的。
    """
    env = os.environ.get("TILT_VGGT_SOCKET")
    if env:
        return env
    dev = os.environ.get("CUDA_VISIBLE_DEVICES") or "all"
    tag = hashlib.sha1(dev.encode("utf-8")).hexdigest()[:8]
    return os.path.join(
        tempfile.gettempdir(), f"tilt-vggt-{os.getuid()}-{tag}.sock"
    )


def lock_path(socket_path: str) -> str:
    """服务存活锁:服务持着它,客户端拿它判断「有没有服务在跑/正在起来」。"""
    return socket_path + ".lock"


def server_log_path(socket_path: str) -> str:
    return socket_path + ".server.log"


def ensure_vggt_on_path() -> None:
    """把 VGGT 的代码目录挂到 sys.path 上(和原脚本一样)。"""
    if VGGT_ROOT not in sys.path:
        sys.path.insert(0, VGGT_ROOT)


# ─────────────────────────────────────────────────────────────────────────────
# 推理(重量级 import 都在函数里)
# ─────────────────────────────────────────────────────────────────────────────
def load_model(checkpoint_path: str):
    """和 demo_gradio.py 的 load_model() 一致。"""
    import torch

    ensure_vggt_on_path()
    from vggt_omega.models import VGGTOmega

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"checkpoint 不存在: {checkpoint_path}")
    if not torch.cuda.is_available():
        raise RuntimeError("VGGT-Ω 需要 CUDA 可用")
    model = VGGTOmega().eval()
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(state_dict)
    # 加载完就把 CPU 那份 state_dict 扔掉 —— 常驻服务不能白占 4.6G 内存
    del state_dict
    return model.to("cuda")


def unproject_depth_map_to_point_map(depth_map, extrinsic, intrinsic):
    """逐字照抄 demo_gradio.py 的同名函数。"""
    import numpy as np

    depth = depth_map[..., 0]
    num_frames, height, width = depth.shape

    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    x = np.broadcast_to(x[None], (num_frames, height, width))
    y = np.broadcast_to(y[None], (num_frames, height, width))

    fx = intrinsic[:, 0, 0][:, None, None]
    fy = intrinsic[:, 1, 1][:, None, None]
    cx = intrinsic[:, 0, 2][:, None, None]
    cy = intrinsic[:, 1, 2][:, None, None]

    camera_points = np.stack(
        [(x - cx) / fx * depth, (y - cy) / fy * depth, depth], axis=-1
    )

    rotation = extrinsic[:, :3, :3]
    translation = extrinsic[:, :3, 3]
    return np.einsum(
        "sij,shwj->shwi",
        np.transpose(rotation, (0, 2, 1)),
        camera_points - translation[:, None, None, :],
    )


def predict(
    images_dir: str,
    out_npz: str,
    image_resolution: int = 512,
    mode: str = "balanced",
    checkpoint: str | None = None,
    model=None,
    log: list[str] | None = None,
) -> dict:
    """跑一次推理,把 npz 写到 out_npz。

    `model` 可以传进来(常驻服务复用);不给就现加载一次。
    返回 {"npz":…, "keys":[…], "log":[…]}。
    """
    import numpy as np
    import torch

    log = log if log is not None else []
    checkpoint = checkpoint or DEFAULT_CHECKPOINT

    image_names = list_images(images_dir)
    if not image_names:
        raise FileNotFoundError(f"目录里没有图片: {images_dir}")
    log.append(f"[vggt] 输入 {len(image_names)} 张图,checkpoint={checkpoint}")

    if model is None:
        model = load_model(checkpoint)

    ensure_vggt_on_path()
    from vggt_omega.utils.load_fn import load_and_preprocess_images
    from vggt_omega.utils.pose_enc import encoding_to_camera

    images = load_and_preprocess_images(
        image_names, mode=mode, image_resolution=image_resolution
    ).to("cuda")
    log.append(f"[vggt] 预处理后 shape={tuple(images.shape)}")

    with torch.inference_mode():
        predictions = model(images)

    extrinsic, intrinsic = encoding_to_camera(
        predictions["pose_enc"], predictions["images"].shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    predictions_np = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            value = value.detach().float().cpu().numpy()
            if value.shape[0] == 1:
                value = value[0]
            predictions_np[key] = value
        else:
            predictions_np[key] = value

    predictions_np["world_points_from_depth"] = unproject_depth_map_to_point_map(
        predictions_np["depth"],
        predictions_np["extrinsic"],
        predictions_np["intrinsic"],
    )

    out_npz = os.path.abspath(out_npz)
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, **predictions_np)

    log.append(f"[vggt] 已写出 {out_npz}")
    log.append(f"[vggt] keys: {sorted(predictions_np.keys())}")
    torch.cuda.empty_cache()
    return {"npz": out_npz, "keys": sorted(predictions_np.keys()), "log": log}


# ─────────────────────────────────────────────────────────────────────────────
# socket 工具(客户端/服务端共用)
# ─────────────────────────────────────────────────────────────────────────────
def connect(socket_path: str, timeout: float = 5.0):
    """连服务;连不上返回 None。"""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout)
    try:
        s.connect(socket_path)
    except OSError:
        s.close()
        return None
    return s


def try_lock(path: str):
    """抢独占锁(非阻塞)。返回 fd 或 None。抢到的进程负责关掉 fd(=释放)。"""
    import fcntl

    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(fd)
        return None
    return fd
