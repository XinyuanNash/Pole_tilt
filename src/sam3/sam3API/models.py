"""Singleton model loaders for image + video inference.

`load_models()` is called once per process: by the Gradio app at startup, by the
CLI before any subcommand runs. Subsequent calls are no-ops.
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

import torch
import torch.utils.checkpoint as _torch_checkpoint

# 本目录(sam3API)要在 sys.path 里,才能 import 同目录的 inference_autocast。
# 入口(app.py / cli.py)都是 `from models import ...`,通常已经在 path 里;
# 这里兜一层,保证被当包导入时也能用。
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from inference_autocast import install_autocast  # noqa: E402

# Container-mounted paths (see docker run -v /data3/.../sam3_xy:/sam3_xy)
CHECKPOINT_PATH = os.environ.get(
    "SAM3_CHECKPOINT",
    "/sam3_xy/sam3_xy/sam3/facebook/sam3/sam3.pt",
)
BPE_PATH = os.environ.get(
    "SAM3_BPE",
    "/sam3_xy/sam3_xy/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz",
)
SAM3_PKG_PATH = os.environ.get(
    "SAM3_PKG_PATH",
    "/sam3_xy/sam3_xy/sam3",
)

# Singletons — populated by load_models().
IMAGE_MODEL: Optional["object"] = None
IMAGE_PROCESSOR: Optional["object"] = None
VIDEO_PREDICTOR: Optional["object"] = None
DEVICE: Optional["object"] = None
LOADED: bool = False

log = logging.getLogger("sam3_api.models")


def _ensure_sam3_pkg_path() -> None:
    """Make `import sam3` work inside the container: PYTHONPATH and cwd."""
    if SAM3_PKG_PATH not in sys.path:
        sys.path.insert(0, SAM3_PKG_PATH)
    pkg_root = Path(SAM3_PKG_PATH)
    if pkg_root.exists() and str(pkg_root) not in sys.path:
        sys.path.insert(0, str(pkg_root))


def _disable_activation_checkpointing() -> None:
    """Replace `torch.utils.checkpoint.checkpoint` with a direct forward pass.

    SAM3's vision backbone + text decoder use `act_ckpt_utils.activation_ckpt_wrapper`
    which calls `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)`.
    For inference we don't need the memory savings, so we just bypass the
    checkpoint entirely. `use_reentrant` is a kwarg for `checkpoint.checkpoint`
    itself, NOT for the wrapped module — strip it before forwarding.

    注意:**不要**把这个 patch 和 "mat1 BFloat16, mat2 Float" 那个 dtype 报错
    联系起来。那次崩溃的根因是 `perflib.addmm_act` 硬转 bf16 + autocast 是线程
    局部的(工作线程里 autocast 关着),见 inference_autocast 模块的 docstring。
    而且推理时 `act_ckpt_enable = self.training` 为 False,压根不会走 checkpoint
    —— 这条路径在推理中从未参与。
    """
    def _passthrough(module, *args, **kwargs):
        kwargs.pop("use_reentrant", None)
        return module(*args, **kwargs)

    _torch_checkpoint.checkpoint = _passthrough


def load_models(compile: bool = False) -> None:
    """Build the three singletons. Called once per process.

    Args:
        compile: enable `torch.compile` for image model (slow first-call, faster
            subsequent). Off by default; containers typically don't have
            `triton` and the build fails.
    """
    global IMAGE_MODEL, IMAGE_PROCESSOR, VIDEO_PREDICTOR, DEVICE, LOADED
    if LOADED:
        return

    _ensure_sam3_pkg_path()

    import torch  # noqa: E402  (deferred so import cost is only paid by callers that need it)

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # bfloat16 autocast **不能**在这里全局开。
    #
    # SAM3 的 MLP 用 `perflib.addmm_act` 把 fc1 的输出硬转成 bf16,而 fc2 的
    # 权重是 fp32 —— 只有 autocast 生效时 nn.Linear 才会把权重一起降到 bf16,
    # 否则 fc2 会炸 "mat1 and mat2 must have the same dtype, but got BFloat16
    # and Float"(vitdet.py:74)。
    #
    # 而 torch.autocast 的 enabled 状态是**线程局部**的:全局 __enter__() 只对
    # 主线程生效,Gradio / FastAPI 把请求丢到工作线程,那边 autocast 是关的 →
    # CLI 正常、Web 一提交就崩。
    #
    # 所以改成**每次推理显式套上下文**,由 inference_autocast 自动完成
    # (见下面 install_autocast(IMAGE_PROCESSOR))。
    # Bypass activation-checkpoint re-runs (see _disable_activation_checkpointing).
    _disable_activation_checkpointing()
    log.info("Device: %s", DEVICE)

    if not Path(CHECKPOINT_PATH).exists():
        raise FileNotFoundError(
            f"SAM3 checkpoint not found at {CHECKPOINT_PATH}. "
            f"Override via SAM3_CHECKPOINT env var."
        )
    if not Path(BPE_PATH).exists():
        raise FileNotFoundError(
            f"SAM3 BPE vocab not found at {BPE_PATH}. "
            f"Override via SAM3_BPE env var."
        )

    # ── image ───────────────────────────────────────────────
    from sam3.model_builder import build_sam3_image_model  # noqa: E402
    from sam3.model.sam3_image_processor import Sam3Processor  # noqa: E402

    log.info("Loading image model from %s", CHECKPOINT_PATH)
    IMAGE_MODEL = build_sam3_image_model(
        bpe_path=BPE_PATH,
        device=DEVICE,
        checkpoint_path=CHECKPOINT_PATH,
        load_from_HF=False,
        compile=compile,
    )
    # Keep model in fp32 — autocast handles bf16 promotion per-op. With
    # activation checkpointing bypassed (see _disable_activation_checkpointing)
    # the re-runs also stay in autocast and dtypes stay consistent.
    IMAGE_MODEL.to(DEVICE)
    # Use SAM3_2D_Tool's default confidence (0.32) as the init threshold so
    # the model returns a richer candidate set out of the box. Per-call callers
    # can still override via `processor.set_confidence_threshold(...)` inside
    # `vocab.per_image_run` (matching how SAM3_2D_Tool picks the threshold from
    # its `config.json`).
    IMAGE_PROCESSOR = Sam3Processor(IMAGE_MODEL, confidence_threshold=0.32)
    # 每次推理显式套 bf16 autocast —— 详见 inference_autocast 的模块 docstring。
    install_autocast(IMAGE_PROCESSOR)
    log.info("Image model ready.")

    LOADED = True


def load_video_predictor() -> None:
    """Build the video predictor (slow: spawns its own worker pool).

    Kept separate from `load_models()` so the web UI / CLI start fast for
    image-only work; the video predictor is only needed by the video paths.
    """
    global VIDEO_PREDICTOR
    if VIDEO_PREDICTOR is not None:
        return

    from sam3.model_builder import build_sam3_video_predictor  # noqa: E402

    log.info("Loading video predictor")
    # Pin to a single GPU; multi-GPU worker spawn is incompatible with Gradio's
    # worker model (the spawned workers re-execute the script and crash on import).
    VIDEO_PREDICTOR = build_sam3_video_predictor(
        bpe_path=BPE_PATH,
        checkpoint_path=CHECKPOINT_PATH,
        has_presence_token=True,
        apply_temporal_disambiguation=True,
        gpus_to_use=[0],
    )
    log.info("Video predictor ready.")


def models_loaded() -> bool:
    return LOADED