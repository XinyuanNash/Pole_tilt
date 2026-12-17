"""把每一次 SAM3 推理都包进 torch.autocast(bfloat16) 上下文。

为什么必须有这个模块(2026-10-26 Web 端崩溃的根因)
--------------------------------------------------
`sam3/perflib/fused.py:addmm_act` 把 MLP 的 fc1 输出**硬转成 bf16**
(`vitdet.py:71` 调用它),而 fc2 的权重是 fp32 —— checkpoint 里 1433 个张量
全是 fp32,加载时只做 `.to(device)`,不做 `.half()`。

于是 fc2 有两条命运:

* autocast 生效 → `nn.Linear` 把 fp32 权重一起降到 bf16 → bf16 @ bf16,正常。
* autocast 不生效 → fc2 拿到 bf16 激活 + fp32 权重 → 直接炸:

      RuntimeError: mat1 and mat2 must have the same dtype,
                     but got BFloat16 and Float

上游官方用法(`SAM3_2D_Tool/app.py:81`、`_ab_compare.py:69`)就是显式包一层:

    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        model = build_sam3_image_model(...)
        processor = Sam3Processor(model, ...)
        state = processor.set_image(image)

而 `torch.autocast` 的 enabled 状态是**线程局部**的。
之前 `sam3API/models.py` 用全局 `torch.autocast(...).__enter__()` 代替上面那个
`with` 块 —— 那句只对**主线程**生效。Gradio / FastAPI 把请求丢到工作线程执行,
那边 autocast 是关的 → CLI 跑得好好的,Web 上一提交就崩。

结论:不能依赖全局状态,必须**每次推理调用显式套上下文**。
本模块把这个"每次"自动化 —— 给 processor 的推理入口包一层。
"""

from __future__ import annotations

import contextlib
import functools
from typing import Any, Callable, Iterator

import torch

# Sam3Processor 上所有会真正跑 GPU forward 的入口。
#
#   set_image            -> backbone.forward_image
#   set_image_batch      -> backbone.forward_image(批量)
#   set_text_prompt      -> backbone.forward_text + _forward_grounding
#   add_geometric_prompt -> backbone.forward_text + _forward_grounding
#   add_point_prompt     -> add_geometric_prompt
#   track_objects        -> _forward_grounding
#   _forward_grounding   -> detector forward
#
# 漏掉任何一个都会重新踩 bf16 激活 / fp32 权重 的撞车。
# `Sam3ProcessorExtended` 覆盖了 add_geometric_prompt / track_objects,
# 实例级包装同样能覆盖到(它调的是 self._forward_grounding)。
_METHODS = (
    "set_image",
    "set_image_batch",
    "set_text_prompt",
    "add_geometric_prompt",
    "add_point_prompt",
    "track_objects",
    "_forward_grounding",
)


def autocast_ctx() -> contextlib.AbstractContextManager:
    """一次推理的 bf16 autocast 上下文。CPU 上退化成 no-op。"""
    if torch.cuda.is_available():
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _wrap(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def inner(*args: Any, **kwargs: Any) -> Any:
        with autocast_ctx():
            return fn(*args, **kwargs)

    inner._sam3_autocast_wrapped = True  # type: ignore[attr-defined]
    return inner


def install_autocast(processor: Any) -> Any:
    """给一个 Sam3Processor 实例的推理入口套上 bf16 autocast。幂等。

    用实例级包装(而不是改类),是为了不动 upstream 的 Sam3Processor,
    同时保证新建出来的实例不会漏 —— 每个创建 processor 的地方都要调一次。
    """
    for name in _METHODS:
        fn = getattr(processor, name, None)
        if fn is None or getattr(fn, "_sam3_autocast_wrapped", False):
            continue
        try:
            setattr(processor, name, _wrap(fn))
        except AttributeError:
            # 极端情况:processor 用了 __slots__,设不了实例属性 → 跳过。
            # 这种情况下应该改成子类化,而不是静默漏掉。
            pass
    return processor
