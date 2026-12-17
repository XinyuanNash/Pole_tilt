"""PIL-based mask/point/box overlays. Ported from prithivMLmods/SAM3-Demo."""

from __future__ import annotations

from typing import Iterable, List, Optional, Tuple

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

matplotlib.use("Agg")  # headless container; no display

# Per-pt SAM3-Demo: rainbow palette so multiple objects are distinguishable.
_RAINBOW = plt.get_cmap("rainbow")


def _to_mask_array(mask: np.ndarray) -> np.ndarray:
    """Coerce mask into a 2-D uint8 array in {0, 255}."""
    arr = np.asarray(mask)
    if arr.ndim == 4:
        arr = arr[0]  # (1, H, W) or (N, 1, H, W) → take first
    if arr.ndim == 3:
        if arr.shape[0] == 1:
            arr = arr[0]
        elif arr.shape[-1] == 1:
            arr = arr[..., 0]
    if arr.dtype != np.uint8:
        arr = (arr > 0.5).astype(np.uint8)
    if arr.max() <= 1:
        arr = (arr * 255).astype(np.uint8)
    return arr


def _color_for_index(idx: int, n: int) -> Tuple[int, int, int, int]:
    """Return an RGBA tuple for object `idx` of `n` total objects."""
    rgba = _RAINBOW(idx / max(n, 1))
    return tuple(int(c * 255) for c in rgba[:4])


def apply_mask_overlay(
    base_image: Image.Image,
    mask_data: np.ndarray | List[np.ndarray],
    opacity: float = 0.5,
) -> Image.Image:
    """Composite one or more masks onto `base_image` with a rainbow palette.

    Ported from prithivMLmods/SAM3-Demo app.py:54-96.
    """
    if base_image.mode != "RGBA":
        base_image = base_image.convert("RGBA")
    W, H = base_image.size

    if isinstance(mask_data, np.ndarray):
        masks = [mask_data]
    else:
        masks = list(mask_data)

    # Detect empty / placeholder cases.
    if not masks:
        return base_image.convert("RGB")
    if masks[0] is None:
        return base_image.convert("RGB")

    composite_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    # If the batch is empty (N=0), still return the base image untouched.
    try:
        first_arr = _to_mask_array(masks[0])
    except Exception:
        return base_image.convert("RGB")
    if first_arr.size == 0:
        return base_image.convert("RGB")
    n = len(masks)
    for i, m in enumerate(masks):
        if m is None:
            continue
        arr = _to_mask_array(m)
        if arr.shape != (H, W):
            img = Image.fromarray(arr, mode="L").resize((W, H), Image.NEAREST)
            arr = np.asarray(img)
        bitmap = Image.fromarray(arr, mode="L")
        # Apply opacity only to mask pixels (preserve background as 0 alpha).
        bitmap = bitmap.point(lambda v: int(v * opacity) if v > 0 else 0)
        color = _color_for_index(i, n)
        layer = Image.new("RGBA", (W, H), color)
        layer.putalpha(bitmap)
        composite_layer = Image.alpha_composite(composite_layer, layer)

    final = Image.alpha_composite(base_image, composite_layer).convert("RGB")
    return final


def draw_points_on_image(
    image: Image.Image,
    points: Iterable[Tuple[float, float]],
    labels: Iterable[int],
) -> Image.Image:
    """Paint 8 px dots with a 4 px white outline. Positive = red, negative = blue.

    Ported from prithivMLmods/SAM3-Demo app.py:98-111.
    """
    base = image.convert("RGBA") if image.mode != "RGBA" else image.copy()
    draw = ImageDraw.Draw(base)
    for (x, y), label in zip(points, labels):
        color = (255, 0, 0, 255) if int(label) == 1 else (0, 0, 255, 255)
        outline = (255, 255, 255, 255)
        # white outline (outer ring)
        draw.ellipse([x - 8, y - 8, x + 8, y + 8], fill=outline)
        # colored inner dot
        draw.ellipse([x - 5, y - 5, x + 5, y + 5], fill=color)
    return base.convert("RGB")


def draw_boxes_on_image(
    image: Image.Image,
    boxes: Iterable[Tuple[int, int, int, int]],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 3,
    labels: Optional[Iterable[str]] = None,
) -> Image.Image:
    """Paint `boxes` (x1, y1, x2, y2) rectangles on the image with optional labels above."""
    base = image.convert("RGBA") if image.mode != "RGBA" else image.copy()
    draw = ImageDraw.Draw(base)
    rgba = (*color, 255)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = [int(v) for v in box]
        for k in range(thickness):
            draw.rectangle([x1 - k, y1 - k, x2 + k, y2 + k], outline=rgba)
        if labels is not None:
            label = list(labels)[i] if i < sum(1 for _ in labels) else ""
            if label:
                draw.text((x1 + 2, max(0, y1 - 14)), label, fill=rgba)
    return base.convert("RGB")


def build_overlay_with_labels(
    pil_image: Image.Image,
    masks: np.ndarray,
    scores: Optional[np.ndarray],
    prompt_text: Optional[str],
) -> Image.Image:
    """Compose the rainbow overlay + bbox rectangles + score labels.

    Used as the image-tab output instead of `gr.AnnotatedImage`. Returns a single
    PIL image the user can download as `segmented.png`.
    """
    if masks is None or (hasattr(masks, "size") and masks.size == 0):
        return pil_image.convert("RGB")

    if isinstance(masks, np.ndarray) and masks.ndim == 4:
        masks = masks.squeeze(1)
    n = len(masks)
    overlay = apply_mask_overlay(pil_image, masks, opacity=0.5)

    # Optional: paint bboxes from the masks' bounding rectangles.
    boxes_xyxy: list[tuple[int, int, int, int]] = []
    labels: list[str] = []
    for i in range(n):
        arr = _to_mask_array(masks[i])
        ys, xs = np.where(arr > 0)
        if xs.size == 0 or ys.size == 0:
            continue
        boxes_xyxy.append((int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())))
        score_str = f"{float(scores[i]):.2f}" if scores is not None and i < len(scores) else "—"
        prefix = prompt_text or "object"
        labels.append(f"{prefix} {score_str}")
    if boxes_xyxy:
        overlay = draw_boxes_on_image(overlay, boxes_xyxy, color=(255, 255, 0), thickness=2, labels=labels)
    return overlay


def extract_xyxy_from_imageeditor(value) -> list[Tuple[int, int, int, int]]:
    """Pull rectangle bboxes out of a Gradio `ImageEditor` value.

    The editor returns `{"background": PIL, "layers": [PIL, ...], "composite": PIL}`.
    Each layer PIL image is RGBA and contains only that layer's drawn shapes on a
    transparent background. The bbox of its alpha>0 region = the rectangle the user
    drew (assuming they used the rectangle tool — strokes/crops may give noisy
    bboxes; we return the layer's `getbbox()` and let the user refine).
    """
    if not value:
        return []
    layers = value.get("layers") if isinstance(value, dict) else None
    background = value.get("background") if isinstance(value, dict) else None
    bg_size = background.size if background is not None else None
    boxes: list[Tuple[int, int, int, int]] = []
    if not layers:
        return boxes
    for layer in layers:
        if layer is None:
            continue
        if layer.mode != "RGBA":
            layer = layer.convert("RGBA")
        bbox = layer.getbbox()
        if bbox is None:
            continue
        # If layer is a thumbnail-style preview of a different resolution than
        # the background, scale the bbox back up.
        if bg_size is not None and layer.size != bg_size:
            sx = bg_size[0] / max(layer.size[0], 1)
            sy = bg_size[1] / max(layer.size[1], 1)
            bbox = (
                int(bbox[0] * sx),
                int(bbox[1] * sy),
                int(bbox[2] * sx),
                int(bbox[3] * sy),
            )
        boxes.append(bbox)
    return boxes