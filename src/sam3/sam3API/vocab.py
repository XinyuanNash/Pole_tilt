"""Vocabulary-based batch text-prompt segmentation.

Ports the dedup / compose / palette / overlay primitives from
`SAM3_2D_Tool/app.py` so the rest of our pipeline can use the same instance
aggregation logic without re-implementing it. The tool is text-only and
image-only; we wrap these primitives for our Gradio + CLI + video paths.

Source: `sam3/SAM3_2D_Tool/app.py`
"""

from __future__ import annotations

import colorsys
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple, TypedDict

import numpy as np
from PIL import Image


class Instance(TypedDict):
    mask: np.ndarray          # (H, W) bool
    score: float              # sigmoid confidence from the model
    label: str                # prompt text that produced this instance
    area: int                 # int(mask.sum())
    fraction: float           # area / (H * W)
    prompt_index: int         # 1-based row index in the prompts file
    obj_index: int            # 1-based instance index within that prompt (set later by pipeline)


def read_prompts(path: str | Path) -> List[str]:
    """Read a SAM3_2D_Tool-compatible `prompts.txt`.

    - UTF-8 with BOM allowed.
    - One concept per line; `#`-prefixed lines are comments.
    - Empty lines skipped.
    - Order preserved; duplicates removed (first occurrence kept).
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"prompts file not found: {p}")
    text = p.read_text(encoding="utf-8-sig")
    seen: set[str] = set()
    out: list[str] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.lstrip().startswith("#"):
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(s)
    if not out:
        raise ValueError(f"prompts file is empty (or all comments): {p}")
    return out


def _iter_prompts_with_index(prompts: Sequence[str]) -> Iterable[Tuple[int, str]]:
    for i, p in enumerate(prompts, start=1):
        yield i, p


# ─── per-image inference ─────────────────────────────────────────


def per_image_run(
    pil_image: Image.Image,
    prompts: Sequence[str],
    confidence: float,
    processor,
    lo: float = 0.0008,
    hi: float = 0.88,
) -> Tuple[List[Instance], List[dict]]:
    """Run every prompt against the same image and collect candidates.

    Returns `(candidates, audit)` where:
    - `candidates`: list[Instance] kept for dedup + compose
    - `audit`: per-prompt metadata mirroring SAM3_2D_Tool's `prompt_results`
      (prompt, prompt_index, scores, pixels). Returned to the caller so
      metadata.json can stay format-compatible with the upstream tool.

    `lo`/`hi` are the area-fraction bounds (SAM3_2D_Tool defaults 0.0008 / 0.88).
    `processor` is the global `IMAGE_PROCESSOR` (a `Sam3Processor`).
    """
    import torch  # local: keep module-level import light
    from PIL import ImageOps

    # Apply EXIF rotation first (SAM3_2D_Tool does this — drone / phone shots
    # often have orientation set via EXIF tag rather than baked into pixels).
    pil_image = ImageOps.exif_transpose(pil_image)

    # The processor was initialized with some default `confidence_threshold`
    # (0.5 in our models.py). Each per-prompt forward run filters masks against
    # that threshold inside `_forward_grounding`, so we MUST set it to the
    # caller-supplied value BEFORE the prompt loop, otherwise masks with score
    # between [0.32, 0.5) get dropped on the floor and we silently miss
    # matches the user is asking for. SAM3_2D_Tool sets the same threshold at
    # processor construction (0.32 from config).
    processor.set_confidence_threshold(confidence)

    w, h = pil_image.size
    state = processor.set_image(pil_image)
    candidates: list[Instance] = []
    audit: list[dict] = []

    for prompt_idx, prompt in _iter_prompts_with_index(prompts):
        result = processor.set_text_prompt(state=state, prompt=prompt)
        # Both masks and scores come back as torch tensors; force float32 so
        # numpy accepts them (numpy ≥ 1.24 doesn't auto-convert bfloat16/float16).
        masks_t = result["masks"].detach().to(torch.float32).cpu()
        scores_t = result["scores"].detach().to(torch.float32).cpu()
        masks = masks_t.numpy().astype(bool)  # (N, 1, H, W) bool
        scores = scores_t.numpy()
        if masks.ndim == 4:
            masks = masks[:, 0]  # (N, H, W)

        per_prompt_scores: list[float] = []
        for mask, score in zip(masks, scores):
            mask_b = mask.astype(bool)
            area = int(mask_b.sum())
            if lo <= area / (h * w) <= hi:
                candidates.append(
                    Instance(
                        mask=mask_b,
                        score=float(score),
                        label=prompt,
                        area=area,
                        fraction=area / (h * w),
                        prompt_index=prompt_idx,
                        obj_index=0,  # filled in by pipeline layer after dedup
                    )
                )
            per_prompt_scores.append(float(score))
        audit.append(
            {
                "prompt": prompt,
                "prompt_index": prompt_idx,
                "scores": per_prompt_scores,
                "pixels": int(masks.any(axis=0).sum()) if masks.size else 0,
            }
        )

    return candidates, audit


# ─── dedup (port from SAM3_2D_Tool/app.py:20-29) ──────────────────


def dedup(instances: Sequence[Instance], iou: float = 0.82, contained: float = 0.96) -> List[Instance]:
    """Remove duplicates. Two masks are duplicates if IoU ≥ `iou` OR
    (contained ≥ `contained` AND IoU ≥ 0.55). Matches SAM3_2D_Tool.
    """
    if not instances:
        return []
    sorted_inst = sorted(instances, key=lambda c: c["score"] + 0.06 * (1 - c["fraction"]), reverse=True)
    kept: list[Instance] = []
    for c in sorted_inst:
        dup = False
        for k in kept:
            inter = int((c["mask"] & k["mask"]).sum())
            iou_v = inter / max(1, c["area"] + k["area"] - inter)
            cont_v = inter / max(1, min(c["area"], k["area"]))
            if iou_v >= iou or (cont_v >= contained and iou_v >= 0.55):
                dup = True
                break
        if not dup:
            kept.append(c)
    return kept


# ─── compose (port from SAM3_2D_Tool/app.py:30-41) ────────────────


def compose(
    instances: Sequence[Instance],
    h: int,
    w: int,
    min_pixels: int,
) -> Tuple[List[Instance], np.ndarray]:
    """Build a uint16 instance-id map.

    For each pixel, the ID with the highest `score + 0.10·(1 - fraction)` wins.
    Instances whose final pixel count is below `min_pixels` are dropped.
    """
    if len(instances) >= 65536:
        raise ValueError("Too many instances for uint16 IDs (max 65535)")

    inst_list = list(instances)
    while True:
        ids = np.zeros((h, w), np.uint16)
        quality = np.full((h, w), -1.0, np.float32)
        for i, c in enumerate(inst_list, start=1):
            v = c["score"] + 0.10 * (1 - c["fraction"])
            take = c["mask"] & (v > quality)
            ids[take] = i
            quality[take] = v
        counts = np.bincount(ids.ravel(), minlength=len(inst_list) + 1)[1:]
        kept = [c for c, cnt in zip(inst_list, counts) if cnt >= min_pixels]
        if len(kept) == len(inst_list):
            return kept, ids
        inst_list = kept


# ─── palette + overlay (port from :103, :106) ────────────────────


def hsv_palette(n: int) -> np.ndarray:
    """Return an (n+1, 3) uint8 palette; index 0 is black (background)."""
    palette = np.zeros((n + 1, 3), np.uint8)
    for i in range(1, n + 1):
        palette[i] = np.array(colorsys.hsv_to_rgb((i * 0.61803398875) % 1, 0.7, 0.96)) * 255
    return palette


def draw_instance_overlay(rgb: np.ndarray, ids: np.ndarray, palette: np.ndarray) -> np.ndarray:
    """Render the SAM3_2D_Tool-style overlay: 0.52·orig + 0.48·palette[ids]."""
    out = rgb.copy()
    valid = ids > 0
    if valid.any():
        out[valid] = (out[valid] * 0.52 + palette[ids[valid]] * 0.48).astype(np.uint8)
    return out


# ─── masks → per-prompt PNG files (our `masks/frame_*.png` convention)


def save_instance_masks(
    instances: Sequence[Instance],
    out_dir: str | Path,
    image_prefix: str = "",
) -> list[str]:
    """Save each instance's mask to `out_dir/p{pi:03d}_obj{oi:02d}.png`.

    `image_prefix` lets the folder mode prepend an image name (e.g. `frame_00000_`).
    Returns the list of saved file paths in prompt-then-obj order.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    # Group by prompt_index so the same-prompt instances cluster in the listing.
    by_prompt: dict[int, list[Instance]] = {}
    for inst in instances:
        # We don't store prompt_index on Instance; re-derive from label via prompts.
        # Caller should pass instances that already encode order — see pipeline.py.
        pass
    # Fallback: enumerate sequentially with a derived pi. The pipeline layer
    # (segment_vocabulary_image / _folder) handles per-image ordering; this helper
    # is just the bit that writes the PNGs given a labeled list.
    for i, inst in enumerate(instances, start=1):
        pi_attr = inst.get("prompt_index", 0)  # may be 0 if not set
        oi_attr = inst.get("obj_index", i)    # 1-based within prompt
        name = f"{image_prefix}p{pi_attr:03d}_obj{oi_attr:02d}.png"
        path = out_dir / name
        Image.fromarray((inst["mask"].astype(np.uint8) * 255), mode="L").save(path)
        saved.append(str(path))
    return saved
