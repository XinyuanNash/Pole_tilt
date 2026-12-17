"""Core segmentation pipeline. Used by both the Gradio UI (app.py) and the
Typer CLI (cli.py). Prompts are accepted in absolute pixel coords; conversion to
the model's normalized form happens at the boundary, once per call.

All four write per-mask PNGs into `./output/{kind}_segment_{ts}/masks/` for
downstream pipelines (colocated naming: `frame_*.png`).
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

import utils as _utils_mod
import overlay as _overlay
from models import (
    load_models,
)
# Resolve singletons through the module attribute at call-time. Importing
# `_models.IMAGE_PROCESSOR` directly would capture the `None` reference at import
# before `load_models()` has run, breaking CLI + first-call invocations.
import models as _models

log = logging.getLogger("sam3_api.pipeline")


# ─── shared helpers ─────────────────────────────────────────────────


def _coerce_masks(masks) -> np.ndarray:
    """Turn whatever `_forward_grounding` returned into a (N, H, W) numpy array.

    Vanilla Sam3Processor stores `masks` as a bool tensor; we want numpy.
    """
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    masks = np.asarray(masks)
    if masks.ndim == 4 and masks.shape[1] == 1:
        masks = masks[:, 0]
    return masks.astype(bool)


def _coerce_boxes(boxes) -> np.ndarray:
    if isinstance(boxes, torch.Tensor):
        # Cast bfloat16 → float32 so numpy accepts it (numpy ≥1.24 doesn't auto-convert).
        if boxes.dtype == torch.bfloat16:
            boxes = boxes.to(torch.float32)
        boxes = boxes.detach().cpu().numpy()
    return np.asarray(boxes, dtype=np.float32)


def _coerce_scores(scores) -> np.ndarray:
    if isinstance(scores, torch.Tensor):
        if scores.dtype == torch.bfloat16:
            scores = scores.to(torch.float32)
        scores = scores.detach().cpu().numpy()
    return np.asarray(scores, dtype=np.float32)


def _coerce_masks_torch(masks) -> np.ndarray:
    """Same as _coerce_masks but accepts torch too; used in video path."""
    if isinstance(masks, torch.Tensor):
        masks = masks.detach().cpu().numpy()
    return _coerce_masks(masks)


def _add_points_to_image_state(
    state: dict,
    points: Sequence[Tuple[int, int]],
    labels: Sequence[int],
) -> None:
    """Inject N image-pixel (x,y) points into `state["geometric_prompt"]`.

    Vanilla `add_geometric_prompt` only takes a single normalized box, so we
    inline the multi-point path (same logic as `Sam3ProcessorExtended`).
    """
    if not points:
        return
    img_w = state["original_width"]
    img_h = state["original_height"]
    norm = [(x / img_w, y / img_h) for (x, y) in points]
    pt_tensor = torch.tensor(norm, dtype=torch.float32, device=_models.IMAGE_PROCESSOR.device).view(len(points), 1, 2)
    lbl_tensor = torch.tensor([bool(int(v)) for v in labels], dtype=torch.bool, device=_models.IMAGE_PROCESSOR.device).view(len(points), 1)
    state["geometric_prompt"].append_points(pt_tensor, lbl_tensor)


def _add_boxes_to_image_state(state: dict, boxes_xyxy: Sequence[Tuple[int, int, int, int]]) -> None:
    """Inject N xyxy image-pixel boxes as geometric prompts (looped calls)."""
    if not boxes_xyxy:
        return
    for (x1, y1, x2, y2) in boxes_xyxy:
        cx = ((x1 + x2) / 2) / state["original_width"]
        cy = ((y1 + y2) / 2) / state["original_height"]
        bw = (x2 - x1) / state["original_width"]
        bh = (y2 - y1) / state["original_height"]
        norm_box = [cx, cy, bw, bh]
        _models.IMAGE_PROCESSOR.add_geometric_prompt(state=state, box=norm_box, label=True)


# ─── image ──────────────────────────────────────────────────────────


def segment_image(
    pil_image: Image.Image,
    prompt_kind: str,
    text: Optional[str],
    points: List[Tuple[int, int]],
    point_labels: List[int],
    boxes_xyxy: List[Tuple[int, int, int, int]],
    confidence: float = 0.5,
    output_dir: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[Image.Image, str, str]:
    """Segment one PIL image. Returns (overlay PIL, masks.zip path, status text)."""
    load_models()

    if output_dir is None:
        output_dir = _utils_mod.make_output_dir("image")
    masks_dir = Path(output_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    state = _models.IMAGE_PROCESSOR.set_image(pil_image)
    _models.IMAGE_PROCESSOR.reset_all_prompts(state)

    prompt_kind = (prompt_kind or "text").lower()
    if prompt_kind == "text":
        if not text or not text.strip():
            raise ValueError("Text prompt is required for prompt_kind='text'")
        state = _models.IMAGE_PROCESSOR.set_text_prompt(state=state, prompt=text.strip())
    elif prompt_kind == "point":
        if not points:
            raise ValueError("At least one point required for prompt_kind='point'")
        _add_points_to_image_state(state, points, point_labels or [1] * len(points))
        state = _models.IMAGE_PROCESSOR._forward_grounding(state)
    elif prompt_kind == "box":
        if not boxes_xyxy:
            raise ValueError("At least one box required for prompt_kind='box'")
        _add_boxes_to_image_state(state, boxes_xyxy)
        state = _models.IMAGE_PROCESSOR._forward_grounding(state)
    else:
        raise ValueError(f"Unknown prompt_kind {prompt_kind!r}")

    # Apply confidence filter (re-runs grounding with the new threshold).
    try:
        _models.IMAGE_PROCESSOR.set_confidence_threshold(confidence, state)
    except Exception as e:
        log.warning("set_confidence_threshold failed (%s); falling back to score filter", e)
        keep = _coerce_scores(state["scores"]) >= confidence
        state["masks"] = state["masks"][keep]
        state["boxes"] = state["boxes"][keep]
        state["scores"] = state["scores"][keep]

    masks = _coerce_masks(state["masks"])
    boxes = _coerce_boxes(state["boxes"])
    scores = _coerce_scores(state["scores"])
    n_masks = len(masks)

    # Input frame → images/frame_0000.png (canonical name; masks pair with it).
    _utils_mod.save_frame_image(pil_image, output_dir, 0)

    # Persist per-mask PNGs (binary 0/255 at original image size).
    # `masks/frame_0000.png` is always written as the union of every detected
    # object, so a mask with the same name as its source image always exists.
    # Per-object files (`_obj00`, `_obj01`, …) are added when there's more than
    # one object, so downstream can still separate instances.
    if n_masks:
        union = np.zeros(masks[0].shape, dtype=bool)
        for m in masks:
            union |= m.astype(bool)
        _utils_mod.save_mask_to_disk(
            pil_image, union, str(masks_dir / f"{_utils_mod.frame_stem(0)}.png")
        )
        if n_masks > 1:
            for i in range(n_masks):
                _utils_mod.save_mask_to_disk(
                    pil_image, masks[i],
                    str(masks_dir / f"{_utils_mod.frame_stem(0)}_obj{i:02d}.png"),
                )

    # Build overlay image + save.
    overlay_pil = _overlay.build_overlay_with_labels(pil_image, masks, scores, text or "object")
    overlay_pil.save(str(Path(output_dir) / "segmented.png"), format="PNG")

    zip_path = _utils_mod.zip_masks(str(masks_dir))

    status = f"Saved {n_masks} mask(s) → {masks_dir}; zip: {zip_path}"
    if progress_cb:
        progress_cb(1.0, status)
    return overlay_pil, zip_path, status


def input_image_copy_path(output_dir: str, name: str) -> Path:
    """Return a path inside `output_dir` for saving the input image (helper)."""
    return Path(output_dir) / name


# ─── video / folder shared ──────────────────────────────────────────


def _open_video_writer(out_path: str, fps: float, width: int, height: int) -> Tuple[cv2.VideoWriter, str]:
    """Try `avc1` first (HTML5-friendly), fall back to `mp4v`. Returns writer + codec name."""
    for codec in ("avc1", "mp4v"):
        fourcc = cv2.VideoWriter_fourcc(*codec)
        w = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        if w.isOpened():
            return w, codec
        w.release()
    raise RuntimeError(f"Could not open VideoWriter for {out_path}")


def propagate_video(
    resource_path: str,
    prompt_kind: str,
    text: Optional[str],
    points: Sequence[Tuple[int, int]],
    point_labels: Sequence[int],
    boxes_xyxy: Sequence[Tuple[int, int, int, int]],
    max_frames: int,
    confidence: float,
    output_dir: str,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, str, str]:
    """Run `start_session → add_prompt → propagate_in_video → close_session`.

    `resource_path` is the video file on disk (mp4/mov/avi/mkv/webm/ts).
    Returns (segmented_mp4_path, masks_zip_path, status_text). Persists the
    decoded source frames to `<output_dir>/images/frame_{idx:04d}.png` and the
    per-frame masks to `<output_dir>/masks/frame_{idx:04d}_obj{NN}.png`, so a
    mask always pairs with its source frame by name.
    """
    load_models()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    masks_dir = Path(output_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    # ── probe dimensions for prompt normalization ────────────
    cap = cv2.VideoCapture(resource_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open video {resource_path}. Container has no ffmpeg binary; "
            "install imageio-ffmpeg or pre-convert to mp4."
        )
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    # ── start session ────────────────────────────────────────
    _models.load_video_predictor()
    resp = _models.VIDEO_PREDICTOR.start_session(resource_path=resource_path)
    session_id = resp["session_id"]

    # defaults that the finally clause may need
    writer = None
    codec = "unknown"
    frame_count = 0
    n_masks_total = 0
    out_mp4 = str(Path(output_dir) / "segmented.mp4")

    try:
        # ── add prompt on frame 0 ────────────────────────────────
        prompt_kind = (prompt_kind or "text").lower()
        kwargs: dict = {"frame_idx": 0, "output_prob_thresh": confidence}
        if prompt_kind == "text":
            if not text or not text.strip():
                raise ValueError("Text prompt required for prompt_kind='text'")
            kwargs["text"] = text.strip()
        elif prompt_kind == "point":
            if not points:
                raise ValueError("At least one point required for prompt_kind='point'")
            norm_pts = [[(x / frame_w, y / frame_h) for (x, y) in points]]
            kwargs["points"] = norm_pts
            kwargs["point_labels"] = [int(v) for v in point_labels]
            kwargs["rel_coordinates"] = True
        elif prompt_kind == "box":
            if not boxes_xyxy:
                raise ValueError("At least one box required for prompt_kind='box'")
            norm_boxes = []
            for (x1, y1, x2, y2) in boxes_xyxy:
                cx = ((x1 + x2) / 2) / frame_w
                cy = ((y1 + y2) / 2) / frame_h
                bw = (x2 - x1) / frame_w
                bh = (y2 - y1) / frame_h
                norm_boxes.append([cx, cy, bw, bh])
            kwargs["bounding_boxes"] = norm_boxes
            kwargs["bounding_box_labels"] = [1] * len(norm_boxes)
            kwargs["rel_coordinates"] = True
        else:
            raise ValueError(f"Unknown prompt_kind {prompt_kind!r}")

        _models.VIDEO_PREDICTOR.add_prompt(session_id=session_id, **kwargs)

        # ── open output video writer (overlay) ──────────────────
        writer, codec = _open_video_writer(out_mp4, fps, frame_w, frame_h)
        log.info("Video writer codec: %s", codec)

        for event in _models.VIDEO_PREDICTOR.propagate_in_video(
            session_id=session_id,
            propagation_direction="forward",
            max_frame_num_to_track=max_frames,
            output_prob_thresh=confidence,
        ):
            frame_index = int(event.get("frame_index", frame_count))
            outputs = event.get("outputs") or {}

            out_masks = outputs.get("out_binary_masks")
            out_obj_ids = outputs.get("out_obj_ids", [])
            out_boxes_xywh = outputs.get("out_boxes_xywh")
            out_probs = outputs.get("out_probs")

            # Read the original frame at this index.
            cap2 = cv2.VideoCapture(resource_path)
            cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, raw_frame = cap2.read()
            cap2.release()
            if not ok or raw_frame is None:
                log.warning("missing raw frame at index %d", frame_index)
                continue
            raw_frame = cv2.resize(raw_frame, (frame_w, frame_h))
            pil_frame = Image.fromarray(cv2.cvtColor(raw_frame, cv2.COLOR_BGR2RGB))

            # Persist the source frame as images/frame_XXXX.png so masks can be
            # paired with their source image by filename.
            stem = _utils_mod.frame_stem(frame_index)
            _utils_mod.save_frame_image(pil_frame, output_dir, frame_index)

            # Persist per-frame masks (multiple objects preserved).
            if out_masks is not None:
                arr = _coerce_masks_for_video(out_masks)  # (N, H, W) bool
                N = arr.shape[0]
                for i in range(N):
                    obj_id = int(out_obj_ids[i]) if i < len(out_obj_ids) else i
                    out_png = masks_dir / f"{stem}_obj{obj_id:02d}.png"
                    _utils_mod.save_mask_to_disk(pil_frame, arr[i], str(out_png))
                    n_masks_total += 1
                # Union of all objects → masks/frame_XXXX.png, matching the
                # image name exactly.
                if N:
                    union = np.zeros(arr[0].shape, dtype=bool)
                    for m in arr:
                        union |= m.astype(bool)
                    _utils_mod.save_mask_to_disk(
                        pil_frame, union, str(masks_dir / f"{stem}.png")
                    )
                overlay_pil = _overlay.apply_mask_overlay(pil_frame, arr, opacity=0.5)
            else:
                overlay_pil = pil_frame

            # Optional: bbox rectangles + per-object score labels.
            if out_boxes_xywh is not None and len(out_boxes_xywh) > 0:
                boxes_xyxy = []
                labels = []
                for i, b in enumerate(np.asarray(out_boxes_xywh)):
                    cx, cy, w, h = [float(v) for v in b]
                    x1 = int((cx - w / 2) * frame_w)
                    y1 = int((cy - h / 2) * frame_h)
                    x2 = int((cx + w / 2) * frame_w)
                    y2 = int((cy + h / 2) * frame_h)
                    boxes_xyxy.append((x1, y1, x2, y2))
                    if out_probs is not None and i < len(out_probs):
                        labels.append(f"{float(out_probs[i]):.2f}")
                overlay_pil = _overlay.draw_boxes_on_image(
                    overlay_pil, boxes_xyxy, color=(255, 255, 0), thickness=2, labels=labels
                )

            bgr = cv2.cvtColor(np.asarray(overlay_pil), cv2.COLOR_RGB2BGR)
            writer.write(bgr)
            frame_count += 1
            if progress_cb:
                progress_cb(min(1.0, frame_count / max(1, max_frames)), f"Tracked {frame_count} frames")

    finally:
        try:
            _models.VIDEO_PREDICTOR.close_session(session_id)
        except Exception as e:
            log.warning("close_session failed: %s", e)
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass

    zip_path = _utils_mod.zip_masks(str(masks_dir))
    images_zip = _utils_mod.zip_images(output_dir)
    status = (
        f"Tracked {frame_count} frames (codec {codec}), "
        f"{n_masks_total} mask PNGs → {masks_dir}; mp4: {out_mp4}; zip: {zip_path}"
    )
    if images_zip:
        status += f"; images zip: {images_zip}"
    if progress_cb:
        progress_cb(1.0, status)
    return out_mp4, zip_path, status


def _coerce_masks_for_video(masks) -> np.ndarray:
    """Like _coerce_masks but the video predictor shape is `(N, H, W)` directly."""
    if isinstance(masks, torch.Tensor):
        # Cast bfloat16 → uint8 (or bool) before numpy.
        if masks.dtype == torch.bfloat16:
            masks = masks.to(torch.bool)
        masks = masks.detach().cpu().numpy()
    arr = np.asarray(masks)
    if arr.ndim == 4 and arr.shape[1] == 1:
        arr = arr[:, 0]
    if arr.ndim == 3 and arr.shape[-1] == 1:
        arr = arr[..., 0]
    return arr.astype(bool)


# ─── single video file ─────────────────────────────────────────────────────────


def segment_video(
    video_path: str,
    prompt_kind: str,
    text: Optional[str],
    points: Sequence[Tuple[int, int]],
    point_labels: Sequence[int],
    boxes_xyxy: Sequence[Tuple[int, int, int, int]],
    max_frames: int,
    confidence: float,
    output_dir: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, str, str]:
    """Segment a single video file. Returns (mp4_path, zip_path, status_text)."""
    if output_dir is None:
        output_dir = _utils_mod.make_output_dir("video")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Copy input into output for downstream reuse (preserves .ts / .mp4 extension).
    ext = os.path.splitext(video_path)[1] or ".mp4"
    saved_input = str(Path(output_dir) / f"input{ext}")
    shutil.copy2(video_path, saved_input)

    return propagate_video(
        resource_path=saved_input,
        prompt_kind=prompt_kind,
        text=text,
        points=list(points),
        point_labels=list(point_labels),
        boxes_xyxy=list(boxes_xyxy),
        max_frames=max_frames,
        confidence=confidence,
        output_dir=output_dir,
        progress_cb=progress_cb,
    )


# ─── image folder / zip ──────────────────────────────────────────────────────


def segment_folder(
    file_paths: List[str],
    prompt_kind: str,
    text: Optional[str],
    points: Sequence[Tuple[int, int]],
    point_labels: Sequence[int],
    boxes_xyxy: Sequence[Tuple[int, int, int, int]],
    fps: int,
    max_frames: int,
    confidence: float,
    output_dir: Optional[str] = None,
    progress_cb: Optional[Callable[[float, str], None]] = None,
) -> Tuple[str, str, str]:
    """Stitch `file_paths` (images + ZIP) into a temp MP4 and run propagation.

    Returns (mp4_path, zip_path, status_text). Source images are copied to
    `<output_dir>/images/frame_{idx:04d}.png` and masks to
    `<output_dir>/masks/frame_{idx:04d}_obj{NN}.png`; `images_to_video` writes
    one video frame per image, so the frame index matches the image index.
    """
    load_models()

    if output_dir is None:
        output_dir = _utils_mod.make_output_dir("folder")
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # Resolve file_paths: may contain a zip or images or a directory.
    image_paths = _collect_image_paths(file_paths, output_dir)
    if not image_paths:
        raise ValueError("No images found in the provided input paths")

    # Copy the source images under the canonical frame names. `images_to_video`
    # writes one video frame per image, so index N here == video frame N.
    #
    # The copies go through cv2 (not PIL) and are resized to the first
    # image's dimensions, so they match the assembled video frame-for-frame.
    # The predictor only ever sees the assembled video, so a mask computed for
    # frame N lines up with `images/frame_000N.png` exactly. (Using PIL here
    # would apply EXIF rotation and keep the original size, so masks and
    # images would drift apart.)
    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        raise RuntimeError(f"Could not read image {image_paths[0]}")
    frame_h, frame_w = first_frame.shape[:2]
    for idx, src in enumerate(image_paths):
        img = cv2.imread(src)
        if img is None:
            log.warning("failed to read %s", src)
            continue
        if img.shape[:2] != (frame_h, frame_w):
            img = cv2.resize(img, (frame_w, frame_h))
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        _utils_mod.save_frame_image(pil, output_dir, idx)

    assembled_mp4 = Path(output_dir) / "assembled.mp4"
    _utils_mod.images_to_video(image_paths, str(assembled_mp4), fps=fps)

    try:
        return propagate_video(
            resource_path=str(assembled_mp4),
            prompt_kind=prompt_kind,
            text=text,
            points=list(points),
            point_labels=list(point_labels),
            boxes_xyxy=list(boxes_xyxy),
            max_frames=max_frames,
            confidence=confidence,
            output_dir=output_dir,
            progress_cb=progress_cb,
        )
    finally:
        try:
            assembled_mp4.unlink()
        except OSError:
            pass


def _collect_image_paths(file_paths: List[str], output_dir: str) -> List[str]:
    """Normalize user input: zip files → unzip to tempdir; directory → list children;
    otherwise treat each as an image path.
    """
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
    collected: list[str] = []

    for p in file_paths:
        if not os.path.exists(p):
            continue
        if p.lower().endswith(".zip"):
            extract_dir = Path(output_dir) / "_unzipped"
            extract_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(p, "r") as zf:
                zf.extractall(extract_dir)
            for child in extract_dir.rglob("*"):
                if child.is_file() and child.suffix.lower() in image_exts:
                    collected.append(str(child))
        elif os.path.isdir(p):
            for child in Path(p).rglob("*"):
                if child.is_file() and child.suffix.lower() in image_exts:
                    collected.append(str(child))
        else:
            if Path(p).suffix.lower() in image_exts:
                collected.append(p)

    collected.sort()
    return collected


# ─── vocabulary (batch text prompts) ─────────────────────────────


def _fill_obj_indices(kept: list) -> list:
    """Re-number `obj_index` (1-based) within each prompt_index group.

    Operates on a list of Instance dicts (the post-dedup set).
    """
    grouped: dict[int, list] = {}
    for inst in kept:
        grouped.setdefault(inst["prompt_index"], []).append(inst)
    for group in grouped.values():
        # Highest-score first → lowest obj_index.
        group.sort(key=lambda c: c["score"], reverse=True)
        for oi, inst in enumerate(group, start=1):
            inst["obj_index"] = oi
    return kept


def segment_vocabulary_image(
    pil_image: Image.Image,
    prompts: list,
    confidence: float = 0.32,
    output_dir: str | None = None,
    progress_cb=None,
) -> Tuple[Image.Image, str, str]:
    """Single image + vocabulary. Returns (overlay PIL, masks.zip, status)."""
    import vocab as _vocab

    load_models()
    if output_dir is None:
        output_dir = _utils_mod.make_output_dir("image_vocab")
    masks_dir = Path(output_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    candidates, audit = _vocab.per_image_run(
        pil_image, prompts, confidence, _models.IMAGE_PROCESSOR,
    )
    kept = _vocab.dedup(candidates)
    _fill_obj_indices(kept)
    rgb = np.asarray(pil_image.convert("RGB"))
    h, w = pil_image.size[1], pil_image.size[0]
    min_pixels = max(1, int(h * w * 0.00015))
    kept, ids = _vocab.compose(kept, h, w, min_pixels=min_pixels)
    palette = _vocab.hsv_palette(len(kept))
    overlay_rgb = _vocab.draw_instance_overlay(rgb, ids, palette)
    overlay_pil = Image.fromarray(overlay_rgb)

    # Single binary B/W mask per image: any instance pixel → 255, background → 0.
    # 8-bit grayscale PNG so any image viewer renders it correctly (the 16-bit
    # version looked "empty" because most viewers can't decode I;16). The exact
    # set of pixels matches `overlay.png` 1:1 — verified with /tmp/verify_align.py.
    # Named `frame_0000.png` to pair with `images/frame_0000.png`.
    combined = (ids > 0).astype(np.uint8) * 255
    Image.fromarray(combined, mode="L").save(
        str(masks_dir / f"{_utils_mod.frame_stem(0)}.png")
    )

    # metadata.json (SAM3_2D_Tool-compatible schema)
    import json as _json
    instances_meta = [
        {
            "id": i + 1,
            "label": c["label"],
            "score": float(c["score"]),
            "area": int(c["area"]),
            "fraction": float(c["fraction"]),
            "box": _bbox_from_mask(c["mask"]),
            "prompt_index": int(c["prompt_index"]),
        }
        for i, c in enumerate(kept)
    ]
    meta = {
        "prompts": list(prompts),
        "instances": instances_meta,
        "prompt_results": audit,
    }
    meta_path = Path(output_dir) / "metadata.json"
    meta_path.write_text(_json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    # Persist overlay + input frame copy.
    _utils_mod.save_frame_image(pil_image, output_dir, 0)
    overlay_pil.save(str(Path(output_dir) / "overlay.png"), format="PNG")

    zip_path = _utils_mod.zip_masks(str(masks_dir))
    status = f"Saved {len(kept)} instances (from {len(prompts)} prompts) → {masks_dir}; zip: {zip_path}"
    if progress_cb:
        progress_cb(1.0, status)
    return overlay_pil, zip_path, status


def segment_vocabulary_folder(
    file_paths: list,
    prompts: list,
    confidence: float = 0.32,
    min_area_fraction: float = 0.0008,
    max_area_fraction: float = 0.88,
    min_visible_pixels: int = 80,
    min_visible_fraction: float = 0.00015,
    output_dir: str | None = None,
    progress_cb=None,
) -> Tuple[str, str, str, str, str]:
    """Image folder / ZIP + vocabulary.

    Returns (results_zip, masks_zip, metadata_path, first_overlay_path, status).
    `first_overlay_path` is a single image (for legacy Gradio single-Image outputs)
    and `results_zip` contains all per-image overlays under `overlays/`.
    """
    import vocab as _vocab
    import json as _json

    load_models()
    if output_dir is None:
        output_dir = _utils_mod.make_output_dir("folder_vocab")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    masks_dir = Path(output_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    image_paths = _collect_image_paths(file_paths, output_dir)
    if not image_paths:
        raise ValueError("No images found in the provided input paths")

    n_images = len(image_paths)
    n_prompts = len(prompts)
    n_instances_total = 0
    all_meta: list[dict] = []
    overlays_dir = Path(output_dir) / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(image_paths):
        try:
            # Apply EXIF rotation (SAM3_2D_Tool does this) so drone / phone
            # photos aren't fed to the model rotated.
            from PIL import ImageOps
            pil = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e:
            log.warning("failed to open %s: %s", p, e)
            continue
        w, h = pil.size
        candidates, audit = _vocab.per_image_run(
            pil, prompts, confidence, _models.IMAGE_PROCESSOR,
            lo=min_area_fraction, hi=max_area_fraction,
        )
        kept = _vocab.dedup(candidates)
        _fill_obj_indices(kept)
        min_pixels = max(min_visible_pixels, int(h * w * min_visible_fraction))
        kept, ids = _vocab.compose(kept, h, w, min_pixels=min_pixels)
        palette = _vocab.hsv_palette(len(kept))
        rgb = np.asarray(pil)
        overlay_rgb = _vocab.draw_instance_overlay(rgb, ids, palette)

        # Canonical frame index → images/frame_XXXX.png, masks/frame_XXXX.png.
        # The frame number is the image's position in the (sorted) input list.
        frame_idx = i
        stem = _utils_mod.frame_stem(frame_idx)
        rel = Path(p).name

        # Single binary B/W mask per image (any instance pixel = 255).
        combined = (ids > 0).astype(np.uint8) * 255
        Image.fromarray(combined, mode="L").save(str(masks_dir / f"{stem}.png"))

        # Copy original image to images/frame_XXXX.png for downstream reference.
        pil.save(str(_utils_mod.images_dir(output_dir) / f"{stem}.png"), format="PNG")

        # Per-image metadata (SAM3_2D_Tool schema).
        instances_meta = [
            {
                "id": k + 1,
                "label": c["label"],
                "score": float(c["score"]),
                "area": int(c["area"]),
                "fraction": float(c["fraction"]),
                "box": _bbox_from_mask(c["mask"]),
                "prompt_index": int(c["prompt_index"]),
            }
            for k, c in enumerate(kept)
        ]
        all_meta.append(
            {
                "source": rel,
                "frame": stem,
                "image_size": [w, h],
                "instances": instances_meta,
                "prompt_results": audit,
            }
        )
        n_instances_total += len(kept)

        # Per-image overlay so users can flip through all results, not just the
        # first. Saved as overlays/frame_XXXX.png (same stem as the image/mask).
        Image.fromarray(overlay_rgb).save(
            str(overlays_dir / f"{stem}.png"), format="PNG"
        )
        if progress_cb:
            progress_cb((i + 1) / n_images, f"image {i + 1}/{n_images}: {len(kept)} instances")
        # Free GPU memory between images.
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass

    # Single metadata.json summarizing all images.
    combined = {
        "prompts": list(prompts),
        "images": all_meta,
    }
    meta_path = Path(output_dir) / "metadata.json"
    meta_path.write_text(_json.dumps(combined, ensure_ascii=False, indent=2), encoding="utf-8")

    zip_path = _utils_mod.zip_masks(str(masks_dir))

    # Bundle per-image overlays + inputs + metadata into a results zip.
    results_zip = str(Path(output_dir) / "results.zip")
    with zipfile.ZipFile(results_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        # metadata.json at the root
        zf.write(meta_path, arcname="metadata.json")
        # overlays at overlays/frame_XXXX.png
        for overlay_png in sorted(overlays_dir.glob("*.png")):
            zf.write(overlay_png, arcname=f"overlays/{overlay_png.name}")
        # per-image inputs at images/frame_XXXX.png (so users can re-create the
        # run offline, and so masks pair with their source image by name)
        for input_png in sorted((Path(output_dir) / "images").glob("*.png")):
            zf.write(input_png, arcname=f"images/{input_png.name}")
        # masks at masks/frame_XXXX.png
        for mask_png in sorted(masks_dir.glob("*.png")):
            zf.write(mask_png, arcname=f"masks/{mask_png.name}")

    status = (
        f"Processed {n_images} images × {n_prompts} prompts → {n_instances_total} instances; "
        f"masks dir: {masks_dir}; results zip (overlays+metadata): {results_zip}; masks zip: {zip_path}"
    )
    if progress_cb:
        progress_cb(1.0, status)
    # Pick the first overlay.png for the single-image Gradio output slot.
    first_overlay = sorted(overlays_dir.glob("*.png"))
    first_overlay_path = str(first_overlay[0]) if first_overlay else None
    return results_zip, zip_path, str(meta_path), first_overlay_path, status


def segment_vocabulary_video(
    video_path: str,
    prompts: list,
    max_frames: int,
    confidence: float = 0.32,
    output_dir: str | None = None,
    progress_cb=None,
) -> Tuple[str, str, str]:
    """Video + vocabulary: each prompt is its own obj_id at frame 0;
    `propagate_in_video` carries all obj_ids together.
    """
    import vocab as _vocab
    import shutil as _shutil

    load_models()
    if output_dir is None:
        output_dir = _utils_mod.make_output_dir("video_vocab")
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    masks_dir = Path(output_dir) / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    # Preserve original extension.
    ext = os.path.splitext(video_path)[1] or ".mp4"
    saved_input = str(Path(output_dir) / f"input{ext}")
    _shutil.copy2(video_path, saved_input)

    # Probe dimensions.
    cap = cv2.VideoCapture(saved_input)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video {saved_input}")
    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    cap.release()

    _models.load_video_predictor()
    resp = _models.VIDEO_PREDICTOR.start_session(resource_path=saved_input)
    session_id = resp["session_id"]

    writer = None
    codec = "unknown"
    frame_count = 0
    n_masks_total = 0
    out_mp4 = str(Path(output_dir) / "segmented.mp4")

    try:
        # Add one obj_id per prompt at frame 0.
        for obj_id, prompt in enumerate(prompts):
            _models.VIDEO_PREDICTOR.add_prompt(
                session_id=session_id,
                frame_idx=0,
                text=prompt,
                obj_id=obj_id,
                output_prob_thresh=confidence,
            )
            log.info("vocab add_prompt: obj_id=%d text=%r", obj_id, prompt)

        writer, codec = _open_video_writer(out_mp4, fps, frame_w, frame_h)
        log.info("vocab video writer codec: %s", codec)

        palette = _vocab.hsv_palette(len(prompts))

        for event in _models.VIDEO_PREDICTOR.propagate_in_video(
            session_id=session_id,
            propagation_direction="forward",
            max_frame_num_to_track=max_frames,
            output_prob_thresh=confidence,
        ):
            frame_index = int(event.get("frame_index", frame_count))
            outputs = event.get("outputs") or {}
            out_masks = outputs.get("out_binary_masks")
            out_obj_ids = outputs.get("out_obj_ids", [])
            out_probs = outputs.get("out_probs", [])

            # Read original frame.
            cap2 = cv2.VideoCapture(saved_input)
            cap2.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, raw = cap2.read()
            cap2.release()
            if not ok or raw is None:
                continue
            raw = cv2.resize(raw, (frame_w, frame_h))
            pil_frame = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))

            # Persist the source frame as images/frame_XXXX.png.
            stem = _utils_mod.frame_stem(frame_index)
            _utils_mod.save_frame_image(pil_frame, output_dir, frame_index)

            # Save per-(prompt, frame) mask PNG.
            if out_masks is not None and len(out_masks) > 0:
                arr = _coerce_masks_for_video(out_masks)
                union = np.zeros(arr[0].shape, dtype=bool)
                for i, m in enumerate(arr):
                    obj_id = int(out_obj_ids[i]) if i < len(out_obj_ids) else i
                    prompt_idx = obj_id + 1
                    name = f"{stem}_p{prompt_idx:03d}_obj{obj_id:02d}.png"
                    _utils_mod.save_mask_to_disk(pil_frame, m, str(masks_dir / name))
                    union |= m.astype(bool)
                    n_masks_total += 1
                # Union across prompts → masks/frame_XXXX.png (same name as the
                # source image).
                _utils_mod.save_mask_to_disk(
                    pil_frame, union, str(masks_dir / f"{stem}.png")
                )
                # Overlay: paint each mask with its prompt's palette color.
                overlay_pil = pil_frame.copy()
                for i, m in enumerate(arr):
                    obj_id = int(out_obj_ids[i]) if i < len(out_obj_ids) else i
                    color = tuple(int(c) for c in palette[obj_id + 1])
                    mask_img = Image.fromarray((m.astype(np.uint8) * 255), mode="L")
                    color_layer = Image.new("RGBA", pil_frame.size, color + (0,))
                    alpha = mask_img.point(lambda v: int(v * 0.5) if v > 0 else 0)
                    color_layer.putalpha(alpha)
                    overlay_pil = Image.alpha_composite(
                        overlay_pil.convert("RGBA"), color_layer
                    ).convert("RGB")
            else:
                overlay_pil = pil_frame

            writer.write(cv2.cvtColor(np.asarray(overlay_pil), cv2.COLOR_RGB2BGR))
            frame_count += 1
            if progress_cb:
                progress_cb(min(1.0, frame_count / max(1, max_frames)), f"Tracked {frame_count} frames")

    finally:
        try:
            _models.VIDEO_PREDICTOR.close_session(session_id)
        except Exception as e:
            log.warning("close_session failed: %s", e)
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass

    zip_path = _utils_mod.zip_masks(str(masks_dir))
    images_zip = _utils_mod.zip_images(output_dir)
    status = (
        f"Tracked {frame_count} frames × {len(prompts)} prompts (codec {codec}), "
        f"{n_masks_total} mask PNGs → {masks_dir}; mp4: {out_mp4}; zip: {zip_path}"
    )
    if images_zip:
        status += f"; images zip: {images_zip}"
    if progress_cb:
        progress_cb(1.0, status)
    return out_mp4, zip_path, status


def _bbox_from_mask(mask: np.ndarray) -> list:
    """Return [x1, y1, x2, y2] in pixel coords for a bool mask. Empty if no pixels."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max() + 1), int(ys.max() + 1)]