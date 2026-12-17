"""Generic helpers shared by pipeline.py / overlay.py / app.py / cli.py.

Mostly ported verbatim from the legacy `sam3_fastapi.py` so the `.ts` extension
fix and `images_to_video` MP4 assembly carry over unchanged.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image

# Container mounts; updated once if the user moves the dataset.
SAM3_ROOT = Path("/sam3_xy/sam3_xy/sam3")

# Frame naming convention: 4-digit zero-padded index, e.g. `frame_0000`.
# Used for both the input images under `images/` and the masks under `masks/`,
# so a mask always pairs with its source image by name.
FRAME_INDEX_WIDTH = 4


def frame_stem(index: int) -> str:
    """Return the canonical `frame_XXXX` stem for a 0-based frame index."""
    return f"frame_{index:0{FRAME_INDEX_WIDTH}d}"


def is_video_file(filename: str) -> bool:
    """Return True if `filename` ends with a supported video extension."""
    video_extensions = {".mp4", ".avi", ".mov", ".mkv", ".flv", ".wmv", ".webm", ".ts"}
    ext = os.path.splitext(filename.lower())[1]
    return ext in video_extensions


def save_video_to_temp_file(video_content: bytes, original_filename: Optional[str] = None) -> str:
    """Write uploaded video bytes to a temp file, preserving the source extension.

    Important: cv2 / ffmpeg use the extension to pick a decoder. Forcing .mp4
    breaks .ts / .webm (see OpenCV "tag 0x7634706d/'mp4v' is not supported with
    codec id 12 and format 'mpegts'" if you forget this).
    """
    suffix = ".mp4"
    if original_filename:
        ext = os.path.splitext(original_filename.lower())[1]
        if ext:
            suffix = ext
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(video_content)
        return tmp.name


def extract_frames_from_video(
    video_content: bytes,
    frame_interval: int = 1,
    output_dir: Optional[str] = None,
    original_filename: Optional[str] = None,
) -> tuple[list[str], int, float, int, int, float]:
    """Decode the video and write every Nth frame as PNG into `output_dir`.

    Used only by the image-tab overlay preview path; the video predictor reads
    the video file directly and doesn't need this. Kept for parity with the
    legacy FastAPI helpers.
    """
    video_path = save_video_to_temp_file(video_content, original_filename)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open video {video_path}. Container has no ffmpeg binary "
            f"and may not support this codec/container combination (e.g. mp4v-in-mpegts)."
        )

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if output_dir is None:
            output_dir = tempfile.mkdtemp(prefix="sam3_frames_")
        Path(output_dir).mkdir(parents=True, exist_ok=True)

        paths: list[str] = []
        frame_idx = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, frame_interval) == 0:
                out = os.path.join(output_dir, f"{frame_stem(saved)}.png")
                cv2.imwrite(out, frame)
                paths.append(out)
                saved += 1
            frame_idx += 1

        duration = total_frames / fps if fps > 0 else 0.0
        return paths, total_frames, fps, width, height, duration
    finally:
        cap.release()
        try:
            os.unlink(video_path)
        except OSError:
            pass


def images_to_video(image_paths: list[str], output_video_path: str, fps: int = 30) -> None:
    """Stitch a list of images into an MP4 with the `mp4v` fourcc.

    The output is fed straight to the video predictor (which doesn't care about
    the fourcc) or to the Gradio video component (which accepts mp4v). For
    HTML5-friendly output see `overlay.write_video_overlay` which tries avc1.
    """
    if not image_paths:
        raise ValueError("images_to_video: empty image_paths")
    first_frame = cv2.imread(image_paths[0])
    if first_frame is None:
        raise RuntimeError(f"images_to_video: failed to read {image_paths[0]}")
    height, width = first_frame.shape[:2]

    Path(output_video_path).parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"images_to_video: failed to open VideoWriter for {output_video_path}")

    for p in image_paths:
        img = cv2.imread(p)
        if img is None:
            continue
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        writer.write(img)
    writer.release()


def save_mask_to_disk(image_pil: Image.Image, mask_np: np.ndarray, output_path: str) -> None:
    """Save a binary mask PNG sized to the original image.

    Background = 0, mask region = 255. Used for the per-frame `masks/frame_*.png`
    files that downstream pipelines consume.
    """
    if mask_np.ndim == 3:
        mask_np = mask_np.squeeze(0) if mask_np.shape[0] == 1 else mask_np[0]
    if mask_np.dtype != np.uint8:
        mask_np = mask_np.astype(np.uint8)
    mask_img = Image.fromarray((mask_np * 255).astype(np.uint8), mode="L")
    if mask_img.size != image_pil.size:
        mask_img = mask_img.resize(image_pil.size, Image.NEAREST)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    mask_img.save(output_path)


def images_dir(output_dir: str) -> Path:
    """Return `<output_dir>/images`, creating it if needed.

    Every task writes its input frames here under the canonical
    `frame_XXXX.png` names so masks can be paired with their source image
    by filename.
    """
    d = Path(output_dir) / "images"
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_frame_image(image_pil: Image.Image, output_dir: str, index: int) -> str:
    """Save one input image as `images/frame_XXXX.png`. Returns the path."""
    path = images_dir(output_dir) / f"{frame_stem(index)}.png"
    image_pil.convert("RGB").save(path, format="PNG")
    return str(path)


def make_output_dir(kind: str, override: Optional[str] = None) -> str:
    """Create and return the per-run output directory."""
    if override:
        out = Path(override)
        out.mkdir(parents=True, exist_ok=True)
        return str(out)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path("output") / f"{kind}_segment_{ts}"
    out.mkdir(parents=True, exist_ok=True)
    return str(out)


def zip_masks(masks_dir: str, zip_path: Optional[str] = None) -> str:
    """Pack every PNG under `masks_dir` into a single zip for download."""
    masks_dir = Path(masks_dir)
    if zip_path is None:
        zip_path = str(masks_dir.parent / "masks.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for png in sorted(masks_dir.glob("*.png")):
            zf.write(png, arcname=png.name)
    return zip_path


def zip_images(output_dir: str, zip_path: Optional[str] = None) -> Optional[str]:
    """Pack `images/frame_XXXX.png` into a zip. Returns None if there are none."""
    src = Path(output_dir) / "images"
    if not src.is_dir():
        return None
    pngs = sorted(src.glob("*.png"))
    if not pngs:
        return None
    if zip_path is None:
        zip_path = str(Path(output_dir) / "images.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for png in pngs:
            zf.write(png, arcname=f"images/{png.name}")
    return zip_path


def convert_numpy_to_native(obj: Any) -> Any:
    """Recursively convert numpy types to native Python for JSON serialization."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: convert_numpy_to_native(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [convert_numpy_to_native(v) for v in obj]
    return obj


def safe_copy(src: str, dst_dir: str) -> str:
    """Copy `src` into `dst_dir` preserving extension. Returns the destination path."""
    dst = Path(dst_dir) / Path(src).name
    shutil.copy2(src, dst)
    return str(dst)


def extract_first_frame(video_path: str) -> Optional[Image.Image]:
    """Return the first frame of `video_path` as a PIL Image, or None on failure."""
    if not video_path or not os.path.exists(video_path):
        return None
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        return None
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)