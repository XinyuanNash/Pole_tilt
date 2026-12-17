"""Typer CLI entry point. Shares the same pipeline as the Gradio UI.

Usage examples:

    python -m sam3_cli.cli image  --input cat.jpg   --prompt-kind text  --text "cat"
    python -m sam3_cli.cli video  --input clip.mp4  --prompt-kind text  --text "person" --max-frames 200
    python -m sam3_cli.cli folder --input ./imgs/   --prompt-kind point --points-file p.json --fps 15

Outputs land in `./output/{kind}_segment_{ts}/masks/` and a `<output>/segmented.{mp4,png}`
file is also produced. The mask zip is printed at the end of every run.

If `typer` is not installed, the Gradio UI still works (decoupled dependency).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Optional, Tuple

import typer
from PIL import Image

# Make the sibling module visible when invoked as `python -m sam3_cli.cli` from
# inside the sam3API directory or via the `sam3` console script.
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from models import load_models  # noqa: E402
import pipeline  # noqa: E402

app = typer.Typer(
    help="SAM3 segmentation CLI — image, video, or image folder; text/point/box prompts.",
    no_args_is_help=True,
)


def _callback() -> None:
    """typer startup hook — load models once before any subcommand."""
    load_models()


app.callback()(_callback)


def _load_points_file(path: Optional[Path]):
    """Parse `[[x, y, label], ...]` into (points, labels)."""
    if path is None:
        return [], []
    data = json.loads(Path(path).read_text())
    points = [(int(p[0]), int(p[1])) for p in data]
    labels = [int(p[2]) if len(p) > 2 else 1 for p in data]
    return points, labels


def _load_boxes_file(path: Optional[Path]):
    if path is None:
        return []
    data = json.loads(Path(path).read_text())
    return [(int(b[0]), int(b[1]), int(b[2]), int(b[3])) for b in data]


def _images_zip_for(mp4_path: Optional[str]) -> Optional[str]:
    """Path of the source-frames zip next to the output mp4 (if it exists).

    Video / folder runs write `images/frame_XXXX.png` plus an `images.zip`
    into the same output dir as `segmented.mp4`.
    """
    if not mp4_path:
        return None
    z = Path(mp4_path).parent / "images.zip"
    return str(z) if z.exists() else None


@app.command()
def image(
    input: Path = typer.Option(..., "--input", "-i", help="Path to a single image."),
    prompt_kind: str = typer.Option(..., "--prompt-kind", help="text | point | box"),
    text: Optional[str] = typer.Option(None, "--text", help="Text prompt (for --prompt-kind text)."),
    points_file: Optional[Path] = typer.Option(None, "--points-file", help="JSON [[x, y, label], ...]"),
    boxes_file: Optional[Path] = typer.Option(None, "--boxes-file", help="JSON [[x1, y1, x2, y2], ...]"),
    confidence: float = typer.Option(0.5, "--confidence", min=0.0, max=1.0),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
):
    """Segment a single image."""
    if not input.exists():
        typer.echo(f"❌ input not found: {input}", err=True)
        raise typer.Exit(code=1)
    pts, lbls = _load_points_file(points_file)
    boxes = _load_boxes_file(boxes_file)

    pil = Image.open(input)
    overlay, zip_path, status = pipeline.segment_image(
        pil, prompt_kind, text, pts, lbls, boxes, confidence=confidence,
        output_dir=str(output_dir) if output_dir else None,
    )
    typer.echo(f"✅ {status}")
    typer.echo(f"   overlay image (PIL): input rendered with masks drawn")
    typer.echo(f"   masks zip: {zip_path}")


@app.command()
def video(
    input: Path = typer.Option(..., "--input", "-i", help="Path to a video file."),
    prompt_kind: str = typer.Option(..., "--prompt-kind", help="text | point | box"),
    text: Optional[str] = typer.Option(None, "--text"),
    points_file: Optional[Path] = typer.Option(None, "--points-file"),
    boxes_file: Optional[Path] = typer.Option(None, "--boxes-file"),
    confidence: float = typer.Option(0.5, "--confidence", min=0.0, max=1.0),
    max_frames: int = typer.Option(120, "--max-frames", min=1),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
):
    """Segment a video file with propagation."""
    if not input.exists():
        typer.echo(f"❌ input not found: {input}", err=True)
        raise typer.Exit(code=1)
    pts, lbls = _load_points_file(points_file)
    boxes = _load_boxes_file(boxes_file)

    mp4, zip_path, status = pipeline.segment_video(
        str(input), prompt_kind, text, pts, lbls, boxes,
        max_frames=max_frames, confidence=confidence,
        output_dir=str(output_dir) if output_dir else None,
    )
    typer.echo(f"✅ {status}")
    typer.echo(f"   output mp4:  {mp4}")
    typer.echo(f"   masks zip:   {zip_path}")
    images_zip = _images_zip_for(mp4)
    if images_zip:
        typer.echo(f"   images zip:  {images_zip}")


@app.command()
def folder(
    input: Path = typer.Option(..., "--input", "-i", help="Path to an image directory OR a .zip."),
    prompt_kind: str = typer.Option(..., "--prompt-kind", help="text | point | box"),
    text: Optional[str] = typer.Option(None, "--text"),
    points_file: Optional[Path] = typer.Option(None, "--points-file"),
    boxes_file: Optional[Path] = typer.Option(None, "--boxes-file"),
    fps: int = typer.Option(10, "--fps", min=1, max=60, help="fps of the stitched video before propagation."),
    max_frames: int = typer.Option(120, "--max-frames", min=1),
    confidence: float = typer.Option(0.5, "--confidence", min=0.0, max=1.0),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
):
    """Segment a folder of images (or a .zip of images) with propagation."""
    if not input.exists():
        typer.echo(f"❌ input not found: {input}", err=True)
        raise typer.Exit(code=1)
    pts, lbls = _load_points_file(points_file)
    boxes = _load_boxes_file(boxes_file)

    # Folder or zip. The pipeline's `_collect_image_paths` handles recursion
    # into sub-directories and ZIP extraction, so we just hand it the path.
    paths = [str(input)]

    mp4, zip_path, status = pipeline.segment_folder(
        paths, prompt_kind, text, pts, lbls, boxes,
        fps=fps, max_frames=max_frames, confidence=confidence,
        output_dir=str(output_dir) if output_dir else None,
    )
    typer.echo(f"✅ {status}")
    typer.echo(f"   output mp4:  {mp4}")
    typer.echo(f"   masks zip:   {zip_path}")
    images_zip = _images_zip_for(mp4)
    if images_zip:
        typer.echo(f"   images zip:  {images_zip}")


# ── vocabulary (batch text prompts) ────────────────────────────────


def _load_prompts_file(path: Optional[Path]) -> list:
    """Read prompts.txt; raise clear error if missing."""
    from vocab import read_prompts  # local import keeps CLI -h snappy
    if path is None:
        # default fallback to ./prompts.txt next to cli.py
        default = Path(__file__).resolve().parent / "prompts.txt"
        if not default.exists():
            raise FileNotFoundError(
                "no --prompts file given and default sam3API/prompts.txt is missing"
            )
        path = default
    return read_prompts(path)


@app.command()
def vocab(
    input: Path = typer.Option(..., "--input", "-i", help="Image directory, .zip, or single image."),
    prompts_file: Path = typer.Option(..., "--prompts", "-p", help="Path to prompts.txt"),
    confidence: float = typer.Option(0.32, "--confidence", min=0.0, max=1.0),
    min_area_fraction: float = typer.Option(0.0008, "--min-area-fraction", min=0.0, max=1.0),
    max_area_fraction: float = typer.Option(0.88, "--max-area-fraction", min=0.0, max=1.0),
    min_visible_pixels: int = typer.Option(80, "--min-visible-pixels", min=1),
    min_visible_fraction: float = typer.Option(0.00015, "--min-visible-fraction", min=0.0, max=1.0),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
):
    """Batch text-prompt segmentation with a vocabulary file.

    One process call runs every prompt in `prompts.txt` against every image
    under `--input`. Mirrors the SAM3_2D_Tool behavior: dedup across prompts,
    compose a single instance-id map, and write per-instance mask PNGs.
    """
    if not input.exists():
        typer.echo(f"❌ input not found: {input}", err=True)
        raise typer.Exit(code=1)
    prompts = _load_prompts_file(prompts_file)
    typer.echo(f"loaded {len(prompts)} prompts from {prompts_file}")

    if input.is_file():
        # Single image — call the per-image function directly.
        from PIL import Image
        pil = Image.open(input)
        overlay, zip_path, status = pipeline.segment_vocabulary_image(
            pil, prompts, confidence=confidence,
            output_dir=str(output_dir) if output_dir else None,
        )
        typer.echo(f"✅ {status}")
        typer.echo(f"   overlay image: rendered with HSV instance colors")
        typer.echo(f"   masks zip:     {zip_path}")
        return

    # Folder or zip. The pipeline's `_collect_image_paths` handles recursion
    # into sub-directories and ZIP extraction, so we just hand it the path.
    paths = [str(input)]
    results_zip, zip_path, meta_path, first_overlay, status = pipeline.segment_vocabulary_folder(
        paths, prompts, confidence=confidence,
        min_area_fraction=min_area_fraction,
        max_area_fraction=max_area_fraction,
        min_visible_pixels=min_visible_pixels,
        min_visible_fraction=min_visible_fraction,
        output_dir=str(output_dir) if output_dir else None,
    )
    typer.echo(f"✅ {status}")
    typer.echo(f"   metadata json:  {meta_path}")
    typer.echo(f"   masks zip:      {zip_path}")
    typer.echo(f"   results zip:    {results_zip}")
    if first_overlay:
        typer.echo(f"   first overlay:  {first_overlay}")


@app.command()
def vocab_video(
    input: Path = typer.Option(..., "--input", "-i", help="Path to a video file."),
    prompts_file: Path = typer.Option(..., "--prompts", "-p", help="Path to prompts.txt"),
    confidence: float = typer.Option(0.32, "--confidence", min=0.0, max=1.0),
    max_frames: int = typer.Option(120, "--max-frames", min=1),
    output_dir: Optional[Path] = typer.Option(None, "--output-dir"),
):
    """Video segmentation with a vocabulary: each prompt is its own obj_id at frame 0.

    Outputs an MP4 with multi-color instance overlay and per-frame mask PNGs
    named `frame_{idx}_p{pi:03d}_obj{oi:02d}.png`.
    """
    if not input.exists():
        typer.echo(f"❌ input not found: {input}", err=True)
        raise typer.Exit(code=1)
    prompts = _load_prompts_file(prompts_file)
    typer.echo(f"loaded {len(prompts)} prompts from {prompts_file}")

    mp4, zip_path, status = pipeline.segment_vocabulary_video(
        str(input), prompts, max_frames=max_frames, confidence=confidence,
        output_dir=str(output_dir) if output_dir else None,
    )
    typer.echo(f"✅ {status}")
    typer.echo(f"   output mp4:  {mp4}")
    typer.echo(f"   masks zip:   {zip_path}")
    images_zip = _images_zip_for(mp4)
    if images_zip:
        typer.echo(f"   images zip:  {images_zip}")


if __name__ == "__main__":
    app()