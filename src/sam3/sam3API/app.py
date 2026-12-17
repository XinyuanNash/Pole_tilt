"""Gradio web UI for SAM3 segmentation.

Three tabs (Image / Video / Image Folder) with text / point / box prompts each.
Run with `python app.py` (defaults to 0.0.0.0:8004).
"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import gradio as gr
from PIL import Image

# Make sibling modules visible regardless of cwd.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import overlay as _overlay  # noqa: E402
import pipeline  # noqa: E402
import utils as _utils  # noqa: E402
from models import load_models  # noqa: E402

logging.basicConfig(level=os.getenv("SAM3_LOG_LEVEL", "INFO"))
log = logging.getLogger("sam3_api.app")


# Load models once at startup (the CLI does the same via a callback).
log.info("Loading SAM3 models...")
load_models()
log.info("Models ready.")


# ── shared click handler for point prompts ────────────────────────


def _append_click_and_redraw(
    canvas_img,
    label_text: str,
    points: List[Tuple[int, int]],
    labels: List[int],
    evt: gr.SelectData,
):
    """Append a click at `evt.index` to the state, return redrawn canvas + state."""
    if canvas_img is None:
        return canvas_img, points, labels
    x, y = int(evt.index[0]), int(evt.index[1])
    points = list(points) + [(x, y)]
    labels = list(labels) + [1 if label_text == "positive" else 0]
    # Redraw canvas with current points.
    base = canvas_img.convert("RGB") if hasattr(canvas_img, "convert") else Image.fromarray(canvas_img).convert("RGB")
    drawn = _overlay.draw_points_on_image(base, points, labels)
    return drawn, points, labels


def _clear_points():
    return [], []


def _extract_imageeditor_boxes(editor_value) -> List[Tuple[int, int, int, int]]:
    """Read rectangles from a Gradio ImageEditor value via `overlay.extract_xyxy_from_imageeditor`."""
    if not editor_value:
        return []
    if hasattr(editor_value, "get"):
        return _overlay.extract_xyxy_from_imageeditor(dict(editor_value))
    if isinstance(editor_value, dict):
        return _overlay.extract_xyxy_from_imageeditor(editor_value)
    return []


def _images_zip_for(mp4_path: Optional[str]) -> Optional[str]:
    """Locate the source-frames zip that sits next to the output mp4.

    The video / folder pipelines write `images/frame_XXXX.png` plus an
    `images.zip` into the same output directory as `segmented.mp4`, so the
    zip path can be derived from the mp4 path without widening the
    pipeline return signature.
    """
    if not mp4_path:
        return None
    z = Path(mp4_path).parent / "images.zip"
    return str(z) if z.exists() else None


# ── Tab 1: image ─────────────────────────────────────────────────


def build_image_tab():
    with gr.Tab("Image"):
        with gr.Row():
            with gr.Column(scale=1):
                img_input = gr.Image(
                    label="Upload image",
                    type="pil",
                    height=380,
                    sources=["upload", "clipboard"],
                )
                prompt_kind_r = gr.Radio(
                    ["text", "point (click)", "box (draw)"],
                    value="text",
                    label="Prompt type",
                )
                # ── text sub-block ──
                with gr.Group(visible=True) as txt_block:
                    txt_prompt = gr.Textbox(label="Text prompt", placeholder="e.g. cat, person riding a bike")

                # ── point sub-block ──
                with gr.Group(visible=False) as pt_block:
                    pt_canvas = gr.Image(
                        label="Click to add points (positive = red, negative = blue)",
                        type="pil",
                        interactive=True,
                        height=380,
                    )
                    with gr.Row():
                        pt_label = gr.Radio(["positive", "negative"], value="positive", label="Click type")
                        pt_clear = gr.Button("Clear points")
                    pt_state = gr.State([])
                    pt_lbl_state = gr.State([])

                # ── box sub-block ──
                with gr.Group(visible=False) as box_block:
                    box_editor = gr.ImageEditor(
                        label="Draw rectangles (then submit)",
                        height=380,
                        brush=False,
                        eraser=False,
                    )

                with gr.Accordion("Advanced", open=False):
                    conf = gr.Slider(0.0, 1.0, step=0.05, value=0.5, label="Confidence threshold")

                btn = gr.Button("Segment Image", variant="primary")

            with gr.Column(scale=1):
                overlay_out = gr.Image(label="Segmented (overlay)", height=420, type="pil")
                masks_zip = gr.File(label="Download per-mask PNGs (.zip)")
                status = gr.Textbox(label="Status", interactive=False)

        # Toggle sub-block visibility. Gradio passes the event itself as a positional
        # arg in addition to the input list, so accept *args.
        def _toggle(*args):
            kind = args[0]
            return (
                gr.update(visible=kind == "text"),
                gr.update(visible=kind == "point (click)"),
                gr.update(visible=kind == "box (draw)"),
            )
        prompt_kind_r.change(_toggle, inputs=[prompt_kind_r], outputs=[txt_block, pt_block, box_block])

        # Wire point click handler.
        pt_canvas.select(
            _append_click_and_redraw,
            inputs=[pt_canvas, pt_label, pt_state, pt_lbl_state],
            outputs=[pt_canvas, pt_state, pt_lbl_state],
        )
        pt_clear.click(_clear_points, outputs=[pt_state, pt_lbl_state])

        # Submit handler.
        def _on_submit(
            img, kind, text_val, pts, pt_lbls, editor_value, confidence_val,
        ):
            try:
                boxes = _extract_imageeditor_boxes(editor_value)
                # For non-box modes we ignore any rectangles.
                if kind != "box (draw)":
                    boxes = []
                _kind = {"text": "text", "point (click)": "point", "box (draw)": "box"}[kind]
                overlay_pil, zip_path, status_text = pipeline.segment_image(
                    img, _kind, text_val, list(pts), list(pt_lbls), boxes, confidence=confidence_val,
                )
                return overlay_pil, zip_path, status_text
            except Exception as e:
                log.exception("image submit failed")
                return None, None, f"❌ {e}"

        btn.click(
            _on_submit,
            inputs=[img_input, prompt_kind_r, txt_prompt, pt_state, pt_lbl_state, box_editor, conf],
            outputs=[overlay_out, masks_zip, status],
        )

        # Sync pt_canvas with img_input (so the canvas background = the uploaded image).
        img_input.change(
            lambda img: img, inputs=[img_input], outputs=[pt_canvas]
        )


# ── Tab 2: video ──────────────────────────────────────────────────


def build_video_tab():
    with gr.Tab("Video"):
        with gr.Row():
            with gr.Column(scale=1):
                vid_input = gr.Video(label="Upload video", format="mp4", height=320, sources=["upload"])
                prompt_kind_r = gr.Radio(
                    ["text", "point (click on frame 0)", "box (draw on frame 0)"],
                    value="text",
                    label="Prompt type",
                )

                with gr.Group(visible=True) as txt_block:
                    txt_prompt = gr.Textbox(label="Text prompt", placeholder="e.g. person")

                with gr.Group(visible=False) as pt_block:
                    pt_canvas = gr.Image(
                        label="Click on frame 0 to add points",
                        type="pil", interactive=True, height=300,
                    )
                    with gr.Row():
                        pt_label = gr.Radio(["positive", "negative"], value="positive", label="Click type")
                        pt_clear = gr.Button("Clear points")
                    pt_state = gr.State([])
                    pt_lbl_state = gr.State([])

                with gr.Group(visible=False) as box_block:
                    box_editor = gr.ImageEditor(
                        label="Draw rectangles on frame 0",
                        height=300,
                        brush=False,
                        eraser=False,
                    )

                max_frames = gr.Slider(10, 500, step=10, value=60, label="Max frames to track")

                # Vocabulary toggle: when checked, ignores per-prompt sub-blocks and
                # uses `segment_vocabulary_video` instead of `segment_video`.
                with gr.Group():
                    use_vocab = gr.Checkbox(label="Use vocabulary (text file, one concept per line)", value=False)
                    vid_prompts_file = gr.File(
                        label="Upload prompts.txt (optional — falls back to sam3API/prompts.txt)",
                        file_types=[".txt"],
                        visible=False,
                    )
                def _on_use_vocab(checked):
                    return gr.update(visible=checked)
                use_vocab.change(_on_use_vocab, inputs=[use_vocab], outputs=[vid_prompts_file])

                with gr.Accordion("Advanced", open=False):
                    conf = gr.Slider(0.0, 1.0, step=0.05, value=0.5, label="Confidence threshold")

                btn = gr.Button("Segment Video", variant="primary")

            with gr.Column(scale=1):
                vid_out = gr.Video(label="Segmented video (overlay)")
                masks_zip = gr.File(label="Download per-frame mask PNGs (.zip)")
                images_zip = gr.File(label="Download source frames (images/frame_XXXX.png) (.zip)")
                status = gr.Textbox(label="Status", interactive=False)

        def _toggle(*args):
            kind = args[0]
            return (
                gr.update(visible=kind == "text"),
                gr.update(visible=kind == "point (click on frame 0)"),
                gr.update(visible=kind == "box (draw on frame 0)"),
            )
        prompt_kind_r.change(_toggle, inputs=[prompt_kind_r], outputs=[txt_block, pt_block, box_block])

        # When the video changes, populate frame-0 canvas + ImageEditor background.
        def _on_video_change(video_path):
            first = _utils.extract_first_frame(video_path) if video_path else None
            editor_bg = first
            return first, editor_bg
        vid_input.change(_on_video_change, inputs=[vid_input], outputs=[pt_canvas, box_editor])

        pt_canvas.select(
            _append_click_and_redraw,
            inputs=[pt_canvas, pt_label, pt_state, pt_lbl_state],
            outputs=[pt_canvas, pt_state, pt_lbl_state],
        )
        pt_clear.click(_clear_points, outputs=[pt_state, pt_lbl_state])

        def _on_submit(video_path, kind, text_val, pts, pt_lbls, editor_value, max_fr, conf_v, use_vocab_v, vocab_file):
            if not video_path:
                return None, None, None, "❌ Please upload a video first."
            try:
                if use_vocab_v:
                    # Vocabulary path: each prompt is its own obj_id at frame 0.
                    prompts = _resolve_prompts(vocab_file)
                    if not prompts:
                        return None, None, None, "❌ no prompts (upload prompts.txt or place one in sam3API/)"
                    mp4, zip_path, status_text = pipeline.segment_vocabulary_video(
                        video_path, prompts, max_frames=int(max_fr), confidence=conf_v,
                    )
                    return mp4, zip_path, _images_zip_for(mp4), status_text
                boxes = _extract_imageeditor_boxes(editor_value) if kind == "box (draw on frame 0)" else []
                _kind = {"text": "text", "point (click on frame 0)": "point", "box (draw on frame 0)": "box"}[kind]
                mp4, zip_path, status_text = pipeline.segment_video(
                    video_path, _kind, text_val, list(pts), list(pt_lbls), boxes,
                    max_frames=int(max_fr), confidence=conf_v,
                )
                return mp4, zip_path, _images_zip_for(mp4), status_text
            except Exception as e:
                log.exception("video submit failed")
                return None, None, None, f"❌ {e}"

        btn.click(
            _on_submit,
            inputs=[vid_input, prompt_kind_r, txt_prompt, pt_state, pt_lbl_state, box_editor, max_frames, conf, use_vocab, vid_prompts_file],
            outputs=[vid_out, masks_zip, images_zip, status],
        )


# ── Tab 3: image folder / zip ─────────────────────────────────────


def build_folder_tab():
    with gr.Tab("Image Folder / ZIP"):
        with gr.Row():
            with gr.Column(scale=1):
                folder_input = gr.File(
                    label="Upload image files OR a .zip of images",
                    file_count="multiple",
                    file_types=["image", ".zip"],
                )
                prompt_kind_r = gr.Radio(
                    ["text", "point (click on first image)", "box (draw on first image)"],
                    value="text",
                    label="Prompt type",
                )

                with gr.Group(visible=True) as txt_block:
                    txt_prompt = gr.Textbox(label="Text prompt")

                with gr.Group(visible=False) as pt_block:
                    pt_canvas = gr.Image(
                        label="Click on first image to add points",
                        type="pil", interactive=True, height=300,
                    )
                    with gr.Row():
                        pt_label = gr.Radio(["positive", "negative"], value="positive", label="Click type")
                        pt_clear = gr.Button("Clear points")
                    pt_state = gr.State([])
                    pt_lbl_state = gr.State([])

                with gr.Group(visible=False) as box_block:
                    box_editor = gr.ImageEditor(
                        label="Draw rectangles on first image",
                        height=300,
                        brush=False,
                        eraser=False,
                    )

                fps = gr.Slider(1, 60, step=1, value=10, label="fps for stitched video")
                max_frames = gr.Slider(10, 2000, step=10, value=120, label="Max frames to track")
                with gr.Accordion("Advanced", open=False):
                    conf = gr.Slider(0.0, 1.0, step=0.05, value=0.5, label="Confidence threshold")

                btn = gr.Button("Segment Image Sequence", variant="primary")

            with gr.Column(scale=1):
                folder_out = gr.Video(label="Segmented sequence (overlay)")
                masks_zip = gr.File(label="Download per-frame mask PNGs (.zip)")
                images_zip = gr.File(label="Download source frames (images/frame_XXXX.png) (.zip)")
                status = gr.Textbox(label="Status", interactive=False)

        def _toggle(*args):
            kind = args[0]
            return (
                gr.update(visible=kind == "text"),
                gr.update(visible=kind == "point (click on first image)"),
                gr.update(visible=kind == "box (draw on first image)"),
            )
        prompt_kind_r.change(_toggle, inputs=[prompt_kind_r], outputs=[txt_block, pt_block, box_block])

        # When files are dropped, populate first image into the point canvas + ImageEditor.
        def _first_image_for(files):
            if not files:
                return None, None
            # gr.File with file_count="multiple" returns a list of file paths (or {path} dicts).
            paths = []
            for f in files:
                if isinstance(f, str):
                    paths.append(f)
                elif isinstance(f, dict):
                    paths.append(f.get("name") or f.get("path"))
                else:
                    paths.append(str(f))
            paths = [p for p in paths if p and os.path.exists(p)]
            if not paths:
                return None, None
            paths.sort()
            first = Image.open(paths[0]).convert("RGB")
            return first, first
        folder_input.change(_first_image_for, inputs=[folder_input], outputs=[pt_canvas, box_editor])

        pt_canvas.select(
            _append_click_and_redraw,
            inputs=[pt_canvas, pt_label, pt_state, pt_lbl_state],
            outputs=[pt_canvas, pt_state, pt_lbl_state],
        )
        pt_clear.click(_clear_points, outputs=[pt_state, pt_lbl_state])

        def _on_submit(files, kind, text_val, pts, pt_lbls, editor_value, fps_v, max_fr, conf_v):
            if not files:
                return None, None, None, "❌ Please upload at least one image or a .zip first."
            try:
                paths = []
                for f in files:
                    if isinstance(f, str):
                        paths.append(f)
                    elif isinstance(f, dict):
                        paths.append(f.get("name") or f.get("path"))
                    else:
                        paths.append(str(f))
                paths = [p for p in paths if p and os.path.exists(p)]
                boxes = _extract_imageeditor_boxes(editor_value) if kind == "box (draw on first image)" else []
                _kind = {"text": "text", "point (click on first image)": "point", "box (draw on first image)": "box"}[kind]
                mp4, zip_path, status_text = pipeline.segment_folder(
                    paths, _kind, text_val, list(pts), list(pt_lbls), boxes,
                    fps=int(fps_v), max_frames=int(max_fr), confidence=conf_v,
                )
                return mp4, zip_path, _images_zip_for(mp4), status_text
            except Exception as e:
                log.exception("folder submit failed")
                return None, None, None, f"❌ {e}"

        btn.click(
            _on_submit,
            inputs=[folder_input, prompt_kind_r, txt_prompt, pt_state, pt_lbl_state, box_editor, fps, max_frames, conf],
            outputs=[folder_out, masks_zip, images_zip, status],
        )


# ── Tab 4: image folder + vocabulary (batch text prompts) ─────


def _read_prompts_from_file(file_obj):
    """Read a Gradio `gr.File` value into a list of prompt strings."""
    from vocab import read_prompts
    if file_obj is None:
        return []
    if isinstance(file_obj, str):
        return read_prompts(file_obj)
    if isinstance(file_obj, dict):
        path = file_obj.get("name") or file_obj.get("path")
        if path:
            return read_prompts(path)
    return []


def _resolve_prompts(prompts_file_value):
    """Read uploaded prompts.txt; fall back to the default `sam3API/prompts.txt`."""
    from vocab import read_prompts
    prompts = _read_prompts_from_file(prompts_file_value)
    if not prompts:
        default = Path(__file__).resolve().parent / "prompts.txt"
        if default.exists():
            prompts = read_prompts(default)
    return prompts


def build_vocab_tab():
    with gr.Tab("Image Folder + Vocabulary"):
        with gr.Row():
            with gr.Column(scale=1):
                vocab_input = gr.File(
                    label="Upload image files OR a .zip of images",
                    file_count="multiple",
                    file_types=["image", ".zip"],
                )
                vocab_prompts_file = gr.File(
                    label="Upload prompts.txt (one concept per line)",
                    file_types=[".txt"],
                )
                vocab_preview = gr.Textbox(
                    label="Loaded prompts (preview)",
                    interactive=False,
                    lines=4,
                )
                with gr.Accordion("Advanced", open=False):
                    vocab_conf = gr.Slider(0.0, 1.0, step=0.05, value=0.32, label="Confidence threshold")
                    vocab_min_area = gr.Slider(0.0, 0.1, step=0.0001, value=0.0008, label="Min area fraction")
                    vocab_max_area = gr.Slider(0.0, 1.0, step=0.01, value=0.88, label="Max area fraction")
                    vocab_min_pix = gr.Slider(1, 1000, step=10, value=80, label="Min visible pixels")

                vocab_btn = gr.Button("Segment with vocabulary", variant="primary")

            with gr.Column(scale=1):
                vocab_gallery = gr.Gallery(
                    label="Per-image overlays (HSV instances)",
                    columns=2,
                    height=420,
                    object_fit="contain",
                )
                vocab_overlay_single = gr.Image(
                    label="Single image: overlay preview",
                    height=420,
                    type="pil",
                    visible=False,
                )
                vocab_results_zip = gr.File(label="Download results zip (overlays + inputs + metadata.json)")
                vocab_masks_zip = gr.File(label="Download per-instance mask PNGs (.zip)")
                vocab_metadata = gr.File(label="Download metadata.json only (SAM3_2D_Tool-compatible)")
                vocab_status = gr.Textbox(label="Status", interactive=False)

        def _on_prompts_change(file_value):
            try:
                prompts = _read_prompts_from_file(file_value)
                if not prompts:
                    return "no file uploaded — will fall back to sam3API/prompts.txt"
                return "\n".join(f"{i:02d}. {p}" for i, p in enumerate(prompts, start=1))
            except Exception as e:
                return f"❌ {e}"
        vocab_prompts_file.change(_on_prompts_change, inputs=[vocab_prompts_file], outputs=[vocab_preview])

        def _on_submit(files, prompts_file_value, conf, lo, hi, min_pix):
            if not files:
                return None, None, None, None, None, None, "❌ please upload at least one image or .zip first"
            try:
                prompts = _resolve_prompts(prompts_file_value)
                if not prompts:
                    return None, None, None, None, None, None, "❌ no prompts (upload prompts.txt or place one in sam3API/)"
                paths = []
                for f in files:
                    if isinstance(f, str):
                        paths.append(f)
                    elif isinstance(f, dict):
                        paths.append(f.get("name") or f.get("path"))
                    else:
                        paths.append(str(f))
                paths = [p for p in paths if p and os.path.exists(p)]

                # Single image: use the image-mode function so we get one overlay.
                if len(paths) == 1 and os.path.isfile(paths[0]) and not paths[0].lower().endswith((".zip",)):
                    from PIL import Image as _PILImage
                    pil = _PILImage.open(paths[0])
                    overlay, zip_path, status = pipeline.segment_vocabulary_image(
                        pil, prompts, confidence=conf, output_dir=None,
                    )
                    return (
                        None,                 # gallery
                        overlay,             # single-image preview
                        None,                 # results zip
                        zip_path,             # masks zip
                        None,                 # metadata
                        status,
                    )

                # Folder / zip: full folder pipeline, return per-image overlays.
                results_zip, zip_path, meta_path, first_overlay, status = pipeline.segment_vocabulary_folder(
                    paths, prompts, confidence=conf,
                    min_area_fraction=lo, max_area_fraction=hi,
                    min_visible_pixels=int(min_pix),
                    output_dir=None,
                )
                # Build gallery from the run's `overlays/` dir (frame_XXXX.png).
                out_dir = Path(results_zip).parent
                gallery_items = sorted((out_dir / "overlays").glob("*.png"))
                return (
                    [(str(p), Path(p).name) for p in gallery_items],
                    first_overlay,
                    results_zip,
                    zip_path,
                    meta_path,
                    status,
                )
            except Exception as e:
                log.exception("vocab submit failed")
                return None, None, None, None, None, None, f"❌ {e}"

        vocab_btn.click(
            _on_submit,
            inputs=[vocab_input, vocab_prompts_file, vocab_conf, vocab_min_area, vocab_max_area, vocab_min_pix],
            outputs=[vocab_gallery, vocab_overlay_single, vocab_results_zip, vocab_masks_zip, vocab_metadata, vocab_status],
        )


# ── assemble ──────────────────────────────────────────────────────


def build_ui() -> gr.Blocks:
    demo = gr.Blocks(title="SAM3 — Image / Video Segmentation")
    demo.theme = gr.themes.Citrus()
    with demo:
        gr.Markdown("# SAM 3 — Segment Anything Model 3")
        gr.Markdown(
            "Segment objects in **images**, **videos**, or **image folders** using "
            "text / point / box prompts. Backed by Meta's `facebook/sam3`. "
            "Outputs are saved to `output/{kind}_segment_{ts}/` for downstream use."
        )
        with gr.Tabs():
            build_image_tab()
            build_video_tab()
            build_folder_tab()
            build_vocab_tab()
    return demo


demo = build_ui()


def _entry():
    # default_concurrency_limit=1 keeps Gradio in a single worker so VIDEO_PREDICTOR
    # loaded at startup stays in scope. Without this, Gradio may spawn workers
    # that re-import the module and re-call load_models (a 60s reload per request).
    demo.queue(max_size=4, default_concurrency_limit=1)
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "8004")),
        show_error=True,
    )


if __name__ == "__main__":
    _entry()