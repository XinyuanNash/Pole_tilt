"""A/B: reference-style loop (SAM3_2D_Tool) vs our pipeline, same image.

Reference loop is re-implemented verbatim from SAM3_2D_Tool/app.py:
  torch.inference_mode() + torch.autocast('cuda', bfloat16) as a context manager
  -> build model -> Sam3Processor(confidence_threshold=cfg)
  -> per image: set_image once, then set_text_prompt per prompt (same state)
  -> area filter -> dedup -> compose

Our path: pipeline.segment_vocabulary_folder (models.py + vocab.py).

Writes instance-id maps to /tmp/ab_ref.npy and /tmp/ab_mine.npy for comparison.
"""
import json
import sys
from pathlib import Path

import numpy as np

SAM3_ROOT = "/sam3_xy/sam3_xy/sam3"
sys.path.insert(0, SAM3_ROOT)

IMG = "/sam3_xy/sam3_xy/sam3/assets/images/truck.jpg"
PROMPTS = ["truck"]
CONF = 0.32
LO, HI = 0.0008, 0.88
MIN_PIXELS = 80
MIN_VISIBLE_FRACTION = 0.00015


def reference_run():
    """Verbatim port of SAM3_2D_Tool's per-image inference + compose."""
    import colorsys
    import torch
    from PIL import Image, ImageOps

    def dedup(candidates):
        kept = []
        for c in sorted(candidates, key=lambda c: c["score"] + .06 * (1 - c["fraction"]), reverse=True):
            duplicate = False
            for k in kept:
                inter = int((c["mask"] & k["mask"]).sum())
                iou = inter / max(1, c["area"] + k["area"] - inter)
                contained = inter / max(1, min(c["area"], k["area"]))
                if iou >= .82 or (contained >= .96 and iou >= .55):
                    duplicate = True
                    break
            if not duplicate:
                kept.append(c)
        return kept

    def compose(candidates, h, w, minimum):
        candidates = list(candidates)
        while True:
            ids = np.zeros((h, w), np.uint16)
            quality = np.full((h, w), -1., np.float32)
            for i, c in enumerate(candidates, 1):
                value = c["score"] + .10 * (1 - c["fraction"])
                take = c["mask"] & (value > quality)
                ids[take] = i
                quality[take] = value
            counts = np.bincount(ids.ravel(), minlength=len(candidates) + 1)[1:]
            keep = [c for c, count in zip(candidates, counts) if count >= minimum]
            if len(keep) == len(candidates):
                return candidates, ids
            candidates = keep

    from sam3.model_builder import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor

    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        model = build_sam3_image_model(
            checkpoint_path="/sam3_xy/sam3_xy/sam3/facebook/sam3/sam3.pt",
            load_from_HF=False,
            device="cuda",
        )
        processor = Sam3Processor(model, device="cuda", confidence_threshold=CONF)

        image = ImageOps.exif_transpose(Image.open(IMG)).convert("RGB")
        rgb = np.array(image)
        w, h = image.size
        state = processor.set_image(image)
        candidates = []
        audit = []
        for pi, prompt in enumerate(PROMPTS, 1):
            result = processor.set_text_prompt(prompt=prompt, state=state)
            union = np.zeros((h, w), bool)
            scores = []
            for mask, score in zip(result["masks"].cpu().numpy()[:, 0], result["scores"].float().cpu().numpy()):
                mask = mask.astype(bool)
                area = int(mask.sum())
                union |= mask
                scores.append(float(score))
                if LO <= area / (h * w) <= HI:
                    candidates.append(dict(mask=mask, score=float(score), label=prompt,
                                           area=area, fraction=area / (h * w)))
            audit.append(dict(prompt=prompt, prompt_index=pi, scores=scores, pixels=int(union.sum())))

        minimum = max(MIN_PIXELS, int(h * w * MIN_VISIBLE_FRACTION))
        kept, ids = compose(dedup(candidates), h, w, minimum)
    return ids, kept, audit


def ours_run():
    import pipeline
    out = "/tmp/ab_ours"
    res_zip, masks_zip, meta_path, overlay, status = pipeline.segment_vocabulary_folder(
        [IMG], PROMPTS, confidence=CONF, min_area_fraction=LO, max_area_fraction=HI,
        min_visible_pixels=MIN_PIXELS, min_visible_fraction=MIN_VISIBLE_FRACTION,
        output_dir=out,
    )
    meta = json.loads(Path(meta_path).read_text())
    inst = meta["images"][0]["instances"]
    print("OURS status:", status)
    print("OURS instances:", [(i["label"], round(i["score"], 4), i["area"]) for i in inst])
    print("OURS audit:", meta["images"][0]["prompt_results"])
    return inst, meta["images"][0]["prompt_results"]


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "both"
    if mode in ("ref", "both"):
        ids, kept, audit = reference_run()
        np.save("/tmp/ab_ref.npy", ids)
        print("REF instances:", [(c["label"], round(c["score"], 4), c["area"]) for c in kept])
        print("REF audit:", audit)
    if mode in ("mine", "both"):
        ours_run()
