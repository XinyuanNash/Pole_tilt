"""临时验证脚本(用完即删):确认 inference_autocast 修复有效**且结果不变**。

A: 不打补丁,工作线程          → 应当复现 "mat1 BFloat16, mat2 Float"
B: 打补丁后,工作线程          → 应当通过
C: 打补丁后,主线程            → 应当通过(CLI 路径)
D: 不打补丁,但用上游官方的
   `with torch.autocast(...)` 写法,工作线程 → 应当通过
E: B 的结果 vs D 的结果        → 应当完全一致(证明修复没改变数值)
"""
import sys
import threading

sys.path.insert(0, "/sam3_xy/sam3_xy/sam3")
sys.path.insert(0, "/sam3_xy/sam3_xy/sam3/sam3API")

import torch
from PIL import Image, ImageOps

from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

IMG = "/sam3_xy/sam3_xy/sam3/SAM3_2D_Tool/input_cmp/groceries.jpg"
CKPT = "/sam3_xy/sam3_xy/sam3/facebook/sam3/sam3.pt"
PROMPTS = ["apple", "fruit", "vegetable", "bottle"]


def _infer(proc, img, prompt):
    state = proc.set_image(img)
    r = proc.set_text_prompt(prompt=prompt, state=state)
    return r


def run_in_worker(tag, proc, img, prompt, official=False):
    box = {}

    def body():
        try:
            if official:
                # 上游官方写法(SAM3_2D_Tool/app.py:81)
                with torch.inference_mode(), torch.autocast(
                    "cuda", dtype=torch.bfloat16
                ):
                    r = _infer(proc, img, prompt)
            else:
                r = _infer(proc, img, prompt)
            box["ok"] = {
                "n": int(r["masks"].shape[0]),
                "scores": [round(float(s), 4) for s in r["scores"].float().cpu()],
                "boxes": r["boxes"].float().cpu().round(1).tolist(),
            }
        except Exception as e:
            box["err"] = f"{type(e).__name__}: {e}"

    t = threading.Thread(target=body)
    t.start()
    t.join()
    print(f"[{tag}] {box.get('ok') or box.get('err')}", flush=True)
    return box


def main():
    print("torch:", torch.__version__, "| 可见卡:", torch.cuda.device_count(), flush=True)
    model = build_sam3_image_model(
        checkpoint_path=CKPT, load_from_HF=False, device="cuda"
    )
    img = ImageOps.exif_transpose(Image.open(IMG)).convert("RGB")
    print("model ready", flush=True)

    from inference_autocast import install_autocast

    proc_plain = Sam3Processor(model, device="cuda", confidence_threshold=0.32)
    proc_patched = Sam3Processor(model, device="cuda", confidence_threshold=0.32)
    install_autocast(proc_patched)

    summary = {}
    for prompt in PROMPTS:
        print(f"\n=========== prompt: {prompt!r} ===========", flush=True)
        a = run_in_worker("A 未打补丁/工作线程", proc_plain, img, prompt)
        b = run_in_worker("B 打补丁/工作线程", proc_patched, img, prompt)
        d = run_in_worker("D 官方with块/工作线程", proc_plain, img, prompt)
        same = b.get("ok") == d.get("ok")
        print(f"  → B 与 D 结果一致: {'✓' if same else '✗ 不一致!'}", flush=True)
        summary[prompt] = (a.get("err"), b.get("ok"), d.get("ok"), same)

    print("\n================= 汇总 =================", flush=True)
    for p, (aerr, bok, dok, same) in summary.items():
        print(
            f"  {p:<10} A复现崩溃={'✓' if aerr else '✗'}  "
            f"B通过={'✓' if bok else '✗'}  D通过={'✓' if dok else '✗'}  "
            f"B==D:{'✓' if same else '✗'}",
            flush=True,
        )


if __name__ == "__main__":
    main()
