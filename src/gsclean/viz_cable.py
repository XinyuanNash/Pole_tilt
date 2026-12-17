"""电缆掩码 / 导线 / 树 的叠加图(人工核对身份用)。

三张图:
    --mode lines    电缆掩码(红) + 提取到的 2D 直线(彩色)  —— 核对 2D 提取
    --mode wires    原图 + 电缆掩码(红) + 树掩码(绿) + 每根导线的投影线(彩色)
    --mode closest  原图 + 最近树点(黄圈)+ 导线投影线

用法:
    python viz_cable.py --mode lines --cameras out_cable/cameras.json \
        --masks data/cabletest/cable_masks --frames frame_0144.png --out_dir /tmp/viz
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mask_line as ml  # noqa: E402


COLORS = [
    (255, 0, 0), (0, 255, 255), (0, 255, 0), (255, 128, 0),
    (255, 0, 255), (255, 255, 255), (128, 255, 255), (0, 128, 255),
]


def load_cameras(path):
    with open(path, "r", encoding="utf-8") as f:
        cams = json.load(f)
    out = {}
    for c in cams:
        c["rotation"] = np.asarray(c["rotation"], dtype=np.float64)
        c["position"] = np.asarray(c["position"], dtype=np.float64)
        out[c.get("img_name", "")] = c
    return out


def load_mask(path, w, h):
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 3:
        img = img[..., 0]
    if img.shape[:2] != (h, w):
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_NEAREST)
    return img > 127


def draw_line(vis, a, b, c, color, thick=6, length=None):
    """把像素直线 a·u+b·v+c=0 画到图上(画一段足够长的)。"""
    H, W = vis.shape[:2]
    if length is None:
        length = max(H, W)
    if abs(b) > 1e-9:
        u0, u1 = 0.0, float(W - 1)
        v0 = -(a * u0 + c) / b
        v1 = -(a * u1 + c) / b
    else:
        v0, v1 = 0.0, float(H - 1)
        u0 = -c / a if abs(a) > 1e-9 else 0.0
        u1 = u0
    cv2.line(vis, (int(round(u0)), int(round(v0))), (int(round(u1)), int(round(v1))),
             color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description="电缆/导线/树 叠加图")
    ap.add_argument("--mode", choices=["lines", "wires"], default="lines")
    ap.add_argument("--cameras", required=True)
    ap.add_argument("--masks", required=True, help="电缆掩码目录")
    ap.add_argument("--tree_masks", default=None, help="树掩码目录(mode=wires 时画绿)")
    ap.add_argument("--images", default=None, help="原图目录")
    ap.add_argument("--wires", default=None, help="wires.json(mode=wires 时用)")
    ap.add_argument("--frames", default="", help="逗号分隔的帧名;空 = 全部")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tau_px", type=float, default=4.0)
    ap.add_argument("--min_px", type=int, default=200)
    ap.add_argument("--max_lines", type=int, default=6)
    ap.add_argument("--scale", type=float, default=0.35, help="输出缩放")
    ap.add_argument("--crop", default="", help="裁剪区 x0,y0,x1,y1(原图像素)")
    args = ap.parse_args()

    cams = load_cameras(args.cameras)
    os.makedirs(args.out_dir, exist_ok=True)

    names = sorted(
        f for f in os.listdir(args.masks)
        if os.path.splitext(f)[1].lower() in (".png", ".jpg", ".jpeg")
    )
    if args.frames:
        want = [x.strip() for x in args.frames.split(",") if x.strip()]
        names = [n for n in names if n in want]

    wires = []
    if args.wires and os.path.exists(args.wires):
        with open(args.wires, "r", encoding="utf-8") as f:
            wires = json.load(f)["wires"]

    for nm in names:
        cam = cams.get(nm)
        if cam is None:
            continue
        W, H = cam["width"], cam["height"]
        mask = load_mask(os.path.join(args.masks, nm), W, H)
        if mask is None:
            continue
        if args.images:
            img = cv2.imread(os.path.join(args.images, nm), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            if img.shape[:2] != (H, W):
                img = cv2.resize(img, (W, H))
            vis = img.copy()
        else:
            vis = np.zeros((H, W, 3), np.uint8)
        # 电缆掩码 → 红(半透明,保留底图结构)
        if mask is not None and mask.any():
            col = vis[mask].astype(np.float32)
            vis[mask] = (0.45 * col + 0.55 * np.array([0.0, 0.0, 255.0],
                                                       dtype=np.float32)).astype(np.uint8)

        if args.tree_masks:
            tm = load_mask(os.path.join(args.tree_masks, nm), W, H)
            if tm is not None:
                green = vis.copy()
                green[tm] = (0, 255, 0)
                vis = cv2.addWeighted(vis, 0.88, green, 0.12, 0)

        if args.mode == "lines":
            import fit_line_masks as flm
            lines = flm.frame_2d_lines(mask, args.tau_px, args.max_lines,
                                       args.min_px, 0, 8.0, 10.0, 400.0, 0.8,
                                       6000, 6000)
            for i, l in enumerate(lines):
                draw_line(vis, l["a"], l["b"], l["c"], COLORS[i % len(COLORS)], 6)
                e0, e1 = ml._line_ends(l)
                cv2.circle(vis, (int(e0[0]), int(e0[1])), 14, COLORS[i % len(COLORS)], 4)
                cv2.putText(vis, str(i), (int(e0[0]) + 18, int(e0[1])),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, COLORS[i % len(COLORS)], 3)
        else:
            for i, w in enumerate(wires):
                p0 = np.asarray(w["p0"], dtype=np.float64)
                d = np.asarray(w["direction"], dtype=np.float64)
                pr = ml.project_line_to_image(p0, d, cam)
                if pr is None:
                    continue
                draw_line(vis, pr[0], pr[1], pr[2], COLORS[i % len(COLORS)], 5)

        if args.crop:
            x0, y0, x1, y1 = (int(x) for x in args.crop.split(","))
            vis = vis[y0:y1, x0:x1]
            H, W = vis.shape[:2]
        if args.scale != 1.0:
            vis = cv2.resize(vis, (int(W * args.scale), int(H * args.scale)))
        out = os.path.join(args.out_dir, nm.replace(".png", ".jpg"))
        cv2.imwrite(out, vis)
        print(f"[viz] {nm} → {out}")


if __name__ == "__main__":
    main()
