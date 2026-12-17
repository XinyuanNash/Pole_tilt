"""命令行跑同一条管线(调试 / 批量用)。

    python -m tilt_api.cli --images_dir /tilt/data/pole1/images
    python -m tilt_api.cli --images_dir <dir> --out /tmp/myrun --confidence 0.15

跟 API 走的是**完全同一个** run_pipeline,不是另一套实现。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import config
from .pipeline import PipelineError, TiltParams, run_pipeline


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="图片目录 → 杆塔倾斜角(SAM3 分割 → 点云清洗 → 地面定上方向)"
    )
    ap.add_argument("--images_dir", default="", help="输入图片目录(两侧都给 --pole_seg_dir/--ground_seg_dir 时可省)")
    ap.add_argument("--out", default=None, help="输出目录(默认 <jobs_root>/cli-<时间戳>)")
    ap.add_argument("--confidence", type=float, default=None)
    ap.add_argument("--min_area_fraction", type=float, default=None)
    ap.add_argument("--max_area_fraction", type=float, default=None)
    ap.add_argument("--min_visible_pixels", type=int, default=None)
    ap.add_argument("--min_visible_fraction", type=float, default=None)
    ap.add_argument("--pole_vocab", default=None, help=f"默认 {config.POLE_VOCAB}")
    ap.add_argument("--ground_vocab", default=None, help=f"默认 {config.GROUND_VOCAB}")
    ap.add_argument("--layer_count", type=int, default=None)
    ap.add_argument("--layer_bootstrap", type=int, default=None)
    ap.add_argument("--ground_inlier_dist", default=str(config.FIT_GROUND_INLIER_DIST),
                    help="地面平面 RANSAC 内点阈值(默认 0.02,和 3dgs/gsclean 手工流程一致;"
                         "给 auto = fit_line 自动按 3× 中位最近邻距离定)")
    ap.add_argument("--pole_inlier_dist", type=float, default=None,
                    help="杆身 RANSAC 内点阈值(不给 = 自动)")
    ap.add_argument("--vggt_npz", default=None, help="复用已有 predictions.npz,跳过 VGGT 推理")
    ap.add_argument("--pole_seg_dir", default=None,
                    help="复用已有的 pole 分割结果(目录里要有 masks/ 和 images/),跳过 pole 的 SAM3")
    ap.add_argument("--ground_seg_dir", default=None,
                    help="复用已有的 ground 分割结果,跳过 ground 的 SAM3")
    args = ap.parse_args(argv)

    out_dir = args.out or os.path.join(
        config.JOBS_ROOT, "cli-" + time.strftime("%Y%m%d-%H%M%S")
    )

    params = TiltParams(images_dir=args.images_dir)
    for name in (
        "confidence", "min_area_fraction", "max_area_fraction",
        "min_visible_pixels", "min_visible_fraction",
        "pole_vocab", "ground_vocab", "layer_count", "layer_bootstrap", "vggt_npz",
        "pole_seg_dir", "ground_seg_dir",
        "pole_inlier_dist",
    ):
        val = getattr(args, name)
        if val is not None:
            setattr(params, name, val)
    # 地面阈值:默认 0.02;"auto"/"none" = 不给 = fit_line 自己按 3× 中位最近邻距离定
    gid = str(args.ground_inlier_dist).strip().lower()
    params.ground_inlier_dist = (
        None if gid in ("auto", "none", "null") else float(gid)
    )

    def _cb(step: str, frac: float, detail: str) -> None:
        print(f"  [{step}] {frac:5.1%}  {detail}", flush=True)

    print(f"输入: {params.images_dir}")
    print(f"输出: {out_dir}")
    try:
        result = run_pipeline(params, out_dir, progress_cb=_cb)
    except PipelineError as exc:
        print(f"\n失败(第 {exc.step} 步): {exc}", file=sys.stderr)
        if exc.log_path:
            print(f"日志: {exc.log_path}", file=sys.stderr)
        return 1

    print("\n=========== fit_line 报告(与手工跑 fit_line.py 一致) ===========")
    fl = result.get("fit_line") or {}
    if fl.get("cmd"):
        print(f"(3dgs) $ {fl['cmd']}")
        print()
    print(fl.get("report") or "(没有报告文本)")
    print("=========== 摘要 ===========")
    print(json.dumps(
        {k: v for k, v in result.items() if k != "fit_line"},
        indent=2, ensure_ascii=False,
    ))
    # ── 最终结果:直接输出 fit_line 的「--- 倾斜角 ---」那一段 ──────────────
    # 倾斜角的口径 = **杆轴与地平面的夹角**(90° = 完全竖直),
    # 和 fit_line 报告里的「与地平面夹角」是同一个数。
    print("\n=========== 最终结果 ===========")
    print(f"倾斜角 = {result['tilt_deg']:.4f}°  (杆轴与地平面的夹角,90° = 完全竖直)")
    print(fl.get("tilt_block") or "(没有取到「--- 倾斜角 ---」段)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
