"""
串联 run_cleaning_bbox.py + merge.py 的自动化脚本。

用法示例（与用户原始两条命令等价）：
    python3 run_cleaning_bbox_and_merge.py \
        --ply data/test2biandianzhan/point_cloud.ply \
        --cameras data/test2biandianzhan/cameras.json \
        --bbox_dir data/test2biandianzhan/labels \
        --output_dir data/test2biandianzhan/output_v3auto \
        --project_convention c2w \
        --min_id_views 5 \
        --min_views 5 \
        --class_ids 2 \
        --clean_ply \
        --iou_threshold 0.1

行为：
    1) 调 run_cleaning_bbox.py，输出到 <output_dir>/pass1/（--clean_ply 时还有 pass2/）
    2) 把第 1 步的结果送进 merge.py 做 AABB IoU 合并，输出到 <output_dir>/merged/
       - 默认输入为 pass1/；启用 --clean_ply 时默认改用 pass2/
       - 可用 --merge_input_pass 显式覆盖（pass1 / pass2 / 原 output_dir）
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUN_CLEANING_BBOX = HERE / "run_cleaning_bbox.py"
MERGE_PY = HERE / "merge.py"


def stream(cmd, desc):
    """实时输出子进程日志，出错抛异常。"""
    print(f"\n[=== {desc} ===]")
    print(f"[CMD] {' '.join(map(str, cmd))}")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        text=True,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="")
    proc.wait()
    if proc.returncode != 0:
        raise SystemExit(f"[FAIL] {desc} 返回码={proc.returncode}")


def parse_args():
    p = argparse.ArgumentParser(
        description="自动串联 run_cleaning_bbox.py + merge.py",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ---- 透传给 run_cleaning_bbox.py ----
    p.add_argument("--ply", required=True, help="原始 3DGS PLY 路径")
    p.add_argument("--cameras", required=True, help="cameras.json 路径")
    p.add_argument("--bbox_dir", default=None)
    p.add_argument("--bbox_json", default=None)
    p.add_argument("--bbox_mapping", default=None)
    p.add_argument("--output_dir", required=True,
                   help="run_cleaning_bbox 输出根目录（会再嵌 pass1/ 或 pass2/）")
    p.add_argument("--min_views", type=int, default=5)
    p.add_argument("--min_id_views", type=int, default=5)
    p.add_argument("--z_near", type=float, default=0.01)
    p.add_argument("--project_convention", choices=["c2w", "w2c"], default="c2w")
    p.add_argument("--cx_override", type=float, default=None)
    p.add_argument("--cy_override", type=float, default=None)
    p.add_argument("--debug_empties", action="store_true")
    p.add_argument("--class_ids", type=int, nargs="*", default=None)
    p.add_argument("--clean_ply", action="store_true",
                   help="启用 run_cleaning_bbox 的 DBSCAN 第二遍")
    p.add_argument("--eps", type=float, default=0.2)
    p.add_argument("--min_points", type=int, default=20)
    p.add_argument("--top_k", type=int, default=1)
    p.add_argument("--keep_ratio", type=float, default=0.9)

    # ---- merge.py 专属 ----
    p.add_argument("--iou_threshold", type=float, default=0.1,
                   help="merge.py 的 IoU 合并阈值（0.1 = 宽松合并）")
    p.add_argument("--merge_input_pass", choices=["pass1", "pass2", "root"], default=None,
                   help="merge.py 要消费的 pass 目录；默认: 启用 --clean_ply 时 pass2，否则 pass1")
    p.add_argument("--merge_output_dir", default=None,
                   help="merge.py 输出目录；默认 <output_dir>/merged/")
    p.add_argument("--no_copy_singles", action="store_true",
                   help="merge.py 不拷贝无重叠的单文件")
    p.add_argument("--log_level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])

    # ---- 工程控制 ----
    p.add_argument("--skip_merge", action="store_true",
                   help="只跑 run_cleaning_bbox，不跑 merge")
    p.add_argument("--skip_cleaning", action="store_true",
                   help="只跑 merge（用于手工已有 pass1/pass2 时）")

    return p.parse_args()


def build_cleaning_cmd(args):
    cmd = [
        sys.executable, str(RUN_CLEANING_BBOX),
        "--ply", args.ply,
        "--cameras", args.cameras,
        "--output_dir", args.output_dir,
        "--min_views", str(args.min_views),
        "--min_id_views", str(args.min_id_views),
        "--z_near", str(args.z_near),
        "--project_convention", args.project_convention,
    ]
    if args.bbox_dir:
        cmd += ["--bbox_dir", args.bbox_dir]
    if args.bbox_json:
        cmd += ["--bbox_json", args.bbox_json]
    if args.bbox_mapping:
        cmd += ["--bbox_mapping", args.bbox_mapping]
    if args.cx_override is not None:
        cmd += ["--cx_override", str(args.cx_override)]
    if args.cy_override is not None:
        cmd += ["--cy_override", str(args.cy_override)]
    if args.debug_empties:
        cmd.append("--debug_empties")
    if args.class_ids:
        cmd += ["--class_ids", *map(str, args.class_ids)]
    if args.clean_ply:
        cmd.append("--clean_ply")
        cmd += ["--eps", str(args.eps),
                "--min_points", str(args.min_points),
                "--top_k", str(args.top_k),
                "--keep_ratio", str(args.keep_ratio)]
    return cmd


def build_merge_cmd(args, input_dir, output_dir):
    cmd = [
        sys.executable, str(MERGE_PY),
        "--input_dir", str(input_dir),
        "--output_dir", str(output_dir),
        "--iou_threshold", str(args.iou_threshold),
        "--log_level", args.log_level,
    ]
    if args.no_copy_singles:
        cmd.append("--no_copy_singles")
    return cmd


def resolve_merge_paths(args):
    if args.merge_input_pass == "root":
        merge_input_dir = Path(args.output_dir)
    else:
        if args.merge_input_pass is None:
            chosen = "pass2" if args.clean_ply else "pass1"
        else:
            chosen = args.merge_input_pass
        merge_input_dir = Path(args.output_dir) / chosen

    merge_output_dir = (
        Path(args.merge_output_dir)
        if args.merge_output_dir
        else Path(args.output_dir) / "merged"
    )
    return merge_input_dir, merge_output_dir


def main():
    args = parse_args()

    # sanity: 依赖脚本存在
    if not args.skip_cleaning and not RUN_CLEANING_BBOX.exists():
        raise SystemExit(f"[错误] 找不到 {RUN_CLEANING_BBOX}")
    if not args.skip_merge and not MERGE_PY.exists():
        raise SystemExit(f"[错误] 找不到 {MERGE_PY}")

    # ---- step 1: run_cleaning_bbox ----
    if not args.skip_cleaning:
        stream(build_cleaning_cmd(args), "step 1/2 · run_cleaning_bbox")

    # ---- step 2: merge ----
    if not args.skip_merge:
        merge_input_dir, merge_output_dir = resolve_merge_paths(args)

        if not merge_input_dir.exists():
            raise SystemExit(
                f"[错误] merge 输入目录不存在: {merge_input_dir}\n"
                f"       请先确保 run_cleaning_bbox 已生成该目录。"
            )
        n_ply = sum(1 for p in merge_input_dir.glob("*.ply"))
        if n_ply == 0:
            raise SystemExit(f"[错误] merge 输入目录里没有任何 .ply: {merge_input_dir}")
        print(f"[*] merge 输入目录: {merge_input_dir}  ({n_ply} 个 PLY)")

        merge_output_dir.parent.mkdir(parents=True, exist_ok=True)
        stream(
            build_merge_cmd(args, merge_input_dir, merge_output_dir),
            f"step 2/2 · merge (IoU>{args.iou_threshold})",
        )

        print("\n[=== 全部完成 ===]")
        print(f"  cleaning_bbox 输出根目录: {args.output_dir}")
        print(f"  merge 输入目录         : {merge_input_dir}")
        print(f"  merge 输出目录         : {merge_output_dir}")


if __name__ == "__main__":
    main()