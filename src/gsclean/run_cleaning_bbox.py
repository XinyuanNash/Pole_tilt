"""
基于 YOLO bbox 的多目标 3DGS 分割

调用 clean_gs_bbox.py：bbox 投影分割 -> output/pass1/object*.ply
可选 --clean_ply：对每个 object*.ply 调一次 cleanply.py 做 DBSCAN 二次聚类去噪，
                  结果写到 output/pass2/object*.ply（默认关闭）。

使用方法:
    python run_cleaning_bbox.py \
        --ply  /path/to/point_cloud.ply \
        --cameras /path/to/cameras.json \
        --bbox_dir /path/to/labels \
        --output_dir /path/to/output

    # 加上 DBSCAN 二次去噪
    python run_cleaning_bbox.py ... --output_dir ./out --clean_ply

输出目录布局:
    output/
    ├── pass1/      # bbox 投影分割结果（每个 object*.ply）
    └── pass2/      # （启用 --clean_ply 后才有）DBSCAN 去噪结果
"""

import os
import sys
import argparse
import subprocess


def run_command(cmd, description):
    """运行命令并显示进度（实时输出）"""
    print(f"\n[=== {description} ===]")
    print(f"Command: {' '.join(cmd)}")
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        bufsize=1,
        text=True,
        universal_newlines=True,
    )
    for line in process.stdout:
        print(line, end='')
    process.wait()
    if process.returncode != 0:
        raise subprocess.CalledProcessError(process.returncode, cmd)


def main():
    parser = argparse.ArgumentParser(
        description="YOLO bbox 多目标 3DGS 分割（只做 bbox 投影分割，不做 DBSCAN 二次聚类）"
    )

    # ===== clean_gs_bbox 参数 =====
    parser.add_argument("--ply", type=str, required=True, help="原始3DGS PLY文件路径")
    parser.add_argument("--cameras", type=str, required=True, help="cameras.json文件路径")
    parser.add_argument("--bbox_dir", type=str, default=None, help="YOLO txt 格式检测框文件夹")
    parser.add_argument("--bbox_json", type=str, default=None, help="JSON 格式检测框文件")
    parser.add_argument("--bbox_mapping", type=str, default=None,
                        help="txt_file -> img_name 显式映射文件")

    parser.add_argument("--output_dir", type=str, required=True,
                        help="输出目录（object*.ply 会直接写在它下面）")
    parser.add_argument("--min_views", type=int, default=1,
                        help="（已 deprecated，保留以兼容旧调用）")
    parser.add_argument("--min_id_views", type=int, default=1,
                        help="ID 至少出现几次才进行分割")
    parser.add_argument("--z_near", type=float, default=0.01,
                        help="near-plane 距离（米）")
    parser.add_argument("--project_convention", choices=["c2w", "w2c"], default="c2w",
                        help="cam['rotation'] 约定: c2w=与 clean_gs.py 一致（默认），w2c=旧 bbox 行为")
    parser.add_argument("--cx_override", type=float, default=None)
    parser.add_argument("--cy_override", type=float, default=None)
    parser.add_argument("--debug_empties", action="store_true",
                        help="为 0 点的 object 写空 PLY 并打印 view_counts 诊断")
    parser.add_argument("--class_ids", type=int, nargs="*", default=None,
                        help="YOLO 类别 id 列表（label txt 第 1 列）；不传=全部类别。例: --class_ids 1 2")

    # ===== cleanply（DBSCAN 二次聚类）参数 =====
    parser.add_argument("--clean_ply", action="store_true",
                        help="对每个 object*.ply 调一次 cleanply.py 做 DBSCAN 去噪（默认关闭）")
    parser.add_argument("--eps", type=float, default=0.2,
                        help="DBSCAN 聚类半径（与 run_cleaning.py 一致，默认 0.2；<=0 走自动估算）")
    parser.add_argument("--min_points", type=int, default=20,
                        help="DBSCAN 最小成簇点数（默认 20）")
    parser.add_argument("--top_k", type=int, default=1,
                        help="保留最大的 k 个簇（默认 1；0 表示用 --keep_ratio）")
    parser.add_argument("--keep_ratio", type=float, default=0.9,
                        help="当 top_k=0 时，按累计点比例保留簇（默认 0.9）")

    args = parser.parse_args()

    if not args.bbox_dir and not args.bbox_json:
        print("[错误] 必须指定 --bbox_dir 或 --bbox_json")
        sys.exit(1)

    # 两遍处理结果分两个子目录存放，方便对比
    pass1_dir = os.path.join(args.output_dir, "pass1")  # bbox 投影分割
    pass2_dir = os.path.join(args.output_dir, "pass2")  # DBSCAN 去噪（启用 --clean_ply 时才用）
    os.makedirs(pass1_dir, exist_ok=True)

    # ===== 第一遍：调 clean_gs_bbox.py =====
    print("\n" + "=" * 60)
    print("开始基于检测框分割多目标（第一遍）...")
    print("=" * 60)
    print(f"[*] 输出目录: {pass1_dir}")
    cmd = [
        sys.executable, "clean_gs_bbox.py",
        "--ply", args.ply,
        "--cameras", args.cameras,
        "--output_dir", pass1_dir,
        "--min_views", str(args.min_views),
        "--min_id_views", str(args.min_id_views),
        "--z_near", str(args.z_near),
        "--project_convention", args.project_convention,
    ]
    if args.bbox_dir:
        cmd.extend(["--bbox_dir", args.bbox_dir])
    else:
        cmd.extend(["--bbox_json", args.bbox_json])
    if args.bbox_mapping:
        cmd.extend(["--bbox_mapping", args.bbox_mapping])
    if args.cx_override is not None:
        cmd.extend(["--cx_override", str(args.cx_override)])
    if args.cy_override is not None:
        cmd.extend(["--cy_override", str(args.cy_override)])
    if args.debug_empties:
        cmd.append("--debug_empties")
    if args.class_ids:
        cmd.extend(["--class_ids", *map(str, args.class_ids)])
    run_command(cmd, "检测框多目标分割")

    # 列出第一遍结果
    pass1_files = sorted(f for f in os.listdir(pass1_dir)
                         if f.startswith('object') and f.endswith('.ply'))
    if not pass1_files:
        print("[错误] 未找到任何 object*.ply 输出，请检查上一步输出。")
        sys.exit(1)
    print(f"\n[*] 第一遍分割得到 {len(pass1_files)} 个目标 -> {pass1_dir}")

    # ===== 第二遍（可选）：对每个 object*.ply 做 DBSCAN 二次聚类 =====
    pass2_files = []
    if args.clean_ply:
        os.makedirs(pass2_dir, exist_ok=True)
        print("\n" + "=" * 60)
        print(f"开始 DBSCAN 二次聚类去噪（第二遍）eps={args.eps}, "
              f"min_points={args.min_points}, top_k={args.top_k}, "
              f"keep_ratio={args.keep_ratio}...")
        print("=" * 60)
        print(f"[*] 输出目录: {pass2_dir}")
        for fname in pass1_files:
            in_path = os.path.join(pass1_dir, fname)
            out_path = os.path.join(pass2_dir, fname)
            cmd = [
                sys.executable, "cleanply.py",
                "--input", in_path,
                "--output", out_path,
                "--eps", str(args.eps),
                "--min_points", str(args.min_points),
                "--top_k", str(args.top_k),
                "--keep_ratio", str(args.keep_ratio),
            ]
            run_command(cmd, f"DBSCAN 去噪: {fname}")
        pass2_files = sorted(f for f in os.listdir(pass2_dir)
                             if f.startswith('object') and f.endswith('.ply'))
        print(f"\n[*] 第二遍 DBSCAN 去噪完成，共处理 {len(pass1_files)} 个文件 -> {pass2_dir}")
    else:
        print("\n[提示] 未启用 --clean_ply，跳过 DBSCAN 二次聚类（结果中可能含浮点）")

    print("\n" + "=" * 60)
    print("[=== 处理完成 ===]")
    print(f"\n输出根目录: {args.output_dir}")
    print(f"  - 第一遍 (bbox 分割): {pass1_dir}/  ({len(pass1_files)} 个文件)")
    if args.clean_ply:
        print(f"  - 第二遍 (DBSCAN 去噪): {pass2_dir}/  ({len(pass2_files)} 个文件)")

    final_dir = pass2_dir if args.clean_ply else pass1_dir
    final_files = pass2_files if args.clean_ply else pass1_files

    print(f"\n最终结果目录: {final_dir}")
    print("\n输出文件:")
    for f in final_files:
        fp = os.path.join(final_dir, f)
        kb = os.path.getsize(fp) / 1024
        print(f"  - {f} ({kb:.1f} KB)")

    if args.clean_ply:
        print("\n全部完成！第一遍和第二遍结果分别在 pass1/ 和 pass2/。")
    else:
        print("\n分割已完成！结果在 pass1/；可加 --clean_ply 启用第二遍 DBSCAN 去噪。")


if __name__ == "__main__":
    main()