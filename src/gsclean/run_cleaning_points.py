"""点云清洗完整流水线(gsclean run_cleaning.py 的点云版)。

四步,和 gsclean 的 mask 流水线一一对应:
    1. resize_data.py   mask 尺寸对齐到相机分辨率
    2. process_mask.py  mask 二值化
    3. clean_points.py  投影过滤(3D 点投到 2D,只保留落在 mask 里的)
    4. DBSCAN           去浮点(open3d 走 cleanply.py,没有就用 dbscan_fallback.py)

区别:第 3 步吃的是**点云**(PLY / COLMAP points3D / XYZ)而不是 3DGS 椭球 PLY。

三种点云来源(--points / --colmap_model / --vggt_npz 三选一):
    --points       已有 PLY / XYZ
    --colmap_model COLMAP sparse model 目录
    --vggt_npz     VGGT 的 predictions.npz —— 直接从 npz 生成点云和 cameras.json,
                  不经过 COLMAP 中转(COLMAP 模型只是 cameras.json 的一个来源,
                  它的 track 从来不参与打分)。见 vggt_npz_source.py。

用法:
    python run_cleaning_points.py \
        --mask_input  ./masks \
        --points      ./cloud.ply \
        --cameras_json ./cameras.json \
        --output_dir  ./out

    # 直接吃 VGGT 的 npz
    python run_cleaning_points.py \
        --mask_input  ./masks \
        --vggt_npz    ./predictions.npz \
        --images_dir  ./images \
        --output_dir  ./out
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def run_command(cmd, description):
    print(f"\n[=== {description} ===]")
    print("Command: " + " ".join(cmd))
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print("\nWarning (stderr): " + result.stderr)
    return result


def has_open3d():
    try:
        import open3d  # noqa: F401

        return True
    except Exception:
        return False


def dbscan_step(in_ply, out_ply, eps, min_points, top_k, keep_ratio, eps_mult):
    """第 4 步:优先用 cleanply.py(open3d),没有就退回 scipy 实现。"""
    if has_open3d():
        cmd = [
            sys.executable, os.path.join(HERE, "cleanply.py"),
            "--input", in_ply,
            "--output", out_ply,
            "--eps", str(eps),
            "--min_points", str(min_points),
            "--top_k", str(top_k),
            "--keep_ratio", str(keep_ratio),
            "--eps_mult", str(eps_mult),
        ]
        run_command(cmd, "第二次聚类去噪点(cleanply.py / open3d)")
        return

    print("\n[=== 第二次聚类去噪点(scipy fallback,未检测到 open3d) ===]")
    import numpy as np

    import pointcloud_io as pio
    from dbscan_fallback import cluster_keep_mask

    xyz, _colors, ply = pio.read_ply_points(in_ply)
    keep = cluster_keep_mask(
        xyz,
        eps=eps,
        min_points=min_points,
        top_k=top_k,
        keep_ratio=keep_ratio,
        eps_mult=eps_mult,
    )
    pio.write_ply_from_template(out_ply, ply, keep)
    print(f"[Done] DBSCAN 后保留 {int(keep.sum())} / {len(xyz)} 点 → {out_ply}")


def prepare_vggt_npz(args, output_dir):
    """npz 模式:从 VGGT 的 predictions.npz 生成 cameras.json 和点云 PLY。

    返回 (cameras.json 路径, 点云 PLY 路径),后面 4 步照常跑。
    """
    import numpy as np

    sys.path.insert(0, HERE)
    import pointcloud_io as pio
    import vggt_npz_source as vns

    print(f"\n[0/4] 读取 VGGT npz: {args.vggt_npz}")
    npz = vns.load_npz(args.vggt_npz)
    n_frames = len(npz["extrinsic"])
    vh, vw = npz["depth_conf"].shape[1:3]
    print(f"  帧数 {n_frames}, VGGT 分辨率 {vw}x{vh}")

    # --- 原图尺寸 / 帧名 ---
    if (args.orig_width is None) != (args.orig_height is None):
        raise SystemExit("错误: --orig_width 和 --orig_height 必须一起给")
    orig_size = None
    if args.orig_width is not None:
        orig_size = (int(args.orig_width), int(args.orig_height))

    names = None
    if args.images_dir:
        entries = vns.list_images(args.images_dir)
        if len(entries) != n_frames:
            raise SystemExit(
                f"错误: --images_dir 里有 {len(entries)} 个文件,"
                f"npz 有 {n_frames} 帧,对不上"
            )
        names = entries
        if orig_size is None:
            try:
                from PIL import Image as PILImage

                with PILImage.open(os.path.join(args.images_dir, entries[0])) as im:
                    orig_size = im.size
            except Exception as exc:  # 读不到就退回 VGGT 分辨率
                print(f"  警告: 读不到原图尺寸({exc}),回退到 VGGT 分辨率 {vw}x{vh}")

    if args.cameras_json:
        print("  警告: npz 模式下 --cameras_json 被忽略(相机由 npz 决定)")

    # --- 相机 ---
    cameras, geom, info = vns.build_cameras(
        npz,
        names=names,
        orig_size=orig_size,
        image_resolution=args.npz_image_resolution,
        patch_size=args.npz_patch_size,
    )
    cameras_path = os.path.join(output_dir, "cameras.json")
    with open(cameras_path, "w") as f:
        json.dump(cameras, f, indent=2, ensure_ascii=False)
    print(f"  工作分辨率 {info['work_size'][0]}x{info['work_size'][1]} ({info['scale']})")
    for c in cameras:
        print(
            f"    [{c['id']}] {c['img_name']}  "
            f"fx={c['fx']:.1f} fy={c['fy']:.1f} cx={c['cx']:.1f} cy={c['cy']:.1f}"
        )

    # --- 点云 ---
    xyz, rgb, per_frame, stats = vns.sample_points(
        npz,
        conf_thresh=args.npz_conf_thresh,
        stride=args.npz_stride,
        voxel_size=args.npz_voxel_size,
    )
    print(f"  采样步长 {stats['stride']}(VGGT 网格),置信度 >= {stats['conf_thresh']}")
    print(
        f"  采样 {stats['sampled_total']} 个像素,过滤后保留 "
        f"{stats['kept_before_voxel']} ({stats['kept_ratio'] * 100:.1f}%)"
    )
    if stats["voxel_size"] > 0:
        print(
            f"  体素融合(边长 {stats['voxel_size']}): "
            f"{stats['kept_before_voxel']} → {stats['kept_total']}"
        )
    if stats["kept_total"] == 0:
        raise SystemExit(
            "错误: 置信度过滤后一个点都不剩,试试调低 --npz_conf_thresh"
        )
    print(
        f"  点云包围盒 p1 {np.round(stats['bbox_p1'], 4)} "
        f"p99 {np.round(stats['bbox_p99'], 4)} 对角线 {stats['diag']:.4f}(VGGT 尺度)"
    )

    # --- 自检:投影回各帧的误差必须是 0 ---
    rt = vns.check_roundtrip(per_frame, cameras, geom)
    print(
        f"  重投影自检: 中位 {rt['median_px']:.6f}px "
        f"p99 {rt['p99_px']:.6f}px 最大 {rt['max_px']:.6f}px"
    )
    print(
        f"  相机→点深度: p5 {rt['depth_p5']:.3f} 中位 {rt['depth_p50']:.3f} "
        f"p95 {rt['depth_p95']:.3f}"
    )

    points_path = os.path.join(output_dir, "vggt_points.ply")
    pio.write_ply_points(points_path, xyz, rgb)
    print(f"  点云已写入 {points_path} ({len(xyz)} 点)")
    if len(xyz) > 500000:
        print(
            "  [!] 点数超过 50 万,DBSCAN(scipy 兜底实现)会明显变慢,"
            "建议 --npz_stride 4 或 --skip_dbscan"
        )
    return cameras_path, points_path


def main():
    ap = argparse.ArgumentParser(
        description="点云清洗流水线:调整mask尺寸 → 二值化 → 投影过滤 → 聚类去噪"
    )
    ap.add_argument("--mask_input", type=str, required=True, help="原始 mask 文件夹")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--points", type=str, help="点云文件(.ply / .xyz)")
    src.add_argument("--colmap_model", type=str, help="COLMAP sparse model 目录")
    src.add_argument(
        "--vggt_npz",
        type=str,
        help="VGGT 的 predictions.npz:直接生成点云和 cameras.json,不经 COLMAP",
    )
    ap.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="原图目录(npz 模式):取每帧的文件名和原图尺寸;文件数必须和 npz 帧数一致",
    )
    ap.add_argument("--orig_width", type=int, default=None, help="手动指定原图宽")
    ap.add_argument("--orig_height", type=int, default=None, help="手动指定原图高")
    ap.add_argument(
        "--npz_conf_thresh",
        type=float,
        default=2.0,
        help="npz 模式的置信度阈值(depth_conf 下限是 1.0;3.0 会只剩不到 5%% 的像素)",
    )
    ap.add_argument(
        "--npz_stride",
        type=int,
        default=2,
        help="npz 模式在 VGGT 网格上的采样步长(1=每个像素都取)",
    )
    ap.add_argument(
        "--npz_voxel_size",
        type=float,
        default=0.0,
        help="npz 模式的体素融合边长;0=不融合(默认,保留每帧的全部观测)",
    )
    ap.add_argument("--npz_image_resolution", type=int, default=512,
                    help="复现 VGGT 预处理几何用(和跑 VGGT 时保持一致)")
    ap.add_argument("--npz_patch_size", type=int, default=16,
                    help="同上")
    ap.add_argument(
        "--cameras_json",
        type=str,
        default=None,
        help="cameras.json;不给的话会从 --colmap_model 直接推导",
    )
    ap.add_argument(
        "--dump_cameras_json",
        type=str,
        default=None,
        help="把实际用的 cameras 存到这里(方便复用)",
    )
    ap.add_argument("--output_dir", type=str, default="./output_points")

    ap.add_argument("--threshold", type=int, default=127, help="mask 二值化阈值")
    ap.add_argument("--invert", action="store_true", help="反转 mask 黑白")
    ap.add_argument("--workers", type=int, default=8, help="并行进程数")

    ap.add_argument("--clean_points_threshold", type=float, default=0.5,
                    help="投影过滤阈值(in_mask/visible)")
    ap.add_argument("--project_convention", choices=["c2w", "w2c"], default="c2w")
    ap.add_argument("--cx_override", type=float, default=None)
    ap.add_argument("--cy_override", type=float, default=None)
    ap.add_argument("--z_near", type=float, default=0.1)
    ap.add_argument("--min_visible", type=int, default=0)
    ap.add_argument("--drop_invisible", action="store_true")
    ap.add_argument("--require_all_views", action="store_true")

    ap.add_argument("--eps", type=float, default=-1.0, help="DBSCAN 半径(<=0 自动估计)")
    ap.add_argument("--min_points", type=int, default=20, help="DBSCAN 最小簇大小")
    ap.add_argument(
        "--top_k",
        type=int,
        default=0,
        help="保留最大的 K 个簇;0=按 --keep_ratio 累计保留(默认)。"
        "点云场景通常有多个不相连的结构(地面/墙面/植被),默认不要用 1;"
        "只有要保留单一连通块时才显式传 1",
    )
    ap.add_argument("--keep_ratio", type=float, default=0.9)
    ap.add_argument("--eps_mult", type=float, default=3.0)

    ap.add_argument("--output_model", type=str, default=None,
                    help="输入是 --colmap_model 时,额外写一份清洗后的 COLMAP 模型")
    ap.add_argument("--skip_dbscan", action="store_true", help="跳过第 4 步")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    resized_mask_dir = os.path.join(args.output_dir, "resized_masks")
    binary_mask_dir = os.path.join(args.output_dir, "binary_masks")
    first_cleaned = os.path.join(args.output_dir, "first_cleaned.ply")
    final_cleaned = os.path.join(args.output_dir, "final_cleaned.ply")

    # 点云来源:npz 模式会自己生成 cameras.json + 点云 PLY
    points_arg = args.points
    cameras_json = args.cameras_json
    if args.vggt_npz:
        cameras_json, points_arg = prepare_vggt_npz(args, args.output_dir)
        if args.output_model:
            print("  警告: npz 模式不支持 --output_model(没有 COLMAP 模型可改写)")

    # cameras.json:没给就从 COLMAP 模型推导一份(第 1 步 resize_data.py 需要它)
    if not cameras_json:
        if not args.colmap_model:
            raise SystemExit("错误: 需要 --cameras_json,或者用 --colmap_model 让程序自己推导")
        sys.path.insert(0, HERE)
        from clean_points import cameras_from_colmap_model

        cameras = cameras_from_colmap_model(args.colmap_model)
        cameras_json = os.path.join(args.output_dir, "cameras.json")
        with open(cameras_json, "w") as f:
            json.dump(cameras, f, indent=2)
        print(f"[0/4] 从 COLMAP 模型推导 cameras: {cameras_json} ({len(cameras)} 个相机)")
    if args.dump_cameras_json:
        shutil.copyfile(cameras_json, args.dump_cameras_json)
        print(f"[0/4] cameras 已存到 {args.dump_cameras_json}")

    try:
        # 1. mask 尺寸对齐
        print("\n[1/4] 调整 mask 尺寸...")
        run_command(
            [
                sys.executable, os.path.join(HERE, "resize_data.py"),
                "--mask_in", args.mask_input,
                "--mask_out", resized_mask_dir,
                "--cameras", cameras_json,
                "--workers", str(args.workers),
            ],
            "调整mask尺寸",
        )

        # 2. 二值化
        print("\n[2/4] mask 二值化...")
        cmd = [
            sys.executable, os.path.join(HERE, "process_mask.py"),
            "-i", resized_mask_dir,
            "-o", binary_mask_dir,
            "-t", str(args.threshold),
            "--workers", str(args.workers),
        ]
        if args.invert:
            cmd.append("--invert")
        run_command(cmd, "二值化mask图片")

        # 3. 投影过滤
        print("\n[3/4] 投影过滤...")
        cmd = [
            sys.executable, os.path.join(HERE, "clean_points.py"),
            "--cameras", cameras_json,
            "--masks", binary_mask_dir,
            "--output", first_cleaned,
            "--threshold", str(args.clean_points_threshold),
            "--project_convention", args.project_convention,
            "--z_near", str(args.z_near),
            "--min_visible", str(args.min_visible),
        ]
        if points_arg:
            cmd += ["--points", points_arg]
        else:
            cmd += ["--colmap_model", args.colmap_model]
        if args.cx_override is not None:
            cmd += ["--cx_override", str(args.cx_override)]
        if args.cy_override is not None:
            cmd += ["--cy_override", str(args.cy_override)]
        if args.drop_invisible:
            cmd.append("--drop_invisible")
        if args.require_all_views:
            cmd.append("--require_all_views")
        if args.output_model:
            cmd += ["--output_model", args.output_model]
        run_command(cmd, "投影过滤(点云)")

        # 4. 聚类去噪
        if args.skip_dbscan:
            print("\n[4/4] 跳过 DBSCAN")
            final = first_cleaned
        else:
            print("\n[4/4] 聚类去噪...")
            dbscan_step(
                first_cleaned, final_cleaned,
                args.eps, args.min_points, args.top_k, args.keep_ratio, args.eps_mult,
            )
            final = final_cleaned

        print("\n[=== 处理完成 ===]")
        print("输出文件:")
        if args.vggt_npz:
            print(f"  - npz 生成的点云   : {os.path.join(args.output_dir, 'vggt_points.ply')}")
            print(f"  - npz 生成的相机   : {cameras_json}")
        print(f"  - 调整尺寸后的 mask: {resized_mask_dir}")
        print(f"  - 二值化后的 mask  : {binary_mask_dir}")
        print(f"  - 投影过滤后的点云 : {first_cleaned}")
        print(f"  - 最终去噪后的点云 : {final}")
        if args.output_model:
            print(f"  - 清洗后的 COLMAP 模型: {args.output_model}")
    except subprocess.CalledProcessError as e:
        print(f"\n[错误] 命令执行失败: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[错误] 处理过程中出现异常: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
