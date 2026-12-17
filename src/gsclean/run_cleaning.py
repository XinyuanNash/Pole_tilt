import os
import sys
import argparse
import subprocess

def run_command(cmd, description):
    """运行命令并显示进度"""
    print(f"\n[=== {description} ===]")
    print(f"Command: {' '.join(cmd)}")
    result = subprocess.run(cmd, check=True, text=True, capture_output=True)
    print(result.stdout)
    if result.stderr:
        print(f"\nWarning (stderr): {result.stderr}")
    return result

def main():
    parser = argparse.ArgumentParser(description="完整的高斯模型清理流程：调整mask尺寸 → 二值化处理 → 首次分割提取单体 → 第二次聚类去噪")
    
    # 输入参数
    parser.add_argument("--mask_input", type=str, required=True, help="原始mask文件夹路径")
    parser.add_argument("--ply_file", type=str, required=True, help="原始高斯模型ply文件路径")
    parser.add_argument("--cameras_json", type=str, required=True, help="camera.json文件路径，用于读取每个图片的尺寸")
    
    # 可选参数
    parser.add_argument("--output_dir", type=str, default="./output", help="输出目录，默认当前目录下的output")
    parser.add_argument("--threshold", type=int, default=127, help="二值化阈值，默认127")
    parser.add_argument("--invert", action="store_true", help="是否反转mask颜色")
    parser.add_argument("--workers", type=int, default=8, help="并行处理的进程数")
    parser.add_argument("--clean_gs_threshold", type=float, default=0.5, help="首次分割阈值，默认0.5")
    parser.add_argument("--eps", type=float, default=0.2, help="DBSCAN聚类半径，默认0.2")
    parser.add_argument("--min_points", type=int, default=20, help="DBSCAN最小点数，默认20")
    parser.add_argument("--top_k", type=int, default=1, help="保留最大的k个簇，默认1")
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 定义中间文件和输出文件路径
    resized_mask_dir = os.path.join(args.output_dir, "resized_masks")
    binary_mask_dir = os.path.join(args.output_dir, "binary_masks")
    first_cleaned_ply = os.path.join(args.output_dir, "first_cleaned.ply")
    final_cleaned_ply = os.path.join(args.output_dir, "final_cleaned.ply")
    
    try:
        # 1. 第一步：使用resize_data.py调整mask尺寸，使其与camera.json中每个图片的尺寸一致
        print("\n[1/4] 开始调整mask尺寸...")
        cmd = [
            sys.executable, "resize_data.py",
            "--mask_in", args.mask_input,
            "--mask_out", resized_mask_dir,
            "--cameras", args.cameras_json,  # 使用camera.json获取每个图片的尺寸
            "--workers", str(args.workers)
        ]
        run_command(cmd, "调整mask尺寸")
        
        # 2. 第二步：使用process_mask.py对调整尺寸后的mask进行0,255的二值处理
        print("\n[2/4] 开始将mask图片二值化...")
        cmd = [
            sys.executable, "process_mask.py",
            "-i", resized_mask_dir,
            "-o", binary_mask_dir,
            "-t", str(args.threshold),
            "--workers", str(args.workers)
        ]
        if args.invert:
            cmd.append("--invert")
        run_command(cmd, "二值化mask图片")
        
        # 3. 第三步：使用clean_gs.py进行首次分割提取单体
        print("\n[3/4] 开始首次分割提取单体...")
        cmd = [
            sys.executable, "clean_gs.py",
            "--ply", args.ply_file,
            "--cameras", args.cameras_json,
            "--masks", binary_mask_dir,
            "--threshold", str(args.clean_gs_threshold),
            "--output", first_cleaned_ply
        ]
        run_command(cmd, "首次分割提取单体")
        
        # 4. 第四步：使用cleanply.py进行第二次聚类去噪点
        print("\n[4/4] 开始第二次聚类去噪点...")
        cmd = [
            sys.executable, "cleanply.py",
            "--input", first_cleaned_ply,
            "--output", final_cleaned_ply,
            "--eps", str(args.eps),
            "--min_points", str(args.min_points),
            "--top_k", str(args.top_k)
        ]
        run_command(cmd, "第二次聚类去噪点")
        
        print("\n[=== 处理完成 ===]")
        print(f"输出文件：")
        print(f"  - 调整尺寸后的mask：{resized_mask_dir}")
        print(f"  - 二值化后的mask：{binary_mask_dir}")
        print(f"  - 首次分割后的ply：{first_cleaned_ply}")
        print(f"  - 最终去噪后的ply：{final_cleaned_ply}")
        print("\n清理流程已完成！")
        
    except subprocess.CalledProcessError as e:
        print(f"\n[错误] 命令执行失败：{e}")
        sys.exit(1)
    except Exception as e:
        print(f"\n[错误] 处理过程中出现异常：{e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
