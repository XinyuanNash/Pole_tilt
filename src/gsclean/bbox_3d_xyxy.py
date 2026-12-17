"""
计算 3DGS PLY 子集的 3D AABB 并输出 xyxy 格式（米）。

说明：
- 3DGS PLY 的 x, y, z 与 cameras.json 的 position 处于同一世界坐标系（米级尺度），
  本脚本不进行任何坐标变换，直接读取 PLY 顶点 x,y,z 计算 AABB。
- 输出 JSON 中 xyxy_3d = [x_min, y_min, z_min, x_max, y_max, z_max]，
  center = [(x_min+x_max)/2, ...]，size = [w, h, d] (m)。

使用方法:
    # 单文件 - 自动生成同名 JSON
    python bbox_3d_xyxy.py <ply_file>

    # 单文件 - 指定输出
    python bbox_3d_xyxy.py <ply_file> -o result.json

    # 批量处理文件夹 - 输出到指定目录
    python bbox_3d_xyxy.py <folder> --output-dir ./bbox_3d_xyxy

    # 批量处理文件夹 - 就地输出 (与 PLY 同名 JSON)
    python bbox_3d_xyxy.py <folder>
"""

import os
import sys
import argparse
import json
import re

import numpy as np
from plyfile import PlyData


def load_xyz(ply_path):
    """从 3DGS PLY 中读取 x, y, z 列，返回 (N, 3) numpy 数组。"""
    vertex = PlyData.read(ply_path)["vertex"]
    xyz = np.stack(
        (np.asarray(vertex["x"]), np.asarray(vertex["y"]), np.asarray(vertex["z"])),
        axis=-1,
    )
    return xyz


def parse_object_id(ply_filename):
    """从 'object12.ply' 解析出 12；无法解析时返回 None。"""
    m = re.match(r"^object(\d+)\.ply$", ply_filename, re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def calc_3d_aabb(ply_path):
    """
    计算 PLY 文件的 3D AABB（坐标与 PLY 相同，3DGS 世界系 = cameras.json 世界系，米）。

    Returns:
        dict: {id, xyxy_3d, center, size, total_vertices}
    """
    ply_filename = os.path.basename(ply_path)
    obj_id = parse_object_id(ply_filename)

    xyz = load_xyz(ply_path)
    n = xyz.shape[0]
    if n == 0:
        raise ValueError(f"PLY has no vertices: {ply_path}")

    mins = xyz.min(axis=0)   # (3,)
    maxs = xyz.max(axis=0)   # (3,)
    center = (mins + maxs) / 2.0
    size = maxs - mins

    result = {
        "source_ply": ply_filename,
        "id": obj_id,
        "xyxy_3d": [
            float(mins[0]), float(mins[1]), float(mins[2]),
            float(maxs[0]), float(maxs[1]), float(maxs[2]),
        ],
        "center": [float(center[0]), float(center[1]), float(center[2])],
        "size":   [float(size[0]),   float(size[1]),   float(size[2])],
        "total_vertices": int(n),
    }
    return result


def process_folder(input_folder, output_folder=None):
    """批量处理文件夹中所有 object*.ply 文件。"""
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    else:
        output_folder = input_folder

    ply_files = sorted(
        f for f in os.listdir(input_folder)
        if f.lower().endswith(".ply") and os.path.isfile(os.path.join(input_folder, f))
    )
    if not ply_files:
        print(f"文件夹中未找到 PLY 文件: {input_folder}")
        return

    print(f"\n找到 {len(ply_files)} 个 PLY 文件，开始批量处理...\n")

    success_count = 0
    for ply_file in ply_files:
        ply_path = os.path.join(input_folder, ply_file)
        json_name = ply_file.rsplit(".ply", 1)[0] + ".json"
        json_path = os.path.join(output_folder, json_name)
        try:
            result = calc_3d_aabb(ply_path)
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            c = result["center"]
            s = result["size"]
            print(
                f"  [{result['id']}] {ply_file:>18s}  "
                f"center=({c[0]:+.3f}, {c[1]:+.3f}, {c[2]:+.3f})  "
                f"size=({s[0]:.3f} x {s[1]:.3f} x {s[2]:.3f}) m  "
                f"-> {json_name}"
            )
            success_count += 1
        except Exception as e:
            print(f"  [错误] {ply_file}: {e}")

    print(f"\n批量处理完成！成功: {success_count}/{len(ply_files)}")


def main():
    parser = argparse.ArgumentParser(
        description="计算 3DGS PLY 的 3D AABB，输出 xyxy 格式（米）"
    )
    parser.add_argument("input_path", type=str, help="PLY 文件路径或包含 PLY 的文件夹")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="单文件时的输出 JSON 路径")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="批量处理时的输出目录（默认就地输出）")
    args = parser.parse_args()

    if not os.path.exists(args.input_path):
        print(f"错误: 路径不存在: {args.input_path}")
        sys.exit(1)

    try:
        if os.path.isdir(args.input_path):
            process_folder(args.input_path, args.output_dir)
        else:
            result = calc_3d_aabb(args.input_path)
            if args.output:
                output_path = args.output
            else:
                output_path = args.input_path.rsplit(".ply", 1)[0] + ".json"
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n{os.path.basename(args.input_path)} -> {output_path}")
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
