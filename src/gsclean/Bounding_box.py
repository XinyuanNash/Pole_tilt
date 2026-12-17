"""
计算3DGS PLY模型的中心点和包围盒

使用方法:
    # 单文件处理 - 自动生成同名JSON
    python calc_bounding_box.py <ply_file>

    # 单文件 - 指定输出
    python calc_bounding_box.py <ply_file> -o result.json

    # 批量处理文件夹 - 输出到指定目录
    python calc_bounding_box.py <folder> --output-dir ./output

    # 批量处理文件夹 - 输出到输入目录
    python calc_bounding_box.py <folder>
"""

import os
import sys
import struct
import argparse
import json


def read_ply_header(filepath):
    """读取PLY文件头，获取顶点数和属性信息"""
    with open(filepath, 'rb') as f:
        # 读取直到end_header
        header_lines = []
        while True:
            line = f.readline().decode('ascii', errors='ignore').strip()
            header_lines.append(line)
            if line == 'end_header':
                break

        # 解析顶点数
        num_vertices = 0
        x_idx = y_idx = z_idx = -1
        props = []

        for i, line in enumerate(header_lines):
            if line.startswith('element vertex'):
                num_vertices = int(line.split()[2])
            elif line.startswith('property'):
                props.append(line)

        # 找到x, y, z的索引
        for i, prop in enumerate(props):
            parts = prop.split()
            if len(parts) >= 3:
                prop_name = parts[2]
                if prop_name == 'x':
                    x_idx = i
                elif prop_name == 'y':
                    y_idx = i
                elif prop_name == 'z':
                    z_idx = i

        # 计算每个顶点数据的字节数
        float_count = sum(1 for p in props if p.startswith('property float'))
        bytes_per_vertex = float_count * 4

        header_text = '\n'.join(header_lines)
        header_end_pos = len(header_text.encode('ascii')) + 1  # +1 for newline after end_header

        return num_vertices, x_idx, y_idx, z_idx, header_end_pos, float_count


def calc_bounding_box(ply_file):
    """
    计算PLY文件的中心点和包围盒

    Returns:
        dict: 包含center, bounds_min, bounds_max, bounding_box_8_corners
    """
    print(f"正在读取文件: {ply_file}")

    # 读取PLY头
    num_vertices, x_idx, y_idx, z_idx, header_pos, float_count = read_ply_header(ply_file)

    if num_vertices == 0:
        raise ValueError("无法读取PLY文件的顶点数")

    print(f"顶点数量: {num_vertices}")
    print(f"坐标属性索引: x={x_idx}, y={y_idx}, z={z_idx}")

    # 读取所有顶点数据
    points = []
    bytes_per_vertex = float_count * 4

    with open(ply_file, 'rb') as f:
        f.seek(header_pos)
        data = f.read(num_vertices * bytes_per_vertex)

    struct_fmt = f'<{float_count}f'
    vertex_size = float_count * 4

    for i in range(num_vertices):
        offset = i * vertex_size
        values = struct.unpack(struct_fmt, data[offset:offset+vertex_size])
        x = values[x_idx]
        y = values[y_idx]
        z = values[z_idx]
        points.append((x, y, z))

    # 计算中心点和包围盒
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    zs = [p[2] for p in points]

    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)
    min_z, max_z = min(zs), max(zs)

    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2
    center_z = (min_z + max_z) / 2

    # 包围盒八个顶点
    # 按照 (x, y, z) 的最小/最大值组合
    corners = [
        (min_x, min_y, min_z),  # 0: 左下前
        (max_x, min_y, min_z),  # 1: 右下前
        (min_x, max_y, min_z),  # 2: 左上前
        (max_x, max_y, min_z),  # 3: 右上前
        (min_x, min_y, max_z),  # 4: 左下后
        (max_x, min_y, max_z),  # 5: 右下后
        (min_x, max_y, max_z),  # 6: 左上后
        (max_x, max_y, max_z),  # 7: 右上后
    ]

    result = {
        "center": {
            "x": center_x,
            "y": center_y,
            "z": center_z
        },
        "bounds_min": {
            "x": min_x,
            "y": min_y,
            "z": min_z
        },
        "bounds_max": {
            "x": max_x,
            "y": max_y,
            "z": max_z
        },
        "bounding_box_8_corners": [
            {"index": i, "x": c[0], "y": c[1], "z": c[2]} for i, c in enumerate(corners)
        ],
        "dimensions": {
            "width": max_x - min_x,
            "height": max_y - min_y,
            "depth": max_z - min_z
        },
        "total_vertices": num_vertices
    }

    return result


def print_result(result, verbose=True):
    """打印结果"""
    if not verbose:
        return

    print("\n" + "=" * 60)
    print("PLY 模型分析结果")
    print("=" * 60)

    print(f"\n顶点总数: {result['total_vertices']}")

    print("\n【中心点 (Center)】")
    c = result['center']
    print(f"  X: {c['x']:.6f}")
    print(f"  Y: {c['y']:.6f}")
    print(f"  Z: {c['z']:.6f}")

    print("\n【包围盒范围 (Bounding Box)】")
    min_p = result['bounds_min']
    max_p = result['bounds_max']
    print(f"  最小点: ({min_p['x']:.6f}, {min_p['y']:.6f}, {min_p['z']:.6f})")
    print(f"  最大点: ({max_p['x']:.6f}, {max_p['y']:.6f}, {max_p['z']:.6f})")

    print("\n【尺寸】")
    d = result['dimensions']
    print(f"  宽度 (X):  {d['width']:.6f}")
    print(f"  高度 (Y):  {d['height']:.6f}")
    print(f"  深度 (Z):  {d['depth']:.6f}")

    print("\n【包围盒8个顶点坐标】")
    print("  索引   X              Y              Z")
    print("  " + "-" * 55)
    for corner in result['bounding_box_8_corners']:
        print(f"  [{corner['index']}]   {corner['x']:12.6f}  {corner['y']:12.6f}  {corner['z']:12.6f}")

    print("\n" + "=" * 60)


def process_folder(input_folder, output_folder=None):
    """
    批量处理文件夹中的所有PLY文件

    Args:
        input_folder: 输入文件夹路径
        output_folder: 输出文件夹路径，None则输出到输入文件夹
    """
    # 确定输出目录
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    else:
        output_folder = input_folder

    # 获取所有PLY文件
    ply_files = [f for f in os.listdir(input_folder)
                 if f.lower().endswith('.ply') and os.path.isfile(os.path.join(input_folder, f))]

    if not ply_files:
        print(f"文件夹中未找到PLY文件: {input_folder}")
        return

    print(f"\n找到 {len(ply_files)} 个PLY文件，开始批量处理...\n")

    success_count = 0
    for ply_file in sorted(ply_files):
        ply_path = os.path.join(input_folder, ply_file)
        json_name = ply_file.rsplit('.ply', 1)[0] + '.json'
        json_path = os.path.join(output_folder, json_name)

        try:
            result = calc_bounding_box(ply_path)
            print_result(result, verbose=False)

            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

            print(f"  -> {json_name}")
            success_count += 1

        except Exception as e:
            print(f"  [错误] {ply_file}: {e}")

    print(f"\n批量处理完成！成功: {success_count}/{len(ply_files)}")


def main():
    parser = argparse.ArgumentParser(
        description="计算3DGS PLY模型的中心点和包围盒八个顶点坐标"
    )
    parser.add_argument("input_path", type=str, help="PLY文件路径或包含PLY文件的文件夹")
    parser.add_argument("--output", "-o", type=str, default=None,
                        help="输出JSON文件路径（单文件时使用）")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="批量输出目录（处理文件夹时使用）")

    args = parser.parse_args()

    if not os.path.exists(args.input_path):
        print(f"错误: 路径不存在: {args.input_path}")
        sys.exit(1)

    try:
        # 判断是文件还是文件夹
        if os.path.isdir(args.input_path):
            # 批量处理文件夹
            process_folder(args.input_path, args.output_dir)
        else:
            # 单文件处理
            result = calc_bounding_box(args.input_path)
            print_result(result)

            # 确定输出路径
            if args.output:
                output_path = args.output
            else:
                # 自动生成同名JSON
                output_path = args.input_path.rsplit('.ply', 1)[0] + '.json'

            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"\n结果已保存到: {output_path}")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
