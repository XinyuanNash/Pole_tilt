"""基于 mask 的 3DGS 高斯清洗。

和 clean_points.py(点云版)共用 mask_match.py 的一套规则:
    - mask 匹配:完全同名 → 同名换扩展名 → 递归子目录里 stem 唯一;同名多个判为歧义(跳过,不猜)
    - 主点:优先用相机的 cx/cy,没有才退回图像中心
    - z:接近 0 时保护,不改变符号
    - 打分:in_mask_counts / visible_counts,visible>0 且 score<threshold 的点被删除
"""
import torch
import numpy as np
import json
import os
import sys
import cv2
from plyfile import PlyData, PlyElement
from tqdm import tqdm
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mask_match import MaskIndex, print_match_report  # noqa: E402

def load_ply(path):
    print(f"[-] 正在加载点云: {path}")
    plydata = PlyData.read(path)
    vertex = plydata['vertex']
    xyz = np.stack((vertex['x'], vertex['y'], vertex['z']), axis=-1)
    return xyz, plydata

def clean_gs_final_fixed(ply_path, json_path, mask_dir, output_path, threshold=0.5):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    xyz_np, original_plydata = load_ply(ply_path)
    xyz = torch.tensor(xyz_np, device=device).float()
    num_points = xyz.shape[0]

    with open(json_path, 'r') as f:
        cameras = json.load(f)

    # 1. 自动适配逻辑 (根据你之前的运行结果，锁定为 C2W_Inverse)
    def transform_func(p, r, t):
        return torch.matmul(p - t, r)

    # 2. 检查 Mask 匹配情况(规则和 clean_points.py 共用 mask_match.py)
    mask_index = MaskIndex(mask_dir)
    print_match_report(mask_dir, cameras, verbose=True, index=mask_index)

    # 3. 核心清理
    visible_counts = torch.zeros(num_points, device=device)
    in_mask_counts = torch.zeros(num_points, device=device)
    matched_count = 0

    for cam in tqdm(cameras, desc="投影过滤中"):
        img_name = cam.get('img_name', '')
        mask_path, _how = mask_index.find(img_name)

        if mask_path is None:
            continue

        matched_count += 1
        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        _, mask_img = cv2.threshold(mask_img, 127, 255, cv2.THRESH_BINARY)
        
        h, w = cam['height'], cam['width']
        if mask_img.shape[:2] != (h, w):
            mask_img = cv2.resize(mask_img, (w, h), interpolation=cv2.INTER_NEAREST)

        mask_tensor = torch.tensor(mask_img, device=device) > 128

        # 主点:优先用相机自带的 cx/cy(和 clean_points.py 一致),没有才退回图像中心
        cx = cam.get('cx')
        cy = cam.get('cy')
        cx = (w / 2.0) if cx is None else float(cx)
        cy = (h / 2.0) if cy is None else float(cy)

        R = torch.tensor(cam['rotation'], device=device).float()
        T = torch.tensor(cam['position'], device=device).float()

        # 分批处理
        batch_size = 1000000
        for i in range(0, num_points, batch_size):
            end = min(i + batch_size, num_points)
            p_c = transform_func(xyz[i:end], R, T)
            z = p_c[:, 2]
            # z 接近 0 时保护(和 clean_points.py 的 z_safe 一致)
            z_safe = torch.where(z.abs() < 1e-8, torch.full_like(z, 1e-8), z)
            u = (cam['fx'] * p_c[:, 0] / z_safe) + cx
            v = (cam['fy'] * p_c[:, 1] / z_safe) + cy

            in_view = (z > 0.1) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            if in_view.any():
                v_idx = torch.where(in_view)[0]
                hits = mask_tensor[v[v_idx].long(), u[v_idx].long()]
                global_idx = i + v_idx
                visible_counts[global_idx] += 1
                in_mask_counts[global_idx] += hits.float()

    print(f"\n[*] 成功匹配并处理了 {matched_count} / {len(cameras)} 张 Mask 图片")

    # 4. 判定逻辑
    if matched_count == 0:
        print("[!!!] 错误：没有找到任何匹配的 Mask 文件。请检查文件名是否对应。")
        return

    scores = in_mask_counts / (visible_counts + 1e-8)
    # 只要被看到过，且不在 Mask 里的点，就删除
    to_delete = (visible_counts > 0) & (scores < threshold)
    keep_mask = ~to_delete

    # 5. 保存
    new_data = original_plydata['vertex'][keep_mask.cpu().numpy()]
    PlyData([PlyElement.describe(new_data, 'vertex')], text=False).write(output_path)
    print(f"[Done] 移除点数: {to_delete.sum().item()} / {num_points}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ply", type=str, required=True)
    parser.add_argument("--cameras", type=str, required=True)
    parser.add_argument("--masks", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=str, default="cleaned.ply")
    args = parser.parse_args()
    clean_gs_final_fixed(args.ply, args.cameras, args.masks, args.output, args.threshold)
