"""
基于检测框的多目标3DGS点云分割脚本

支持两种输入格式：
1. YOLO格式txt文件夹 - 每个图像对应一个txt文件
2. JSON格式 - 检测结果JSON文件

使用方法:
    # YOLO txt格式
    python clean_gs_bbox.py --ply model.ply --cameras cameras.json --bbox_dir ./yolo_output --output_dir ./output

    # JSON格式
    python clean_gs_bbox.py --ply model.ply --cameras cameras.json --bbox_json detections.json --output_dir ./output
"""

import torch
import numpy as np
import json
import os
from plyfile import PlyData, PlyElement
from tqdm import tqdm
import argparse


def load_ply(path):
    """加载PLY文件"""
    print(f"[-] 正在加载点云: {path}")
    plydata = PlyData.read(path)
    vertex = plydata['vertex']
    xyz = np.stack((vertex['x'], vertex['y'], vertex['z']), axis=-1)
    return xyz, plydata


def parse_yolo_txt(filepath, img_width, img_height):
    """
    解析YOLO格式txt文件

    格式: label x_center y_center width height id
    坐标为归一化值 (0-1)

    Returns:
        list of {'label', 'bbox': [x_min, y_min, x_max, y_max], 'id'}
    """
    detections = []
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 6:
                label = int(parts[0])
                x_c, y_c, w, h = map(float, parts[1:5])
                obj_id = int(parts[5])

                # 转换为像素坐标 (xyxy格式)
                x_min = (x_c - w / 2) * img_width
                x_max = (x_c + w / 2) * img_width
                y_min = (y_c - h / 2) * img_height
                y_max = (y_c + h / 2) * img_height

                detections.append({
                    'label': label,
                    'bbox': [x_min, y_min, x_max, y_max],
                    'id': obj_id
                })
    return detections


def load_bbox_mapping(mapping_file):
    """
    加载bbox到相机的映射文件

    格式: txt文件名 相机img_name
    示例: test_1.txt image1.jpg

    Returns:
        dict: {txt文件名: 相机img_name}
    """
    mapping = {}
    with open(mapping_file, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                txt_name = parts[0]
                img_name = parts[1]
                mapping[txt_name] = img_name
    print(f"[-] 加载映射: {len(mapping)} 条记录")
    return mapping


# -----------------------------------------------------------------------------
# 三段式 txt_file -> camera 解析（参考 clean_gs.py:41-55 的 img_name 匹配风格）
# -----------------------------------------------------------------------------
def resolve_txt_to_cam(txt_file, cameras, explicit_mapping):
    """
    三段式匹配：
      1) 显式映射（用户通过 --bbox_mapping 提供）
      2) txt 文件名（带或不带 .txt 后缀）匹配 cam['img_name'] 或其 basename
      3) 返回 None（调用方自行 fallback 到位置映射）
    """
    stem = txt_file.rsplit('.', 1)[0]  # e.g. "000000" from "000000.txt"

    # 1) 显式映射
    if explicit_mapping is not None and txt_file in explicit_mapping:
        target = explicit_mapping[txt_file]
        target_base = os.path.basename(target)
        for cam in cameras:
            inb = cam.get('img_name', '')
            if inb == target or os.path.basename(inb) == target_base \
                    or inb.rsplit('.', 1)[0] == target_base:
                return cam
        return None  # 显式映射里有，但 cameras.json 找不到

    # 2) txt stem 直接匹配 cam['img_name']
    for cam in cameras:
        inb = cam.get('img_name', '')
        if inb == txt_file or inb == stem:
            return cam
        # 也允许带扩展名（e.g. txt "000000.png" vs cam "000000.png"）
        if os.path.basename(inb) == txt_file or os.path.basename(inb) == stem:
            return cam

    return None


def clean_by_bbox_per_object(ply_path, cameras_path, bbox_dir=None, bbox_json_path=None,
                              output_dir="bbox_output", min_views=1, min_id_views=1,
                              z_near=0.01, project_convention="c2w",
                              cx_override=None, cy_override=None,
                              bbox_mapping_path=None, debug_empties=False,
                              class_ids=None):
    """
    基于检测框分割3DGS点云，每个目标输出独立的PLY
    使用2D投影验证：点必须能投影到所有帧的bbox内（与 clean_gs.py 的 mask 语义一致）

    Args:
        ply_path: 原始3DGS PLY文件路径
        cameras_path: cameras.json文件路径
        bbox_dir: YOLO txt格式的检测框文件夹路径
        bbox_json_path: JSON格式的检测框文件路径
        output_dir: 输出目录
        min_views: 参数已 deprecated（保留以兼容旧调用；不影响过滤行为）
        min_id_views: ID至少出现几次才进行分割
        z_near: near-plane 距离（米），小于此距离的点被丢弃
        project_convention: 'c2w'（cam['rotation'] 是 R_c2w，与 clean_gs.py 一致，默认）
                           'w2c'（cam['rotation'] 是 R_w2c，旧行为）
        cx_override / cy_override: 可选的主点覆盖（None 时走 w/2, h/2）
        bbox_mapping_path: 可选的 txt->img_name 显式映射文件
        debug_empties: 是否对空输出的 object 写一个空 PLY 以便定位
        class_ids: 可选的 YOLO 类别 id 列表/集合；None 或空 = 全部类别参与
    """
    assert project_convention in ("c2w", "w2c"), \
        f"project_convention must be 'c2w' or 'w2c', got {project_convention}"
    print(f"[-] projection convention: cam['rotation'] interpreted as R_{project_convention}  "
          f"({'(matches clean_gs.py)' if project_convention == 'c2w' else '(legacy bbox behavior)'})")

    class_ids_set = set(class_ids) if class_ids else None
    if class_ids_set is not None:
        print(f"[-] class filter: {sorted(class_ids_set)} (其它类别的 detection 将被忽略)")
    else:
        print(f"[-] class filter: all classes")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[-] 使用设备: {device}")

    # 1. 加载数据
    xyz_np, original_plydata = load_ply(ply_path)
    xyz = torch.tensor(xyz_np, device=device).float()
    num_points = xyz.shape[0]
    print(f"[-] 原始点数: {num_points}")

    with open(cameras_path, 'r') as f:
        cameras = json.load(f)
    print(f"[-] 相机数量: {len(cameras)}")

    # 构建 camera_id -> camera 的映射（保留，方便向后兼容）
    camera_by_id = {}
    for cam in cameras:
        camera_by_id[cam['id']] = cam

    # 加载显式映射（如提供）
    explicit_mapping = load_bbox_mapping(bbox_mapping_path) if bbox_mapping_path else None

    # 2. 加载检测框
    if bbox_dir:
        print(f"[-] 加载YOLO txt格式检测框: {bbox_dir}")
        txt_files = sorted(f for f in os.listdir(bbox_dir) if f.endswith('.txt'))
        print(f"[-] 找到 {len(txt_files)} 个txt文件")
    elif bbox_json_path:
        print(f"[-] 加载JSON格式检测框: {bbox_json_path}")
        with open(bbox_json_path, 'r') as f:
            detections_dict = json.load(f)
        txt_files = None
    else:
        print("[错误] 必须指定 --bbox_dir 或 --bbox_json")
        return []

    # 3. 构建 txt -> cam 的稳健映射
    #    Tier1: 显式 mapping
    #    Tier2: stem 匹配 cam['img_name']
    #    Tier3 (fallback): 按 txt_files 排序 vs cam 按 img_name 排序做位置映射（带 warning）
    txt_to_cam = {}
    unmapped_txts = []
    if txt_files is not None:
        for txt in txt_files:
            cam = resolve_txt_to_cam(txt, cameras, explicit_mapping)
            if cam is not None:
                txt_to_cam[txt] = cam

        if len(txt_to_cam) < len(txt_files):
            sorted_cams = sorted(cameras, key=lambda c: c.get('img_name', c['id']))
            unmapped = [t for t in txt_files if t not in txt_to_cam]
            for i, txt in enumerate(unmapped):
                if i < len(sorted_cams):
                    txt_to_cam[txt] = sorted_cams[i]
                    unmapped_txts.append(txt)

        if unmapped_txts:
            print(f"[!] WARNING: {len(unmapped_txts)} txt files fell back to positional mapping. "
                  f"First few: {unmapped_txts[:5]}. Use --bbox_mapping for safety.")
        print(f"[-] 成功映射 txt -> camera: {len(txt_to_cam)} / {len(txt_files)}")

    # 4. 收集所有object_id及其出现次数
    object_id_counts = {}  # id -> 出现次数

    if txt_files is not None:
        for txt_file in txt_files:
            cam = txt_to_cam.get(txt_file)
            if cam is None:
                continue
            h, w = int(cam['height']), int(cam['width'])
            dets = parse_yolo_txt(os.path.join(bbox_dir, txt_file), w, h)
            for det in dets:
                if 'id' in det:
                    if class_ids_set is not None and det.get('label') not in class_ids_set:
                        continue
                    det_id = det['id']
                    object_id_counts[det_id] = object_id_counts.get(det_id, 0) + 1
    else:
        for img_name, dets in detections_dict.items():
            for det in dets:
                if 'id' in det:
                    if class_ids_set is not None and det.get('label') not in class_ids_set:
                        continue
                    det_id = det['id']
                    object_id_counts[det_id] = object_id_counts.get(det_id, 0) + 1

    # 筛选出现次数>=min_id_views的id
    all_object_ids = {id_: count for id_, count in object_id_counts.items() if count >= min_id_views}

    if all_object_ids:
        all_object_ids = sorted(all_object_ids.keys())
        print(f"[-] 检测到的目标ID (出现>={min_id_views}次): 共 {len(all_object_ids)} 个")
    else:
        print(f"[!] 警告：没有ID出现>={min_id_views}次")
        all_object_ids = None

    # 5. 统计匹配情况
    matched_count = len(txt_to_cam) if txt_files is not None else 0
    print(f"[-] 成功匹配检测框的相机: {matched_count} / {len(cameras)}\n")

    if matched_count == 0:
        print("[!!!] 错误：没有找到任何匹配的检测框。")
        return []

    # 6. 收集每个ID在所有帧的bbox和相机参数
    print("[收集bbox数据...]")
    id_bbox_ranges = {}  # id -> [(bbox, cam_params), ...]

    if txt_files is not None:
        # 遍历顺序：按 cam 顺序走（保证相机视角连续）
        cams_with_txt = [(cam, txt) for txt, cam in txt_to_cam.items()]
        cams_with_txt.sort(key=lambda x: x[0].get('id', 0))
        for cam, txt_file in cams_with_txt:
            h, w = int(cam['height']), int(cam['width'])
            fx, fy = cam['fx'], cam['fy']
            cx = cx_override if cx_override is not None else w / 2.0
            cy = cy_override if cy_override is not None else h / 2.0

            bboxes = parse_yolo_txt(os.path.join(bbox_dir, txt_file), w, h)
            if not bboxes:
                continue

            for det in bboxes:
                if 'bbox' in det and 'id' in det:
                    if class_ids_set is not None and det.get('label') not in class_ids_set:
                        continue
                    det_id = det['id']
                    if all_object_ids and det_id in all_object_ids:
                        id_bbox_ranges.setdefault(det_id, []).append({
                            'bbox': det['bbox'],
                            'h': h, 'w': w,
                            'fx': fx, 'fy': fy,
                            'cx': cx, 'cy': cy,
                            'R': cam['rotation'],
                            'T': cam['position']
                        })
    else:
        for cam in cameras:
            h, w = int(cam['height']), int(cam['width'])
            fx, fy = cam['fx'], cam['fy']
            cx = cx_override if cx_override is not None else w / 2.0
            cy = cy_override if cy_override is not None else h / 2.0

            img_name = os.path.basename(cam['img_name'])
            bboxes = detections_dict.get(img_name) or detections_dict.get(cam['img_name'])
            if not bboxes:
                continue

            for det in bboxes:
                if 'bbox' in det and 'id' in det:
                    if class_ids_set is not None and det.get('label') not in class_ids_set:
                        continue
                    det_id = det['id']
                    if all_object_ids and det_id in all_object_ids:
                        id_bbox_ranges.setdefault(det_id, []).append({
                            'bbox': det['bbox'],
                            'h': h, 'w': w,
                            'fx': fx, 'fy': fy,
                            'cx': cx, 'cy': cy,
                            'R': cam['rotation'],
                            'T': cam['position']
                        })

    # 7. 对每个ID进行2D投影验证
    print("[2D投影验证...]")
    os.makedirs(output_dir, exist_ok=True)
    output_files = []

    if not all_object_ids:
        print("[!] 没有有效的目标ID")
        return output_files

    total_ids = len(all_object_ids)
    kept_counts = []  # for summary

    for id_idx, obj_id in enumerate(tqdm(all_object_ids, desc="处理目标")):
        if obj_id not in id_bbox_ranges or len(id_bbox_ranges[obj_id]) == 0:
            print(f"  [{id_idx+1}/{total_ids}] object{obj_id}: 无有效帧")
            kept_counts.append(0)
            continue

        ranges_list = id_bbox_ranges[obj_id]
        num_frames = len(ranges_list)
        view_counts = torch.zeros(num_points, device=device)

        for range_info in ranges_list:
            bbox = range_info['bbox']
            h, w = range_info['h'], range_info['w']
            fx, fy = range_info['fx'], range_info['fy']
            cx, cy = range_info['cx'], range_info['cy']
            R = torch.tensor(range_info['R'], device=device).float()
            T = torch.tensor(range_info['T'], device=device).float()

            x_min, y_min, x_max, y_max = bbox

            # 投影点到 2D
            #   project_convention='c2w'  -> cam['rotation'] 是 R_c2w，公式 (P - T) @ R  (与 clean_gs.py 一致)
            #   project_convention='w2c'  -> cam['rotation'] 是 R_w2c，公式 (P - T) @ R.T (旧行为)
            pts_centered = xyz - T
            if project_convention == "c2w":
                p_c = torch.matmul(pts_centered, R)            # 关键修复
            else:
                p_c = torch.matmul(pts_centered, R.T)          # 旧行为
            z = p_c[:, 2]
            u = fx * p_c[:, 0] / (z + 1e-8) + cx
            v = fy * p_c[:, 1] / (z + 1e-8) + cy

            in_view = (z > z_near) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
            in_bbox = (u >= x_min) & (u <= x_max) & (v >= y_min) & (v <= y_max)

            view_counts += (in_view & in_bbox).float()

        # 所有帧检查：必须在所有帧的bbox内都可见（设计意图，与 clean_gs.py mask 语义一致）
        keep_mask = view_counts >= num_frames
        point_count = keep_mask.sum().item()

        # 诊断：view_counts 分布
        vc = view_counts.cpu().numpy()
        n_with_hits = int((vc > 0).sum())
        n_full = int((vc >= num_frames).sum())
        n_partial = n_with_hits - n_full
        n_zero = num_points - n_with_hits

        output_path = os.path.join(output_dir, f"object{obj_id}.ply")
        if point_count > 0:
            new_data = original_plydata['vertex'][keep_mask.cpu().numpy()]
            PlyData([PlyElement.describe(new_data, 'vertex')], text=False).write(output_path)
            print(f"  [{id_idx+1}/{total_ids}] object{obj_id}: {point_count} 点 "
                  f"(frames={num_frames}, hits>0={n_with_hits}, full={n_full}, partial={n_partial}, zero={n_zero})")
            output_files.append(output_path)
        else:
            kept_counts.append(0)
            if debug_empties:
                # 写一个空 PLY（不丢字段），方便下游发现"这个 id 真的没点"
                empty_mask = np.zeros(num_points, dtype=bool)
                new_data = original_plydata['vertex'][empty_mask]
                PlyData([PlyElement.describe(new_data, 'vertex')], text=False).write(output_path)
                print(f"  [{id_idx+1}/{total_ids}] object{obj_id}: 0 点 ⚠ "
                      f"(frames={num_frames}, hits>0={n_with_hits}, full={n_full}, partial={n_partial}, zero={n_zero})")
                print(f"    → 候选: 试 --project_convention {'w2c' if project_convention=='c2w' else 'c2w'}; "
                      f"或调 --z_near 更小；或检查 bbox 是否覆盖目标")
                output_files.append(output_path)  # 也放进 list，让 orchestrator 知道
            else:
                print(f"  [{id_idx+1}/{total_ids}] object{obj_id}: 0 点 ⚠ "
                      f"(frames={num_frames}, hits>0={n_with_hits}, full={n_full}, partial={n_partial}, zero={n_zero})")
            continue
        kept_counts.append(point_count)

    # Summary
    nonempty = [c for c in kept_counts if c > 0]
    if nonempty:
        print(f"\n[Summary] 共处理 {len(kept_counts)} 个 object, "
              f"非空 {len(nonempty)} 个, "
              f"min/median/max kept = {min(nonempty)}/{int(np.median(nonempty))}/{max(nonempty)}")
    else:
        print(f"\n[Summary] 共处理 {len(kept_counts)} 个 object, 全部为空。")
        print(f"  排查建议: 1) 试 --project_convention 切换 c2w/w2c "
              f"2) 加 --debug_empties 看每个 id 的 view_counts 分布 "
              f"3) 检查 bbox 是否覆盖目标 4) 检查 cameras.json 与 labels 的对应")

    print(f"\n[Done] 分割完成！共 {len(output_files)} 个输出文件")
    return output_files


def main():
    parser = argparse.ArgumentParser(
        description="基于检测框分割3DGS点云（多目标版本）"
    )
    parser.add_argument("--ply", type=str, required=True,
                        help="原始3DGS PLY文件路径")
    parser.add_argument("--cameras", type=str, required=True,
                        help="cameras.json文件路径")
    parser.add_argument("--bbox_dir", type=str, default=None,
                        help="YOLO txt格式的检测框文件夹")
    parser.add_argument("--bbox_json", type=str, default=None,
                        help="JSON格式的检测框文件")
    parser.add_argument("--bbox_mapping", type=str, default=None,
                        help="可选的 txt_file -> img_name 显式映射文件")
    parser.add_argument("--output_dir", type=str, default="bbox_output",
                        help="输出目录")
    parser.add_argument("--min_views", type=int, default=1,
                        help="（已 deprecated，保留以兼容旧调用）")
    parser.add_argument("--min_id_views", type=int, default=1,
                        help="ID至少出现几次才进行分割，默认1")
    parser.add_argument("--z_near", type=float, default=0.01,
                        help="near-plane 距离（米），小于此距离的点被丢弃（默认 0.01）")
    parser.add_argument("--project_convention", choices=["c2w", "w2c"], default="c2w",
                        help="cam['rotation'] 的约定: c2w=与 clean_gs.py 一致（默认），w2c=旧 bbox 行为")
    parser.add_argument("--cx_override", type=float, default=None,
                        help="主点 x 覆盖（None 时走 w/2）")
    parser.add_argument("--cy_override", type=float, default=None,
                        help="主点 y 覆盖（None 时走 h/2）")
    parser.add_argument("--debug_empties", action="store_true",
                        help="为 0 点的 object 写空 PLY 并打印 view_counts 诊断")
    parser.add_argument("--class_ids", type=int, nargs="*", default=None,
                        help="YOLO 类别 id 列表（来自 label txt 第 1 列）；不传=全部类别参与。例: --class_ids 1 2")

    args = parser.parse_args()

    # 检查输入文件
    if not os.path.exists(args.ply):
        print(f"[错误] PLY文件不存在: {args.ply}")
        return

    if not os.path.exists(args.cameras):
        print(f"[错误] cameras.json不存在: {args.cameras}")
        return

    if args.bbox_dir and not os.path.exists(args.bbox_dir):
        print(f"[错误] 检测框文件夹不存在: {args.bbox_dir}")
        return

    if args.bbox_json and not os.path.exists(args.bbox_json):
        print(f"[错误] 检测框JSON不存在: {args.bbox_json}")
        return

    if not args.bbox_dir and not args.bbox_json:
        print("[错误] 必须指定 --bbox_dir 或 --bbox_json")
        return

    # 执行分割
    clean_by_bbox_per_object(
        args.ply,
        args.cameras,
        args.bbox_dir,
        args.bbox_json,
        args.output_dir,
        args.min_views,
        args.min_id_views,
        z_near=args.z_near,
        project_convention=args.project_convention,
        cx_override=args.cx_override,
        cy_override=args.cy_override,
        bbox_mapping_path=args.bbox_mapping,
        debug_empties=args.debug_empties,
        class_ids=args.class_ids,
    )


if __name__ == "__main__":
    main()
