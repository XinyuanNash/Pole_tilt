import open3d as o3d
import numpy as np
from plyfile import PlyData, PlyElement
import argparse
import os
import sys
import shutil


def _auto_eps(pts, eps_mult=3.0, max_sample=20000, rng_seed=0):
    """
    用 median nearest-neighbor 距离自动估算 DBSCAN eps。
    适用于 3DGS 等点云尺度不固定的数据。
    """
    n = len(pts)
    if n == 0:
        return 0.01
    if n > max_sample:
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(n, max_sample, replace=False)
        sub = pts[idx]
    else:
        sub = pts
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(sub)
    # 用 KDTree 算真正的最近邻（k=2 拿第二个 = 离自己最近的那个邻居）
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    nn_dists = []
    k = 2
    for i in range(len(sub)):
        [_, idxs, dists2] = pcd_tree.search_knn_vector_3d(pcd.points[i], k)
        if len(idxs) >= 2:
            nn_dists.append(np.sqrt(dists2[1]))
    if not nn_dists:
        return 0.01
    med = float(np.median(nn_dists))
    eps = max(1e-4, eps_mult * med)
    print(f"[-] Auto eps: median_nn={med:.6f} -> eps={eps:.6f} (mult={eps_mult})")
    return eps


def clean_by_clustering(input_path, output_path, eps=-1.0, min_points=5, top_k=0,
                        keep_ratio=0.9, eps_mult=3.0, preserve_all=False):
    """
    使用 DBSCAN 聚类算法计算连通分量，并保留若干个组件。

    Args:
        input_path:  输入 .ply 路径
        output_path: 输出 .ply 路径
        eps:         DBSCAN 半径。<=0 意味着从数据自动估算（推荐）
        min_points:  构成一个簇所需的最小点数（默认 5，原来是 20）
        top_k:       保留最大的几个簇；0 = 由 keep_ratio 决定
        keep_ratio:  当 top_k=0 时，按累计点比例保留簇（默认 0.9）
        eps_mult:    自动 eps 的倍数（median_nn * eps_mult）
        preserve_all: 跳过 DBSCAN，直接复制输入到输出
    """

    # 0. preserve_all: 直接拷贝
    if preserve_all:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        shutil.copyfile(input_path, output_path)
        print(f"[Done] --preserve_all set; copied {input_path} -> {output_path}")
        return

    print(f"[-] Loading 3DGS PLY file: {input_path}")

    # 1. 使用 plyfile 读取原始数据（确保不丢失 3DGS 的特有属性如 f_dc, scale 等）
    try:
        plydata = PlyData.read(input_path)
    except Exception as e:
        print(f"[!] Error reading PLY file: {e}")
        return

    vertex = plydata['vertex']

    # 提取坐标 XYZ 用于 Open3D 计算
    pts = np.stack([vertex['x'], vertex['y'], vertex['z']], axis=1)

    print(f"[-] Total points: {pts.shape[0]}")
    if len(pts) == 0:
        print("[!] Input PLY has no points. Copying empty file to output as fallback.")
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        PlyData([vertex], text=False).write(output_path)
        return

    # 2. 自动 eps
    if eps <= 0:
        eps = _auto_eps(pts, eps_mult=eps_mult)
    else:
        print(f"[-] Using user-supplied eps={eps}")

    print(f"[-] Running DBSCAN clustering (eps={eps}, min_points={min_points})...")
    print("    This may take a while for large scenes (millions of points)...")

    # 3. Open3D 转换
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)

    # 4. DBSCAN
    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug) as cm:
        labels = np.array(pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=True))

    max_label = labels.max()
    print(f"[-] Clustering done. Found {max_label + 1} clusters (incl. -1=noise).")

    # 5. 兜底：完全没聚出来
    if max_label < 0:
        print(f"[!] No clusters found at eps={eps}. Falling back to copy of input.")
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        PlyData([vertex], text=False).write(output_path)
        print(f"[Done] Fallback copy: {output_path}")
        return

    # 6. 统计每个簇大小
    counts = np.bincount(labels + 1)        # idx 0 = noise, idx 1 = cluster 0, ...
    cloud_counts = counts[1:]               # 去掉噪声
    if len(cloud_counts) == 0:
        print("[!] All points were classified as noise. Falling back to copy of input.")
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        PlyData([vertex], text=False).write(output_path)
        print(f"[Done] Fallback copy: {output_path}")
        return

    # 按大小排序
    sorted_indices = np.argsort(cloud_counts)[::-1]

    # 7. 决定保留哪些簇
    if top_k > 0:
        top_clusters = sorted_indices[:top_k]
        mode_str = f"top_k={top_k}"
    elif keep_ratio >= 1.0:
        # 保留所有 >= min_points 的簇
        top_clusters = sorted_indices[cloud_counts[sorted_indices] >= min_points]
        mode_str = f"keep_ratio>=1.0 (all clusters with >= {min_points} points)"
    else:
        # 累计比例模式：保留前 N 大簇直到累计占比 >= keep_ratio
        sorted_counts = cloud_counts[sorted_indices]
        cumsum = np.cumsum(sorted_counts)
        total = cumsum[-1]
        cutoff = int(np.searchsorted(cumsum, keep_ratio * total)) + 1
        cutoff = max(1, cutoff)
        top_clusters = sorted_indices[:cutoff]
        mode_str = f"keep_ratio={keep_ratio} -> kept {cutoff} clusters covering " \
                   f"{cumsum[cutoff-1]/total*100:.1f}% of points"

    print(f"[-] Selection mode: {mode_str}")
    for i, cid in enumerate(top_clusters[:5]):
        print(f"    Cluster {cid}: {cloud_counts[cid]} points")
    if len(top_clusters) > 5:
        print(f"    ... and {len(top_clusters) - 5} more clusters")

    # 8. 保留掩码
    keep_mask = np.isin(labels, top_clusters)
    removed_count = len(labels) - keep_mask.sum()
    print(f"[-] Filtering complete. Removing {removed_count} floaters "
          f"({(removed_count/len(labels))*100:.2f}%).")

    # 9. 写出
    filtered_vertex_data = vertex[keep_mask]
    new_ply_element = PlyElement.describe(filtered_vertex_data, 'vertex')
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    PlyData([new_ply_element], text=False).write(output_path)
    print(f"[Done] Cleaned model saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean 3DGS using Connected Components (DBSCAN)")

    parser.add_argument("--input", type=str, required=True, help="Path to input .ply file")
    parser.add_argument("--output", type=str, default="cleaned_connected.ply", help="Path to output .ply file")

    # eps：<=0 表示从数据自动估算
    parser.add_argument("--eps", type=float, default=-0.5,
                        help="Distance threshold for connectivity (<=0 means auto-estimate, default)")
    parser.add_argument("--eps_mult", type=float, default=3.0,
                        help="Multiplier for median NN distance when auto-estimating eps (default 3.0)")

    parser.add_argument("--min_points", type=int, default=20,
                        help="Minimum points to form a cluster (default 5; was 20)")

    # 互斥：top_k > 0 直接保留前 K 大；否则按 keep_ratio 决定
    parser.add_argument("--top_k", type=int, default=1,
                        help="Number of largest clusters to keep (0 = use --keep_ratio, default)")
    parser.add_argument("--keep_ratio", type=float, default=0.9,
                        help="When top_k=0, keep enough top clusters to retain this fraction of points (default 0.9)")

    parser.add_argument("--preserve_all", action="store_true",
                        help="Skip DBSCAN entirely; just copy input to output")

    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file {args.input} not found.")
        sys.exit(1)

    clean_by_clustering(
        args.input, args.output,
        eps=args.eps,
        min_points=args.min_points,
        top_k=args.top_k,
        keep_ratio=args.keep_ratio,
        eps_mult=args.eps_mult,
        preserve_all=args.preserve_all,
    )
