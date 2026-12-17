"""不依赖 open3d 的 DBSCAN 兜底实现。

gsclean 的 cleanply.py 用 open3d 做 DBSCAN,但 open3d 常常只在它的 docker 容器里
装得上。这里用 scipy 的 KDTree 实现同样的语义,方便在普通环境跑点云流水线:

    eps <= 0  →  按 median 最近邻距离 * eps_mult 自动估计
    top_k > 0 →  保留最大的 K 个簇
    top_k == 0 →  按 keep_ratio 累计保留(和 cleanply.py 一致)
"""
from __future__ import annotations

import numpy as np


def auto_eps(pts, eps_mult=3.0, max_sample=20000, rng_seed=0):
    """用 median 最近邻距离自动估计 DBSCAN eps(与 cleanply.py 的 _auto_eps 同思路)。"""
    from scipy.spatial import cKDTree

    n = len(pts)
    if n == 0:
        return 0.01
    if n > max_sample:
        rng = np.random.default_rng(rng_seed)
        idx = rng.choice(n, max_sample, replace=False)
        sub = pts[idx]
    else:
        sub = pts
    tree = cKDTree(sub)
    d, _ = tree.query(sub, k=2)
    nn = d[:, 1]
    nn = nn[np.isfinite(nn)]
    if len(nn) == 0:
        return 0.01
    med = float(np.median(nn))
    eps = max(1e-4, eps_mult * med)
    print(f"[-] Auto eps: median_nn={med:.6f} -> eps={eps:.6f} (mult={eps_mult})")
    return eps


def dbscan_labels(pts, eps, min_points):
    """标准 DBSCAN,返回 labels(-1 = 噪声)。"""
    from scipy.spatial import cKDTree

    n = len(pts)
    labels = np.full(n, -1, dtype=np.int64)
    if n == 0:
        return labels
    tree = cKDTree(pts)
    neighbors = tree.query_ball_point(pts, eps)
    cid = 0
    for i in range(n):
        if labels[i] != -1:
            continue
        if len(neighbors[i]) < min_points:
            continue  # 暂时当噪声,后面可能作为边界点被吸收
        labels[i] = cid
        queue = list(neighbors[i])
        while queue:
            j = queue.pop()
            if labels[j] == -1:
                labels[j] = cid
                if len(neighbors[j]) >= min_points:
                    queue.extend(neighbors[j])
        cid += 1
    return labels


def cluster_keep_mask(pts, eps=-1.0, min_points=5, top_k=1, keep_ratio=0.9, eps_mult=3.0):
    """返回 keep_mask(布尔数组),语义与 cleanply.py 的 clean_by_clustering 一致。"""
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    if eps <= 0:
        eps = auto_eps(pts, eps_mult=eps_mult)
    else:
        print(f"[-] Using user-supplied eps={eps}")

    print(f"[-] Running DBSCAN clustering (eps={eps}, min_points={min_points})...")
    labels = dbscan_labels(pts, eps, min_points)
    max_label = labels.max()
    print(f"[-] Clustering done. Found {max_label + 1} clusters (incl. -1=noise).")
    if max_label < 0:
        print("[!] 没有聚出任何簇,保留全部点")
        return np.ones(n, dtype=bool)

    counts = np.bincount(labels + 1)
    cloud_counts = counts[1:]
    if len(cloud_counts) == 0:
        print("[!] 全部被判为噪声,保留全部点")
        return np.ones(n, dtype=bool)

    sorted_indices = np.argsort(cloud_counts)[::-1]
    if top_k > 0:
        top = sorted_indices[:top_k]
        mode = f"top_k={top_k}"
    elif keep_ratio >= 1.0:
        top = sorted_indices[cloud_counts[sorted_indices] >= min_points]
        mode = f"keep_ratio>=1.0 (>= {min_points} points)"
    else:
        cum = np.cumsum(cloud_counts[sorted_indices])
        cutoff = max(1, int(np.searchsorted(cum, keep_ratio * cum[-1])) + 1)
        top = sorted_indices[:cutoff]
        mode = f"keep_ratio={keep_ratio} -> {cutoff} 个簇"
    print(f"[-] Selection mode: {mode}")
    for i, cid in enumerate(top[:5]):
        print(f"    Cluster {cid}: {cloud_counts[cid]} points")
    if len(top) > 5:
        print(f"    ... and {len(top) - 5} more clusters")

    keep = np.isin(labels, top)
    print(
        f"[-] 移除 {int((~keep).sum())} 个浮点 "
        f"({(~keep).sum() / n * 100:.2f}%)"
    )
    return keep
