"""
按 3D AABB 的 Jaccard IoU 合并 3DGS PLY 文件

输入：一个文件夹（通常是 run_cleaning_bbox.py 跑出来的 pass1/ 或 pass2/），
     里面全是 3DGS 格式的 object*.ply。

行为：
    1) 计算每个 PLY 的 3D AABB
    2) 配对计算 IoU = |A∩B| / |A∪B|
    3) IoU > threshold 的两组用 Union-Find 并到同一连通分量
       (A↔B↔C 的传递闭包自动并到一组)
    4) 多文件分量：np.concatenate 所有 vertex 数组，写出 merged_{组号}_{ids}.ply
    5) 单文件分量：原样拷贝到 output_dir

输出文件命名：
    - 合并组（>=2 个文件）：merged_{组号:03d}_{id1}_{id2}_...ply
    - 单文件（无重叠）：object<id>.ply（保留原 stem）

使用:
    python3 merge.py \\
        --input_dir  ./output/pass1/ \\
        --output_dir ./output/merged/
"""

import argparse
import logging
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Sequence

import numpy as np
from plyfile import PlyData, PlyElement


# -----------------------------------------------------------------------------
# Union-Find（带路径压缩 + 按秩合并）
# -----------------------------------------------------------------------------
class UnionFind:
    """Disjoint Set Union."""

    def __init__(self, n: int):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        # 路径压缩
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        # 按秩合并
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1

    def groups(self) -> list:
        """返回所有连通分量，每个分量是一个 index 列表."""
        d = defaultdict(list)
        for i in range(len(self.parent)):
            d[self.find(i)].append(i)
        return list(d.values())


# -----------------------------------------------------------------------------
# AABB 工具
# -----------------------------------------------------------------------------
def compute_aabb(ply_path: str) -> tuple:
    """读取单个 3DGS PLY 的 x/y/z，返回 AABB (min_xyz, max_xyz).

    只读 x/y/z 三个字段以加速；空 PLY 退化为零体积盒于原点。
    """
    plydata = PlyData.read(ply_path)
    v = plydata['vertex']
    xyz = np.stack([v['x'], v['y'], v['z']], axis=-1).astype(np.float32)
    if xyz.size == 0:
        zeros = np.zeros(3, dtype=np.float32)
        return zeros, zeros.copy()
    return xyz.min(axis=0), xyz.max(axis=0)


def aabb_iou(a_min: np.ndarray, a_max: np.ndarray,
             b_min: np.ndarray, b_max: np.ndarray) -> float:
    """计算两个 3D AABB 的 Jaccard IoU = |A∩B| / |A∪B|.

    退化（union=0）返回 1.0（视为完全重合）.
    """
    inter_min = np.maximum(a_min, b_min)
    inter_max = np.minimum(a_max, b_max)
    inter_d = np.clip(inter_max - inter_min, a_min=0.0, a_max=None)
    inter_vol = float(inter_d.prod())
    a_vol = float(np.prod(a_max - a_min))
    b_vol = float(np.prod(b_max - b_min))
    union_vol = a_vol + b_vol - inter_vol
    if union_vol <= 0.0:
        return 1.0
    return inter_vol / union_vol


# -----------------------------------------------------------------------------
# PLY 合并
# -----------------------------------------------------------------------------
def merge_plys(ply_paths: Sequence[str], out_path: str) -> int:
    """把多个 3DGS PLY 的 vertex 数组拼接，写出一个 PLY.

    全部 62 个 3DGS 字段（xyz / normals / f_dc / f_rest / opacity / scale / rot）
    通过 np.concatenate + PlyElement.describe 保留（同 clean_gs.py:104 风格）.
    返回合并后的顶点数.
    """
    arrays = [PlyData.read(p)['vertex'].data for p in ply_paths]
    merged = np.concatenate(arrays) if len(arrays) > 1 else arrays[0]
    PlyData([PlyElement.describe(merged, 'vertex')], text=False).write(out_path)
    return int(len(merged))


def _extract_id_from_stem(stem: str) -> str:
    """从 object<id> 这类 stem 中提取 id 串；其他 stem 原样返回."""
    # 约定：'object<id>' -> '<id>'；其它（merged_xxx 等）原样返回
    if stem.startswith("object"):
        return stem[len("object"):]
    return stem


def _merged_filename(gid: int, source_stems: Sequence[str]) -> str:
    """生成 merged 文件名: merged_{组号:03d}_{id1}_{id2}_...ply.

    组号 + 源 id 列表，源 id 从 stem 抽取，溯源清楚.
    """
    ids = [_extract_id_from_stem(s) for s in source_stems]
    return f"merged_{gid:03d}_{'_'.join(ids)}.ply"


# -----------------------------------------------------------------------------
# 编排
# -----------------------------------------------------------------------------
def merge_folder(input_dir: str,
                 output_dir: str,
                 iou_threshold: float = 0.5,
                 copy_singles: bool = True) -> dict:
    """对 input_dir 下所有 PLY 做 AABB IoU 合并，写到 output_dir.

    Returns:
        dict with keys:
          - 'components': list[list[str]]   每组包含的 stem 列表
          - 'merged_count': int             合并组（>=2 个文件）的数量
    """
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if input_dir == output_dir:
        raise ValueError(
            f"output_dir 与 input_dir 相同 ({input_dir}), "
            f"为防误覆盖已拒绝。请换一个 output_dir."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    ply_paths = sorted(p for p in input_dir.iterdir() if p.suffix == ".ply")
    if not ply_paths:
        logging.warning("输入目录无 PLY 文件: %s", input_dir)
        return {"components": [], "merged_count": 0}

    n = len(ply_paths)
    names = [p.stem for p in ply_paths]
    logging.info("共发现 %d 个 PLY，开始计算 AABB ...", n)

    aabbs = []
    for p in ply_paths:
        try:
            aabbs.append(compute_aabb(str(p)))
        except Exception as e:
            logging.error("[跳过] 读取 AABB 失败: %s (%s)", p.name, e)
            aabbs.append(None)

    # 过滤掉读取失败的
    valid_indices = [i for i, a in enumerate(aabbs) if a is not None]
    if len(valid_indices) < n:
        logging.warning("成功读取 AABB: %d / %d（其余跳过）", len(valid_indices), n)

    if not valid_indices:
        return {"components": [], "merged_count": 0}

    # 在 valid 集合上做 IoU 计算 + Union-Find
    # 映射：全局 index -> 局部 index
    local = {g: li for li, g in enumerate(valid_indices)}
    m = len(valid_indices)
    uf = UnionFind(m)
    iou_mat = np.eye(m, dtype=np.float32)

    mins = np.stack([aabbs[g][0] for g in valid_indices], axis=0)
    maxs = np.stack([aabbs[g][1] for g in valid_indices], axis=0)

    for i in range(m):
        for j in range(i + 1, m):
            v = aabb_iou(mins[i], maxs[i], mins[j], maxs[j])
            iou_mat[i, j] = iou_mat[j, i] = v
            if v > iou_threshold:
                uf.union(i, j)

    groups = uf.groups()
    logging.info("连通分量: %d 个（IoU > %s）", len(groups), iou_threshold)

    components_out = []
    merged_count = 0
    for gid, local_idxs in enumerate(groups, 1):
        # local_idxs -> 全局 index
        global_idxs = [valid_indices[li] for li in local_idxs]
        members = [ply_paths[g] for g in global_idxs]
        member_names = [names[g] for g in global_idxs]

        if len(global_idxs) == 1:
            # 单文件：原样拷贝
            src = members[0]
            dst = output_dir / f"{member_names[0]}.ply"
            if copy_singles:
                dst.write_bytes(src.read_bytes())
                logging.info("[单例] %s -> %s", src.name, dst.name)
            components_out.append(member_names)
        else:
            # 多文件：拼接 vertex 数组后写出
            merged_name = _merged_filename(gid, member_names)
            dst = output_dir / merged_name
            try:
                nv = merge_plys([str(m) for m in members], str(dst))
            except Exception as e:
                logging.error("[跳过] 合并失败 %s: %s",
                              ', '.join(m.name for m in members), e)
                continue
            # 输出每个 pair 的 IoU（方便排查）
            ious_str = []
            for ii in range(len(local_idxs)):
                for jj in range(ii + 1, len(local_idxs)):
                    ious_str.append(
                        f"({member_names[ii]},{member_names[jj]})={iou_mat[local_idxs[ii], local_idxs[jj]]:.3f}")
            logging.info(
                "[合并] 组 %d (%s) -> %s, 顶点数=%d, 配对 IoU: %s",
                gid,
                ', '.join(member_names),
                dst.name,
                nv,
                ', '.join(ious_str),
            )
            merged_count += 1
            components_out.append(member_names)

    logging.info("完成: %d 个组, 其中合并组 %d 个, 输出到 %s",
                 len(groups), merged_count, output_dir)
    return {"components": components_out, "merged_count": merged_count}


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="按 3D AABB 的 Jaccard IoU 合并 3DGS PLY 文件"
    )
    p.add_argument("--input_dir", type=str, required=True,
                   help="输入 PLY 文件夹（通常 run_cleaning_bbox 的 pass1/ 或 pass2/）")
    p.add_argument("--output_dir", type=str, required=True,
                   help="输出文件夹（将与 input_dir 不同）")
    p.add_argument("--iou_threshold", type=float, default=0.5,
                   help="IoU 阈值，超过则合并（默认 0.5）")
    p.add_argument("--no_copy_singles", action="store_true",
                   help="不拷贝无重叠的单文件到 output_dir（默认会原样拷贝）")
    p.add_argument("--log_level", type=str, default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                   help="日志级别（默认 INFO）")
    return p.parse_args()


def main():
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="[%(levelname)s] %(message)s",
    )
    merge_folder(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        iou_threshold=args.iou_threshold,
        copy_singles=not args.no_copy_singles,
    )


if __name__ == "__main__":
    main()
