"""mask 文件的匹配规则 —— clean_points.py(点云)和 clean_gs.py(3DGS 高斯)共用。

背景:两条线以前各写了一套匹配,行为对不上:

    clean_gs.py    只认 ``img_name + ext`` 和 ``basename(img_name).split('.')[0] + ext``
                   —— 扩展名只试 .png/.jpg/.jpeg;不递归子目录;
                   ``split('.')[0]`` 会把 "img.v2.png" 截成 "img"。
    clean_points.py 加了递归索引兜底 —— 但索引是 ``setdefault(stem, path)``,
                   同名 stem 有多个时按 os.walk 的顺序随手取一个,
                   可能把**别的图集的 mask**绑到这一帧,而且顺序不可复现。

统一后的规则(从严到松):

    1. exact : mask_dir 下与图片**完全同名**的文件
    2. ext   : 同 stem、换扩展名(图是 .jpg、mask 是 .png 之类)
    3. stem  : 递归子目录里 stem **唯一**时才用;同名多个 → 判为歧义,宁可不用也不猜

找不到 / 有歧义 → 这个相机不参与投票(和原来的行为一致:跳过),但会打印清单。
匹配规则只决定「哪张 mask 配哪个相机」;投影和打分公式两边本来就一致
(score = in_mask_counts / visible_counts,阈值 0.5)。
"""
from __future__ import annotations

import os

#: 认作图片/掩码的扩展名
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".pgm", ".webp")


class MaskIndex:
    """mask 目录的索引 + 匹配。

    索引只扫一次,之后每帧 O(1) 查找。目录里的文件按 (深度, 路径) 排序后建立索引,
    保证同样的输入永远得到同样的结果。
    """

    def __init__(self, mask_dir):
        self.mask_dir = os.path.abspath(mask_dir)
        self.by_name = {}  # 小写文件名 -> [路径, ...]
        self.by_stem = {}  # 小写 stem    -> [路径, ...]
        self._scan()

    # -- 内部 ---------------------------------------------------------------
    def _scan(self):
        if not os.path.isdir(self.mask_dir):
            return
        entries = []
        for root, dirs, files in os.walk(self.mask_dir):
            dirs.sort()
            depth = root[len(self.mask_dir):].count(os.sep)
            for f in sorted(files):
                ext = os.path.splitext(f)[1].lower()
                if ext not in IMG_EXTS:
                    continue
                entries.append((depth, os.path.join(root, f)))
        entries.sort()  # 先浅后深,同深度按路径 → 可复现
        for _depth, path in entries:
            fname = os.path.basename(path).lower()
            stem = os.path.splitext(fname)[0]
            self.by_name.setdefault(fname, []).append(path)
            self.by_stem.setdefault(stem, []).append(path)

    # -- 对外 ---------------------------------------------------------------
    def find(self, img_name):
        """给一张图片找它的 mask。

        返回 (path, how):
            path 非空 → 找到了,how 是匹配方式
                        ("exact" 顶层同名 / "sub" 子目录同名 / "ext" 同名换扩展名 / "stem" 同 stem)
            path 为空 → 没找到,how 说明原因("missing" / "ambiguous:N")

        歧义判定:同一优先级上有多个候选 → 判为歧义,宁可跳过这个相机也不猜。
        (顶层的同名文件优先于子目录里的同名文件;子目录里的只有一个时也算唯一。)
        """
        base = os.path.basename(img_name or "")
        stem, _ext = os.path.splitext(base)

        # 1. 同名(顶层优先)
        cands = self.by_name.get(base.lower(), [])
        if len(cands) == 1:
            return cands[0], ("exact" if self._is_top(cands[0]) else "sub")
        if len(cands) > 1:
            top = [p for p in cands if self._is_top(p)]
            if len(top) == 1:
                return top[0], "exact"
            return None, "ambiguous:%d" % len(cands)

        # 2. 同 stem、换扩展名(只看 mask_dir 顶层)
        if stem:
            for ext in IMG_EXTS:
                cand = os.path.join(self.mask_dir, stem + ext)
                if os.path.exists(cand):
                    return cand, "ext"

        # 3. 递归索引里的 stem(必须唯一)
        lst = self.by_stem.get(stem.lower(), []) if stem else []
        if len(lst) == 1:
            return lst[0], "stem"
        if len(lst) > 1:
            return None, "ambiguous:%d" % len(lst)
        return None, "missing"

    def _is_top(self, path):
        return os.path.dirname(os.path.abspath(path)) == self.mask_dir

    def stats(self):
        return {
            "n_files": sum(len(v) for v in self.by_name.values()),
            "n_names": len(self.by_name),
            "n_stems": len(self.by_stem),
        }


def match_cameras(mask_dir, cameras, index=None):
    """给一批相机配 mask,返回 (匹配表, 未匹配表, 歧义表)。

    匹配表每项 = {"img_name", "path", "how"};未匹配/歧义只带 img_name 和原因。
    """
    if index is None:
        index = MaskIndex(mask_dir)
    matched, missing, ambiguous = [], [], []
    for cam in cameras:
        img_name = cam.get("img_name", "")
        path, how = index.find(img_name)
        if path:
            matched.append({"img_name": img_name, "path": path, "how": how})
        elif how.startswith("ambiguous"):
            ambiguous.append({"img_name": img_name, "reason": how})
        else:
            missing.append({"img_name": img_name, "reason": how})
    return matched, missing, ambiguous


def print_match_report(mask_dir, cameras, verbose=True, index=None):
    """匹配情况一览:匹配了多少、怎么匹配的、哪些没匹配上、哪些有歧义。"""
    if index is None:
        index = MaskIndex(mask_dir)
    matched, missing, ambiguous = match_cameras(mask_dir, cameras, index=index)
    if not verbose:
        return matched
    print(f"[-] mask 目录: {mask_dir}")
    print(
        f"[-] 相机 {len(cameras)} 个,匹配到 mask {len(matched)} 个"
        f"(未匹配 {len(missing)},同名歧义 {len(ambiguous)})"
    )
    for m in matched:
        print(f"      [ok:{m['how']}] {m['img_name']}  →  {m['path']}")
    for m in missing:
        print(f"      [缺 mask] {m['img_name']}  ({m['reason']})")
    for m in ambiguous:
        print(
            f"      [同名歧义] {m['img_name']}  ({m['reason']} 个同名文件,"
            f"不猜,跳过这个相机)"
        )
    return matched
