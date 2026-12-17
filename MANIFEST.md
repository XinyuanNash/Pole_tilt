<!--
  这是**原开发环境**里 Tilt/ 目录的来源映射(哪些文件从哪来、哪些没复制)。
  公开仓库里 `src/sam3`、`src/vggt`、`src/gsclean` 是**随仓库附带的代码副本**
  (不含权重、不含大测试集),上游地址与许可见 [THIRD_PARTY.md](THIRD_PARTY.md)。
  与开发机的差别:
    * 上游仓库的 `.git/`(clone 来的历史)在公开副本里**没有**,所以没法 `git diff` 上游;
      需要比对时自己 clone 一份上游,或看 [THIRD_PARTY.md](THIRD_PARTY.md) 里的地址。
    * `src/gsclean/data/` 下的大测试集(cabletest / testbiandianzhan)**没有**跟过来。
    * 本机绝对路径已换成 `/path/to/...` 占位符。
-->

# MANIFEST —— Tilt 副本的来源映射

生成方式:`scripts/sync_from_sources.sh`(只读源目录,幂等,可重复执行)。
本文件记录**哪些文件从哪来**、**哪些没复制**、以及**为什么**。

## 1. 来源 → 目标

| Tilt 路径 | 源路径 | 说明 |
| --- | --- | --- |
| `src/sam3/` | `/path/to/sam3_xy/sam3_xy/sam3/` | SAM3 仓库 + `sam3API/` + `facebook/sam3/` 权重 |
| `src/vggt/` | `/path/to/vggt/` | VGGT-Ω(`vggt-omega/`) + `tools/`(含 `vggt_to_colmap.py`) |
| `src/gsclean/` | `/path/to/3dgs/gsclean/` | 3DGS 杆塔倾斜(清洗 / 拟合 / 线缆净空) |
| `weights/vggt/vggt_omega_1b_512.pt` | → `src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt` | **符号链接**,不重复占磁盘 |
| `weights/sam3/sam3.pt` | → `src/sam3/facebook/sam3/sam3.pt` | **符号链接**,不重复占磁盘 |
| `vendor/plyfile.py` | `3dgs/miniconda3/envs/3dgs/lib/python3.10/site-packages/plyfile.py` | 离线兜底(纯 Python,py3.10 源码在 3.12 下可用) |
| `scripts/run_vggt_npz.py` | **Tilt 新增** | VGGT 无 gradio 推理入口(现在是**客户端**),不改 `demo_gradio.py` |
| `scripts/vggt_core.py` | **Tilt 新增** | VGGT 推理核心 + 客户端/服务端公共件(逻辑从 `run_vggt_npz.py` 搬过来) |
| `scripts/vggt_server.py` | **Tilt 新增** | VGGT 常驻服务:权重只加载一次,UNIX socket 收图推理 |
| `scripts/verify_env.sh` | **Tilt 新增** | 三部分自检 |
| `scripts/cleanup_intermediates.sh` | **Tilt 新增** | 清理 legacy builder 的 `<none>` 中间镜像 |
| `docker/*` | **Tilt 新增** | 镜像 / compose / 入口 |
| `.dockerignore` | **Tilt 新增** | 把 `src/`、`weights/`、`work/` 排除出构建上下文 |
| `src/`, `weights/`, `vendor/` 之外的一切 | — | 原始目录**零改动** |

三个 `.git` 目录(`src/sam3/.git`、`src/sam3/facebook/sam3/.git`、`src/vggt/vggt-omega/.git`)一并复制,
保留本地 fork 的历史,方便后续 `diff` 出改动。`src/sam3/facebook/sam3/.git` 已排除(纯 HF 快照)。

> **镜像不含 `src/`。** `src/` 和 `weights/` 只存在于宿主机磁盘,运行时 bind mount 到 `/tilt/src`。
> 镜像(19.4G)只有底座 + 系统库 + pip 依赖 + `scripts/` + 兼容软链。
> 详见 README §4。

## 2. 排除清单

| 被排除的路径 | 大小 | 理由 |
| --- | --- | --- |
| `sam3/sam3API/output/` | 9.1G | 历史推理结果(掩码/overlay),不是代码也不是权重 |
| `sam3/sam3API/__pycache__/`、`**/__pycache__/` | - | 字节码缓存 |
| `sam3/facebook/sam3/.git/` | 1.6M | HF 模型快照的 git 元数据 |
| `vggt/colmap_out/` | 72K | COLMAP 运行产物 |
| `vggt/demo_src_images/` | 4K | 演示素材 |
| `vggt/vggt-omega/demo_outputs/` | 586M | demo_gradio 的历史输出 |
| `gsclean/out/` | 19M | 清洗运行产物 |
| `gsclean/out_cable/` | 313M | 线缆运行产物 |
| `gsclean/data/cabletest/` | 2.6G | 大测试集(原件仍在源目录) |
| `gsclean/data/testbiandianzhan/` | 750M | 大测试集(原件仍在源目录) |

> `gsclean/data/` 下**保留**了 `test2/`(337M,含 `predictions.npz`)、`pole/`(99M)、`ground/`(99M)、
> `test/`(33M)—— 这些是回归/自检用的小夹具。
> 两个大数据集没复制,需要时直接从源目录挂载或再同步:
> `/path/to/3dgs/gsclean/data/{cabletest,testbiandianzhan}`

## 3. 权重清单

| 文件 | 大小 | SHA256 |
| --- | --- | --- |
| `src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt` | 4.58G | `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934` |
| `src/sam3/facebook/sam3/sam3.pt` | 3.45G | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

校验(完整清单见 [SHA256SUMS](SHA256SUMS)):

```
cd /path/to/Tilt && sha256sum -c SHA256SUMS
```

两份权重与源目录里的原件**逐字节一致**(rsync 复制,已校验)。

## 4. 目录占用

```
src/sam3     3.4G   (其中权重 3.4G)
src/vggt     4.4G   (其中权重 4.6G,代码+示例 0.1G)
src/gsclean  567M   (代码 0.2G,小夹具 0.37G)
weights      16K    (符号链接)
Tilt 合计    8.3G
```

> `/data3` 只剩 ~31G(99% 已用),所以**没有**复制两个大测试集;
> 镜像也**不**打包这 8.3G —— 代码和权重靠 bind mount 进容器(`-v .../Tilt/src:/tilt/src`),
> 镜像只有 19.4G。
