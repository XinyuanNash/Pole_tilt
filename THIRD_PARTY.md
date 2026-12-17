# 第三方依赖与许可

本仓库是**混合许可**。自己的代码按 [LICENSE](LICENSE)(MIT),随附的上游代码各自保留
上游条款 —— 下面逐项列清楚。

## 1. 组件总表

| 组件 | 仓库内位置 | 来源 | 许可 | 备注 |
| --- | --- | --- | --- | --- |
| **SAM3**(Meta) | `src/sam3/` | <https://github.com/facebookresearch/sam3> | **SAM License**(见 `src/sam3/LICENSE`) | 代码随附,**不含权重**。原仓库的 `.git` 没有带进来 |
| **VGGT-Ω**(Meta) | `src/vggt/vggt-omega/`、`src/vggt/tools/` | <https://github.com/facebookresearch/vggt-omega> | **FAIR Noncommercial Research License**(见 `src/vggt/vggt-omega/LICENSE`)—— **非商用** | 代码随附,**不含权重** |
| **gsclean** | `src/gsclean/` | 上游未在文件里标注来源、也未附 LICENSE(疑为 3DGS 工具链的一部分) | **不明确** | 代码随附,**不含 `data/`**。再分发授权不明,商用前请自行确认 |
| **algorithm-sdk** | 不在仓库里 | 算法平台内部提供的 MQ 客户端 | 内部 | 见 §4 |
| **plyfile** | `vendor/plyfile.py` | PyPI `plyfile` | MIT | 只是离线兜底,环境里装了新版就不需要 |

> ⚠️ **因为 VGGT-Ω 是非商用许可,本仓库(含随附的第三方代码)整体只可用于非商业/研究用途。**
> 商用要单独向 FAIR 取得授权。

## 2. 权重(仓库里没有,共 7.8G)

两个权重都托管在 HuggingFace,**需要先申请访问权限**:

| 权重 | HuggingFace | 放到 | 大小 | SHA256 |
| --- | --- | --- | --- | --- |
| VGGT-Ω 1B/512 | <https://huggingface.co/facebook/VGGT-Omega> → `vggt_omega_1b_512.pt` | `src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt` | 4.58G | `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934` |
| SAM3 checkpoint | <https://huggingface.co/facebook/sam3>(新版 3.1 在 <https://huggingface.co/facebook/sam3.1>) | `src/sam3/facebook/sam3/sam3.pt` | 3.45G | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

申请通过后下载(需要 `huggingface_hub` + 已登录的 token):

```bash
# VGGT-Ω
huggingface-cli download facebook/VGGT-Omega vggt_omega_1b_512.pt \
    --local-dir src/vggt/vggt-omega/weight

# SAM3
huggingface-cli download facebook/sam3 sam3.pt \
    --local-dir src/sam3/facebook/sam3
```

放好后校验:

```bash
sha256sum -c SHA256SUMS
```

> `src/sam3/facebook/sam3/` 里随附的是 **HuggingFace 快照的 tokenizer / config**
> (`config.json`、`tokenizer.json`、`merges.txt` 等),这部分在仓库里,不用再下。
> 上游那个 `model.safetensors` 是个 135 字节的 git-lfs 指针(指向别的权重),
> 没有跟着带进来。

## 3. 基础镜像

`docker/Dockerfile.tilt` 的 `BASE_IMAGE` 默认值是占位符:

```
ARG BASE_IMAGE=your-registry/sam3-base:22.04
```

需要一个带 **SAM3 运行时依赖**的镜像:**CUDA 12.8 + Python 3.12.1 + torch 2.9.1+cu128**
(以及 numpy 1.26 / opencv / fastapi / transformers / timm 等,见
`docker/requirements.tilt.txt` 的说明)。原开发环境用的是内部镜像仓库,这里换成了
你自己镜像仓库里的等价镜像。

## 4. algorithm-sdk(MQ 那条路)

MQ worker 依赖一个**算法平台内部提供**的 Python 包 `algorithm_sdk`(纯 Python,约 110KB),
**不包含在本仓库里**(内部实现,不宜公开)。

要跑 MQ 那条路:

1. 从平台拿到 SDK 源码,放到本仓库旁边的 `algorithm-sdk/` 目录下:

   ```
   <你的工作目录>/
   ├── pole-tilt/          ← 本仓库
   └── algorithm-sdk/      ← SDK 源码(内部)
   ```

2. 同步进 `vendor/algorithm_sdk/`:

   ```bash
   bash scripts/sync_sdk.sh
   ```

   脚本会把 `algorithm-sdk/src/algorithm_sdk/` 拷到 `vendor/algorithm_sdk/`,
   并把版本号写进 `vendor/algorithm_sdk/VERSION`。**改了 SDK 记得重跑这个脚本。**

3. SDK 要求的版本是 **0.6.0**(信封字段顺序 `task_id, status, latency_ms, error, data`,
   `error` 成功时是空字符串)。

## 5. Python 依赖

基础镜像之外还要装的见 `docker/requirements.tilt.txt`。**numpy 必须锁在 1.x**:
VGGT-Ω 要求 `numpy<2`,SAM3 要求 `numpy>=1.26,<2`,基础镜像里的 opencv 也是用
numpy 1.x 编译的(装 open3d 时 pip 会把 numpy 顶到 2.x,会把 `import cv2` 弄崩)。

```bash
pip install -r docker/requirements.tilt.txt
```
