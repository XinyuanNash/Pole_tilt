# pole-tilt —— 杆塔倾斜角计算

用 **SAM3 词表分割 + VGGT-Ω 多视图几何 + 点云拟合**,从几张杆塔照片算出倾斜角。

单任务 5~7 张同一根杆的图 → 端到端约 **2~3 分钟**(8G 显存 / 单卡),角度误差约 **1°**。

---

## 角度口径(先看这个)

| 说法 | 值 | 含义 |
| --- | --- | --- |
| **与地平面的夹角** | 倾斜角本体 | 90° = 完全竖直,0° = 完全躺倒。点云路线(`fit_line --ground_ply`)给出的就是这个 |
| **与竖直方向的夹角** | 对外报的数 | 上面那个角的**补角**。例:倾斜角 85.46° → 对外报 `4.54` |

对外的结果字段是 `tilt_block`,值是**裸数值文本**(`"4.54"`),不带单位。

---

## 快速开始

### 0. 先把权重放好(仓库里没有,7.8G)

| 权重 | 放到 | 大小 | SHA256 |
| --- | --- | --- | --- |
| VGGT-Ω 1B/512 | `src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt` | 4.58G | `c02da418b18bb01d0392598d3f6147366bcde1bb70fd08a5e3bf7925b0667934` |
| SAM3 checkpoint | `src/sam3/facebook/sam3/sam3.pt` | 3.45G | `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e` |

```bash
sha256sum -c SHA256SUMS
```

权重从哪下、许可证是什么,见 **[THIRD_PARTY.md](THIRD_PARTY.md)**。

### 1. 建镜像

```bash
docker build -f docker/Dockerfile.tilt -t tilt:v1 .
```

`Dockerfile.tilt` 里的 `BASE_IMAGE` 默认是占位符,换成你自己的 SAM3 基础镜像
(需要 CUDA 12.8 + Python 3.12.1 + torch 2.9.1+cu128;见 THIRD_PARTY.md)。

### 2. 三条入口,任选

**HTTP API**(FastAPI,默认端口 8012)

```bash
docker run -d --gpus all --ipc=host -p 8012:8012 \
  -v $PWD/src:/tilt/src -v $PWD/scripts:/tilt/scripts -v $PWD/work:/tilt/work \
  tilt:v1 tilt-api
curl -s http://127.0.0.1:8012/api/health | python3 -m json.tool
```

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 状态、`models_ready`、GPU、词表路径 |
| POST | `/api/tilt/jobs` | 提交计算。JSON 给 `images_dir`,multipart 给 `files`(**目录和上传同一个入口**)。**202** 立刻返回 `job_id`;带 `wait_seconds` 就等它跑完;**管线失败 → 500**,响应体只有 `{"detail": "..."}` |
| GET | `/api/tilt/jobs/{job_id}` | 状态/结果/失败原因。`?wait=N` 阻塞等待。**永远 200** |
| POST | `/api/tilt` | 同步跑完整条管线,阻塞到出结果;失败 → **500** |

**命令行**

```bash
docker run --rm --gpus all --ipc=host \
  -v $PWD/src:/tilt/src -v $PWD/data:/tilt/data:ro -v $PWD/work:/tilt/work \
  tilt:v1 python -m tilt_api.cli --images_dir /tilt/data/pole1/images
```

**MQ worker**(接算法平台的 RabbitMQ 协议)

```bash
docker run -d --gpus all --ipc=host \
  -v /etc/algorithm/config.yaml:/etc/algorithm/config.yaml:ro \
  -v $PWD/work:/tilt/work \
  <你的镜像> tilt-worker
```

一次任务给 **5~7 张**图(少了多了都直接回 `FAILED`),结果信封形如:

```json
{"task_id":"...","status":"SUCCESS","latency_ms":162403.7,"error":"",
 "data":{"type":"region","results":[
   {"label":"tilt","confidence":0.0,"shape":"polygon","items":[],
    "attributes":{"tilt_block":"4.54"}}]}}
```

MQ 那条路还需要 **algorithm-sdk**(平台内部提供的 MQ 客户端,不在本仓库里),
按 [THIRD_PARTY.md](THIRD_PARTY.md) 放好再 `scripts/sync_sdk.sh`。

---

## 管线四步

```
图片目录(5~7 张)
   │
   ├─ ① SAM3 词表分割     pole_utility.txt / ground_default.txt → 杆塔掩码 + 地面掩码
   │
   ├─ ② VGGT-Ω 出点云     多视图几何 → 相机位姿 + 深度 → 点云(npz)
   │
   ├─ ③ 点云清洗 ×2        pole 掩码投影出杆塔点云;ground 掩码投影出地面点云
   │
   └─ ④ fit_line 定上方向  用地面点云拟合平面 → 杆轴与该平面的夹角 = 倾斜角
```

第 ④ 步是**点云路线**(`src/gsclean/fit_line.py --ground_ply --ground_inlier_dist 0.02`),
没有另外造一套算法。

### 词表

| 用途 | 文件 | 词 |
| --- | --- | --- |
| 杆塔 | `src/wordlists/pole_utility.txt` | `Utility pole` |
| 地面 | `src/wordlists/ground_default.txt` | `ground` / `land` / `floor` |

> 仓库里一共有 6 份词表,内容分两套:
>
> | 文件 | 词 | 说明 |
> | --- | --- | --- |
> | `src/wordlists/pole_utility.txt` | `Utility pole` | **默认走这个** |
> | `src/wordlists/ground_default.txt` | `ground` / `land` / `floor` | **默认走这个** |
> | `src/wordlists/Utility Pole.txt` | `Utility pole` | 同上,另一份文件名 |
> | `src/wordlists/ground.txt` | `ground` / `land` / `floor` | 同上,另一份文件名 |
> | 根目录 `Utility Pole.txt` | `silver stick` | 另一套口径 |
> | 根目录 `ground.txt` | `sponge` | 另一套口径 |
>
> 根目录那两个(`silver stick` / `sponge`)在杆塔照片上**掩码命中 0 像素**,跑不出角度。
> 六个文件**原样保留**,只是**默认走上面标「默认走这个」的两份**。

---

## 目录结构

```
pole-tilt/
├── src/
│   ├── tilt_api/          ← 本项目:算法主体
│   │   ├── pipeline.py      四步管线(SAM3 → VGGT → 清洗 ×2 → fit_line)
│   │   ├── app.py           FastAPI 服务(端口 8012)
│   │   ├── worker.py        MQ worker(接算法平台)
│   │   ├── jobs.py          job 表 + 单并发调度
│   │   ├── vggt_geom.py     内参换算(含画布补边的坑,见工程日志 §6.9.1)
│   │   └── config.py        词表路径 / SAM3 参数 / 路径常量
│   ├── wordlists/         词表(4 份)
│   ├── sam3/              上游 SAM3 代码(无权重)   ← 见 THIRD_PARTY.md
│   ├── vggt/              上游 VGGT-Ω 代码(无权重) ← 见 THIRD_PARTY.md
│   └── gsclean/           上游 gsclean 代码(无 data/)← 见 THIRD_PARTY.md
├── scripts/               VGGT 常驻服务、CLI、自测、同步脚本
├── docker/                Dockerfile ×4、entrypoint、compose
├── vendor/plyfile.py      离线兜底的 plyfile
├── data/                  13 张测试帧(PNG,无 EXIF)
└── docs/ENGINEERING-LOG.md  完整工程日志(96K,踩坑记录都在这)
```

---

## 许可(**重要**)

本仓库是**混合许可**,不是一个统一的许可证:

| 部分 | 许可 |
| --- | --- |
| `src/tilt_api/`、`scripts/`、`docker/`、`vendor/`、本文档 | 本项目自有许可,见 [LICENSE](LICENSE) |
| `src/sam3/` | Meta **SAM License**(随目录里的 `LICENSE` 文件) |
| `src/vggt/` | **FAIR Noncommercial Research License** —— **非商用**,随目录里的 `LICENSE` 文件 |
| `src/gsclean/` | 上游未附 LICENSE 文件 |

> ⚠️ **因为 VGGT-Ω 是非商用许可,本仓库(含随附的上游代码)只可用于非商业/研究用途。**
> 商用需要单独向 FAIR 取得授权,并替换掉 VGGT 部分。
>
> ⚠️ `src/gsclean/` 的上游代码没有附 LICENSE 文件,再分发授权不明确,
> 商用前请自行确认;必要时删掉该目录并按 [THIRD_PARTY.md](THIRD_PARTY.md) 改成外部依赖。

---

## 已知限制

- **一次必须 5~7 张**同一根杆的图:少于 5 张点云重建不可靠,多于 7 张推理成本不划算。
- 需要 **1 张 GPU(≥8G 显存)**;SAM3 + VGGT 常驻,合计约 8~10G。
- 角度误差主要来自 **VGGT 深度图(约 1°)**,不是掩码 —— 掩码换成别的词表几乎不影响结果。
- VGGT 的世界系锚在**第 1 帧相机**,不是 ENU;竖图要特别注意画布补边(工程日志 §6.9.1)。

## 文档

完整工程日志(所有踩坑、实测数据、修复过程)在
**[docs/ENGINEERING-LOG.md](docs/ENGINEERING-LOG.md)**,建议至少读这几节:

| 章节 | 内容 |
| --- | --- |
| §6.2 | HTTP API 端点与返回体 |
| §6.3.1 | 后端怎么调(约定 / 错误处理) |
| §6.7 | 管线细节:**帧序契约**(整条链路最容易错的地方) |
| §6.7.1 | VGGT 常驻服务(权重只加载一次,28s → 2.3s) |
| §6.9 | 精度:误差到底在哪 |
| §6.11 | MQ worker(接算法平台的完整约定) |
| §7 | 已知耦合 / 坑(接 pipeline 前必读) |
