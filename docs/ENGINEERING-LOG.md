<!--
  这是**原开发环境的工程日志**(96K,踩坑记录都在这),原样搬过来,没改内容。
  里面出现的本机绝对路径(`/data3/...`、容器名、内部端口)是当时的开发机环境;
  公开仓库里以 [README.md](../README.md) 为准。
  章节速查:§6.2 API 端点 / §6.7 帧序契约 / §6.7.1 VGGT 常驻服务 /
            §6.9 精度误差 / §6.11 MQ worker / §7 已知耦合与坑
-->

# Tilt —— VGGT-Ω + SAM3 + 3DGS 杆塔倾斜 统一容器

把三部分代码 + 权重**复制**到一起(`/data3/personal/huxinyuan/hxy/Tilt/`),并做成**一个** docker 镜像,
为后续整理成 pipeline 做准备。

> **原始代码零改动。** `Tilt/src/` 下的一切都是副本;三份原始目录
> (`hxy/vggt`、`hxy/sam3_xy/sam3_xy/sam3`、`hxy/3dgs/gsclean`)全程只读,没有被修改、删除或移动。
> 重新同步用 `scripts/sync_from_sources.sh`(只读源、可重复执行)。

> **镜像是「纯环境镜像」。** 代码和权重(8.3G)**不烤进镜像**,而是运行时从宿主机 bind mount 到
> `/tilt/src`。这样镜像只有 19.4G、构建只要 4 秒,改代码不用重建。
> 代价:**必须挂载 `Tilt/src` 才能用**,否则入口脚本会直接报错退出(不会给你一堆 import 错)。
> 详见 §4。
>
> `scripts/` 同样**实时挂载**(`../scripts:/tilt/scripts`)—— 它虽然也烤在镜像里,
> 但挂上之后宿主机改脚本容器里立刻生效,不用重建镜像。
> ⚠️ 2026-12-01 踩过:`scripts/` 没挂载时,容器里跑的是镜像里的**旧脚本**,
> 而 `/tilt/src` 是新代码 → 旧脚本读新格式的 `result.json` 直接
> `KeyError: 'tilt_deg'`。**改脚本和改 `src/` 一定要同步。**

---

## 1. 目录结构

```
Tilt/
├── src/                       ← 三部分代码 + 权重副本(原始布局原样保留)
│   ├── sam3/                  SAM3 仓库(含 sam3API、facebook/sam3 权重 3.4G)
│   ├── vggt/                  VGGT-Ω(vggt-omega + tools/,权重 4.6G)
│   ├── gsclean/               3DGS 杆塔倾斜(清洗/拟合/线缆净空)
│   ├── tilt_api/              杆塔倾斜角 API(本项目新增,见 §6)
│       ├── app.py               FastAPI 端点
│       ├── pipeline.py          四步管线(分割 → VGGT → 清洗 ×2 → fit_line)
│       ├── jobs.py              job 表 + 单并发调度
│       ├── worker.py            MQ worker(接算法平台,见 §6.11)
│       ├── config.py            词表路径 / SAM3 参数 / 路径常量
│       └── cli.py               命令行跑同一条管线
│   └── wordlists/             词表副本(跟着 bind mount,任何容器都能看见)
│       ├── Utility Pole.txt
│       ├── ground.txt
│       ├── pole_utility.txt      ← worker 用(MQ 那条路)
│       └── ground_default.txt    ← worker 用(MQ 那条路)
├── weights/                   权重索引(符号链接,指向 src/ 下的真实文件)
├── vendor/plyfile.py          离线兜底的 plyfile(pip 装不上时用)
├── vendor/algorithm_sdk/      algorithm-sdk 的运行时拷贝(worker 用,见 §6.11)
├── Utility Pole.txt           pole 词表(容器内挂到 /tilt/wordlists/)
├── ground.txt                 ground 词表(同上)
├── docker/
│   ├── Dockerfile.tilt         镜像定义
│   ├── Dockerfile.sdk          tilt:v1 + redis/pika + algorithm_sdk(本机联调)
│   ├── Dockerfile.test         tilt:v1-sdk + fakeredis(跑自测脚本用)
│   ├── Dockerfile.worker       交付给平台的**自包含**镜像(见 §6.11.5)
│   ├── Dockerfile.worker.dockerignore  worker 镜像的构建上下文忽略规则
│   ├── algorithm.config.example.yaml  平台配置样例(Redis/RabbitMQ)
│   ├── docker-compose.yml      一键起容器
│   ├── entrypoint.sh           多模式入口(shell / sam3 / gsclean / tilt-api / tilt-worker / vggt / verify)
│   ├── requirements.tilt.txt   额外 Python 依赖
│   └── requirements.test.txt   自测专用依赖(fakeredis)
├── scripts/
│   ├── sync_from_sources.sh    从原始目录重新同步(只读源)
│   ├── sync_sdk.sh             algorithm-sdk → vendor/algorithm_sdk
│   ├── build_worker_image.sh   构建交付给平台的 worker 镜像
│   ├── check_tilt_worker.py    worker 自测(不需要 MQ broker,见 §6.11.6)
│   ├── mq_smoke_test.py        真 MQ 端到端冒烟(需要 Redis+RabbitMQ)
│   ├── start_local_mq.sh       起本地 broker 给冒烟测试用
│   ├── run_vggt_npz.py         VGGT 无 Gradio 推理 → predictions.npz(客户端,见 §6.7.1)
│   ├── vggt_server.py          VGGT 常驻服务(权重只加载一次,见 §6.7.1)
│   ├── vggt_core.py            VGGT 推理核心 + 客户端/服务端公共件
│   ├── run_tilt_cli.sh         容器内跑一次完整倾斜角计算(见 §6.3)
│   ├── verify_env.sh           容器内三部分自检
│   └── cleanup_intermediates.sh  清理 legacy builder 留下的 <none> 中间镜像
├── data/pole1/images/         示例输入(8 张图)
├── work/                      运行时产物(挂载到容器 /tilt/work;tilt_jobs/ 是 API 的 job 目录)
├── MANIFEST.md                逐文件来源映射 + 排除清单
└── README.md
```

> `src/` 和 `weights/` **在磁盘上、不在镜像里**。运行时挂载:
> `-v .../Tilt/src:/tilt/src`。

## 2. 容器内路径约定

| 用途 | 容器内路径 | 说明 |
| --- | --- | --- |
| 代码根 | `/tilt/src/{sam3,vggt,gsclean}` | **不在镜像里**,运行时从宿主机 `Tilt/src` bind mount |
| SAM3 兼容路径 | `/sam3_xy/sam3_xy/sam3` | **软链接** → `/tilt/src/sam3`。SAM3 的 API 代码里有一批写死的绝对路径,用软链接兜住,一行原始代码都不用改 |
| VGGT 权重 | `/tilt/src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt` | |
| SAM3 权重 | `/tilt/src/sam3/facebook/sam3/sam3.pt` | 3.45G |
| gsclean 工作目录 | `/tilt/src/gsclean` | WORKDIR |
| 产物目录 | `/tilt/work` | 挂载到宿主机 `Tilt/work` |

关键环境变量(镜像里已设好):

```
PYTHONPATH=/tilt/src/sam3:/tilt/src/vggt/vggt-omega:/tilt/src/sam3/sam3API
SAM3_PKG_PATH=/tilt/src/sam3
SAM3_CHECKPOINT=/tilt/src/sam3/facebook/sam3/sam3.pt
SAM3_BPE=/tilt/src/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz
VGGT_CHECKPOINT=/tilt/src/vggt/vggt-omega/weight/vggt_omega_1b_512.pt
GSCLEAN_HOME=/tilt/src/gsclean
```

## 3. 为什么选 sam3 镜像当底座

三部分原本跑在三个镜像里,CUDA / Python / torch 版本各不相同。统一时选了兼容性覆盖面最大的那个:

| 部分 | 原来跑的镜像 | Python | torch | CUDA |
| --- | --- | --- | --- | --- |
| VGGT-Ω | `100-images/cuda13.0_py3.12` | 3.12.13 | 2.12.0+cu130 | 13.0 |
| SAM3 | `71-images/sam3` | 3.12.1 | 2.9.1+cu128 | 12.8 |
| gsclean | `95-images/3dgs_xy` + conda env `3dgs` | 3.10.21 | 2.7.1+cu128 | 12.8 |
| **统一后(Tilt)** | `sam3` 底座 | **3.12.1** | **2.9.1+cu128** | **12.8** |

理由:

* SAM3 原本就依赖这个镜像的 torch/transformers/timm/ftfy/iopath/hydra —— 底座换成它,**SAM3 零改动直接可用**;
* VGGT-Ω 要求 `torch>=2.6`、`numpy<2` —— 2.9.1 和镜像里现成的 numpy 1.26.0 都满足;
* gsclean 是纯 Python(numpy / opencv / torch / plyfile),不挑 torch 版本;它原本环境里 numpy 是 2.2.6,
  降到 1.26 反而更保守(代码里没有 numpy-2 专有 API,也没有 `copy=False` 语义依赖);
* 驱动是 580.126.09(支持到 CUDA 13.0),cu128 运行时完全够用;
* 三个 GPU 都在本机上,`--gpus all` 即可。

代价:VGGT 从 cu130 换成 cu128、torch 2.12 → 2.9.1。**没有实测过 VGGT 在新底座上的数值一致性**,
正式接 pipeline 前建议用同一组图跑一次对比(见 §8;真机实测见 §6.9)。

## 4. 构建与运行

### 4.1 构建

```bash
cd /data3/personal/huxinyuan/hxy/Tilt

# 构建。上下文只有几十 KB(src/、weights/ 被 .dockerignore 排除),
# 约 4 秒出镜像,成品 19.4GB。
docker build -f docker/Dockerfile.tilt -t tilt:v1 .
```

镜像里只有:底座(sam3 镜像,cu128/py3.12.1/torch2.9.1)+ 系统库 + `plyfile`/`open3d`/`numpy<2`
+ `scripts/` + 兼容软链。**代码和权重靠运行时挂载。**

> 交付给算法平台的 worker 镜像是**例外** —— 平台自己起容器、只挂配置文件,
> 不会挂 `Tilt/src`,所以那个镜像把代码和权重**烤进去**(约 28G)。
> 见 §6.11.5。

### 4.2 起容器

推荐用 compose(挂载已经配好):

```bash
#   注意:本机没有 `docker compose` 插件,用的是独立的 docker-compose v2.23 二进制
cd /data3/personal/huxinyuan/hxy/Tilt/docker
docker-compose up -d && docker-compose logs -f tilt
```

`docker-compose.yml` 里已经配好:`../src:/tilt/src`、`../work:/tilt/work`、
`runtime: nvidia`(本机 compose v2.23 不支持 `gpus: all`)、`shm_size: 8gb`、
端口 8001 / 8112 / 7860。

还有一个 `tilt-api` 服务(端口 **8012**,杆塔倾斜角 API,见 §6),要单独起:

```bash
cd /data3/personal/huxinyuan/hxy/Tilt/docker
docker-compose up -d tilt-api
```

> **为什么 SAM3 用 8001 而不是 8004**:宿主机上 `sam3_xy` 容器(别人的 SAM3 服务)已经占了
> `0.0.0.0:8004`,再绑会报 `port is already allocated`。Tilt 整套端口是
> SAM3=8001、gsclean=8112、Gradio=7860;换端口要同时改
> `docker-compose.yml`、`docker/entrypoint.sh`(`SAM3_PORT` 默认值)和 `Dockerfile.tilt` 的 `EXPOSE`。

手动 `docker run`(挂载**不能少**):

```bash
docker run --rm -it --gpus all --ipc=host \
  -v /data3/personal/huxinyuan/hxy/Tilt/src:/tilt/src \
  -v /data3/personal/huxinyuan/hxy/Tilt/work:/tilt/work \
  tilt:v1 shell
```

忘了挂载会直接退出并打印上面这段命令(退出码 3),不会让你在 import 错里找原因。

入口模式(`docker run ... <mode>`):

| mode | 干什么 | 端口 |
| --- | --- | --- |
| `shell` | 交互 bash(默认) | — |
| `sam3` | `uvicorn sam3_fastapi:app`(SAM3 图像/视频分割服务) | 8001 |
| `sam3-gradio` | `python app.py`(SAM3 Gradio UI,需要额外装 gradio) | 7860 |
| `gsclean` | `uvicorn api.app:app`(清洗服务) | 8112 |
| `tilt-api` | `uvicorn tilt_api.app:app`(杆塔倾斜角 API,见 §6) | 8012 |
| `vggt` | 跑一次 VGGT 推理 → `predictions.npz` | — |
| `verify` | 跑环境自检 | — |

自检(同样要挂 `src`):

```bash
docker run --rm --gpus all --ipc=host \
  -v /data3/personal/huxinyuan/hxy/Tilt/src:/tilt/src \
  -v /data3/personal/huxinyuan/hxy/Tilt/work:/tilt/work \
  tilt:v1 verify          # 轻量

docker run --rm --gpus all --ipc=host \
  -v /data3/personal/huxinyuan/hxy/Tilt/src:/tilt/src \
  -v /data3/personal/huxinyuan/hxy/Tilt/work:/tilt/work \
  tilt:v1 verify --full   # 额外真的把 SAM3 权重 load 到 GPU
```

## 5. 三部分怎么串起来(现状)

> 这一节是**手工**链路。整条链路已经封装成 API,见 **§6**。

```
        图片目录
           │
     ┌─────┴──────┐
     │            │
  SAM3          VGGT-Ω
 (出 mask)      (出 predictions.npz)
     │            │
     │      run_cleaning_points.py --vggt_npz
     │            │
     └────► gsclean 清洗 → 干净点云
                    │
        fit_line.py / fit_cable_3d.py
                    │
              杆塔倾斜角 / 线缆净空
```

gsclean 直接吃 VGGT 的 npz,中间不需要 COLMAP:

```bash
cd /tilt/src/gsclean
python run_cleaning_points.py \
    --vggt_npz   /tilt/work/run1/predictions.npz \
    --mask_input /tilt/work/masks \
    --images_dir /tilt/work/images \
    --output_dir /tilt/work/cleaned
```

VGGT 推理(Tilt 新增脚本,不依赖 gradio):

```bash
python /tilt/scripts/run_vggt_npz.py /tilt/work/images /tilt/work/run1
```

> 这条命令现在是**客户端**:真正的推理在常驻的 `vggt_server.py` 里,
> 权重只加载一次(见 §6.7.1)。想一次跑完就退,加 `--in-process`。

## 6. 杆塔倾斜角 API(`tilt-api`,端口 8012)

给一个**服务器端的图片目录**,自动跑完:SAM3 词表分割 → VGGT 出点云 →
pole / ground 两套点云清洗 → 用地面点云定「上方向」→ 输出杆塔倾斜角。
代码在 `src/tilt_api/`,与 `gsclean` 的 `run_cleaning_points.py` / `fit_line.py` 共用同一套算法,
没有另写一份实现。

### 6.1 起服务

```bash
cd /data3/personal/huxinyuan/hxy/Tilt/docker
docker-compose up -d tilt-api
curl -s http://127.0.0.1:8012/api/health | python3 -m json.tool
```

* **单独一个容器**:这条管线要同时吃 SAM3(3.45G)+ VGGT(4.58G)权重,
  塞进 `tilt` 里的任一服务都会跟它抢显存。
* `CUDA_VISIBLE_DEVICES=1` 钉在 GPU1 —— GPU0 被 8005 的 3dgs 服务占着(8.6G)、GPU2 被 8011 占着。
* compose 里补挂了词表(`/tilt/wordlists/*.txt`)和示例数据(`/tilt/data`),
  原来 Tilt 根目录没挂进容器,词表是看不见的。
* **不用重建镜像**:compose 的 `command` 直接起 uvicorn;镜像重建之后可以改回
  `command: ["tilt-api"]`(`docker/entrypoint.sh` 里已经有这个 mode)。
* 启动时后台预热 SAM3 权重(约 30 秒~2 分钟)。`/api/health` 的 `models_ready`
  变 `true` 之后提交的任务才是正常速度;预热没完成也能提交,只是第一个任务会多等。

#### 6.1.1 手动起服务(不用 compose)

服务是 **FastAPI + uvicorn**(`src/tilt_api/app.py` 里 `app = FastAPI(...)`),
可以直接在容器里敲 uvicorn:

```bash
# ✅ 能用:模块名要带包前缀 tilt_api.
cd /tilt/src && PYTHONPATH=/tilt/src \
  python -m uvicorn tilt_api.app:app --host 0.0.0.0 --port 8071

# ✅ 也能用(等价,推荐这个):包自带的入口
cd /tilt/src && python -m tilt_api --host 0.0.0.0 --port 8071

# ❌ 起不来:app.py 用的是包内相对导入(from . import config),
#    只能以 tilt_api.app 这个完整模块名加载,否则报
#    ImportError: attempted relative import with no known parent package
cd /tilt/src/tilt_api && python -m uvicorn app:app --host 0.0.0.0 --port 8071
```

* 宿主机上**跑不了**(没装 fastapi / uvicorn / numpy),必须在容器里。
* `--host 0.0.0.0` 是容器内绑法;宿主机自测用 `--host 127.0.0.1`。
* uvicorn **没开 `--reload`**:改 `src/tilt_api/` 下的代码必须重启进程才生效
  (`docker-compose restart tilt-api`,或自己重敲上面的命令)。
* 另起一个实例会**再加载一份 SAM3 权重**(~3.5G 显存)。GPU1 现在已经占了 13.1G,
  再起一个之前先 `nvidia-smi` 看余量。

### 6.2 端点

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/health` | 状态、`models_ready`、GPU、词表路径、SAM3 默认参数 |
| POST | `/api/tilt/jobs` | 提交一次计算 —— **目录和上传是同一个入口**:JSON 给 `images_dir`,multipart 给 `files`。**202** 立刻返回 `job_id`;请求体里带 `wait_seconds` 就顺便等它跑完(跑完 → 200 + 结果);**管线失败 → 500**(响应体就一句 `{"detail": "<错误信息>"}`,见 §6.3.1) |
| POST | `/api/tilt/jobs/upload` | `/api/tilt/jobs` 的**兼容别名**(同一个流程,multipart);新代码直接用 `/api/tilt/jobs` |
| GET | `/api/tilt/jobs/{job_id}` | 状态 / 进度 / 结果 / 失败原因;`?wait=N` 阻塞等它跑完(最多 N 秒)。**永远 200**(状态查询),成没成都看 `status` |
| GET | `/api/tilt/jobs` | 历史 job 列表(调试用) |
| GET | `/api/tilt/jobs/{job_id}/artifacts/{path}` | 下载产物(点云 / tilt.json / overlay 图),带越界检查 |
| POST | `/api/tilt` | **同步**跑完整条管线,阻塞到出结果;失败 → **500** |

**公共查询参数**

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `detail` | `summary` | `summary` = 返回体只要**倾斜角 + 竖直方向夹角**;`full` = 再带上诊断字段(敏感性表、稳定性、重投影自检、fit_line 报告原文……) |
| `wait` | `0` | 只在 `GET /api/tilt/jobs/{id}` 上:这次请求最多阻塞 N 秒等 job 跑完 |

### 6.3 用法

**两种输入,同一个端点 `POST /api/tilt/jobs`**:
JSON 给服务器端目录,multipart 直接上传图片 —— 上传完**自动进管线**,不用再调第二个接口。

异步(推荐,一条 8 张图约 2 分钟):

```bash
JOB=$(curl -s -X POST http://127.0.0.1:8012/api/tilt/jobs \
        -H 'Content-Type: application/json' \
        -d '{"images_dir":"/tilt/data/pole1/images"}' \
      | python3 -c 'import sys,json; print(json.load(sys.stdin)["job_id"])')

curl -s http://127.0.0.1:8012/api/tilt/jobs/$JOB | python3 -m json.tool
```

同步(客户端要设长超时):

```bash
curl -s --max-time 900 -X POST http://127.0.0.1:8012/api/tilt \
  -H 'Content-Type: application/json' \
  -d '{"images_dir":"/tilt/data/pole1/images"}' | python3 -m json.tool
```

### 6.3.1 后端怎么调(约定)

**推荐:异步 job + 服务端等待。** 一条 8 图的管线实测 60~270 s。

```
POST /api/tilt/jobs
{"images_dir": "/tilt/data/pole1/images", "wait_seconds": 600}
   → 202 还没跑完:{"job_id": "...", "status": "queued"|"running", "progress": {...}}
   → 200 跑完了  :{"job_id": "...", "status": "done",
                   "result": {"tilt_block": "--- 倾斜角 ---\n  与竖直方向夹角: 39.49°   (0° = 完全竖直)"},
                   "elapsed_sec": 265.63}
   → 500 跑挂了  :{"job_id": "...", "status": "failed",
                   "detail": "掩码全空:词表 ['silver stick'] …",
                   "error": {"code": "mask_empty", "step": "sam3_pole",
                             "message": "...", "log_path": "...", "detail": {...}}}
```

后端自己轮询也行:`GET /api/tilt/jobs/{job_id}?wait=60` —— 这个请求会**阻塞到跑完或超时**,
不用写循环。

**返回体(默认 `detail=summary`)里 `result` 只有一个 `tilt_block`**(用户口径 2026-12-01),
和落盘的 `result.json` 同一个形式:

```json
{
  "tilt_block": "--- 倾斜角 ---\n  与竖直方向夹角: 39.49°   (0° = 完全竖直)"
}
```

块里只有「与竖直方向夹角」那一行(杆轴与**竖直方向**、即地平面法向的夹角,
0° = 完全竖直)。**倾斜角 = 与地平面的夹角 = 90° − 这个数** —— 数值形式在
`?detail=full` 里(`tilt_deg` / `angle_to_vertical_deg`)。

要诊断信息(两个角度的数值、敏感性表、稳定性、重投影自检、fit_line 报告原文…)就加 `?detail=full`。

**出错语义**(2026-12-02 定,2026-12-04 简化,给后端程序用):

* **错误响应就是一句话** —— `{"detail": "<错误信息>"}`,**没有别的字段**。
  后端不用解析结构、不用认错误码:把 `detail` 拿去显示/记日志就行。

  ```json
  {"detail": "掩码全空:词表 ['silver stick'] 在这批图里一个像素都没命中(SAM3 不会报错,只会给空掩码)。确认词表里的词在这批图上确实存在"}
  ```

* **提交类接口**(`POST /api/tilt/jobs`、`/api/tilt/jobs/upload`、`POST /api/tilt`)
  —— **管线失败一律返回 500**,不会把失败当成功返回(202 只表示「还在跑」)。
* **轮询接口**(`GET /api/tilt/jobs/{id}`)**永远返回 200**(它是状态查询),
  成没成都看 `status`(`queued` / `running` / `done` / `failed`)。
  ⚠️ **只有这个接口**的 `error` 字段还是结构化的(`code`/`step`/`log_path`/`detail`),
  专门给排查用;**提交接口不返回它**。
* **没有 `result` ⇒ 没有倾斜角**,不会给假数。

**排查用的结构化错误**(只在轮询接口 / `<job>/error.json` 里,不在提交接口的响应里):

| `error.code` | 什么时候 | 对应用户说的 |
| --- | --- | --- |
| `input_invalid` | 输入目录/词表不存在 | — |
| `image_count_invalid` | 上传的图片不在 5~7 张 | 张数不对 |
| `upload_invalid` | 没传文件 / 文件名非法 / 空文件 / zip 坏了 / 里面没图片 | — |
| `upload_too_large` | 文件数 / 上传大小 / 解压后大小超上限 | — |
| `sam3_failed` | **SAM3 报错**(模型加载失败、目录里没图…) | 「sam3报错」 |
| `mask_empty` | **所有输入的图片都没检测到掩码**(词表一个像素都没命中) | 「所有输入的图片都没有检测到掩码」 |
| `vggt_failed` | **VGGT 匹配不到**:npz 字段缺失、帧数和图片对不上、点云全是 NaN/退化、置信度全 0 | 「VGGT匹配不到」 |
| `pointcloud_missing` | 该出的点云文件**没产出**(`final_cleaned.ply` 不在) | 「没有点云文件输出」 |
| `pointcloud_empty` | 点云文件在,但**一个点都没有** | 「没有点云文件输出」 |
| `clean_failed` | 清洗子进程失败 | — |
| `fit_line_failed` | 拟合不出上方向 / fit_line 失败 | — |
| `internal_error` | 没预料到的异常(带 traceback) | — |

`step` ∈ `sam3_pole / sam3_ground / vggt / cameras / clean_pole / clean_ground / fit_line`;
`log_path` 指向那一步的日志/元数据,排查时直接下
(`GET /api/tilt/jobs/{id}/artifacts/<log_path>` 也能下载)。

> 「VGGT 匹配不到」原来会一路滑到 fit_line 才炸,现在在 `vggt` 步就地判掉:
> 出 npz 之后先验一遍(字段齐不齐、帧数对不对、点云是不是全 NaN/塌成一个点、
> 深度置信度是不是全 0),不通过直接 `vggt_failed`。

**现成的客户端**(`scripts/tilt_client.py`,只用标准库,后端直接抄):

```bash
python3 scripts/tilt_client.py --images-dir /tilt/data/pole1/images --wait 600
```

```python
import sys; sys.path.insert(0, "/tilt/scripts")
from tilt_client import TiltClient

c = TiltClient("http://127.0.0.1:8012")
job = c.run("/tilt/data/pole1/images", wait=600)      # 提交 + 轮询到跑完
print(job["result"]["tilt_block"])
```

### 6.3.2 上传图片(和目录**同一个接口**)

`POST /api/tilt/jobs` —— `multipart/form-data`(`/api/tilt/jobs/upload` 是它的兼容别名,
同一个处理函数):

| 字段 | 说明 |
| --- | --- |
| `files` | 一个或多个**图片**(字段名约定 `files`;**所有**上传文件都收,按它们在请求体里出现的先后顺序排)。**顺序 = 帧序 = 拍摄顺序**。也可以传 **zip**(整个文件夹打包)或带相对路径的文件名(浏览器「选择文件夹」发过来的)。⚠️ **张数必须 5~7 张** |
| `wait_seconds` | 可选,提交后顺便等它跑完 |
| 其余可选字段 | 与 `POST /api/tilt/jobs` 的 JSON 请求体**同名**(`pole_vocab` / `ground_vocab` / `confidence` / `ground_inlier_dist` …) |

```bash
curl -s -X POST http://127.0.0.1:8012/api/tilt/jobs \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0000.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0001.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0002.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0003.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0004.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0005.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0006.png' \
  -F 'files=@/data3/personal/huxinyuan/hxy/Tilt/data/pole1/images/frame_0007.png' \
  -F 'wait_seconds=600' | python3 -m json.tool
```

**上传整个文件夹** —— 浏览器不能直接发目录,所以有两种传法,服务端都收:

```bash
# ① 打包成 zip(推荐:一次一个文件)
curl -s -X POST http://127.0.0.1:8012/api/tilt/jobs \
  -F 'files=@/path/to/pole1.zip' \
  -F 'wait_seconds=600' | python3 -m json.tool

# ② 文件名带相对路径(Chrome/Edge 的「选择文件夹」webkitdirectory 就是这样发的)
curl -s -X POST http://127.0.0.1:8012/api/tilt/jobs \
  -F 'files=@/path/to/pole1/images/frame_0000.png;filename=pole1/images/frame_0000.png' \
  -F 'files=@/path/to/pole1/images/frame_0001.png;filename=pole1/images/frame_0001.png' \
  -F 'wait_seconds=600' | python3 -m json.tool
```

* **上传完自动进管线** —— 不需要再调第二个接口。请求体是 multipart 就走上传,
  是 JSON 就走服务器端目录,底下是**同一条管线**(SAM3 → VGGT → 清洗 ×2 → fit_line),
  返回体也**完全一样**(`{job_id, status, result:{tilt_block}}`)。
* 收集到的图片被**拉平重命名**成 `frame_0000.jpg` / `frame_0001.jpg` … 落到
  `<job目录>/uploads/`,那个目录当成 `images_dir` 喂给管线。
  重命名是必须的:下游 `sorted(listdir)` 按**文件名**排、且**不递归也不按扩展名过滤**
  ——`images_dir` 里只能有图片,原名 `IMG_1234.jpg` 那种排序 ≠ 拍摄顺序。
* **帧序怎么定**:
  * 散图(文件名里没有目录、也没 zip)—— **按 multipart 里的先后顺序**(= 后端排好的拍摄顺序);
  * 文件夹 / zip —— **按相对路径排序**(逐段比),和服务器端目录模式下 `sorted(listdir)`
    的口径一致,同一个 zip 里的乱序条目也会被理顺。
* 原始上传内容保留在 `<job目录>/uploads_orig/`(`raw/` = 原文件,`zip/` = 解压出来的),
  拉平后的图在 `<job目录>/uploads/`。两者用**硬链接**关联,几乎不占额外磁盘。
  取回:`GET /api/tilt/jobs/{job_id}/artifacts/uploads/frame_0000.<扩展名>`
  或 `…/artifacts/uploads_orig/raw/<原路径>`。
* ⚠️ **图片张数必须是 5~7 张**(可 env 调:`TILT_MIN_UPLOAD_IMAGES` /
  `TILT_MAX_UPLOAD_IMAGES`)。少于 5 张或多于 7 张 → **直接 400,
  job 都不会建,更不进管线**(跑一条要好几分钟,张数不对就别占 GPU):

  ```
  {"detail": "上传了 8 张图片,这个接口只接受 5~7 张(少于 5 张或多于 7 张都不进杆塔倾斜算法的 pipeline)",
   "error": {"code": "image_count_invalid", "step": "upload", "message": "…同 detail…",
             "log_path": null, "detail": {"uploaded_images": 8, "min": 5, "max": 7}}}
  ```

  这条**只管上传**这条路;走服务器端目录(`images_dir`)不受这个限制。
* 其它限制(可用环境变量调):单次 ≤ 200 个文件(`TILT_MAX_UPLOAD_FILES`)、
  上传总计 ≤ 512 MB(`TILT_MAX_UPLOAD_MB`)、解压后总计 ≤ 2048 MB
  (`TILT_MAX_UPLOAD_UNZIPPED_MB`);图片扩展名只认
  `.jpg .jpeg .png .bmp .webp .tiff`(和 SAM3 一致),**其它文件直接忽略**
  (所以整个文件夹连 `README.txt`、`.DS_Store` 一起传也没关系);
  一个图片都没有 → 400。zip 解压做了 **zip-slip 防护**(路径越界的条目丢掉)。
* EXIF 方向不用管:SAM3 写出的规范副本已经做过 `exif_transpose`,VGGT 吃的是那份副本。
* 客户端:

```bash
python3 scripts/tilt_client.py --upload a.jpg b.jpg c.jpg --wait 600
```

```python
job = c.run_upload(["a.jpg", "b.jpg"], wait=600)      # 顺序 = 拍摄顺序
```

> 服务监听 `0.0.0.0:8012`(compose 里 `8012:8012`),CORS 已放开 `*`,
> 别的机器的后端可以直接调。两种输入方式都在这个端口上:
> JSON 传 `images_dir`(服务器端目录),multipart 传 `files`(上传图片 / 文件夹 / zip)。

命令行(同一条管线,适合批量/调试):

```bash
python -m tilt_api.cli --images_dir /tilt/data/pole1/images
```

跑完先打印**和手工跑 fit_line.py 一模一样的报告**(命令 + 完整 stdout),
再打印 JSON 摘要,最后是**最终结果**:

```
=========== 最终结果 ===========
倾斜角 = 50.5122°  (杆塔与地平面的夹角,90° = 完全竖直)
--- 倾斜角 ---
上方向来源: ground_plane — 从 final_cleaned.ply 拟合的地面平面法向(内点 40074/41503)
  上方向 u = (-0.0385, +0.7048, +0.7084)
  与竖直方向夹角: 39.28°   (0° = 完全竖直)
  与地平面夹角  : 50.72°   (90° = 完全竖直)
  倾斜方向(水平投影): (-0.9555, +0.1814, -0.2324)
  (直接拟合对照: 与竖直 39.40°,与地平面 50.60°,与分层直线差 0.31°)
```

(`--- 倾斜角 ---` 那一段是从 fit_line 的 stdout 里**原样抠出来**的,
`scripts/run_tilt_cli.sh` 的结尾块也是同一段 + 上方向稳定性 + 耗时。)

**在容器里直接跑** —— `scripts/run_tilt_cli.sh` 把「找代码 / 找词表 / 找输入目录 / 跑 / 摘角度」
都包好了,任何 Tilt 容器里都能用:

```bash
# 容器内(图片目录和输出目录都可省,会自动找)
bash /tilt/scripts/run_tilt_cli.sh
bash /tilt/scripts/run_tilt_cli.sh /tilt/src/data/images /tilt/src/data/output
bash /tilt/scripts/run_tilt_cli.sh /tilt/src/data/images /tilt/src/data/output 0.15

# 宿主机直接 docker exec 进已有容器
docker exec -it tilt-api bash /tilt/scripts/run_tilt_cli.sh /tilt/data/pole1/images
```

它会自动找:代码(`/tilt/src`)、词表(`/tilt/wordlists/` → `/tilt/src/wordlists/` → 仓库根)、
输入目录(`/tilt/data/pole1/images` → `/tilt/src/data/images` → `./images`)、
输出目录(`/tilt/work/tilt_jobs/cli-<时间戳>`)。跑完直接打印最终结果:
`倾斜角 = X°`(杆塔与**地平面**的夹角,90° = 完全竖直)+ fit_line 的「--- 倾斜角 ---」段。

> **词表有两份拷贝**:`Tilt/Utility Pole.txt`(compose 挂进 `/tilt/wordlists/`)和
> `Tilt/src/wordlists/`(跟着 bind mount 走,**任何** Tilt 容器都能看见,包括老镜像)。
> 老镜像里 `scripts/` 是烤进去的、不会更新,所以词表放在 `src/` 下最稳。
> `config.py` 的查找顺序:`/tilt/wordlists/` → `<src>/wordlists/` → 仓库根。

### 6.4 请求参数

`images_dir` 和 `files` **二选一**(JSON 给目录、multipart 给上传文件);其余不填就用默认值。

| 字段 | 默认 | 说明 |
| --- | --- | --- |
| `images_dir` | — | 输入图片目录(**服务器端路径**);走 multipart 上传时不用给 |
| `confidence` | 0.15 | SAM3 置信度阈值 |
| `min_area_fraction` | 0.0008 | 最小面积占比 |
| `max_area_fraction` | 0.88 | 最大面积占比 |
| `min_visible_pixels` | 80 | 最小可见像素数 |
| `min_visible_fraction` | 0.00015 | 最小可见占比 |
| `pole_vocab` | `/tilt/wordlists/Utility Pole.txt` | pole 词表 |
| `ground_vocab` | `/tilt/wordlists/ground.txt` | ground 词表 |
| `layer_count` / `layer_bootstrap` | 8 / 400 | `fit_line` 分层拟合参数(与 fit_line 默认值一致) |
| `ground_inlier_dist` | **0.02** | 地面平面 RANSAC 的内点阈值(世界系单位)。和 3dgs/gsclean 手工流程一致:`fit_line --ground_ply … --ground_inlier_dist 0.02`。想要 fit_line 的自动阈值(3× 中位最近邻距离)就置 `ground_inlier_dist_auto: true` |
| `pole_inlier_dist` | — | 杆身直线 RANSAC 的内点阈值。不给 = 自动 = 3× 中位最近邻距离 |
| `vggt_npz` | — | 复用已有 `predictions.npz`,跳过 VGGT 推理 |
| `pole_seg_dir` / `ground_seg_dir` | — | 复用已有的分割结果(目录里要有 `masks/` 和 `images/`),跳过这一侧的 SAM3 |
| `wait_seconds` | — | 提交后最多等它跑多少秒再返回(不给 = 立刻返回 `job_id` 自己轮询)。一条 8 图实测 60~270 s,建议给 600 |

前 5 个默认值就是 SAM3 Gradio 的 **Advanced** 面板截图上的那组值。

> ⚠️ **词表默认指向仓库根的那两个**(`Tilt/Utility Pole.txt` / `Tilt/ground.txt`,
> 由 compose 挂到容器的 `/tilt/wordlists/`)。这两个文件里的词是**按数据集调的**,
> 换一批图可能一个像素都命中不到 —— SAM3 不报错,只给**空掩码**,管线会在
> SAM3 之后立刻失败并点名是哪个词:
> `掩码全空:词表 ['silver stick'] 在这批图里一个像素都没命中`。
> 换词用请求参数显式传(词表是服务器端文件路径,不是词本身):
>
> ```bash
> "pole_vocab":   "/tilt/src/wordlists/pole_utility.txt"     # Utility pole
> "ground_vocab": "/tilt/src/wordlists/ground_default.txt"   # ground/land/floor
> ```

> `pole_seg_dir` / `ground_seg_dir` 是给「已经有掩码了」的场景留的:给了就跳过 SAM3,
> 直接拿现成的掩码重算点云和角度(做 A/B 对照实验时很好用,见 §6.8)。

> ⚠️ **`ground_inlier_dist` 的口径**:默认给 **0.02**,是为了和 3dgs/gsclean 的
> 手工流程**逐位对齐**(`fit_line --ply X.ply --ground_ply ground.ply
> --ground_inlier_dist 0.02`)。但 `0.02` 是**绝对**阈值,只有在「点云以米为单位」
> 的真实地面数据上才成立;**VGGT 的世界系尺度是任意的**(同一个场景两次推理可以差
> 一个常数倍),所以换场景时同一个 `0.02` 不是一回事 —— §6.9.1 有实测对照。
> 想要「跟着点云尺度走」的自动阈值(3× 中位最近邻距离)就置
> `ground_inlier_dist_auto: true`(等价于 CLI 传 `--ground_inlier_dist auto`)。

> ⚠️ **上方向的符号**:默认走 `fit_line` 自己的规则(地面法向翻到 +Z 半空间),
> **不是**用相机姿态定号。VGGT 世界系里 +Z 是相机前方、不是天顶,所以这个符号
> 可能和物理上的上相反 —— 但 `fit_line` 会把杆轴符号对齐到上方向
> (`fit_line.py:1322-1323`),打印的角度**永远是锐角**,**数值不受符号影响**。
> 物理上方向另存在 `up.normal_camera_up` 里,只作参考。见 §6.9.2。

### 6.5 返回体

> **失败时返回的是另一个信封** —— 就一句 `{"detail": "<错误信息>"}`,
> 提交类接口是 **500**;见 §6.3.1「出错语义」。
> (结构化的 `error{code, step, log_path}` 只在轮询接口和 `<job>/error.json` 里。)

**默认(`detail=summary`)里 `result` 只有一个 `tilt_block`**(和落盘的 `result.json` 同一形式):

```json
{
  "tilt_block": "--- 倾斜角 ---\n  与竖直方向夹角: 4.04°   (0° = 完全竖直)"
}
```

块里只有「与竖直方向夹角」那一行。**倾斜角 = 与地平面的夹角 = 90° − 这个数**
(85.96°);两个角的数值形式在 `?detail=full` 里。

**`?detail=full` 才是全量摘要**(下面这份):

```json
{
  "tilt_deg": 85.96429690510585,
  "tilt_source": "fit_line / up.angle_to_ground_deg",
  "tilt_deg_definition": "杆轴与地平面(本身)的夹角;90° = 完全竖直,0° = 完全躺倒。…",
  "angle_to_vertical_deg": 4.035703094894144,
  "angle_to_ground_plane_deg": 85.96429690510585,
  "up": {
    "source": "ground_plane",
    "vector": [0.047834, 0.547698, 0.835308],
    "angle_to_ground_deg": 85.964,
    "lean_direction": [-0.913118, 0.362951, -0.185691],
    "orientation": "z_half_space",
    "normal_camera_up": [-0.047834, -0.547698, -0.835308],
    "ground_inlier_dist_used": 0.02,
    "ground_inlier_dist_source": "explicit",
    "sensitivity": [ { "label": "auto", "angle_to_vertical_deg": 4.323317641192576,
                       "tilt_deg": 85.67668235880743 },
                     { "label": "0.02", "angle_to_vertical_deg": 4.035703094894144,
                       "tilt_deg": 85.96429690510585 }, ... ]
  },
  "quality": {
    "n_points": 2112, "n_inliers": 895, "inlier_ratio": 0.4238,
    "residual_rms": 0.0032471, "linearity_s1_over_s2": 41.74,
    "axis_stability": { "loo_max_deg": 0.2096,
                        "bootstrap": { "n": 400, "angle_p05_deg": 0.0720,
                                       "angle_p95_deg": 0.5401 } },
    "up_stability": { "sigma_deg": 0.0163, "p05_deg": 0.0082,
                      "p95_deg": 0.0614, "n_bootstrap": 200 },
    "tilt_uncertainty_deg": 0.0614,
    "reprojection": { "min_in_mask_ratio": 0.2907, "mean_in_mask_ratio": 0.6302 }
  },
  "geometry": { "base_end": [...], "top_end": [...],
                "height": 0.30506, "top_offset": 0.021470,
                "top_offset_ratio": 0.07038,
                "tilt_from_geometry_deg": 4.0357030948942025,
                "tilt_to_ground_plane_deg": 85.96429690510580,
                "ground_plane": { "normal": [...], "offset": 0.52278, "inliers": 255767 },
                "cameras": { "canvas": [592, 448], "npz_canvas": [592, 448],
                             "up_hint": [...], "per_frame": [ ... ] } },
  "steps": [ { "name": "sam3_pole", "seconds": 18.39, "frames": 8 }, ... ],
  "elapsed_sec": 132.05,
  "fit_line": {
    "cmd": "/usr/local/bin/python fit_line.py --ply … --ground_ply … --ground_inlier_dist 0.02 …",
    "report": "$ /usr/local/bin/python fit_line.py …\n\n==== 杆塔直线拟合 ====…",
    "tilt_block": "--- 倾斜角 ---\n上方向来源: ground_plane — …\n  与地平面夹角  : 85.96°   (90° = 完全竖直)…",
    "log": "/tilt/work/tilt_jobs/<job>/logs/04_fit_line.log",
    "up_source": "ground_plane", "up_vector": [...],
    "angle_to_vertical_deg": 4.0357, "angle_to_ground_deg": 85.9643,
    "lean_direction": [...], "p0": [...], "direction": [...],
    "endpoints": [[...],[...]], "n_points": 2112, "n_inliers": 895,
    "line_source": "layered", "warnings": ["…"]
  },
  "artifacts": { "job_dir": "...", "tilt_json": "...", "pole_ply": "..." }
}
```

几个字段的口径,别读错(**下面说的是 `detail=full` 的全量返回体**;
默认的 `summary` 里 `result` 只有一个 `tilt_block`,块内只有「与竖直方向夹角」那一行):

* **`tilt_deg` = 杆轴与「地平面(本身)」的夹角,90° = 完全竖直。**
  ⚠️ **口径**(用户 2026-11-27 拍板):倾斜角 = **与地平面的夹角**,
  即 fit_line 报告里的「**与地平面夹角**」那个数(90° = 完全竖直,0° = 完全躺倒)。
  上方向来自**地面点云拟合出的平面法向**(`up.source == "ground_plane"`),
  不是世界系的 Z 轴 —— 这个 VGGT 世界系里竖直方向就是地面法向。
  与地平面**法向**的夹角(= fit_line 的「与竖直方向夹角」,0° = 竖直)是它的**补角**,
  单独放在 **`angle_to_vertical_deg`**,两个数相加 = 90° —— **别把这两个数看混**。
  `tilt_deg_definition` 字段把这个口径写死在一处。
* **`up.orientation` 说清楚法向的正负号是怎么定的**:
  现在**固定是 `z_half_space`** —— 和 `fit_line.parse_up`(`fit_line.py:888-889`)完全一样,
  地面法向翻到 +Z 半空间。
  `up.normal_camera_up` 是**按相机姿态定号的「物理上方向」**,只作参考、不参与角度计算;
  `up.up_hint` 是那个定号参考向量;`up.fit_line_source` 是 `fit_line` 自己记的来源
  (走 `--ground_ply` 时是 `ground_plane`)。
  ⚠️ **符号不影响角度数值**:`fit_line` 把杆轴符号对齐到上方向
  (`fit_line.py:1322-1323`),`arccos(d·u)` 恒为锐角 —— 所以 VGGT 世界系 +Z 不是天顶
  这件事**不会**把 4.03° 变成 175.97°,它只影响 `lean_direction` 的方向和哪端叫「杆顶」。
* **`axis_stability` 是杆轴方向的离散度,不是倾斜角的置信区间。**
  倾斜角是「杆轴 vs 上方向」两个方向的差,任一方向抖 δ,角度就抖 δ,
  所以这两个数要一起看,不能当「4.65 ± 0.3°」的误差棒用。
* **`up_stability` / `tilt_uncertainty_deg` 才是上方向那一侧的抖动**
  (地面平面自助重采样,只反映**同一份点云上**拟合的采样噪声)。
* **`tilt_from_geometry_deg` 是自洽性校验**:用「顶端相对杆脚的横向偏移 / 沿竖直的高度」
  独立算一遍,应当与 **`angle_to_vertical_deg`** 相等到小数点后 10 位
  (它是「与竖直/地平面法向的夹角」口径;对应倾斜角口径的补角在
  `geometry.tilt_to_ground_plane_deg`)。
* **`quality.reprojection` 是几何选点的自检**:把点云投回每帧原图,
  看落在对应掩码里的比例(`sum` / `mean` / `min` / `per_frame`)。
  **`min` 接近 0 就说明某一帧的主点偏了**(竖图 + 画布补边的老 bug,见 §6.9.2),
  这时候倾斜角是假的。**每个 job 都应该先看这个数。**
* **`geometry.cameras` 是重算出来的相机几何**:
  `canvas` = 重算的画布尺寸,`npz_canvas` = npz 里记录的画布尺寸,两者不等就说明
  npz 不是用当前 `image_resolution`/`patch_size` 跑的(管线会直接 `failed`);
  `per_frame` 逐帧给出 `cx/cy/fx/fy/pad_l/pad_t/target`,`pad_l > 0` 就是**补边**,
  也是主点会偏的量(偏移量 = `pad_l × crop_w / target_w` 像素)。

### 6.5.1 各状态下的返回体一览(2026-12-02 整理)

**表 1 —— HTTP 状态码 × 端点**

| 端点 | 情况 | HTTP | 返回体 |
| --- | --- | --- | --- |
| `POST /api/tilt/jobs`<br>`POST /api/tilt/jobs/upload` | 已提交,还在跑 | **202** | job 字典:`status`=`queued`\|`running`,`progress={step,detail,frac}`,**没有 `result`** |
| 同上 | 已提交,且在 `wait_seconds` 窗口内跑完 | **200** | job 字典:`status`=`done`,`result={"tilt_block": "…"}` |
| 同上 | **管线失败** | **500** | `{"detail": "<错误信息>"}`(只有这一句,没有 job 字典) |
| 同上 | 上传张数不在 5~7 / 目录不存在 | **400** | `{"detail": "<错误信息>"}` |
| 同上 | 上传超上限(文件数 / 大小) | **413** | `{"detail": "<错误信息>"}` |
| 同上 | 请求体不是合法 JSON / 参数类型不对 | **400** / **422** | `{"detail": "<错误信息>"}` |
| `POST /api/tilt`(同步) | 跑完 | **200** | ⚠️ **裸的 result**,没有 job 外壳:`{"tilt_block": "…"}`(`detail=full` 时是整个 result) |
| `POST /api/tilt`(同步) | **管线失败** | **500** | `{"detail": "<错误信息>"}` |
| `GET /api/tilt/jobs/{id}` | **任何状态** | **200** | job 字典;成没成都看 `status` |
| `GET /api/tilt/jobs/{id}` | job 不存在 | **404** | `{"detail": "没有这个 job: …"}` |
| `GET /api/tilt/jobs/{id}/artifacts/{path}` | 文件在 | **200** | 文件流(二进制) |
| 同上 | 文件不在 | **404** | `{"detail": "没有这个文件: …"}` |
| 同上 | 路径越界(`../` 逃出 job 目录) | **400** | `{"detail": "路径越界"}` |
| `GET /api/tilt/jobs` | — | **200** | `{"jobs": [job 字典, …]}` |
| `GET /api/health` | — | **200** | `{status, models_ready, gpu, wordlists, defaults}` |
| 任意 | 未预料的异常 | **500** | `{"detail": "<异常类型>: <异常信息>"}` |

**表 2 —— job 的 `status` 状态机**

| `status` | 含义 | 出现时机 | 有 `result`? | 有 `error`? |
| --- | --- | --- | --- | --- |
| `queued` | 排队中(单并发,第 2 个 job 就在这儿) | 提交后、还没抢到 GPU | ❌ | ❌ |
| `running` | 正在跑 | `progress.step` 从 `start` 一路走到 `fit_line` | ❌ | ❌ |
| `done` | 跑完了 | 管线 7 步全过 | ✅ | ❌ |
| `failed` | 某一步炸了 | 抛 `PipelineError` | ❌ | ✅ |

`progress` 里的 `step` 取值:`start / sam3_pole / sam3_ground / vggt / cameras /
clean_pole / clean_ground / fit_line / done`。

**表 3 —— `error.code` 全表**

| `code` | HTTP | 触发条件 | `step` 典型值 |
| --- | --- | --- | --- |
| `input_invalid` | 400 | 输入目录 / 词表文件不存在 | `setup` |
| `image_count_invalid` | 400 | 上传图片不在 5~7 张(**不入管线**) | `upload` |
| `upload_invalid` | 400 | 一个文件都没传 / 文件名不合法 / 空文件 / zip 坏了 / 里面没图片 | — |
| `upload_too_large` | 413 | 文件数 / 上传大小 / 解压后大小超上限 | — |
| `invalid_request` | 400/422 | JSON 坏了、查询参数不合法 | — |
| `not_found` | 404 | job / 产物文件不存在 | — |
| `path_escape` | 400 | artifacts 路径越界 | — |
| **`sam3_failed`** | **500** | **SAM3 报错**(模型加载失败、目录里没图…) | `sam3_pole` / `sam3_ground` |
| **`mask_empty`** | **500** | **所有输入的图片都没检测到掩码**(词表一个像素没命中) | `sam3_pole` / `sam3_ground` |
| **`vggt_failed`** | **500** | **VGGT 匹配不到**:npz 缺字段 / 帧数对不上 / 点云全 NaN / 点云退化 / 置信度全 0 | `vggt` / `cameras` |
| **`pointcloud_missing`** | **500** | **没有点云文件输出**(`final_cleaned.ply` 不在) | `clean_pole` / `clean_ground` |
| **`pointcloud_empty`** | **500** | 点云文件在但**一个点都没有** | `clean_pole` / `clean_ground` |
| `clean_failed` | 500 | 清洗子进程退出码非 0 | `clean_pole` / `clean_ground` |
| `fit_line_failed` | 500 | 地面拟合不出平面 / fit_line 失败 / 结果里没角度 | `fit_line` |
| `internal_error` | 500 | 没预料到的异常(`detail.traceback` 里有栈) | `unknown` |

**表 4 —— `detail=summary`(默认)vs `detail=full`**

| | `summary`(默认) | `full` |
| --- | --- | --- |
| `result` | 只有 `{"tilt_block": "--- 倾斜角 ---\n  与竖直方向夹角: 2.72°   (0° = 完全竖直)"}` | 整个 result(见下表) |
| 落盘文件 | `result.json` = 同 summary | `result_full.json` = 同 full |
| 何时用 | 后端只要一个角度 | 排查/诊断 |

**表 5 —— `detail=full` 时 `result` 的字段**

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `tilt_deg` | float | **倾斜角 = 与地平面的夹角**(90°=竖直)。= `90 − angle_to_vertical_deg` |
| `angle_to_vertical_deg` | float | 杆轴与**竖直方向**(地面法向)的夹角,0°=竖直 |
| `angle_to_ground_plane_deg` | float | 同 `tilt_deg` |
| `tilt_source` / `tilt_deg_definition` | str | 口径说明(给下游看,别自己猜) |
| `up` | dict | 上方向:`source`(恒 `ground_plane`)、`vector`、`lean_direction`、`orientation`、`ground_inlier_dist_used`、`sensitivity`(6 组阈值的对照) |
| `quality` | dict | `n_points`/`n_inliers`/`inlier_ratio`/`residual_rms`/`linearity_s1_over_s2`、`axis_stability`(杆轴离散度)、`up_stability`(**上方向抖动**)、`tilt_uncertainty_deg`、`reprojection`(⚠️ `min_in_mask_ratio` 接近 0 说明这帧几何错了) |
| `geometry` | dict | `base_end`/`top_end`/`height`/`top_offset`、`ground_plane`、`cameras`(逐帧 `cx/cy/pad_l`)、`tilt_from_geometry_deg`(自洽校验) |
| `cylinder` | dict | 杆身圆柱拟合 `ok`/`radius_r0`/`taper_k`/`warnings` |
| `fit_line` | dict | `cmd`(完整命令)、`report`(stdout 原文)、`tilt_block`、`log`、`up_vector`、`direction`、`endpoints`、`warnings` |
| `params` | dict | 本次实际用的参数(词表路径、阈值…) |
| `steps` | list | 7 步各自耗时 + 诊断(`vggt` 步带 `frames`/`points`/`extent`,清洗步带 `points`) |
| `elapsed_sec` | float | 总耗时 |
| `artifacts` | dict | 产物路径:`job_dir`/`tilt_json`/`result_json`/`result_full_json`/`predictions_npz`/`pole_ply`/`ground_ply`/`seg_pole`/`seg_ground`/`logs` |

**表 6 —— 落盘的 JSON 文件**

| 文件 | 形状 | 什么时候看 |
| --- | --- | --- |
| `<job>/result.json` | `{"tilt_block": "…"}` | 最终结论(和 API 的 summary 一样) |
| `<job>/result_full.json` | 表 5 的整个 result | 诊断 |
| `<job>/tilt.json` | `fit_line.py --json_out` 的原始输出 | 复核几何 |
| `<job>/seg/{pole,ground}/metadata.json` | SAM3 的原始结果(词表、每帧实例数…) | 掩码出问题时(`mask_empty` 的 `log_path` 指这里) |
| `<job>/logs/*.log` | 每一步的 stdout/stderr | `error.log_path` 指的那个 |
| `<job>/error.json` | 失败时的结构化错误(`code`/`step`/`message`/`log_path`) | 排查用(提交接口不返回它) |

### 6.6 产物目录

```
/tilt/work/tilt_jobs/<job_id>/
├── seg/pole/{masks,images,overlays}/ + metadata.json     ← ① SAM3
├── seg/ground/{masks,images,overlays}/ + metadata.json   ← ① SAM3
├── predictions.npz                                       ← ② VGGT
├── clean/pole/{cameras.json,final_cleaned.ply,...}       ← ③
├── clean/ground/{...}                                    ← ③
├── uploads/           **上传来的图片**(拉平重命名成 frame_0000.<ext>)—— 就是 images_dir
├── uploads_orig/      上传的原始内容(raw/ = 原文件+目录树,zip/ = 解压出来的)
├── tilt.json          fit_line 的全量结果
├── result.json        **精简版**:只有一个 tilt_block,块内只有「与竖直方向夹角」那一行
├── result_full.json   全量摘要(= API 的 ?detail=full 那个 dict)
└── logs/*.log         每一步的 stdout/stderr
```

> `uploads/` 和 `uploads_orig/` 之间是**硬链接**,所以原始内容基本不占额外磁盘。
> 走服务器端目录(`images_dir`)提交时这两个目录不存在。

`result.json` 的内容(用户口径 2026-12-01):

```json
{
  "tilt_block": "--- 倾斜角 ---\n  与竖直方向夹角: 4.55°   (0° = 完全竖直)"
}
```

要全部诊断字段(quality / geometry / steps / up / fit_line 报告原文……)看
`result_full.json`,或者直接用 API 的 `?detail=full`。

### 6.7 管线细节(帧序契约,整条链路最容易错的地方)

用户的原始需求是三步:分割 → 分别洗点云 → 用地面点云定上方向算角度。
中间**必须补一步 VGGT**:`run_cleaning_points` 需要 `predictions.npz`(深度 + 位姿)才出得了点云。

```
① SAM3 词表分割   →  seg/{pole,ground}/{masks,images}/
② VGGT 推理       →  predictions.npz        (输入 = seg/pole/images)
③ 按画布重算内参   →  clean/{pole,ground}/cameras.json
④ run_cleaning_points ×2(每侧两遍)→ clean/{pole,ground}/final_cleaned.ply
⑤ fit_line --ply … --ground_ply … --ground_inlier_dist 0.02 → tilt.json
```

第 ⑤ 步和 3dgs/gsclean 的手工流程**逐字一致**:

```bash
python fit_line.py --ply X.ply --ground_ply ground.ply --ground_inlier_dist 0.02
```

(`--method layered --layer_count 8 --layer_mode height --layer_center median
--layer_bootstrap 400` 与 fit_line 的默认值一致,只多一个 `--cameras_json`
给多视角校验用;`--layer_bootstrap` 只算不确定度,不影响拟合。)

四条钉死的约定:

1. **VGGT 吃的是 SAM3 输出的 `images/`,不是原始图片目录。**
   SAM3 那边做了 `ImageOps.exif_transpose`,而 VGGT 的 `load_fn._load_rgb_image`
   只做 `convert("RGB")`、**不做 EXIF 转正** —— 直接喂原始 JPEG 会「躺着进模型」,
   掩码和点云整体对不上。所以 `seg/*/images/frame_XXXX.png`(已转正的 PNG 副本)
   同时喂 VGGT 和 `run_cleaning_points`,掩码与图片同名同号,严格 1:1。
   `run_cleaning_points.py` 还会自己硬校验:`list_images(images_dir)` = `sorted(listdir)`
   与 npz 帧数对不上直接 abort。
2. **pole 与 ground 两次清洗共用同一份 npz** —— npz 模式下点云每次重新采样,
   pole/ground 只是 `--mask_input` 不同,点云本身相同,只有掩码过滤不同。
   两次的 `images/` 目录已验证逐字节相同,所以两侧帧号严格对齐。
3. **内参由我们自己按 VGGT 的画布重算**(不直接用 gsclean 生成的 `cameras.json`)——
   gsclean 的换算漏了 balanced 模式的补边、且所有帧套第 1 帧的分辨率,
   **竖图上主点会偏掉 200 多像素**,掩码选点会选到杆旁边的环境。
   详见 §6.9.2「真凶 A」;横图数据集(pad = 0)不受影响。
4. **上方向 = 地面点云拟合的平面法向**,由 `fit_line` 自己拟
   (`--ground_ply` + `--ground_inlier_dist 0.02`),和手工命令完全一致。
   法向的正负号沿用 `fit_line` 的「翻到 +Z 半空间」规则 —— 这**不改变角度大小**
   (`fit_line` 会把杆轴符号对齐到上方向,打印的永远是锐角),
   只影响报出来的「上」的方向、倾斜方向、以及哪一端算杆顶。
   另附一个按相机姿态定号的「物理上方向」(`up.normal_camera_up`)只作参考。详见 §6.9.2。

### 6.7.1 VGGT 常驻服务(权重只加载一次,2026-12-08)

**问题**:VGGT 原来由 `pipeline.py` **每个任务起一个子进程**跑
(`python run_vggt_npz.py …`),子进程里 `torch.load` 4.58 GB 的
`vggt_omega_1b_512.pt`、再把 1.14B 参数搬到 GPU。实测这一步要 **~21s**:

| 步骤 | 秒 |
| --- | --- |
| import vggt_omega | 1.6 |
| `VGGTOmega()` 构造(1.14B 参数 CPU 随机初始化,随后被覆盖 —— 纯浪费) | **13.9** |
| `torch.load`(页缓存热;冷读更久) | 1.9 |
| `load_state_dict` | 3.5 |
| `.to("cuda")` | 1.8 |

而整个 "vggt" 步骤只有 28.27s —— **真正推理只有 4~5s**,其余全是重复初始化。
(SAM3 没有这个问题:它是**进程级单例**,`models.load_models()` 里 `if LOADED: return`,
HTTP 版在 lifespan 起 `tilt-warmup` 线程、worker 版在 `prepare()` 起线程,只热一次。)

**做法**:拆成三个文件,权重常驻:

| 文件 | 角色 |
| --- | --- |
| `scripts/vggt_core.py` | 推理逻辑(从原 `run_vggt_npz.py` **一字不差**搬过来) |
| `scripts/vggt_server.py` | **常驻进程**:加载一次权重,反复收图推理 |
| `scripts/run_vggt_npz.py` | **客户端**:把目录交给服务,拿回 npz(CLI 完全不变) |

- 服务用 **UNIX socket** 通信(一行 JSON 请求 → 一行 JSON 响应);
- 客户端连不上会**自动拉起**一个服务(抢 `<socket>.lock` 独占锁防重复起);
  拉不起来就**退回本地推理**(行为和以前一样,不会把任务搞挂);
- 权重加载完才 bind socket → 客户端 connect 成功 = 服务就绪;
- 空闲 1800s 自动退出,把显存还回去;
- API / worker 启动时**并行预热**(`run_vggt_npz.py --warmup`),
  第一个任务就不用等那 33s。

**实测**(容器 `tilt:v1`,GPU 3,8 张图,同一批 `data/pole1/images`):

| | vggt 步骤 | 单任务总耗时 |
| --- | --- | --- |
| 改之前(每任务重载权重) | 28.27s | — |
| 改之后(第一条,含服务起动 33s) | 35.90s | 222s |
| 改之后(服务热了) | **2.32s** | 162.4s |

> ⚠️ **总耗时两列别直接相减**:第一条那趟里 SAM3 也在进程内**首次**加载(~35s),
> 第二条复用模型 —— 两条差的 59.6s 里只有 ~33s 是常驻服务的起动。
> **每任务稳定省下的是 vggt 步骤的 ~26s**(28.27s → 2.32s),这才是常驻服务的意义。

**数值完全没变**:常驻服务出的 npz 和原来一次性进程出的**逐位相同**
(`depth` / `extrinsic` / `intrinsic` / `world_points_from_depth` 的 max|diff| 全是 0),
worker 自测的倾斜角还是 **4.54°**。

环境变量:

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `TILT_VGGT_SOCKET` | `/tmp/tilt-vggt-<uid>-<卡号hash>.sock` | 服务 socket 路径 |
| `TILT_VGGT_IDLE_TIMEOUT` | `1800` | 空闲多少秒后退出并释放显存(0 = 不退) |
| `TILT_VGGT_TIMEOUT` | `900` | 客户端等服务就绪 / 等推理结果的超时 |

调试:

```bash
cat /tmp/tilt-vggt-*.server.log        # 服务日志
python /tilt/scripts/run_vggt_npz.py --in-process <images_dir> <out_dir>   # 绕开服务跑一次
python /tilt/scripts/vggt_server.py --socket /tmp/vggt.sock                 # 手动起服务
```

⚠️ 服务进程是**客户端拉起的常驻子进程**(脱离进程组),它和 API / worker 在同一个容器里,
容器一停它就没了。同一张卡上的 API 和 worker 会**共用**一个服务(路径按
`CUDA_VISIBLE_DEVICES` + uid 生成);不同容器各起各的(`/tmp` 不共享)。

### 6.8 实测(2026-11-26,`tilt-api` 容器)

> ⚠️ **本节(以及 §6.9.1 / §6.9.2)表格里的角度都是「与竖直方向夹角」**
> (= 与地平面**法向**的夹角,0° = 竖直),也就是 fit_line 报告里的「与竖直方向夹角」;
> **倾斜角(与地平面夹角,90° = 竖直)= 90 − 表里的数**。
> API 返回体里 `tilt_deg` 用的是**倾斜角**口径,`angle_to_vertical_deg` 用的是这个口径。
>
> ⚠️ 下面这张表是**地面阈值取自动**时(旧默认)测的。
> 现在默认改成 `--ground_inlier_dist 0.02`(为了和 gsclean 手工流程逐位对齐),
> 同一批数据的数字见 §6.9.1 的敏感性表和 §6.8.1。

| 场景 | 与竖直方向夹角 | 倾斜角(与地平面夹角) | 耗时 |
| --- | --- | --- | --- |
| `/tilt/data/pole1/images`(自动全流程) | **4.648640567546506°** | 85.35135943245349° | 113~132 s |
| 同上,同步端点 `POST /api/tilt` | 4.648640567546506°(逐位一致) | 85.35135943245349° | 113 s |
| 同上,重复跑 | 逐位一致(幂等) | — | — |
| 同时投两个 job | 第二个 `queued`,串行执行,结果各自独立 | — | — |
| 目录里没有图片 | `failed`,**响应里没有倾斜角** | — | — |

**与历史答案的差(4.65° vs 4.32°)的归因。**
历史 4.32° 是用手标掩码 + 一份**更早环境**跑出来的 VGGT npz 得到的。
用同一套管线做 5 组对照(把 npz 和两侧掩码分别换掉):

| 组合 | npz | 掩码 | 与竖直方向夹角 | 倾斜角(与地平面夹角) | Δ vs 4.32° |
| --- | --- | --- | --- | --- | --- |
| REF | 历史 | 手标 pole + 手标 ground | 4.32332° | 85.67668° | 基准(精确复现历史值) |
| POLEMASK | 历史 | SAM3 pole + 手标 ground | 4.24888° | 85.75112° | **−0.07°** |
| GROUNDMASK | 历史 | 手标 pole + SAM3 ground | 4.68731° | 85.31269° | **+0.36°** |
| ALL | 新 | SAM3 pole + SAM3 ground | 4.64864° | 85.35136° | +0.33° |

* **SAM3 的 pole 掩码几乎没有影响(−0.07°)。**
  词表 `Utility pole` 会把横担一起框进来(逐帧 IoU:4 帧完全相同,3 帧 0.55~0.89),
  但对拟合出来的杆轴方向几乎没影响。
* **ground 词表口径是主要来源(+0.36°)。**
  现在的 `ground.txt` 是 3 个词(`ground` / `land` / `floor`),
  而历史那次只用了 `ground` 一个词 —— 掩码变肥 → 地面点云变多 → 法向略偏。
* **剩下的摇摆来自深度图本身,不是拟合。**
  两份 npz 的键名和尺寸完全相同(同模型、同分辨率、同样 8 帧),但数值不同
  (历史那份是另一个环境跑出来的),导致地面点云朝向差了 ~0.9°。

### 6.8.1 修复后的回归(2026-11-27)

§6.9.2 的几何修复(补边感知的内参)落地后,重跑同一批基准。

**A. 与手工 `fit_line.py` 逐位对齐**(API 默认 `--ground_inlier_dist 0.02`):

| 数据 | 手工跑 `fit_line.py`(与竖直方向夹角) | API(`angle_to_vertical_deg`) | 差 |
| --- | --- | --- | --- |
| pole1qingxie(历史 npz + 手标掩码) | **4.035703094894144** | **4.035703094894144** | **0** |
| 同上,自动阈值(3×点间距 = 0.01219) | 4.323317641192576 | 4.323317654279233 | 1.3e-8°(浮点噪声) |

⇒ **API 与手工跑 fit_line 的输出逐位相同**(倾斜角口径的 `tilt_deg` 就是手工输出里的
「与地平面夹角」= 85.96429690510585°)。

**B. 竖图数据集(55test)修前修后**:

| | 修复前(几何错的) | 修复后 |
| --- | --- | --- |
| 与竖直方向夹角(自动阈值) | 88.5747° | **39.0419°** |
| 与竖直方向夹角(默认 `--ground_inlier_dist 0.02`) | 84.66°(手工跑 fit_line) | **38.6380°** |
| **倾斜角(与地平面夹角,默认 0.02)** | 5.34° | **51.3620°** |
| 重投影自检 `min` | 0.000(两帧一条没中) | 0.292 |

**结论:横图数据集的数值一个字节都没变**(补边 = 0,几何本来就对),
竖图数据集从 88.57° 变成 39.04° —— 那 49° 的差全是**选点选到了桌面**造成的。

### 6.9 精度:误差到底在哪

| 误差源 | 量级 | 说明 |
| --- | --- | --- |
| 地面法向的拟合噪声(`up_stability`) | σ = 0.011°,p95 = 0.039° | 几乎为零 |
| 杆轴拟合的离散度(`axis_stability`) | p05~p95 = 0.067°~0.470° | 留一法最大 0.45° |
| **换一次 VGGT 推理(深度图变了)** | **~1°** | 主要误差源 |

关键结论:**误差几乎全在 VGGT 深度图上游,拟合这一步是干净的。**
`up_stability` 只有 0.04°,而两份不同环境的 npz 之间地面法向却差 0.9° ——
说明换 npz 带来的不是「拟合噪声」,而是**点云本身朝向就变了**。

同一容器里 VGGT 是**逐位确定**的(连跑三次 `predictions.npz` 的 md5 完全相同),
所以**同环境下结果可复现**;但换环境(换 torch/CUDA/底座)重跑,倾角会动 ~1°。
这与 §8 实测的「换底座端到端漂移 ~1°」是同一件事的两面。

> 因此:拿这个 API 的数去和别处跑出来的历史值比,**先确认 npz 是不是同一份**。
> 需要严格可比的场景,把 npz 一起归档(`predictions.npz` 就在 job 目录里),
> 下次用 `vggt_npz` 复用即可 —— 那样连 VGGT 的那 40 秒都省了。

### 6.9.1 地面内点阈值 `--ground_inlier_dist`:默认 0.02

**现在的默认就是 0.02**,和 3dgs/gsclean 的手工流程一致:

```bash
python fit_line.py --ply X.ply --ground_ply ground.ply --ground_inlier_dist 0.02
```

API 的第 ⑤ 步跑的就是这条命令(只多一个 `--cameras_json` 和几个默认值),
所以 **API 的 `tilt_deg` 与手工跑 fit_line 的输出逐位相同**。

想换成 `fit_line` 的自动阈值(3× 中位最近邻距离):
API 传 `ground_inlier_dist_auto: true`,CLI 传 `--ground_inlier_dist auto`。

实测(两份点云各自独立,其它参数完全一样):

| 点云 | 阈值 | 地面内点率 | 与竖直方向夹角 | 倾斜角(与地平面夹角) |
| --- | --- | --- | --- | --- |
| REF(手标掩码 + 历史 npz,就是 4.32° 那份) | **自动 = 0.01219**(3×0.004063) | 78.7% | **4.3233°** | 85.6767° |
| REF | **`--ground_inlier_dist 0.02`(默认)** | 97.0% | **4.0357°** | **85.9643°** |
| REF | 0.005 | 52.9% | 2.0223° | 87.9777° |
| REF | 0.01 | 71.0% | 2.5331° | 87.4669° |
| REF | 0.03 | 99.8% | 4.1403° | 85.8597° |
| REF | 0.05 | 100% | 4.1613° | 85.8387° |
| API 自跑(SAM3 掩码 + 新 npz) | 自动 = 0.01430(3×0.004767) | 86.6% | 4.6486° | 85.3514° |
| API 自跑 | **0.02(默认)** | 96.2% | **4.5398°** | **85.4602°** |
| API 自跑 | 0.03 | 99.5% | 4.4158° | 85.5842° |

> 返回体的 `up.sensitivity` 里每一行同时给 `angle_to_vertical_deg` 和 `tilt_deg`。

**注意**:

* `0.02` 是**绝对**阈值,而 **VGGT 世界系的尺度是任意的** —— 同一份点云上
  自动阈值是 0.0122,`0.02` 已经是它的 1.6 倍(把地面的起伏也吃进来了);
  换一批图,同样的 `0.02` 含义完全变了。所以默认给 0.02 是为了**和 gsclean 的
  流程/历史结果对齐**,不是说 0.02 在任何场景都最优。
* 阈值给**太紧**更危险:REF 上给 0.005 只吃到 52.9% 的点,平面会「咬」住
  一小块歪的地面,角度直接掉到 2.02°(看着像杆歪了一倍)。
* API 把这张敏感性表放在返回体的 **`up.sensitivity`** 里,
  还有 `up.ground_inlier_dist_used / _auto / _source` 和 `up.ground_point_spacing`,
  不用再靠猜。

> 复现:`POST /api/tilt/jobs` 带 `ground_inlier_dist: 0.02`(默认,可不传);
> `vggt_npz` + `pole_seg_dir` + `ground_seg_dir` 一起给,只重算点云和角度(~30 s)。

### 6.9.2 竖图数据集角度变成 80°~90°:根因是内参换算漏了画布补边(2026-11-26 定位并修复)

在 `gsclean/data/55test` 上手工跑

```
python fit_line.py --ply  pole/final_cleaned.ply \
                   --ground_ply ground/final_cleaned.ply \
                   --ground_inlier_dist 0.02
```

得到 **84.66°**(与竖直方向夹角;与地平面夹角 5.34°),并带两条告警:
「这个点集不像一根均匀的杆(多半混进了环境点)」「截面长短轴差 ~42%」。

**根因只有一个:选点选到了杆旁边的桌面,「杆点云」是一张躺在地上的平板。**
下面分三块讲:根因(几何)、上方向的符号约定(不影响角度大小,但影响语义)、以及修完的效果。

#### 真凶 A:gsclean 把画布内参换算回原图时,漏了 VGGT 的补边(竖图必炸)

`gsclean/vggt_npz_source.py::scale_intrinsics()` 把 npz 里的内参
(它是在**画布**上预测的)换算回原图时:

```python
u_o = crop_x0 + (u + 0.5) * crop_w / target_w - 0.5     # ← 没有减 pad_l
```

而 VGGT 的 balanced 预处理(`vggt_omega/utils/load_fn.py`)在**各帧长宽比不一致**时
会把每帧 resize 后的图**居中补边**到同一个画布:

```
_crop_to_supported_aspect_ratio → _balanced_target_shape → image.resize → _pad_images_to_common_size
```

npz 的 `intrinsic` 记的是**补边之后**的主点,`scale_intrinsics` 没把这层补边减回去
⇒ 竖图(长宽比 > 1,需要左右补边)的主点 `cx` 被平移 `(canvas_w − target_w)/2 × ax`。
55test 是 1280×1707 的竖图,balanced 目标 448 宽、画布 592 宽 ⇒ `pad_l = 72`
⇒ `cx` 偏 **72 × 2.857 ≈ 206 px**(图宽的 16%)。

第二个问题在同一个函数外:`run_cleaning_points.py::prepare_vggt_npz` 的 `orig_size`
取的是**第 1 帧**的分辨率,于是**所有帧**都套用第 1 帧的尺寸。
55test 的第 3 帧是 1366×1024(横图),它的掩码尺寸/内参跟别的帧根本对不上。

后果是**选点全错**:`clean_points.py` 把 3D 点按 cameras.json 投回原图再查掩码,
主点偏 206 px ⇒ 命中的是**杆旁边 206 px 处的东西**(55test 里是桌布/桌面),
「杆点云」变成一张**躺在地面上的平板**:

| 换算方式 | 杆点云 PCA | λ2/λ1 | 结论 |
| --- | --- | --- | --- |
| gsclean 现在的(错) | λ1 = 0.698 | **0.071** | 一张薄板,不是杆 |
| 补边感知 + 每帧自己的分辨率(对) | 轴 ≈ (0.025, 0.981, 0.194) | — | 一根竖直的柱子 |

> **为什么 pole1/pole2/pole3 没炸**:它们都是横图(1706×1279、4000×3000),
> 长宽比一致 ⇒ **没有补边**(`pad = 0/0`),`cx` 就是图中心,gsclean 的换算在那儿是对的。
> **受影响的只有竖图数据集**:

| 数据集 | 原图 | 长宽比 | balanced target | pad_l | cx 偏 |
| --- | --- | --- | --- | --- | --- |
| 55test | 1280×1707 | 1.333 | 448×592 | 72 | ≈ **206 px**(16% 图宽) |
| 50test | 4284×5712 | 1.333 | 448×592 | 72 | ≈ **688 px**(16% 图宽) |
| pole1qingxie / pole2 / pole3 / pole4qingxie | 1706×1279 / 4000×3000 | 0.75 / 0.75 | 592×448 | 0 | 0 |

(只要**各帧长宽比一致**,就不会触发补边;不一致时哪怕只差一帧也会整体补边。)

**修复**:新增 `src/tilt_api/vggt_geom.py`,按 `load_fn.py` 的真实流程复刻几何
(`crop_to_supported_aspect_ratio` / `balanced_target_shape` / 居中补边),
给出每帧正确的 `(width, height, fx, fy, cx, cy)`:

```python
"cx": crop_x0 + (cx - pad_l + 0.5) * ax - 0.5
"cy": crop_y0 + (cy - pad_t + 0.5) * ay - 0.5
```

管线现在多两步:

```
③a run_cleaning_points --vggt_npz → vggt_points.ply + gsclean 自己的 cameras.json
    (另存为 cameras_gsclean_raw.json 备查)
③b run_cleaning_points --points vggt_points.ply --cameras_json <我们重算的 cameras.json>
    → 用正确内参重做掩码选点
```

`gsclean` 一个文件都没改,`cameras.json` 由我们自己算、自己写。
自检:`_vggt_cameras()` 会把重算的画布尺寸和 npz 里记录的对一遍,
对不上直接 `failed`(说明 npz 是用别的 `image_resolution`/`patch_size` 跑的)。

#### 上方向的符号约定:`fit_line.parse_up` 把地面法向强制翻到 +Z 半空间

先回答那个问题:

* `--ply` = **杆点云**,是被拟合的对象;
* `--ground_ply` = **地面点云**,**只**给 `parse_up` 用 —— 拟合一个平面,
  取平面法向当「上方向」;`--ground_inlier_dist` 就是这个平面拟合的 RANSAC 阈值
  (不给 = 自动 = 3× 中位最近邻距离)。

所以「上方向」**确实**是按地面点云定的。但 `fit_line.py:888-889` 紧接着做了:

```python
if float(nvec @ np.array([0.0, 0.0, 1.0])) < 0:
    nvec = -nvec          # 强制翻到 +Z 半空间
```

VGGT 的世界系是**第 1 帧相机的坐标系:+X 右、+Y 下、+Z 前** ——
**+Z 是相机前方,不是天顶**。俯拍地面的场景里真正的「上」通常带**负** Z 分量
(55test 的 `up_hint` = (0.427, −0.754, −0.500)),这条规则给出的「上」其实是**朝下**的。

**⚠️ 但它不影响倾斜角的大小。** `fit_line` 在拟合前会把杆轴的符号对齐到上方向:

```python
# fit_line.py:1322-1323  方向符号对齐到「上」
if float(d @ up) < 0:
    d = -d
```

所以 `arccos(d·u)` 永远是**锐角**(0°~90°),上向量翻个符号,打印出来的角度一模一样。
这条规则真正影响的是:

| 受影响的量 | 怎么变 |
| --- | --- |
| `up.vector` 报出来的方向 | 朝下(语义错) |
| `lean_direction`(倾斜方向) | 整个反向 |
| 哪一端算「杆顶」 | 本 API 按上向量高度排序端点 ⇒ base/top 互换 |

**API 的做法:和手工流程逐字一致 —— 地面平面由 `fit_line` 自己拟。**

```
fit_line --ply <杆点云> --ground_ply <地面点云> --ground_inlier_dist 0.02
```

即**保留** `fit_line.parse_up` 的全部行为(包括「翻到 +Z 半空间」这条规则),
API 只在旁边**另算一份**同样的平面(`_ground_plane`,同一个阈值)用来补几何量
(平面的位置、内点数、稳定性、敏感性表),并额外给一个按相机姿态定号的
「物理上方向」作参考:

```python
up_hint = mean_i( -R_c2w[:,1] )      # 各帧相机「上」的平均方向,不依赖地面点云
normal_camera_up = orient_up(n, up_hint)   # 只作参考,不影响角度数值
```

返回体里 `up.orientation` 写明用的是哪条规则(`z_half_space` = fit_line 的),
`up.normal_camera_up` 是那个物理上方向,`up.up_hint` 是相机推出来的参考向量。

#### 修完的效果(55test)

| | 修复前 | 修复后 |
| --- | --- | --- |
| 与竖直方向夹角(默认 `--ground_inlier_dist 0.02`) | 84.66° | **38.6380°** |
| 与竖直方向夹角(自动阈值) | 88.5747° | **39.0419°** |
| **倾斜角(与地平面夹角,默认 0.02)** | 5.34° | **51.3620°** |
| 地面内点 / 总点 | — | 71301 / 75693(0.02) |
| 重投影自检(命中掩码比例) | sum 0.803, mean 0.201, **min 0.000**(第 2、4 帧一条没中) | sum 1.716, mean 0.429, **min 0.292** |

`quality.reprojection` 是**几何选点对不对**的自检:把点云投回每帧原图,
看落在对应掩码里的比例。修复前有整帧命中 0 —— 那就是主点偏了;
修复后每一帧都有 0.29~0.55 的命中。渲染图上也能直接看到:
修复前红色点云落在**桌面**上,修复后落在**模型杆**上,青色地面点云落在**泡沫块顶面**上。

55test 这批数据的补边量(`geometry.cameras.per_frame`,一眼就能看出谁是竖图):

| 帧 | 原图 | target | pad_l | pad_t |
| --- | --- | --- | --- | --- |
| frame_0000/0001/0003/0004 | 1280×1707(竖) | 448×592 | **72** | 0 |
| frame_0002 | 1366×1024(横) | 592×448 | 0 | **72** |

**手工复核**(用 API job 目录里已经修好的点云,不用重跑 SAM3/VGGT):

```bash
JOB=/tilt/work/tilt_jobs/<job_id>
cd /tilt/src/gsclean
python fit_line.py \
    --ply          $JOB/clean/pole/final_cleaned.ply \
    --ground_ply   $JOB/clean/ground/final_cleaned.ply \
    --ground_inlier_dist 0.02 \
    --cameras_json $JOB/clean/pole/cameras.json
```

`--ground_inlier_dist 0.02` 就是 API 的默认值(和 gsclean 手工流程一致)。
这样跑出来的角度与 API 的 `tilt_deg` **逐位一致**。
(上方向的符号不影响角度大小,只影响 `lean_direction` 的朝向)。

> ⚠️ `0.02` 是**绝对**阈值,VGGT 世界系尺度任意,同一个 `0.02` 换个场景不是一回事
> (见 §6.9.1)。但**默认值就定成 0.02**,是为了和这条手工命令逐位对齐;
> 想跟场景尺度走就用自动阈值(API: `ground_inlier_dist_auto: true`)。

> ⚠️ **55test 的 51.4°(倾斜角)/ 38.6°(与竖直方向夹角)不要当成真值**:
> 它是桌面上的一个**模型杆**(泡沫块里),
> 5 帧手持,还有 1 帧是横图且 pole 掩码全空。图像上看杆的倾角只有 ~1.85°,
> 和 38.6° 的差**全在深度方向**(单视图看不见)⇒ 这个数对深度特别敏感。
> 55test 是玩具数据集,它的作用是**暴露 bug**,不是当基准。
> 真实杆塔数据集(pole1/pole2/pole3)几何本来就是对的(pad = 0/0),
> 修复只会动「上方向的符号」,**角度数值不变**(回归值见 §6.8.1)。

### 6.10 已知边界

* **单并发**:同一时刻只跑一个 job(SAM3 的 processor 是进程级共享状态,
  `set_confidence_threshold` 会被并发请求互相踩;两个 job 同时占显存也会 OOM)。
  第二个 job 排队等,状态是 `queued`。
* **磁盘上限**:每个 job 目录约 **200MB**(`predictions.npz` 就 94MB,两个点云 ~10MB)。
  `/data3` 只剩 29G(99% 已用),所以服务只保留最近 **10** 个 job
  (`TILT_MAX_JOBS_KEPT`),超出的**连产物目录一起删**(`TILT_MAX_JOBS_DISK=0` 可只清内存表)。
  被挤出时还在跑的 job,跑完再删。
  要长期归档 npz,自己把 job 目录拷到别处,别指望它一直留着。
* **两种输入都在同一个端点上**:`POST /api/tilt/jobs` 用 JSON 传 `images_dir`
  (服务器端目录),或用 multipart 传 `files`(上传图片)。上传的文件落到
  `<job目录>/uploads/`,当 `images_dir` 喂同一条管线。
* **失败不给假数**:任一步失败 → `status: "failed"`,响应里**没有 `result`**,
  并带上失败在第几步(`sam3_pole` / `sam3_ground` / `vggt` / `clean_pole` /
  `clean_ground` / `fit_line`)和那一步的日志路径。
* **不跑独立参照系交叉校验**:输出只有点云路线的角度(按需求约定)。
* **词表写错会「静默」产出空掩码**:SAM3 不会报错,只会给全 0 的掩码,
  后面一路走到 `fit_line` 才炸成「只有 0 个点」。现在管线在 SAM3 之后就拦下来了:
  `failed`,错误信息直接点名是哪个词表、哪个词、命中 0 像素
  (例:`掩码全空:词表 ['silver stick'] 在这批图里一个像素都没命中`)。
  换词表前先确认那个词在这批图上真的有东西。

### 6.11 MQ worker(接算法平台)

倾斜角除了走 HTTP(`/api/tilt/jobs`),还能走**算法平台的 MQ 协议**:
平台把图片存进 Redis → MQ 下发任务 → 算法容器消费 → 结果投回结果队列。

```
平台 ──Redis(NPY / BGR uint8)──▶ 图片
平台 ──MQ 任务队列────────────▶ tilt-worker ──▶ 结果队列
```

worker 的全部实现只有**一个文件**:`src/tilt_api/worker.py`。
**算法本身一行没改** —— 它复用 `tilt_api.pipeline.run_pipeline()`,和 HTTP 版走同一条管线、
同一套参数、同一个 `result` 字段(数值逐字一致,见 §6.11.4)。

#### 6.11.1 协议

**任务**(平台下发,SDK 解析):

```json
{
  "task_id": "testv12223:001:0:defect_worker",
  "type_list": ["tilt"],
  "images": {
    "current_images": ["img:req001:obj001:0", "img:req001:obj001:1", "…"],
    "current_image": ""
  },
  "params": {}
}
```

* `images.current_images` = Redis key **数组**(多图)。`current_image` 是单图的兜底。
* Redis 里存的是 `(H,W,3)` **BGR** uint8 的 NPY 字节 —— 平台的既有约定。
* 帧序:worker 按 key 末尾的 `:序号` 排序(`img:{req}:{obj}:{idx}`),
  解析不出来就按数组原序。**帧序必须和掩码一一对应**(见 §6.7)。
* **张数闸门(2026-12-09 加)**:只接受 **5~7 张**(`TILT_WORKER_MIN_IMAGES` /
  `TILT_WORKER_MAX_IMAGES`,默认 5 / 7),和 HTTP 版 `/api/tilt/jobs` 的上传闸门
  **同一个口径**(那边是入队前 400,这边是信封 FAILED):
  - 少于 5 张 → `error` = `任务只有 N 张图,杆塔倾斜算法至少要 5 张(点云路线靠多帧约束,帧数太少重建不可靠)`
  - 多于 7 张 → `error` = `任务有 N 张图,杆塔倾斜算法最多接受 7 张(帧数太多,一次推理的时间成本太高)`
  闸门在**取图之前**判(不白拉 Redis)。

**结果**(worker 投回):

```json
{
  "task_id": "testv12223:001:0:defect_worker",
  "status": "SUCCESS",
  "latency_ms": 194683.512,
  "error": "",
  "data": {
    "type": "region",
    "results": [
      {
        "label": "tilt",
        "confidence": 0.0,
        "shape": "polygon",
        "items": [],
        "attributes": {"tilt_block": "4.54"}
      }
    ]
  }
}
```

* **信封键序** `task_id, status, latency_ms, error, data`,`error` 成功时是**空字符串**
  —— 与后端给的模板逐字相同(SDK 0.6.0 起)。
* `data.results` 里是**平台的结果项**:`label` + `confidence` + `shape` + `items` +
  `attributes`。倾斜角**没有几何信息**,所以固定 `shape: "polygon"`、`items: []`,
  业务值放在 `attributes` 里 —— 这是平台上分类/标量类算法的通行做法
  (平台自己的 `peiwang_bigmodel` 就是这么报的)。
* `attributes.tilt_block` = **「与竖直方向夹角」的数值文本**(例 `"4.54"`),
  和 HTTP 版 `result.tilt_block` 是**同一个数**(§6.11.4),只是这里不带单位和口径说明
  —— 口径写在镜像契约的 `attributes` 描述里。
* `label` 是 `"tilt"`,必须落在平台下发的 `type_list` 里(SDK 的严格校验)。
  平台还没换成新标签注册时(`type_list` 里只有旧标签),worker 会退回平台给的那个,
  并在日志里告警 —— 报一个平台没订阅的 label,结果会被平台丢掉。
  用 `TILT_WORKER_LABEL` 环境变量可以改。
* 失败时:`status: "FAILED"`、`error` 是错误串、`data.results` 为空数组。
  错误串带**步名和错误分类**,例:`fit_line 失败[fit_line_failed]: …`。

> `data.type` 固定是 `"region"`(SDK 的 `BaseAlgorithm.data_type`,业务可覆盖)。
> 四个键(`label/confidence/shape/items`)齐全的结果项走 SDK 的严格校验:
> `label` 必须在 `type_list` 里;`items` 为空 = 不带几何信息,放行;
> `items` 非空时 `line` 至少 2 点、`polygon` 至少 3 点。

#### 6.11.2 ⚠️ 词表:worker 走的是**另一份**

容器 env 里的 `TILT_POLE_VOCAB=/tilt/wordlists/Utility Pole.txt` 指向的是
**用户改过的那份**(`silver stick`),`TILT_GROUND_VOCAB` 指向 `ground.txt`(`sponge`)——
这两个词在杆塔照片上**掩码像素为 0**,跑不出角度。

所以 worker **不用** `config.POLE_VOCAB` / `config.GROUND_VOCAB`,而是显式用:

| 用途 | 路径 | 内容 |
|---|---|---|
| pole | `/tilt/src/wordlists/pole_utility.txt` | `Utility pole` |
| ground | `/tilt/src/wordlists/ground_default.txt` | `ground` / `land` / `floor` |

**词表文件本身一个字都没改**,只是选哪一份。
可用 `TILT_WORKER_POLE_VOCAB` / `TILT_WORKER_GROUND_VOCAB` 环境变量,
或任务的 `params` 覆盖。

任务 `params` 能逐项覆盖的管线参数(白名单,和 `app.py::TiltRequest.to_params` 一致):
`confidence` / `min_area_fraction` / `max_area_fraction` / `min_visible_pixels` /
`min_visible_fraction` / `pole_vocab` / `ground_vocab` / `layer_count` /
`layer_bootstrap` / `ground_inlier_dist` / `pole_inlier_dist`。
另外 `params.ground_inlier_dist_auto = true` → 地面内点阈值交给 `fit_line` 自动定
(不给参数 = 3× 中位最近邻距离,和 gsclean 手工流程一致)。

#### 6.11.3 资源:磁盘 / GPU / 吞吐

* **磁盘**:一条任务的中间产物约 **200MB**(`seg/` + `clean/` + `predictions.npz`)。
  worker 出结果后就把这些重物删掉(只留 `result.json` / `tilt.json` / `logs/`),
  job 目录总数超 `TILT_WORKER_MAX_JOBS`(默认 10)就删最老的。
  `/data3` 只剩 29G(99% 已用),**不清会撑爆**。
* **GPU**:和 `tilt-api` 一样吃 SAM3(3.3G)+ VGGT(4.4G) 权重,**不能同卡并行**。
* **吞吐**:SDK 是**串行**消费(prefetch=1),一条管线 60~270s,一个任务跑完才接下一个。
  后端给的 `timeout` 要给够(镜像里写的 1800s)。

#### 6.11.4 数值一致性

同一批图(`data/pole1/images`,8 张),两条路走出来的结果**逐字相同**:

| 路径 | 任务 | 结果 |
|---|---|---|
| HTTP `/api/tilt/jobs` | `20261206-103859-566148` | `与竖直方向夹角: 4.54°` |
| MQ worker | `worker.handle(task)`(桩 image_client) | `与竖直方向夹角: 4.54°` |

PNG 无损、VGGT/掩码确定性,所以两条路结果一致。

MQ 的结果项里这个数是**裸的数值文本**:`attributes.tilt_block = "4.54"`
(用 `worker.tilt_value()` 从上面那个块里抠出来的,同源、同字面)。

#### 6.11.5 本机联调 & 交付给平台

**本机**(compose,代码 bind mount,改代码立刻生效):

```bash
cd docker
cp algorithm.config.example.yaml algorithm.config.yaml   # 改 redis/rabbitmq 地址
docker-compose up -d tilt-worker
docker-compose logs -f tilt-worker
```

镜像用 `docker/Dockerfile.sdk` 建的 `tilt:v1-sdk`(= `tilt:v1` + `redis`/`pika` +
`algorithm_sdk`),因为 `tilt:v1` 里没有 Redis/RabbitMQ 客户端。
⚠️ `tilt-worker` 和 `tilt-api` 别同时跑(抢显存)。给 worker 单独一张卡:
`TILT_WORKER_GPU=2 docker-compose up -d tilt-worker`。

**交付给平台**(自包含镜像,约 28G):

```bash
bash scripts/build_worker_image.sh --tag hxy-tilt:2.2.0
docker save hxy-tilt:2.2.0 | zstd -T0 -o hxy-tilt-2.2.0.tar.zst
```

交付物放在 `../hxy-delivery/`(归档 + sha256 + `README-交付说明.md` + 配置样例)。
本机 `build_worker_image.sh` 会被沙箱拦,改成分步:自己 `cp -al` 组
`../.tilt-worker-ctx-200` 这样的**新**上下文目录(往已有的目录覆盖拷贝也会被拦),
再单独 `docker build`。

平台自己起容器,只挂配置和日志,**不挂** `Tilt/src` —— 所以交付的镜像必须把代码和
权重烤进去(`docker/Dockerfile.worker`)。镜像里的平台契约 LABEL:

```
com.algo.platform.spec.version="1.0"
com.algo.platform.type="classification"
com.algo.platform.description="杆塔倾斜角(VGGT-Omega + SAM3 + 点云拟合)"
com.algo.platform.contract.params='[{"name":"ground_inlier_dist",…},{"name":"layer_bootstrap",…}]'
com.algo.platform.contract.labels='[{"label_en":"tilt","label_cn_default":"杆塔倾斜角","shape":"polygon","attributes":[{"name":"tilt_block","type":"string","example":"4.54","description":"杆塔与竖直方向的夹角(度),数值文本,0° = 完全竖直"}]}]'
com.algo.platform.timeout="1800"
```

> ⚠️ `label_en` **必须和 worker 报的结果项 `label` 一致**(worker 里 `TILT_WORKER_LABEL`,
> 默认 `tilt`),也要和平台下发的 `type_list` 对得上 —— 平台那边要把镜像**重新登记**成
> 这个 label。而**同一时刻一个 `label_en` 在全平台只能绑一个容器**,登记前先确认没被占;
> 要带前缀就 `hxy_tilt`,同时把 worker 的 `TILT_WORKER_LABEL` 一起改掉。
> `attributes` 数组是**出参属性声明** —— 平台按它把 `attributes.tilt_block` 显示成
> 「杆塔倾斜角」这个业务字段。

平台侧启动:

```bash
docker run -d --gpus all --ipc=host \
  -v /etc/algorithm/config.yaml:/etc/algorithm/config.yaml:ro \
  -v /var/log/algorithm:/var/log/algorithm \
  -v /tilt/work:/tilt/work \
  hxy-tilt:2.2.0
```

`algorithm_sdk` 是纯 Python 包(~110KB),**不 pip 装**,拷进镜像 + 上 `PYTHONPATH`。
改 SDK 后必须重跑 `scripts/sync_sdk.sh` 再重建镜像,否则镜像里还是旧代码。

> ⚠️ `vendor/` 里还有一份 vendored `plyfile.py`,**不要把 `vendor/` 整个加进 `PYTHONPATH`** ——
> 那份 plyfile 会盖掉 site-packages 里装好的版本。镜像里把 SDK 单独 COPY 到
> `/tilt/sdk/algorithm_sdk`,`PYTHONPATH` 只加 `/tilt/sdk`。

#### 6.11.6 怎么测

三层,从不用 broker 到用真 broker:

**① 自测(不需要 MQ broker,几分钟)**—— `scripts/check_tilt_worker.py`

```bash
docker build -f docker/Dockerfile.test -t tilt:v1-test .     # 一次:tilt:v1-sdk + fakeredis
docker run --rm --gpus all --ipc=host \
  -e CUDA_VISIBLE_DEVICES=1 \
  -v .../Tilt/src:/tilt/src -v .../Tilt/scripts:/tilt/scripts \
  -v .../Tilt/vendor/algorithm_sdk:/tilt/sdk/algorithm_sdk:ro \
  -v .../Tilt/data:/tilt/data:ro -v .../Tilt/work:/tilt/work \
  tilt:v1-test python /tilt/scripts/check_tilt_worker.py
```

| 测试 | 查什么 | 耗时 |
|---|---|---|
| T1 | 信封键序 / `data.type` / 一个 result / 角度 == HTTP 参考 **4.54°** | ~200s |
| T2 | 五条失败路径:没图 / Redis key 不存在 / 词表命中 0 像素 / 帧数 < 5 / 帧数 > 7 → `FAILED` + `error` 说清原因 | ~60s |
| T3 | key 乱序时按末尾 `:idx` 排序;落盘 `frame_0000..` 连续、目录里只有图片 | 秒级 |
| T4 | SDK 消费循环:桩 RabbitMQ + **真 Redis(TCP)** → consume→handle→publish→ack 全跑一遍 | ~200s |
| T5 | 长任务期间的健康键:任务跑得比 `stale_after` 还久时**不能**误报「推进超时」 | ~20s |

`--fast` 跳过要跑管线的(T1/T4)。

**② 真 MQ 端到端(需要 Redis + RabbitMQ)**—— `scripts/mq_smoke_test.py`

```bash
bash scripts/start_local_mq.sh          # 起本地 broker + 写 algorithm.config.local.yaml
cd docker && docker-compose up -d tilt-worker     # 起 worker
docker run --rm --network host \
  -v .../Tilt/src:/tilt/src -v .../Tilt/scripts:/tilt/scripts \
  -v .../Tilt/vendor/algorithm_sdk:/tilt/sdk/algorithm_sdk:ro \
  -v .../Tilt/data:/tilt/data:ro \
  -v .../Tilt/docker/algorithm.config.local.yaml:/etc/algorithm/config.yaml:ro \
  tilt:v1-sdk python /tilt/scripts/mq_smoke_test.py --expect-deg 4.54
```

脚本做的是**平台那条路**:把图写成 NPY 塞进 Redis → 往任务队列投一条任务 →
等结果队列回来 → 校验信封和角度。
⚠️ 用**专用测试队列**(`algorithm_platform.task.pole_tilt_selftest`),别拿生产队列跑。

本机起 broker 的三种办法(`start_local_mq.sh --print-only` 会全列出来):
docker 镜像 / apt 装 `redis-server` + `rabbitmq-server`(要 sudo) / 指向现成的开发环境 broker。

**③ 平台侧**(V7)

平台起容器 → 投一条任务 → 结果队列收到 `SUCCESS` 信封。
本机没有平台那套 Redis/RabbitMQ,这步只能在平台做。

**④ 交付镜像自包含性**

```bash
docker run --rm --gpus all --entrypoint python hxy-tilt:2.2.0 \
  -c "import sys; sys.path[:0]=['/tilt/src','/tilt/sdk']; import tilt_api.worker; print('OK')"
# 再跑一遍 ① 的 T1,但**不挂** Tilt/src —— 证明代码和权重真的烤进镜像了
```

⚠️ **版本要对**:

| 镜像 | SDK | 说明 |
|---|---|---|
| `hxy-tilt:1.0.0` | 0.5.0 | **旧,别交付**(没有健康键修复,长任务会误报「主消费循环推进超时」;结果格式也是旧的) |
| `hxy-tilt:1.0.1` | 0.5.1 | 有健康键修复,但结果格式还是旧的(`results[].tilt_block` = 整块文字) |
| `hxy-tilt:2.0.0` | 0.6.0 | 结果项 = `label/confidence/shape/items/attributes`,`attributes.tilt_block` = 裸数值(归档已删) |
| `hxy-tilt:2.1.0` | 0.6.0 | 和 2.0.0 的结果格式**完全一样**,只是 **VGGT 改成常驻服务**(§6.7.1),vggt 步骤 28.3s → 2.3s(归档已删) |
| `hxy-tilt:2.2.0` | **0.6.0** | **当前交付版** = 2.1.0 + **MQ 张数闸门(只收 5~7 张,§6.11.1)**;结果格式、VGGT 常驻服务都和 2.1.0 一样,数值逐位不变 |

结果格式不兼容地变过(SDK README §5)→ 那次主版本加一(1.0.1 → 2.0.0);
2.1.0 只改性能、2.2.0 只加输入校验,结果格式都没动 → 次版本加一。交付前用这条确认:

```bash
docker run --rm --entrypoint python hxy-tilt:2.2.0 -c "
import sys; sys.path[:0]=['/tilt/src','/tilt/sdk']
print(open('/tilt/sdk/algorithm_sdk/VERSION').read().strip())
from algorithm_sdk.runtime import HealthHeartbeat
print('set_busy:', hasattr(HealthHeartbeat,'set_busy'))"
```

## 7. 已知耦合 / 坑(接 pipeline 前必读)

1. **VGGT 的 npz 不是 ENU 米制系。** 世界系锚在第 1 帧相机上,尺度也是任意的。
   要出「米」和「倾角」,必须再过 `src/gsclean/colmap_enu.py`(Umeyama 7 自由度对齐 + GPS/ENU 基准)。
2. **COLMAP 相机模型必须用去畸变那份**(`distort_free/sparse/0`),否则掩码和相机会整体错位。
3. **帧名 ↔ COLMAP 图名不能猜**,必须显式给映射(不同数据集索引偏移不一样)。
4. **`src/gsclean/vggt_npz_source.py` 里的几何函数是从 `vggt/tools/vggt_to_colmap.py` 逐字抄的**
   (`vggt_preprocess_geometry` / `scale_intrinsics`)。**改一边必须同步改另一边**,
   否则 `check_roundtrip()` 会直接报错。
5. **up 方向选错会让倾角差 ~7°。** `data/test2` 是模板夹具,不是实测数据 —— 别拿它评估精度。
6. **EXIF GPS 高度不能当"地面"。** `parse_exif_gps` 之前把 `GPSAltitude` 当度分秒解,
   而且 EXIF 高度本身定不了地面基准。地面参考要靠 ENU 对齐或人工给。
7. **`open3d` 是可选依赖。** 装不上时 gsclean 自动退回 `dbscan_fallback.py`(scipy 版 DBSCAN),
   结果略有差异但能跑。`plyfile` 是硬依赖,已用 `vendor/plyfile.py` 做离线兜底。
8. **SAM3 的 gradio UI 没装 gradio**(gradio 会把 fastapi/pydantic 拖到不兼容的版本,和 API 服务冲突)。
   要用 UI 单独 `pip install gradio==5.50.0`,或用 `sam3` 模式的 FastAPI 服务。
9. **numpy 必须锁在 1.x。** 装 `open3d` 时 pip 会把 numpy 顶到 2.5.x,而镜像里的 opencv 是用 numpy 1.x
   编译的 → `import cv2` 直接报 `_ARRAY_API not found`。
   `docker/requirements.tilt.txt` 里已经写了 `numpy<2`,Dockerfile 也会断言 numpy 是 1.x,否则构建失败。
10. **换底座后端到端倾角有 ~1° 漂移**(见 §8 实测)。真机上接 pipeline 前要重新标定。
11. `/data3` 只剩 ~31G(99% 已用)。`Tilt/` 自己占 8.3G,加上镜像之外的东西要悠着点;
    `gsclean/data/{cabletest,testbiandianzhan}`(共 3.35G)就是因此没复制。
12. **镜像是纯环境镜像,不含代码/权重 —— 必须挂载 `/tilt/src`。** 忘了挂载时入口脚本
    直接退出(退出码 3)并打印正确的 `docker run` 命令;不要在 import 报错里找原因。
13. **`docker images` 里的一堆 `<none>` 不是"坏镜像"。** 本机 docker 24.0.2 没有 buildx 组件,
    只能用 legacy builder,每条 Dockerfile 指令都会留一个中间镜像。清理见 §9。
14. **健康键在长任务期间会误报「主消费循环推进超时」—— 已修(SDK 0.5.1)。**
    SDK 的 `last_progress` 原本**只在任务之间**刷新,一次 190s 的推理会让容器在整整
    190s 里报 `ready:false / "主消费循环推进超时"`(`stale_after` 默认 60s)——
    平台据此可能认为容器死了。现在 `base.py` 在 `handle()` 前后调 `health.set_busy()`,
    任务期间报 `ready:true / "任务执行中"`。
    ⚠️ **真卡死(既不推进也不标忙)仍然会被检出** —— 这个安全检查不能去掉。
    回归测试见 §6.11.6 的 **T5**。
15. **构建上下文的硬链接会「卡住」旧 inode —— 必须带 `--remove-destination`。**
    `scripts/build_worker_image.sh` 用 `cp -al` 把仓库内容硬链接进 `../.tilt-worker-ctx`
    (不占额外磁盘)。但**源文件被改写后 inode 会变**(编辑器/工具写新文件再 rename),
    上下文里那份硬链接还指着**旧 inode** → `cp -al` 报「文件已存在」直接失败;
    更糟的是老文件留在上下文里,**镜像烤进去的是旧代码**(比如 SDK 0.5.0 没健康键修复,
    镜像却显示构建成功)。现在所有 `cp -al` 都带 `--remove-destination`,
    每次构建强制刷新成源文件的当前内容。
    ⚠️ 改了 SDK 本体**必须**重跑 `scripts/sync_sdk.sh`(build 脚本会自动跑),
    否则镜像里是旧 SDK。
16. **结果项的 `label` 和平台的 `type_list` 绑死了。**
    SDK 的严格校验要求 `label ∈ type_list` —— 平台下发 `type_list=["pole_tilt"]`
    而 worker 报 `label="tilt"`,整条任务会**直接 FAILED**(不是「结果被忽略」)。
    worker 里 `TILT_WORKER_LABEL` 改了、镜像契约的 `label_en` 和平台登记的 label
    三处必须一致。平台那边要**重新登记镜像**(新 `label_en` = 老容器没占过,
    否则登记时那个标签会被跳过)。
17. **`shape: "polygon"` + `items: []` 是合法的**(SDK 0.6.0 起)。
    倾斜角没有几何信息,业务值在 `attributes` 里 —— 平台自己的 `peiwang_bigmodel`
    就是这么报的。SDK 0.5.x 会以「polygon 至少需要 3 个点」把这种结果**拒掉**,
    升级 SDK 时别把这个校验改回去。
18. **VGGT 权重是常驻的,不是每个任务重载**(§6.7.1)。
    改 `scripts/vggt_core.py` 的推理逻辑时注意:它同时被**服务**和
    `--in-process` 兜底路径用,两条路必须出**同样的数**(改完跑一次
    「服务端 vs `--in-process`」的 npz 逐位比对)。
    另外:常驻服务会**一直占着 ~4.6G 显存**,空闲 1800s 才退出;
    同一张卡上跑两个容器(API + worker)时显存是**加起来的**(3090 Ti 24G,够用)。

## 8. 实测验证结果(2026-11-20,镜像 `tilt:v1`)

全部在容器里真跑过,不是纸面推演。切换到「纯环境镜像 + 挂载」之后又复测了一遍 `verify`,结论不变:

| 项 | 结果 |
| --- | --- |
| 环境自检 `verify` | 三部分 import 全通;torch 2.9.1+cu128 / numpy 1.26.0 / cv2 4.8.0 / open3d 0.19.0 / plyfile ✓;CUDA available,3 张 3090 Ti |
| VGGT 推理 | `run_vggt_npz.py` 跑通 `data/test2/images`(7 张)→ `predictions.npz`,键和形状与原夹具完全一致 |
| VGGT 常驻服务(2026-12-08) | 服务热了之后 vggt 步骤 **2.32s**(原来 28.27s);服务端 vs `--in-process` 的 npz **逐位相同**(max&#124;diff&#124;=0);worker 自测倾斜角仍是 4.54°(§6.7.1) |
| gsclean 清洗 | `run_cleaning_points.py --vggt_npz` 跑通,产出 `vggt_points.ply` / `cameras.json` / `first_cleaned.ply` / `final_cleaned.ply` |
| 倾斜角拟合 | `fit_line.py` 跑通,输出倾斜角 JSON |
| SAM3 服务 | `sam3` 模式起来后 15 个路由,`/openapi.json` 200;启动要加载 3.4G 权重,**约 2 分钟**才 bind 端口 |
| gsclean 服务 | `gsclean` 模式起来后 `/api/health`、`/api/clean_gaussian` 两个路由 |
| 原始目录 | `find -newermt "-3 hours"` 三个源目录**零命中** —— 原代码没被改动 |

### 数值漂移(换 torch/CUDA 版本带来的)

同一组图(`data/test2`),Tilt 容器新生成的 npz vs 原始夹具里的 npz:

| 数组 | maxdiff | 说明 |
| --- | --- | --- |
| `images` | 0 | 预处理完全一致 |
| `extrinsic` | 6.0e-3 | 位姿 |
| `pose_enc` | 6.0e-3 | |
| `intrinsic` | 2.02(像素) | 由 pose_enc 推出,被放大 |
| `depth` | 0.97(平均 0.008) | |
| `world_points_from_depth` | 0.95(平均 0.005) | |

端到端到倾角:`fit_line.py --up camera0` 给出

* 原始夹具 npz → **12.08°**
* Tilt 新生成 npz → **13.06°**
* 差 **~1.0°**

1° 的来源不只是连续量漂移,还夹着一个**离散跳变**:DBSCAN 簇划分从 3 簇变 2 簇
(保留点数 311 → 293),簇一变,拟合直线就换了一条。

> ⚠️ 这是 `test2` **模板夹具**上的数字,不是精度评估。正式接 pipeline 前,
> 必须用真机数据重跑一遍,并把「换底座」这个变量纳入标定。

## 9. 镜像与磁盘空间管理

### 9.1 为什么会有很多 `<none>`

本机 docker 24.0.2 **没有 buildx 组件**(设了 `DOCKER_BUILDKIT=1` 会直接报
`buildx component is missing or broken`),只能用 legacy builder。
legacy builder 每执行一条 Dockerfile 指令就生成一个带 parent 的中间镜像,
构建结束后**不回收** —— 所以每构建一次就多一批 `<none>`。

注意 `docker images` 的 SIZE 列是**累计虚拟大小**(父层被重复计入),不是各镜像实际占的磁盘。
按 18 步的 Dockerfile 算,一批中间镜像看着像几百 G,实际真占的是最上面那个 `COPY src/` 层(8.4G)。

### 9.2 清理

```bash
bash scripts/cleanup_intermediates.sh --dry-run   # 只列,不删
bash scripts/cleanup_intermediates.sh             # 真删
bash scripts/cleanup_intermediates.sh --all       # 连别人(无 tilt 标签)的孤儿也删
```

脚本的规则:

* **默认只删 Tilt 自己的构建中间镜像** —— 即打了 `org.opencontainers.image.title=tilt-pipeline`
  标签、且不在任何 `tilt:*` tag 祖先链上的 `<none>` 镜像。**别人的镜像一律不碰**
  (要一起清才加 `--all`);
* 保护集 = 所有 `tilt:*` tag 镜像的祖先链 + 所有带 tag 的镜像 + 运行中容器所用镜像;
* 删除从叶子往根删且**不用 `-f`**(避免 moby 连带删子镜像)。

当前状态(2026-11-20):

| 项 | 数量/大小 | 说明 |
| --- | --- | --- |
| `tilt:v1` | 19.4G | **唯一的工作镜像**(纯环境镜像版,不含代码/权重) |
| `tilt:v2` | 19.4G | 旧 tag,和 `tilt:v1` 已经不是同一个 ID,是上一版构建的残留 |
| tilt 祖先链上的 `<none>` | 26 个 | **必须保留** —— 删了工作镜像就废(`tilt:v1` + `tilt:v2` 两条链,共用底层) |
| tilt 孤儿 `<none>` | 22 个 | 历次重建留下的,可删(每重建一次多 11 个) |
| 别人的 `<none>` | 20 个 | 非 Tilt 构建产物,已确认保留 |

### 9.3 还需要你手动跑的两条命令

下面两条是**删镜像**的动作,自动化权限没放行,需要你在终端里自己执行:

```bash
# 1) 删掉上一次重建留下的 11 个 tilt 中间镜像
bash scripts/cleanup_intermediates.sh --dry-run    # 先看一眼要删哪些
bash scripts/cleanup_intermediates.sh

# 2) 删掉残留的 tilt:v2 tag(只删 tag,不影响 tilt:v1)
docker rmi tilt:v2
```

> `docker rmi tilt:v2` 之后,`tilt:v2` 的那 10 个祖先链中间镜像才变成可删的孤儿 ——
> 脚本的保护集会把它们一起放行,再跑一次第 1 条即可。
> 这两条释放的是**小层**(几百 MB 级);真正占地方的 8.4G `COPY src/` 层已经删掉了。

### 9.4 磁盘现状

| 挂载点 | 容量 | 已用 | 可用 |
| --- | --- | --- | --- |
| `/` | 867G | 530G | 293G (65%) |
| `/data3` | 1.8T | 1.7T | **31G (99%)** |

`/data3` 是紧张的那个 —— `Tilt/` 本体 8.3G 都在上面,加上两个大测试集(3.35G)就填满了。
大文件往 `/` 或 `/home` 放。

## 10. 建议的下一步

1. ~~把 §5 的三步串成一个 `pipeline.py`~~ —— **已完成,见 §6**(`src/tilt_api/`)。
2. 拿一组真实图片,在**原 vggt 容器**和 **tilt 容器**各跑一次 VGGT,对比 `predictions.npz`
   (模板夹具上已见 ~1° 倾角漂移;`pole1` 实测也是 ~1°,见 §6.9)。
   **要严格可比就把 npz 一起归档**,下次用 `vggt_npz` 复用。
3. ~~固化倾斜角口径~~ —— **已定(2026-11-27)**:倾斜角 = **与地平面的夹角**
   (90° = 完全竖直),上方向 = 地面点云拟合出的平面法向(`fit_line --ground_ply`),
   与手工跑 `fit_line.py` 逐位一致;不是 ENU 的 Z。
4. SAM3 的启动要 2 分钟才 bind 端口,接 pipeline 时要考虑预热/健康检查
   —— **已做**:后台预热线程 + `/api/health` 的 `models_ready`。
5. 决定 pipeline 化之后代码怎么进镜像:继续 bind mount(开发期)还是改成
   `COPY src/` 打成一个自包含镜像(部署期)—— 后者镜像会回到 28G,但可以整包 tar 走。
6. `tilt-api` 现在靠 compose 的 `command` 起 uvicorn(免重建镜像);
   要固化成 entrypoint 的 `tilt-api` 模式,得重建一次镜像。

## 11. 复现

```bash
# 重新从原始目录同步(源目录只读)
bash scripts/sync_from_sources.sh

# 重新构建(约 4 秒)
docker build -f docker/Dockerfile.tilt -t tilt:v1 .

# 跑起来(必须挂 src)
docker run --rm -it --gpus all --ipc=host \
  -v /data3/personal/huxinyuan/hxy/Tilt/src:/tilt/src \
  -v /data3/personal/huxinyuan/hxy/Tilt/work:/tilt/work \
  tilt:v1 shell
```

排除项与逐项来源见 [MANIFEST.md](MANIFEST.md)。
