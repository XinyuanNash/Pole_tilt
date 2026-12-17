#!/usr/bin/env python
"""杆塔倾斜角 worker 的自测脚本 —— **不需要 MQ broker**。

    用法(容器里,推荐):
    docker run --rm --gpus all --ipc=host \
      -e CUDA_VISIBLE_DEVICES=1 \
      -v /path/to/pole-tilt/src:/tilt/src \
      -v /path/to/pole-tilt/scripts:/tilt/scripts \
      -v /path/to/algorithm-sdk/src/algorithm_sdk:/tilt/sdk/algorithm_sdk:ro \
      -v /path/to/pole-tilt/data:/tilt/data:ro \
      -v /path/to/pole-tilt/work:/tilt/work \
      tilt:v1-sdk python /tilt/scripts/check_tilt_worker.py

    参数:
      --fast          跳过 T1/T2c/T4(要跑管线的,各 1~4 分钟)
      --image-dir DIR 测试图目录(默认 ../data/pole1/images)
      --keep          保留 job 目录(默认跑完清掉)

测什么:
    T1  信封 + 数值   跑完整条管线,断言信封逐字符合后端模板,角度 == HTTP 参考
    T2  失败路径      a) 没图  b) Redis key 不存在  c) 词表命中 0 像素  d) 帧数 < 5  e) 帧数 > 7
    T3  帧序          key 乱序时按末尾 :idx 排序,落盘文件名连续
    T4  SDK 消费循环  桩 RabbitMQ + 真 Redis(TCP)→ consume→handle→publish→ack 全跑一遍
    T5  长任务健康键  任务跑得比 stale_after 还久时,健康键不能误报「推进超时」

T4/T5 需要 `fakeredis`(提供真 socket 的 RESP 服务端):
    pip install fakeredis
没有就跳过(会打印怎么装)。
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import logging
import os
import queue
import sys
import tempfile
import threading
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _first_dir(*candidates: str) -> str:
    """挑第一个真实存在的目录(宿主机 / 容器两种布局都认)。"""
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return candidates[-1]


def _first_sdk_parent(*candidates: str) -> str:
    """挑第一个**真的装着 algorithm_sdk 包**的父目录。

    ⚠️ 光看目录存不存在会被坑:tilt:v1 镜像里有 /tilt/vendor(只放了 plyfile.py),
    它不是 SDK 的位置。必须看 <dir>/algorithm_sdk/__init__.py 在不在。
    """
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "algorithm_sdk", "__init__.py")):
            return c
    return candidates[-1]


# 宿主机上: <repo>/src 和 <repo>/vendor/(里面就是 algorithm_sdk 包)
# 容器里:   /tilt/src 和 /tilt/sdk/(交付镜像就是放这里的)
# ⚠️ 上 PYTHONPATH 的是**包的父目录**,不是包本身。
TILT_SRC = _first_dir(
    os.environ.get("TILT_SRC") or "",
    os.path.join(REPO, "src"),
    "/tilt/src",
)
SDK_PARENT = _first_sdk_parent(
    os.environ.get("TILT_SDK_DIR") or "",
    os.path.join(REPO, "vendor"),
    "/tilt/sdk",
    "/tilt/vendor",
)
sys.path.insert(0, TILT_SRC)
sys.path.insert(0, SDK_PARENT)

# worker.py 在**导入时**读 TILT_WORKER_ROOT,必须先设。
os.environ.setdefault("TILT_WORKER_ROOT", os.path.join(tempfile.gettempdir(), "tilt_worker_selftest"))

import cv2
import numpy as np

from algorithm_sdk.schema import Task

from tilt_api import worker as worker_mod
from tilt_api.worker import TiltWorker

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("selftest")

# HTTP 参考任务 20261206-103859-566148 的返回(同一批图)。
REFERENCE_BLOCK = "--- 倾斜角 ---\n  与竖直方向夹角: 4.54°   (0° = 完全竖直)"
REFERENCE_DEG = 4.54
# MQ 结果项里 attributes.tilt_block 的值 = 「与竖直方向夹角」那一行的数值文本。
REFERENCE_VALUE = "4.54"

RESULTS: list[tuple[str, str, bool, str]] = []


# ── 小工具 ──────────────────────────────────────────────────────────────────
class StubImageClient:
    """假装是 Redis:按 key 返回预先读好的 BGR 数组。"""

    def __init__(self, mapping):
        self._mapping = mapping

    def get(self, key):
        if key not in self._mapping:
            raise KeyError(key)
        return self._mapping[key]

    def get_many(self, keys):
        return [self.get(k) for k in keys]

    def ping(self):
        return True

    def close(self):
        pass


class StubWorker(TiltWorker):
    """只桩掉 SDK 的三个客户端,管线部分原样用。"""

    def __init__(self, mapping):
        # 刻意不调 BaseAlgorithm.__init__ —— 那会去连 Redis/RabbitMQ。
        self.logger = logging.getLogger("tilt-worker")
        self.image_client = StubImageClient(mapping)


def load_frames(image_dir: str):
    """按文件名排序读图 —— 和 gsclean 的 list_images = sorted(listdir) 同口径。"""
    paths = sorted(p for p in glob.glob(os.path.join(image_dir, "*"))
                   if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    if not paths:
        raise SystemExit(f"目录里没有图片: {image_dir}")
    mapping = {}
    for i, path in enumerate(paths):
        bgr = cv2.imread(path, cv2.IMREAD_COLOR)
        if bgr is None:
            raise SystemExit(f"读不了: {path}")
        mapping[f"img:req001:obj001:{i}"] = bgr
    log.info("载入 %d 帧: %s", len(paths), [os.path.basename(p) for p in paths])
    return mapping, paths


def make_task(task_id="testv12223:001:0:defect_worker", keys=None, params=None):
    """后端会下发的多图 payload。"""
    return Task.from_dict({
        "task_id": task_id,
        "type_list": ["tilt"],
        "images": {"current_images": list(keys or []), "current_image": ""},
        "params": params or {},
    })


def check(name: str, ok: bool, detail: str = "") -> bool:
    RESULTS.append((name, "", ok, detail))
    mark = "\033[1;32m✅\033[0m" if ok else "\033[1;31m❌\033[0m"
    print(f"  {mark} {name}" + (f"  —— {detail}" if detail else ""), flush=True)
    return ok


# ── T1 信封 + 数值 ──────────────────────────────────────────────────────────
def t1_envelope_and_value(frames):
    print("\n\033[1;34m[T1] 信封形状 + 数值(跑完整条管线)\033[0m", flush=True)
    worker = StubWorker(frames)
    task = make_task(keys=list(frames))
    result = worker.handle(task)
    env = result.to_dict()
    print(json.dumps(env, ensure_ascii=False, indent=2))

    ok = True
    ok &= check("信封键序 = task_id,status,latency_ms,error,data",
                list(env.keys()) == ["task_id", "status", "latency_ms", "error", "data"],
                str(list(env.keys())))
    ok &= check("status = SUCCESS", env["status"] == "SUCCESS", env["status"])
    ok &= check("error 是空字符串", env["error"] == "", repr(env["error"]))
    ok &= check("latency_ms 是正数", isinstance(env["latency_ms"], float) and env["latency_ms"] > 0,
                f"{env['latency_ms']}")
    ok &= check("data = {type, results}", list(env["data"].keys()) == ["type", "results"],
                str(list(env["data"].keys())))
    ok &= check("data.type = region", env["data"]["type"] == "region", env["data"]["type"])
    ok &= check("一个文件夹 → 一个 result", len(env["data"]["results"]) == 1,
                f"{len(env['data']['results'])} 个")
    item = env["data"]["results"][0] if env["data"]["results"] else {}
    ok &= check("结果项 = label/confidence/shape/items/attributes",
                {"label", "confidence", "shape", "items", "attributes"} <= set(item),
                str(sorted(item)))
    ok &= check("label = tilt", item.get("label") == "tilt", str(item.get("label")))
    ok &= check("confidence = 0.0", item.get("confidence") == 0.0, str(item.get("confidence")))
    ok &= check("shape = polygon", item.get("shape") == "polygon", str(item.get("shape")))
    ok &= check("items = [](这条结果没有几何信息)", item.get("items") == [], str(item.get("items")))
    value = (item.get("attributes") or {}).get("tilt_block", "")
    ok &= check(f"attributes.tilt_block == {REFERENCE_VALUE}", value == REFERENCE_VALUE, repr(value))
    # 和 HTTP 参考块同一个数:用 worker 自己的解析函数抠参考块,两边必须一致
    ok &= check(f"数值和 HTTP 参考 {REFERENCE_DEG}° 同源",
                worker_mod.tilt_value(REFERENCE_BLOCK) == value,
                f"{worker_mod.tilt_value(REFERENCE_BLOCK)!r} vs {value!r}")
    return ok


# ── T2 失败路径 ─────────────────────────────────────────────────────────────
def t2_failure_paths(frames, image_dir):
    print("\n\033[1;34m[T2] 失败路径\033[0m", flush=True)
    ok = True

    # a) 任务里没有图
    worker = StubWorker(frames)
    env = worker.handle(make_task(task_id="t2a:001:0:w", keys=[])).to_dict()
    ok &= check("a) 没图 → FAILED", env["status"] == "FAILED", env["status"])
    ok &= check("a) error 说清楚是缺图", "没有图片" in (env["error"] or ""), repr(env["error"]))
    ok &= check("a) data.results 为空", env["data"]["results"] == [], str(env["data"]["results"]))

    # b) Redis 里没这个 key
    #    注意:keys 得凑够 MIN_IMAGES 张,否则先被「帧数不够」那道闸门拦掉,
    #    走不到 get_many 抛 KeyError 那一步(闸门在取图之前)。
    worker = StubWorker(frames)
    few_missing = list(frames)[:4] + ["img:missing:obj:0"]
    env = worker.handle(
        make_task(task_id="t2b:001:0:w", keys=few_missing)).to_dict()
    ok &= check("b) key 不存在 → FAILED", env["status"] == "FAILED", env["status"])
    ok &= check("b) error 非空", bool(env["error"]), repr(env["error"]))
    ok &= check("b) error 点名缺的那个 key", "img:missing:obj:0" in (env["error"] or ""),
                repr(env["error"])[:140])
    ok &= check("b) data.results 为空", env["data"]["results"] == [])

    # c) 词表在这批图上一个像素都命中不到
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False,
                                     encoding="utf-8") as fh:
        fh.write("zzz_nonexistent_word_for_selftest\n")
        bogus = fh.name
    try:
        worker = StubWorker(frames)
        env = worker.handle(
            make_task(task_id="t2c:001:0:w", keys=list(frames),
                      params={"pole_vocab": bogus})).to_dict()
        ok &= check("c) 空掩码 → FAILED", env["status"] == "FAILED", env["status"])
        ok &= check("c) error 带 mask_empty 分类", "mask_empty" in (env["error"] or ""),
                    repr(env["error"])[:140])
        ok &= check("c) error 点名是哪个词表", "zzz_nonexistent_word" in (env["error"] or ""),
                    repr(env["error"])[:140])
    finally:
        os.unlink(bogus)

    # d) 帧数不够(点云路线靠多帧约束,少于 MIN_IMAGES 直接失败)
    worker = StubWorker(frames)
    few = list(frames)[:3]
    env = worker.handle(make_task(task_id="t2d:001:0:w", keys=few)).to_dict()
    ok &= check("d) 帧数 < 5 → FAILED", env["status"] == "FAILED", env["status"])
    ok &= check("d) error 说清楚是帧数不够",
                "至少要" in (env["error"] or "") and str(len(few)) in (env["error"] or ""),
                repr(env["error"])[:140])
    ok &= check("d) data.results 为空", env["data"]["results"] == [], str(env["data"]["results"]))

    # e) 帧数超过上限(生产闸门 5~7 张;这批测试图有 8 张)
    worker_mod.MAX_IMAGES = 7
    try:
        worker = StubWorker(frames)
        many = list(frames)
        env = worker.handle(make_task(task_id="t2e:001:0:w", keys=many)).to_dict()
        ok &= check("e) 帧数 > 7 → FAILED", env["status"] == "FAILED", env["status"])
        ok &= check("e) error 说清楚是超了上限",
                    "最多接受" in (env["error"] or "") and str(len(many)) in (env["error"] or ""),
                    repr(env["error"])[:140])
        ok &= check("e) data.results 为空", env["data"]["results"] == [], str(env["data"]["results"]))
    finally:
        worker_mod.MAX_IMAGES = 0
    return ok



# ── T3 帧序 ────────────────────────────────────────────────────────────────
def t3_frame_order(frames):
    print("\n\033[1;34m[T3] 帧序\033[0m", flush=True)
    ok = True
    keys = list(frames)
    shuffled = [keys[5], keys[0], keys[3], keys[7], keys[1], keys[6], keys[2], keys[4]]

    got = TiltWorker._image_keys(make_task(keys=shuffled))
    ok &= check("按 key 末尾 :idx 排序", got == keys, f"{[k.rsplit(':', 1)[-1] for k in got]}")

    # 落盘文件名必须连续且顺序一致(gsclean 的 list_images = sorted(listdir))
    import tempfile as _tf
    with _tf.TemporaryDirectory() as tmp:
        images_dir = __import__("pathlib").Path(tmp) / "images"
        StubWorker(frames)._write_frames(got, images_dir)
        names = sorted(os.listdir(images_dir))
        ok &= check("落盘成 frame_0000.. 连续编号", names == [f"frame_{i:04d}.png" for i in range(len(got))],
                    str(names[:3]) + " …")
        ok &= check("目录里只有图片(多一个文件下游就 abort)",
                    all(n.endswith(".png") for n in names), str(names))
    return ok


# ── T4 SDK 消费循环 ────────────────────────────────────────────────────────
def t4_sdk_consume_loop(frames):
    print("\n\033[1;34m[T4] SDK 消费循环(桩 RabbitMQ + 真 Redis TCP)\033[0m", flush=True)
    try:
        from fakeredis import TcpFakeServer
    except ImportError:
        print("  \033[1;33m⚠️  跳过:没装 fakeredis。装一下再来:pip install fakeredis\033[0m")
        RESULTS.append(("T4 SDK 消费循环", "", True, "跳过(没装 fakeredis)"))
        return True

    import redis as redis_mod
    import algorithm_sdk.base as sdk_base

    # 桩 RabbitMQClient:只替掉传输层,SDK 的 consume→handle→publish→ack 循环原样跑。
    task_q: "queue.Queue[dict]" = queue.Queue()
    published: list[tuple[str, dict]] = []

    class FakeRabbit:
        def __init__(self, config):
            self.config = config

        def check_ready(self):
            pass

        def consume(self, timeout: float = 1.0):
            try:
                return task_q.get(timeout=timeout)
            except queue.Empty:
                return None

        def publish(self, queue_name, message):
            published.append((queue_name, message))

        def ack(self):
            pass

        def close(self):
            pass

    sdk_base.RabbitMQClient = FakeRabbit

    # 真 Redis(TCP socket),让 redis-py 走真网络栈
    port = 6399
    for candidate in range(6399, 6420):
        try:
            server = TcpFakeServer(("127.0.0.1", candidate), server_type="redis")
            port = candidate
            break
        except OSError:
            continue
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.3)

    conn = redis_mod.Redis(host="127.0.0.1", port=port, decode_responses=False)
    for key, arr in frames.items():
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        conn.set(key.encode("utf-8"), buf.getvalue())

    cfg = {
        "redis": {"host": "127.0.0.1", "port": port, "password": None, "db": 0,
                  "socket_timeout": 10},
        "rabbitmq": {"host": "127.0.0.1", "port": 5672, "username": "u", "password": "p",
                      "virtual_host": "/", "task_queue": "tilt.selftest",
                      "result_queue": "tilt.selftest.result", "heartbeat": 60,
                      "socket_timeout": 10, "operation_timeout": 30},
        "runtime": {"container_name": "tilt_selftest", "health_ttl": 5, "stale_after": 60},
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as fh:
        import yaml
        yaml.safe_dump(cfg, fh)
        cfg_path = fh.name

    errors: list[BaseException] = []

    def run_worker():
        try:
            TiltWorker(config_path=cfg_path).run()
        except BaseException as exc:      # noqa: BLE001
            errors.append(exc)
            log.error("worker 退出: %s", traceback.format_exc())

    thread = threading.Thread(target=run_worker, daemon=True)
    thread.start()

    # 等 worker 就绪(SAM3 预热 + 健康探测)
    deadline = time.time() + 240
    while time.time() < deadline and not published and not errors:
        time.sleep(0.5)

    # 投递任务
    payload = {
        "task_id": "t4:001:0:defect_worker",
        "type_list": ["tilt"],
        "images": {"current_images": list(frames), "current_image": ""},
        "params": {},
    }
    task_q.put(payload)

    deadline = time.time() + 600
    while time.time() < deadline and not published and not errors:
        time.sleep(1.0)

    ok = True
    ok &= check("worker 消费到任务并回了结果", bool(published),
                f"{len(published)} 条" + (f" / 异常 {errors[0]!r}" if errors else ""))
    if published:
        qname, msg = published[0]
        print(json.dumps(msg, ensure_ascii=False, indent=2))
        ok &= check("投到结果队列", qname == "tilt.selftest.result", qname)
        ok &= check("task_id 对得上", msg.get("task_id") == "t4:001:0:defect_worker",
                    str(msg.get("task_id")))
        ok &= check("信封键序 = task_id,status,latency_ms,error,data",
                    list(msg.keys()) == ["task_id", "status", "latency_ms", "error", "data"],
                    str(list(msg.keys())))
        ok &= check("status = SUCCESS", msg.get("status") == "SUCCESS", str(msg.get("status")))
        ok &= check("error 是空字符串", msg.get("error") == "", repr(msg.get("error")))
        ok &= check("data = {type, results}", list(msg.get("data", {})) == ["type", "results"],
                    str(list(msg.get("data", {}))))
        item = (msg.get("data", {}).get("results") or [{}])[0]
        ok &= check("结果项 = label/confidence/shape/items/attributes",
                    {"label", "confidence", "shape", "items", "attributes"} <= set(item),
                    str(sorted(item)))
        ok &= check("label = tilt", item.get("label") == "tilt", str(item.get("label")))
        ok &= check("shape = polygon", item.get("shape") == "polygon", str(item.get("shape")))
        ok &= check("items = []", item.get("items") == [], str(item.get("items")))
        value = (item.get("attributes") or {}).get("tilt_block", "")
        ok &= check(f"attributes.tilt_block == {REFERENCE_VALUE}", value == REFERENCE_VALUE, repr(value))
    ok &= check("健康键写进 Redis 了",
                bool(conn.get(b"health.tilt_selftest.ok")),
                repr(conn.get(b"health.tilt_selftest.ready")))

    try:
        os.unlink(cfg_path)
    except OSError:
        pass
    server.shutdown()
    return ok


# ── T5 长任务期间的健康键 ──────────────────────────────────────────────────
def t5_health_during_long_task():
    """回归测试:任务跑得比 stale_after 还久时,健康键不能误报「推进超时」。

    ⚠️ 这条曾经是真 bug:SDK 的 last_progress 只在**任务之间**刷新,
    一次 190s 的推理会让容器在整整 190s 里报 ready=false/"主消费循环推进超时",
    平台据此可能认为容器死了。
    """
    print("\n\033[1;34m[T5] 长任务期间的健康键(stale_after=3s,任务跑 12s)\033[0m", flush=True)
    try:
        from fakeredis import TcpFakeServer
    except ImportError:
        print("  \033[1;33m⚠️  跳过:没装 fakeredis\033[0m")
        RESULTS.append(("T5 长任务期间的健康键", "", True, "跳过(没装 fakeredis)"))
        return True

    import redis as redis_mod
    from algorithm_sdk.config import RedisConfig, RuntimeConfig
    from algorithm_sdk.runtime import HealthHeartbeat
    from threading import Event

    port = 6499
    server = None
    for candidate in range(6499, 6520):
        try:
            server = TcpFakeServer(("127.0.0.1", candidate), server_type="redis")
            port = candidate
            break
        except OSError:
            continue
    if server is None:
        print("  \033[1;33m⚠️  跳过:端口都被占了\033[0m")
        RESULTS.append(("T5 长任务期间的健康键", "", True, "跳过(没端口)"))
        return True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.3)

    conn = redis_mod.Redis(host="127.0.0.1", port=port, decode_responses=True,
                            socket_timeout=10)
    # health_ttl 调大一点:续写间隔 = ttl/3,间隔太短时 fakeredis 的 socket 容易超时。
    rt = RuntimeConfig(container_name="tilt_hb", health_ttl=10, stale_after=3)
    rc = RedisConfig(host="127.0.0.1", port=port, password=None, db=0, socket_timeout=10)
    stop = Event()
    hb = HealthHeartbeat(rt, rc, lambda: None, stop)
    hb.start()
    hb.prepared()

    # 模拟 SDK 主循环:空闲时每轮都刷新 last_progress(base.py 里就是这个)。
    # 任务执行时主循环**停住**不刷新 —— 那才是这个 bug 的成因。
    loop_alive = Event()
    loop_alive.set()

    def refresher():
        while not stop.is_set():
            if loop_alive.is_set():
                hb.last_progress = time.monotonic()
            time.sleep(0.5)

    threading.Thread(target=refresher, daemon=True).start()

    def ready():
        raw = conn.get("health.tilt_hb.ready")
        return json.loads(raw) if raw else {}

    def wait_ready(pred, timeout=20.0):
        """轮询等健康键满足条件。

        健康键每 health_ttl/3 秒才续写一次,读一次可能拿到**上一轮**的值;
        而且刚 start() 时读到的可能是 prepared() 之前的旧值。
        """
        deadline = time.time() + timeout
        r = {}
        while time.time() < deadline:
            try:
                r = ready()
            except Exception:
                time.sleep(0.5)
                continue
            if pred(r):
                return r
            time.sleep(0.5)
        return r

    ok = True
    r = wait_ready(lambda v: v.get("ready") is True)
    ok &= check("空闲时 ready = true", r.get("ready") is True, str(r))

    # 任务执行:主循环停住(不刷新 last_progress)+ 标记忙。
    # 一次推理 8 秒,远超 stale_after=3 秒。
    loop_alive.clear()
    hb.set_busy(True)
    time.sleep(8)
    r = wait_ready(lambda v: v.get("reason") == "任务执行中", timeout=15)
    ok &= check("任务执行 8s(>stale_after=3s)后仍然 ready",
                r.get("ready") is True, str(r))
    ok &= check("理由是「任务执行中」,不是「推进超时」",
                r.get("reason") == "任务执行中", str(r))

    # 任务结束:主循环恢复推进,标记解除
    loop_alive.set()
    hb.set_busy(False)
    r = wait_ready(lambda v: v.get("reason") == "运行中", timeout=15)
    ok &= check("任务结束回到空闲,理由恢复「运行中」",
                r.get("reason") == "运行中", str(r))

    # 真卡死:主循环停了,也没标忙 —— 必须仍然被检出
    loop_alive.clear()
    r = wait_ready(lambda v: v.get("ready") is False, timeout=20)
    ok &= check("真卡死时仍然报 ready=false",
                r.get("ready") is False, str(r))
    ok &= check("真卡死的理由是「主消费循环推进超时」",
                r.get("reason") == "主消费循环推进超时", str(r))

    stop.set()
    hb.close()
    server.shutdown()
    return ok


# ── main ────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="跳过要跑管线的测试")
    ap.add_argument("--image-dir", default=os.environ.get(
        "CHECK_IMAGE_DIR", os.path.join(REPO, "data", "pole1", "images")))
    args = ap.parse_args()

    frames, _paths = load_frames(args.image_dir)

    # 本批测试图是 **8 帧**,超过生产闸门的上限(5~7 张)。跑管线的用例(T1/T2c)
    # 把上限放开,只测信封/数值/掩码;闸门本身在 T2d(< 5)和 T2e(> 7)里单独测。
    worker_mod.MAX_IMAGES = 0

    tests = []
    if not args.fast:
        tests.append(("T1 信封+数值", lambda: t1_envelope_and_value(frames)))
    tests.append(("T2 失败路径", lambda: t2_failure_paths(frames, args.image_dir)))
    tests.append(("T3 帧序", lambda: t3_frame_order(frames)))
    if not args.fast:
        tests.append(("T4 SDK 消费循环", lambda: t4_sdk_consume_loop(frames)))
    tests.append(("T5 长任务健康键", lambda: t5_health_during_long_task()))

    failed = 0
    for name, fn in tests:
        try:
            if not fn():
                failed += 1
        except Exception:
            failed += 1
            print(f"  \033[1;31m❌ {name} 抛异常\033[0m")
            traceback.print_exc()

    print("\n" + "=" * 60)
    for name, _sub, ok, detail in RESULTS:
        print(f"  {'✅' if ok else '❌'} {name}" + (f"  —— {detail}" if detail else ""))
    print("=" * 60)
    print(f"{'全部通过 ✅' if failed == 0 else f'{failed} 项失败 ❌'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
