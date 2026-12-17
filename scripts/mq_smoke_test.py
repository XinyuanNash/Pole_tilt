#!/usr/bin/env python
"""杆塔倾斜角 worker 的**真 MQ 端到端**冒烟测试。

和 `check_tilt_worker.py` 的区别:那个不接 broker(桩掉传输层),
这个**真连 Redis + RabbitMQ**,走平台那条路:
    写图进 Redis → 发任务到 MQ → worker 消费 → 结果回到结果队列 → 本脚本取回并校验

    用法:
        # 1) 先起 broker(见 scripts/start_local_mq.sh,或用平台/开发环境的)
        # 2) 起 worker:
        #      docker-compose -f docker/docker-compose.yml up -d tilt-worker
        #    (或者直接起交付镜像:
        #      docker run -d --gpus all --ipc=host \
        #        -v /etc/algorithm/config.yaml:/etc/algorithm/config.yaml:ro \
        #        -v /var/log/algorithm:/var/log/algorithm -v /tilt/work:/tilt/work \
        #        hxy-tilt:1.0.0)
        # 3) 跑本脚本(容器里跑,镜像自带 redis/pika/pillow):
        docker run --rm --network host \
          -v .../Tilt/src:/tilt/src \
          -v .../Tilt/scripts:/tilt/scripts \
          -v .../Tilt/vendor/algorithm_sdk:/tilt/sdk/algorithm_sdk:ro \
          -v .../Tilt/data:/tilt/data:ro \
          -v .../Tilt/docker/algorithm.config.yaml:/etc/algorithm/config.yaml:ro \
          tilt:v1-sdk python /tilt/scripts/mq_smoke_test.py

        参数:
          --config PATH     平台格式的 config.yaml(默认 /etc/algorithm/config.yaml)
          --image-dir DIR   测试图目录(默认 ../data/pole1/images)
          --timeout SEC     等结果的超时(默认 900,一条管线 200~300s)
          --expect-deg X    期望的倾斜角(默认不校验,只打印)

    ⚠️ 本脚本**会往 Redis 写图、往队列投任务** —— 队列名来自 config.yaml,
       别拿生产队列跑。
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)


def _first_dir(*candidates: str) -> str:
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return candidates[-1]


def _first_sdk_parent(*candidates: str) -> str:
    for c in candidates:
        if c and os.path.isfile(os.path.join(c, "algorithm_sdk", "__init__.py")):
            return c
    return candidates[-1]


TILT_SRC = _first_dir(os.environ.get("TILT_SRC") or "", os.path.join(REPO, "src"), "/tilt/src")
SDK_PARENT = _first_sdk_parent(
    os.environ.get("TILT_SDK_DIR") or "", os.path.join(REPO, "vendor"), "/tilt/sdk", "/tilt/vendor")
sys.path.insert(0, TILT_SRC)
sys.path.insert(0, SDK_PARENT)

import cv2
import numpy as np
import pika
import redis as redis_mod
import yaml


def find_config(explicit: str | None) -> str:
    if explicit:
        return explicit
    for c in (os.environ.get("ALGORITHM_CONFIG"),
              "/etc/algorithm/config.yaml",
              os.path.join(REPO, "docker", "algorithm.config.yaml")):
        if c and os.path.isfile(c):
            return c
    raise SystemExit("找不到 config.yaml,用 --config 指定")


def ensure_queue(channel, queue: str) -> None:
    """队列不存在就建一个(durable);存在就直接用。

    平台的队列一般是预先建好的 —— 用**被动**声明探测,失败再**主动**建,
    免得参数不一样(PRECONDITION_FAILED)把连接搞挂。
    """
    probe = channel.channel()
    try:
        probe.queue_declare(queue=queue, passive=True)
        probe.close()
        print(f"  队列已存在: {queue}")
        return
    except Exception:
        try:
            probe.close()
        except Exception:
            pass
    channel.queue_declare(queue=queue, durable=True)
    print(f"  队列已创建: {queue}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--image-dir", default=os.environ.get(
        "CHECK_IMAGE_DIR", os.path.join(REPO, "data", "pole1", "images")))
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--expect-deg", type=float, default=None)
    ap.add_argument("--task-id", default="smoketest:001:0:defect_worker")
    args = ap.parse_args()

    cfg_path = find_config(args.config)
    print(f"配置: {cfg_path}")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    redis_cfg = cfg["redis"]
    mq_cfg = cfg["rabbitmq"]

    # ── 1. 图进 Redis ──────────────────────────────────────────────────────
    paths = sorted(p for p in glob.glob(os.path.join(args.image_dir, "*"))
                   if p.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")))
    if not paths:
        raise SystemExit(f"目录里没有图片: {args.image_dir}")
    print(f"\n[1/4] 写 {len(paths)} 张图进 Redis({redis_cfg['host']}:{redis_cfg['port']} "
          f"db={redis_cfg.get('db', 0)})")
    conn = redis_mod.Redis(
        host=redis_cfg["host"], port=redis_cfg.get("port", 6379),
        password=redis_cfg.get("password"), db=redis_cfg.get("db", 0),
        socket_timeout=redis_cfg.get("socket_timeout", 10),
        decode_responses=False,
    )
    conn.ping()
    keys = []
    for i, path in enumerate(paths):
        arr = cv2.imread(path, cv2.IMREAD_COLOR)
        if arr is None:
            raise SystemExit(f"读不了: {path}")
        key = f"img:{args.task_id.split(':')[0]}:obj001:{i}"
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        conn.set(key.encode("utf-8"), buf.getvalue())
        keys.append(key)
    print(f"  写了 {len(keys)} 个 key,例: {keys[0]}")

    # ── 2. 投递任务 ────────────────────────────────────────────────────────
    print(f"\n[2/4] 投递任务到 {mq_cfg['task_queue']}")
    amqp = pika.ConnectionParameters(
        host=mq_cfg["host"], port=mq_cfg.get("port", 5672),
        virtual_host=mq_cfg.get("virtual_host", "/"),
        credentials=pika.PlainCredentials(mq_cfg["username"], mq_cfg["password"]),
        heartbeat=mq_cfg.get("heartbeat", 60),
        socket_timeout=mq_cfg.get("socket_timeout", 10),
    )
    amqp_conn = pika.BlockingConnection(amqp)
    channel = amqp_conn.channel()
    ensure_queue(channel, mq_cfg["task_queue"])
    ensure_queue(channel, mq_cfg["result_queue"])

    payload = {
        "task_id": args.task_id,
        "type_list": ["tilt"],
        "images": {"current_images": keys, "current_image": ""},
        "params": {},
    }
    channel.basic_publish(
        exchange="", routing_key=mq_cfg["task_queue"],
        body=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        properties=pika.BasicProperties(content_type="application/json",
                                         delivery_mode=2),
        mandatory=True,
    )
    print(f"  已投递: task_id={args.task_id}")

    # ── 3. 等结果 ──────────────────────────────────────────────────────────
    print(f"\n[3/4] 等结果队列 {mq_cfg['result_queue']}(最多 {args.timeout:.0f}s)")
    got: list[dict] = []

    def on_message(ch, method, props, body):
        got.append(json.loads(body.decode("utf-8")))
        ch.stop_consuming()

    channel.basic_consume(queue=mq_cfg["result_queue"], on_message=on_message, auto_ack=True)
    deadline = time.time() + args.timeout
    while not got and time.time() < deadline:
        amqp_conn.process_data_events(time_limit=1.0)
    if not got:
        print("  \033[1;31m❌ 超时,没收到结果\033[0m")
        return 2
    message = got[0]
    print(f"  收到结果(task_id={message.get('task_id')})")

    # ── 4. 校验 ────────────────────────────────────────────────────────────
    print("\n[4/4] 校验信封")
    print(json.dumps(message, ensure_ascii=False, indent=2))
    ok = True

    def chk(name, cond, detail=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"  {'✅' if cond else '❌'} {name}" + (f"  —— {detail}" if detail else ""))

    chk("键序 = task_id,status,latency_ms,error,data",
        list(message.keys()) == ["task_id", "status", "latency_ms", "error", "data"],
        str(list(message.keys())))
    chk("task_id 对得上", message.get("task_id") == args.task_id, str(message.get("task_id")))
    chk("status = SUCCESS", message.get("status") == "SUCCESS", str(message.get("status")))
    chk("error 是空字符串", message.get("error") == "", repr(message.get("error")))
    chk("data = {type, results}", list(message.get("data", {})) == ["type", "results"],
        str(list(message.get("data", {}))))
    chk("data.type = region", message.get("data", {}).get("type") == "region",
        str(message.get("data", {}).get("type")))
    results = message.get("data", {}).get("results") or []
    chk("一个文件夹 → 一个 result", len(results) == 1, f"{len(results)} 个")
    item = results[0] if results else {}
    chk("结果项 = label/confidence/shape/items/attributes",
        {"label", "confidence", "shape", "items", "attributes"} <= set(item),
        str(sorted(item)))
    chk("label = tilt", item.get("label") == "tilt", str(item.get("label")))
    chk("shape = polygon", item.get("shape") == "polygon", str(item.get("shape")))
    chk("items = []", item.get("items") == [], str(item.get("items")))
    value = (item.get("attributes") or {}).get("tilt_block", "")
    chk("attributes.tilt_block 有值", bool(value), repr(value))

    deg = None
    if value:
        try:
            deg = float(value)
        except (TypeError, ValueError):
            deg = None
        chk("角度能解析出来", deg is not None, str(deg))
    if args.expect_deg is not None and deg is not None:
        chk(f"角度 == 期望 {args.expect_deg}°", abs(deg - args.expect_deg) < 0.01, str(deg))

    amqp_conn.close()
    print("\n" + ("全部通过 ✅" if ok else "有失败项 ❌"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
