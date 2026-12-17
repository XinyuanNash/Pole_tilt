"""`python -m tilt_api` —— 直接起服务(不用记 uvicorn 的 `模块:属性` 写法)。

    cd /tilt/src && python -m tilt_api --host 0.0.0.0 --port 8071

等价于:

    cd /tilt/src && python -m uvicorn tilt_api.app:app --host 0.0.0.0 --port 8071

⚠️ `python -m uvicorn app:app` 在这个包里**起不来**:`app.py` 用的是包内相对导入
(`from . import config`),必须以 `tilt_api.app` 这个完整模块名被加载,
否则报 `ImportError: attempted relative import with no known parent package`。
"""

from __future__ import annotations

import argparse
import os
import sys


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m tilt_api",
        description="启动杆塔倾斜角 API(FastAPI + uvicorn)",
    )
    parser.add_argument("--host", default="0.0.0.0", help="监听地址(默认 0.0.0.0)")
    parser.add_argument("--port", type=int,
                        default=int(os.environ.get("TILT_API_PORT", "8012")),
                        help="监听端口(默认 8012,或环境变量 TILT_API_PORT)")
    parser.add_argument("--reload", action="store_true",
                        help="改代码自动重启(开发用;生产别开)")
    parser.add_argument("--log-level", default="info", help="日志级别(默认 info)")
    args = parser.parse_args(argv)

    try:
        import uvicorn
    except ImportError:
        print("缺 uvicorn:pip install uvicorn fastapi", file=sys.stderr)
        return 1

    uvicorn.run(
        "tilt_api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level=args.log_level,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
