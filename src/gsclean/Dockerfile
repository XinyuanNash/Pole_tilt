# 使用Python 3.8官方镜像
FROM python:3.8.13

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    g++ \
    make \
    cmake \
    libgl1-mesa-glx \
    libx11-xcb1 \
    # 添加OpenCV所需的GLib和X11相关库
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libfontconfig1 \
    libfreetype6 \
    && rm -rf /var/lib/apt/lists/*

# 复制gsclean代码和API服务代码
COPY . .

# 安装Python依赖
RUN pip install --no-cache-dir -r api/requirements.txt

# 配置临时目录
RUN mkdir -p /tmp/gsclean_uploads

# 暴露API端口（根据用户要求改为8112）
EXPOSE 8112

# 启动API服务
CMD ["uvicorn", "api.app:app", "--host", "0.0.0.0", "--port", "8112"]
