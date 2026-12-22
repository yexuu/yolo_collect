# yolo_collect 镜像（由 package.sh build 调用，构建上下文为项目根目录）
#
# 基础镜像为多架构 CUDA 运行时，经 docker.1ms.run 加速拉取 Docker Hub；
# 在哪种架构的机器上构建，得到的就是哪种架构的镜像。
# 两套 Python 环境共用系统 Python 的 torch：
#   系统 Python      主进程：抽帧、YOLO、比对、上传
#   /opt/vlx_venv    VLX-Seek 子进程（transformers 5.x，继承系统包后覆盖）
# 模型不进镜像，运行时只读挂载到 /models；容器内不联网下载模型。
ARG BASE_IMAGE=docker.1ms.run/nvidia/cuda:13.0.2-cudnn-runtime-ubuntu24.04
FROM ${BASE_IMAGE}

ARG PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple/
# apt 镜像站主机名（替换 Ubuntu 官方源），置空则保持官方源
ARG APT_MIRROR=mirrors.cloud.tencent.com
ARG TORCH_VERSION=2.11.0
ARG TORCHVISION_VERSION=0.26.0
ENV PIP_INDEX_URL=${PIP_INDEX_URL} PIP_NO_CACHE_DIR=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 PYTHONUNBUFFERED=1 \
    DEBIAN_FRONTEND=noninteractive TZ=Asia/Shanghai

# tzdata：定时模式按北京时间判断“到点”和“昨天”
RUN if [ -n "$APT_MIRROR" ]; then \
      find /etc/apt \( -name '*.list' -o -name '*.sources' \) -exec sed -i -E \
        "s#(archive|security|ports)\.ubuntu\.com#$APT_MIRROR#g" {} +; \
    fi \
    && apt-get update \
    && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv libgl1 libglib2.0-0 tzdata \
    && ln -snf /usr/share/zoneinfo/$TZ /etc/localtime \
    && apt-get clean && rm -rf /var/lib/apt/lists/*

# 系统自带的 pip 24.0 遇到下载中断会把半个文件当成完整文件，报哈希不符；
# 先升到支持断点续传的版本（装到 /usr/local，不动 apt 装的那份）
RUN python3 -m pip install --timeout 120 --retries 5 --ignore-installed \
      'pip>=25.1' \
    && python3 -m pip --version
ENV PIP_RESUME_RETRIES=20 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=5

# torch 必须是带 CUDA 的版本；把版本写进约束文件，后续安装不得改动它
RUN python3 -m pip install \
      torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION} \
    && python3 -c "import torch; \
print('torch', torch.__version__, 'cuda', torch.version.cuda, \
torch._C._cuda_getArchFlags()); \
assert torch.version.cuda, 'torch 不是 CUDA 版本'" \
    && python3 -m pip list --format=freeze | grep -E '^(torch|torchvision)==' \
      > /opt/constraints.txt

WORKDIR /app
COPY requirements.txt requirements-vlx.txt ./
RUN python3 -m pip install \
      -c /opt/constraints.txt -r requirements.txt \
    && python3 -c "import torch, ultralytics, cv2, requests"

RUN python3 -m venv --system-site-packages /opt/vlx_venv \
    && python3 -m pip --python /opt/vlx_venv/bin/python install \
      -c /opt/constraints.txt -r requirements-vlx.txt \
    && /opt/vlx_venv/bin/python -c \
      "import transformers.models.qwen3_5, timm, einops, cv2; print(transformers.__version__)"

COPY app/ ./app/
COPY third_party/ ./third_party/
COPY config/config.docker.ini ./config/config.ini

ENV APP_CONFIG=/app/config/config.ini HF_HOME=/app/data/hf \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    YOLO_CONFIG_DIR=/app/data/ultralytics YOLO_OFFLINE=1
CMD ["python3", "-m", "app.main"]
