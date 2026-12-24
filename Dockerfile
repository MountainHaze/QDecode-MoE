# syntax=docker/dockerfile:1
# 扩展在首次调用时编译，保留 nvcc、开发头文件和 Compute Sanitizer。
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04

ENV CUDA_HOME=/usr/local/cuda \
    PATH=/opt/venv/bin:/usr/local/cuda/bin:${PATH} \
    PYTHONUTF8=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates cuda-sanitizer-13-0 python3-dev python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv \
    && nvcc --version && compute-sanitizer --version \
    && nvcc --list-gpu-arch | grep -qx compute_90 \
    && nvcc --list-gpu-arch | grep -qx compute_120

# 依赖先单独成层，修改算子源码无需重新下载 PyTorch。
RUN python -m pip install setuptools==80.9.0 wheel==0.45.1 \
    && python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu130 \
    && python -m pip install transformers==4.57.3 safetensors==0.7.0 ninja==1.13.0 \
    && python -c "import torch; assert torch.version.cuda == '13.0' and torch.distributed.is_nccl_available()"

WORKDIR /opt/qdecode
COPY pyproject.toml ./
COPY qdecode/ qdecode/
RUN python -m pip install --no-build-isolation -e . && python -m pip check
COPY scripts/ scripts/
COPY configs/ configs/
COPY docker/ docker/

# Compose 将工作目录外的输入、编译缓存和实验结果分别挂载。
ENV HOME=/tmp \
    USER=qdecode \
    HF_HUB_OFFLINE=1 \
    MAX_JOBS=2
USER 1000:1000
CMD ["python", "-m", "qdecode", "--help"]
