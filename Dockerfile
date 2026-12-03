FROM ghcr.io/astral-sh/uv:0.13.9 AS uv
FROM nvidia/cuda:12.8.0-cudnn-devel-ubuntu22.04

RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential ca-certificates curl ffmpeg git patch \
        libegl1 libgl1 libglib2.0-0 libglu1-mesa libvulkan1 libxkbcommon0 \
        mesa-vulkan-drivers vulkan-tools \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
ENV UV_PYTHON_INSTALL_DIR=/opt/python
RUN uv python install 3.11.18 \
    && ln -s "$(uv python find --managed-python 3.11.18)" /usr/local/bin/python3.11 \
    && python3.11 -m venv /tmp/venv-check && rm -rf /tmp/venv-check

ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics \
    OMNI_KIT_ALLOW_ROOT=1 \
    GALBOT_GPU_A=0 GALBOT_GPU_B=1
WORKDIR /workspace/galbot
CMD ["/bin/bash"]
