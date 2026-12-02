# Flow-ERD
# Copyright (c) 2026 NAVER LABS Corp.
# Derived from CAT-K (https://github.com/NVlabs/catk),
# Copyright (c) NVIDIA CORPORATION & AFFILIATES.
# NVIDIA Source Code License for CAT-K (licenses/NVIDIA_CATK_LICENSE):
# research or evaluation purposes only.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-CAT-K
#
# Training and evaluation image for Flow-ERD on WOMD: a CUDA 12.4 base image,
# CPython 3.11.9 built from source, the pinned Python packages from
# install/requirements.txt, and the PyG extensions built for torch 2.4.

FROM nvidia/cuda:12.4.1-cudnn-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.11.9
ENV TZ=Etc/UTC

# System packages: a C toolchain and the headers CPython links against, plus
# ffmpeg for rollout videos and git for version stamps. ImageMagick is removed
# because nothing in this image uses it.
RUN apt-get update -y \
    && apt-get install -y --no-install-recommends \
        build-essential curl ffmpeg git tk-dev wget \
        libbz2-dev libffi-dev libgdbm-dev liblzma-dev libncurses5-dev \
        libnss3-dev libreadline-dev libsqlite3-dev libssl-dev zlib1g-dev \
    && apt-get purge -y imagemagick imagemagick-6-common \
    && rm -rf /var/lib/apt/lists/*

# CPython from source, so that the interpreter is exactly the pinned version.
RUN cd /tmp \
    && wget -q "https://www.python.org/ftp/python/${PYTHON_VERSION}/Python-${PYTHON_VERSION}.tgz" \
    && tar -xzf "Python-${PYTHON_VERSION}.tgz" \
    && cd "Python-${PYTHON_VERSION}" \
    && ./configure --enable-optimizations \
    && make -j"$(nproc)" install \
    && cd / \
    && rm -rf "/tmp/Python-${PYTHON_VERSION}" "/tmp/Python-${PYTHON_VERSION}.tgz" \
    && update-alternatives --install /usr/bin/python python /usr/local/bin/python3.11 1 \
    && curl -sS https://bootstrap.pypa.io/get-pip.py | python3.11

# Python packages. torch_scatter and torch_cluster come from the PyG wheel index
# for torch 2.4 + cu121; the Waymo package is installed without its dependency
# list so that it cannot replace the pinned TensorFlow.
COPY install/requirements.txt /tmp/requirements.txt
RUN python3.11 -m pip install --no-cache-dir -r /tmp/requirements.txt \
    && python3.11 -m pip install --no-cache-dir torch_geometric==2.8.0 \
    && python3.11 -m pip install --no-cache-dir torch_scatter==2.1.2 torch_cluster==1.6.3 \
        -f https://data.pyg.org/whl/torch-2.4.0+cu121.html \
    && python3.11 -m pip install --no-cache-dir --no-deps waymo-open-dataset-tf-2-12-0==1.6.7

WORKDIR /opt/flow-erd
COPY . /opt/flow-erd
RUN python3.11 scripts/internal/doctor.py --strict-dependencies

CMD ["/bin/bash"]
