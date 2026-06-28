FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV FORCE_CUDA=1

RUN apt-get update && apt-get install -y \
    python3 python3-pip python3-dev git wget curl ffmpeg libgl1 libglib2.0-0 \
    build-essential ninja-build \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .

RUN python3 -m pip install --upgrade pip setuptools wheel
RUN python3 -m pip install -r requirements.txt

RUN python3 -m pip install 'git+https://github.com/facebookresearch/detectron2.git'

COPY . .

CMD ["bash"]
