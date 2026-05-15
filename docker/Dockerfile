FROM nvidia/cuda:12.2.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.10 python3-pip python3.10-dev \
    git wget curl build-essential \
    libgl1 libglib2.0-0 libsm6 libxrender1 libxext6 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
COPY pyproject.toml .

# Install PyTorch first (CUDA 12.2)
RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu122

# Install package
COPY . .
RUN pip3 install -e ".[dev]"

# Verify GPU access
RUN python3 -c "import torch; print('CUDA:', torch.cuda.is_available())" || true

CMD ["/bin/bash"]
