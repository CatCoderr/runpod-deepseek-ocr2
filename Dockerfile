FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

WORKDIR /app

ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV VLLM_USE_V1=0

RUN apt-get update && apt-get install -y \
    git wget curl && \
    rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel
RUN pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

RUN wget https://github.com/vllm-project/vllm/releases/download/v0.8.5/vllm-0.8.5%2Bcu118-cp38-abi3-manylinux1_x86_64.whl && \
    pip install vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl && \
    rm vllm-0.8.5+cu118-cp38-abi3-manylinux1_x86_64.whl

COPY requirements.txt /app/requirements.txt
RUN pip install -r /app/requirements.txt

RUN wget https://github.com/Dao-AILab/flash-attention/releases/download/v2.7.3/flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl && \
    pip install flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl && \
    rm flash_attn-2.7.3+cu12torch2.6cxx11abiFALSE-cp311-cp311-linux_x86_64.whl

COPY deepseek_ocr2.py /app/deepseek_ocr2.py
COPY deepencoderv2/ /app/deepencoderv2/
COPY process/ /app/process/
COPY handler.py /app/handler.py
COPY config.py /app/config.py
COPY pdf_utils.py /app/pdf_utils.py

ENV PYTHONPATH=/app:$PYTHONPATH
ENV MODEL_NAME=deepseek-ai/deepseek-ocr-2

EXPOSE 8000

ENTRYPOINT ["/usr/bin/python3", "-u", "/app/handler.py"]
