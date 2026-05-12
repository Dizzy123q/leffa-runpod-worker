FROM nvidia/cuda:12.1.0-cudnn8-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV HF_HOME=/app/Leffa/ckpts/hf_cache

RUN apt-get update && apt-get install -y \
    python3 python3-pip git wget \
    libgl1 libglib2.0-0 \
    gcc g++ \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu121

RUN git clone https://github.com/franciszzj/Leffa.git && \
    cd Leffa && \
    pip3 install -r requirements.txt && \
    pip3 install runpod huggingface_hub

RUN pip3 install 'git+https://github.com/facebookresearch/detectron2.git'

WORKDIR /app/Leffa

RUN python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='franciszzj/Leffa', local_dir='./ckpts')"

COPY handler.py .

CMD ["python3", "handler.py"]
