# Modal sandbox image. torch 2.14 (pinned by vllm 0.33) is built for CUDA 13.0, hence the matching devel base.
FROM nvidia/cuda:13.0.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    UV_NO_CACHE=1 \
    UV_LINK_MODE=copy \
    PYTHONDONTWRITEBYTECODE=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-dev python3-venv ca-certificates curl git build-essential procps util-linux \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/0.13.4/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh

# root-only GPU venv: forward server and graders
RUN uv venv /opt/gpu-venv --python /usr/bin/python3 \
    && uv pip install --python /opt/gpu-venv/bin/python \
        "vllm==0.33.0" "transformers>=5.16.1,<5.21" "safetensors" "numpy" "huggingface_hub" \
        "nltk==3.10.4" "langdetect==1.0.9" "immutabledict" \
        "instruction_following_eval @ git+https://github.com/josejg/instruction_following_eval@0c495b2f95155e8b10acb919ae283bfb4d5be6e2"

# the agent's kernel: CPU only, the libraries MIT's exp8 kernel had
RUN uv venv /opt/kernel-venv --python /usr/bin/python3 \
    && uv pip install --python /opt/kernel-venv/bin/python --index-url https://download.pytorch.org/whl/cpu "torch==2.14.0" \
    && uv pip install --python /opt/kernel-venv/bin/python \
        numpy scipy scikit-learn pandas sympy networkx safetensors tokenizers

ARG MODEL_ID=Qwen/Qwen3-0.6B
ARG MODEL_REVISION=c1899de289a04d12100db370d81485cdf75e47ca
RUN /opt/gpu-venv/bin/python -c "from huggingface_hub import snapshot_download; snapshot_download('${MODEL_ID}', revision='${MODEL_REVISION}', local_dir='/model')" \
    && rm -rf /model/.cache && chmod -R a+rX /model
RUN /opt/gpu-venv/bin/python -m nltk.downloader -d /opt/nltk_data punkt punkt_tab && chmod -R a+rX /opt/nltk_data
ENV NLTK_DATA=/opt/nltk_data HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

RUN useradd -m -u 1001 -s /bin/bash agent
# graders in the kernel too (the prelude's grade() helper), late in the file to keep the layers above cached
RUN uv pip install --python /opt/kernel-venv/bin/python "nltk==3.10.4" "langdetect==1.0.9" "immutabledict" \
        "instruction_following_eval @ git+https://github.com/josejg/instruction_following_eval@0c495b2f95155e8b10acb919ae283bfb4d5be6e2" \
    && rm -rf /opt/kernel-venv/lib/python3*/site-packages/instruction_following_eval/data  # the IFEval test prompts

# practice pools come from scripts/build_data.py
COPY lora_lab /opt/lab/lora_lab
COPY data/practice /opt/lab/data/practice
RUN chmod -R a+rX /opt/lab && chmod 700 /opt/gpu-venv && mkdir -p /work /srv && chmod 700 /srv

WORKDIR /work
