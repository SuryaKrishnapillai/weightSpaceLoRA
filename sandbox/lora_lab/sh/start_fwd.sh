#!/usr/bin/env bash
# (Re)start the forward server as root in the GPU venv.
set -euo pipefail
LAB=${LAB_ROOT:-/opt/lab}
source /srv/lab/config.env
pkill -f "lora_lab.fwd_server" 2>/dev/null || true
sleep 1
cd /
# venv bin on PATH for JIT build tools (ninja); PyTorch sampler instead of FlashInfer's JIT-compiled one
PATH="/opt/gpu-venv/bin:$PATH" VLLM_USE_FLASHINFER_SAMPLER=0 PYTHONPATH="$LAB" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 \
  setsid nohup /opt/gpu-venv/bin/python -P -m lora_lab.fwd_server \
    --task "$TASK" --profile "$PROFILE" --max-rank "$MAX_RANK" --backend "$BACKEND" \
    --gpu-memory-utilization "$GPU_MEM" --max-concise-tokens "$MAX_CONCISE_TOKENS" \
    > /srv/lab/logs/fwd.log 2>&1 < /dev/null &
echo $! > /srv/lab/fwd.pid
