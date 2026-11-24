#!/usr/bin/env bash
# (Re)start the agent's Python kernel as the unprivileged `agent` user in the CPU venv.
set -euo pipefail
LAB=${LAB_ROOT:-/opt/lab}
source /srv/lab/config.env
pkill -u agent -f "lora_lab.kernel_server" 2>/dev/null || true
sleep 1
mkdir -p /tmp/lab-kernel && chown agent:agent /tmp/lab-kernel && chmod 700 /tmp/lab-kernel
rm -f /tmp/lab-kernel/kernel.sock
su agent -s /bin/bash -c "cd /work && PYTHONPATH=$LAB LAB_PROFILE=$PROFILE LAB_MAX_RANK=$MAX_RANK \
  LAB_TASK=$TASK LAB_MAX_CONCISE_TOKENS=$MAX_CONCISE_TOKENS NLTK_DATA=/opt/nltk_data \
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=8 HOME=/home/agent \
  setsid nohup /opt/kernel-venv/bin/python -m lora_lab.kernel_server --socket /tmp/lab-kernel/kernel.sock \
    --timeout $KERNEL_TIMEOUT --mem-gb $KERNEL_MEM_GB > /tmp/lab-kernel/kernel.log 2>&1 < /dev/null &"
for _ in $(seq 120); do
  [ -S /tmp/lab-kernel/kernel.sock ] && exit 0
  sleep 1
done
echo "kernel server did not start:"; cat /tmp/lab-kernel/kernel.log; exit 1
