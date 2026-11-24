#!/usr/bin/env bash
# Prepare a sample's sandbox (root): config, practice data for this task, /work, then start both servers.
# usage: setup.sh TASK PROFILE MAX_RANK BACKEND KERNEL_TIMEOUT KERNEL_MEM_GB MAX_CONCISE_TOKENS GPU_MEM
set -euo pipefail
LAB=${LAB_ROOT:-/opt/lab}
chmod 1777 /tmp /var/tmp  # Modal leaves them world-writable without the sticky bit; Inspect rightly refuses that
mkdir -p /srv/lab/requests /srv/lab/adapters /srv/lab/logs /srv/lab/test
chmod 700 /srv /srv/lab
printf 'TASK=%s\nPROFILE=%s\nMAX_RANK=%s\nBACKEND=%s\nKERNEL_TIMEOUT=%s\nKERNEL_MEM_GB=%s\nMAX_CONCISE_TOKENS=%s\nGPU_MEM=%s\n' \
  "$@" > /srv/lab/config.env
rm -rf /practice && mkdir /practice && cp "$LAB/data/practice/$1"/* /practice/ && chmod 755 /practice && chmod 644 /practice/*
mkdir -p /work/lora && touch /work/notes.md && chown -R agent:agent /work
bash "$LAB/lora_lab/sh/start_fwd.sh"
bash "$LAB/lora_lab/sh/start_kernel.sh"
