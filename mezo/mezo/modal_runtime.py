"""Shared Modal image and volumes for training and checkpoint evaluation."""

from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
RESULTS_VOLUME = "kavish-mezo-results"
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"), optional_dependencies=["compute"])
    .env({"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_python_source("mezo")
)
cache = modal.Volume.from_name("kavish-mezo-cache", create_if_missing=True)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)

VLLM_VERSION = "0.33.0"
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "lm-eval[ifeval]==0.4.13")
    .env({
        "HF_HOME": "/cache/huggingface", "VLLM_CACHE_ROOT": "/cache/vllm",
        "TOKENIZERS_PARALLELISM": "false", "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # Greedy scoring doesn't require FlashInfer's CUDA sampling extension.
        "VLLM_USE_FLASHINFER_SAMPLER": "0", "VLLM_USE_V2_MODEL_RUNNER": "0",
    })
    .add_local_python_source("mezo")
)
