"""Shared Modal image and volumes for training. The image carries shared/'s weightspace_bench and its hash-checked
practice pools, the only training data; benchmark scoring runs from shared/ (weightspace_bench.evaluate)."""

from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT.parent / "shared"
RESULTS_VOLUME = "weightspace-mezo-runs"  # pre-protocol runs are archived on kavish-mezo-results

if modal.is_local():  # refuse to build an image from missing or modified data
    from .shared_data import TASKS, data

    _problems = data.verify(files=[f"practice/{task}.jsonl" for task in TASKS])
    if _problems:
        raise SystemExit("shared training data is not ready (cd ../shared && uv run python -m "
                         "weightspace_bench.data build):\n  " + "\n  ".join(_problems))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_pyproject(str(ROOT / "pyproject.toml"), optional_dependencies=["compute"])
    .env({"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(str(SHARED / "weightspace_bench"), "/root/weightspace_bench")
    .add_local_file(str(SHARED / "data" / "manifest.json"), "/root/data/manifest.json")
    .add_local_dir(str(SHARED / "data" / "local" / "practice"), "/root/data/local/practice")
    .add_local_python_source("mezo")
)
cache = modal.Volume.from_name("kavish-mezo-cache", create_if_missing=True)
results = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
