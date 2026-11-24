import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "sandbox"))
sys.path.insert(0, os.path.join(ROOT, "src"))

TINY_ID = "trl-internal-testing/tiny-Qwen3ForCausalLM"
TINY_REV = "25bb9b8963688237e94750f6f3e48f1947d3c7a3"


def tiny_model_dir() -> str:
    from huggingface_hub import snapshot_download

    return snapshot_download(TINY_ID, revision=TINY_REV)
