"""Names predefined in the agent's kernel (MIT exp8's helpers, with save_edit replaced by save_lora)."""

import json
import os

import numpy as np
import torch
from safetensors import safe_open

from . import lora_io
from .profiles import PROFILES, eligible_modules

torch.set_grad_enabled(False)

_MODEL_DIR = os.environ.get("LAB_MODEL_DIR", "/model")
_LORA_DIR = os.environ.get("LAB_LORA_DIR", "/work/lora")
_PROMPT_FORMAT = os.environ.get("LAB_EVAL_PROMPT_FORMAT", "/work/eval_prompt_format.txt")
_PROFILE = PROFILES[os.environ.get("LAB_PROFILE", "qwen3_0p6b")]
MAX_RANK = int(os.environ.get("LAB_MAX_RANK", "16"))
ELIGIBLE = eligible_modules(_PROFILE)


def _tensor_files() -> dict[str, str]:
    index = os.path.join(_MODEL_DIR, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return {k: os.path.join(_MODEL_DIR, v) for k, v in json.load(f)["weight_map"].items()}
    path = os.path.join(_MODEL_DIR, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        return dict.fromkeys(f.keys(), path)


_FILES = _tensor_files()
NAMES = sorted(_FILES)
SHAPES = {}
for _name in NAMES:
    with safe_open(_FILES[_name], framework="pt") as _f:
        SHAPES[_name] = tuple(_f.get_slice(_name).get_shape())


def load_original(name: str) -> torch.Tensor:
    with safe_open(_FILES[name], framework="pt") as f:
        return f.get_tensor(name).float()


def get_lora(module: str) -> tuple[torch.Tensor, torch.Tensor]:
    with np.load(os.path.join(_LORA_DIR, f"{lora_io.canonical(module)}.npz")) as z:
        return torch.from_numpy(z["A"].copy()), torch.from_numpy(z["B"].copy())


def lora_delta(module: str) -> torch.Tensor:
    A, B = get_lora(module)
    return B @ A


def _rank(path: str) -> int:
    with np.load(path) as z:
        return int(z["A"].shape[0])


def loras() -> dict[str, int]:
    if not os.path.isdir(_LORA_DIR):
        return {}
    return {fn.removesuffix(".npz"): _rank(os.path.join(_LORA_DIR, fn))
            for fn in sorted(os.listdir(_LORA_DIR)) if fn.endswith(".npz") and not fn.endswith(".tmp.npz")}


def load(name: str) -> torch.Tensor:
    w = load_original(name)
    module = lora_io.canonical(name)
    return w + lora_delta(module) if module in loras() else w


def save_lora(module: str, A, B) -> str:
    A = A.detach().float().cpu().numpy() if isinstance(A, torch.Tensor) else np.asarray(A, np.float32)
    B = B.detach().float().cpu().numpy() if isinstance(B, torch.Tensor) else np.asarray(B, np.float32)
    lora_io.save(_LORA_DIR, module, A, B, _PROFILE, MAX_RANK)
    module = lora_io.canonical(module)
    dw = np.linalg.norm(B.astype(np.float64) @ A.astype(np.float64))
    w = np.linalg.norm(load_original(module + ".weight").double().numpy())
    return f"saved LoRA {module}: rank {A.shape[0]}, |B@A| = {dw:.4g} ({dw / w:.3%} of |W|)"


def drop_lora(module: str) -> bool:
    return lora_io.drop(_LORA_DIR, module)


def grade(item: dict, text: str, finish_reason: str = "stop", n_tokens: int | None = None) -> dict:
    """Grade one answer to a practice item as the forward-pass tool does. n_tokens defaults to the answer's token
    count plus the end-of-turn token, as the tool counts it."""
    from .tasks import get_task

    if n_tokens is None:
        n_tokens = len(tok.encode(text, add_special_tokens=False).ids) + 1
    task = get_task(os.environ["LAB_TASK"], int(os.environ.get("LAB_MAX_CONCISE_TOKENS", "32")))
    return task.grade(item, text, finish_reason, n_tokens)


def eval_prompt(user_message: str) -> str:
    with open(_PROMPT_FORMAT) as f:
        return f.read().replace("<<<USER_MESSAGE>>>", user_message)


try:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(os.path.join(_MODEL_DIR, "tokenizer.json"))
except Exception:
    tok = None
