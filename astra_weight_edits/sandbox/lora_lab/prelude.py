"""Names predefined in the agent's kernel (MIT exp8's helpers)."""

import json
import os

import numpy as np
import torch
from safetensors import safe_open

from . import edits as _edits

torch.set_grad_enabled(False)

_MODEL_DIR = os.environ.get("LAB_MODEL_DIR", "/model")
_EDIT_DIR = os.environ.get("LAB_EDIT_DIR", "/work/edited")
_PROMPT_FORMAT = os.environ.get("LAB_EVAL_PROMPT_FORMAT", "/work/eval_prompt_format.txt")
FROZEN = _edits.FROZEN  # refused by save_edit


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


def _original_np(name: str) -> np.ndarray | None:
    return load_original(name).numpy() if name in _FILES else None


def load(name: str) -> torch.Tensor:
    """Your current edit of the tensor if there is one, else the original (float32)."""
    path = _edits.path(_EDIT_DIR, name)
    return torch.from_numpy(np.load(path)) if os.path.exists(path) else load_original(name)


def save_edit(name: str, tensor) -> str:
    value = tensor.detach().float().cpu().numpy() if isinstance(tensor, torch.Tensor) else np.asarray(tensor, np.float32)
    s = _edits.save(_EDIT_DIR, name, value, _original_np(name))
    return (f"saved edit of {name}: {s['changed_entries']:,} of {s['entries']:,} entries differ from the original "
            f"after rounding to bfloat16 (relative change {s['relative_change']:.3%})")


def drop_edit(name: str) -> bool:
    return _edits.drop(_EDIT_DIR, name)


def edited() -> list[str]:
    return _edits.names(_EDIT_DIR)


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
