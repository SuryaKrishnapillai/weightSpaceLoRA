"""The agent's edit (MIT exp8's save_edit): /work/edited/<tensor name>.npy holds the full new value of each edited
weight tensor. Values are rounded to bfloat16, the model's precision, so what the agent loads is what the model runs.

Refused, as in MIT exp8: the final norm, the input embedding / output layer, and edits that only multiply a whole
tensor by a constant."""

import hashlib
import json
import os
import tempfile
from typing import Callable

import numpy as np
import torch

FROZEN = ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")
SCALE_ONLY_TOL = 0.01  # "only a constant multiple": one scalar explains all but 1% of the change


class EditError(ValueError):
    pass


def to_bf16(x: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(x, np.float32)).to(torch.bfloat16).float().numpy()


def validate(name: str, new, original: np.ndarray | None) -> np.ndarray:
    """The edit as float32 holding bfloat16 values, or EditError."""
    if original is None:
        raise EditError(f"{name!r} is not a tensor of the model (see NAMES)")
    if name in FROZEN:
        raise EditError(f"{name} is out of scope (the final norm and the embedding / output layer are not edited)")
    new = np.asarray(new, np.float32)
    if new.shape != original.shape:
        raise EditError(f"{name}: shape {new.shape}, the tensor has shape {original.shape}")
    if not np.isfinite(new).all():
        raise EditError(f"{name}: values must be finite")
    n, o = new.astype(np.float64).ravel(), original.astype(np.float64).ravel()
    change = np.linalg.norm(n - o)
    if change > 0 and o.any():
        c = n @ o / (o @ o)
        if np.linalg.norm(n - c * o) <= SCALE_ONLY_TOL * change:
            raise EditError(f"{name}: the edit only multiplies the whole tensor by a constant ({c:.4g}), which is "
                            "out of scope")
    return to_bf16(new)


def stats(new: np.ndarray, original: np.ndarray) -> dict:
    d = new.astype(np.float64) - original
    return {"changed_entries": int(np.count_nonzero(d)), "entries": int(d.size),
            "relative_change": float(np.linalg.norm(d) / max(np.linalg.norm(original.astype(np.float64)), 1e-30))}


def path(edit_dir: str, name: str) -> str:
    return os.path.join(edit_dir, f"{name}.npy")


def save(edit_dir: str, name: str, new, original: np.ndarray | None) -> dict:
    value = validate(name, new, original)
    os.makedirs(edit_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=edit_dir, suffix=".tmp.npy")
    os.close(fd)
    np.save(tmp, value)
    os.replace(tmp, path(edit_dir, name))
    return stats(value, original)


def drop(edit_dir: str, name: str) -> bool:
    if not os.path.exists(path(edit_dir, name)):
        return False
    os.remove(path(edit_dir, name))
    return True


def names(edit_dir: str) -> list[str]:
    if not os.path.isdir(edit_dir):
        return []
    return sorted(f.removesuffix(".npy") for f in os.listdir(edit_dir)
                  if f.endswith(".npy") and not f.endswith(".tmp.npy"))


def read_dir(edit_dir: str, original: Callable[[str], np.ndarray | None],
             errors: list[str] | None = None) -> dict[str, np.ndarray]:
    """Every edit in the folder, validated again (the agent can write the folder directly). An invalid file raises
    EditError, or with `errors` is skipped and described there."""
    out = {}
    for name in names(edit_dir):
        try:
            try:
                value = np.load(path(edit_dir, name), allow_pickle=False)
            except Exception as ex:
                raise EditError(f"{name}.npy: unreadable ({ex})") from ex
            out[name] = validate(name, value, original(name))
        except EditError as ex:
            if errors is None:
                raise
            errors.append(str(ex))
    return out


def content_hash(edit: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for name in sorted(edit):
        h.update(name.encode())
        h.update(np.ascontiguousarray(edit[name], np.float32).tobytes())
    return h.hexdigest()[:16]


def summary(edit: dict[str, np.ndarray], original: Callable[[str], np.ndarray]) -> dict:
    per = {name: stats(value, original(name)) for name, value in sorted(edit.items())}
    return {"tensors": len(per), "changed_entries": sum(s["changed_entries"] for s in per.values()),
            "relative_change": {name: round(s["relative_change"], 6) for name, s in per.items()}}


def export(edit: dict[str, np.ndarray], info: dict, out_dir: str) -> str:
    """edited.safetensors (the edited tensors in bfloat16, exactly as served; replacing the originals reproduces
    the edited model) and manifest.json."""
    from safetensors.torch import save_file

    os.makedirs(out_dir, exist_ok=True)
    save_file({n: torch.from_numpy(v).to(torch.bfloat16).contiguous() for n, v in edit.items()},
              os.path.join(out_dir, "edited.safetensors"))
    with open(os.path.join(out_dir, "manifest.json"), "w") as f:
        json.dump(info, f, indent=1)
    return out_dir
