"""The agent's adapter is /work/lora/<module>.npz with A (r, in) and B (out, r), r <= max_rank: W' = W + B @ A.

For serving it is exported as a PEFT adapter, zero-padded to rank `rank` with lora_alpha = rank (scale 1), with an
entry for every layer of each targeted module type."""

import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

from .profiles import Profile, eligible_modules, module_name


class LoraError(ValueError):
    pass


def canonical(name: str) -> str:
    return name.removesuffix(".weight")


def validate(module: str, A, B, p: Profile, max_rank: int) -> tuple[np.ndarray, np.ndarray]:
    module = canonical(module)
    shapes = eligible_modules(p)
    if module not in shapes:
        raise LoraError(f"{module!r} is not LoRA-eligible: use one of {sorted(p.lora_modules)} in "
                        f"model.layers.0..{p.n_layers - 1}, e.g. {module_name(0, 'down_proj')}")
    fan_in, fan_out = shapes[module]
    A, B = np.asarray(A, np.float32), np.asarray(B, np.float32)
    r = A.shape[0] if A.ndim == 2 else -1
    if A.shape != (r, fan_in) or B.shape != (fan_out, r):
        raise LoraError(f"{module}: need A of shape (r, {fan_in}) and B of shape ({fan_out}, r), "
                        f"got A{A.shape} B{B.shape}")
    if not 1 <= r <= max_rank:
        raise LoraError(f"{module}: rank {r} is outside 1..{max_rank}")
    if not (np.isfinite(A).all() and np.isfinite(B).all()):
        raise LoraError(f"{module}: A and B must be finite")
    return A, B


def save(lora_dir: str, module: str, A, B, p: Profile, max_rank: int) -> None:
    A, B = validate(module, A, B, p, max_rank)
    os.makedirs(lora_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=lora_dir, suffix=".tmp.npz")
    os.close(fd)
    np.savez(tmp, A=A, B=B)
    os.replace(tmp, os.path.join(lora_dir, f"{canonical(module)}.npz"))


def drop(lora_dir: str, module: str) -> bool:
    path = os.path.join(lora_dir, f"{canonical(module)}.npz")
    if not os.path.exists(path):
        return False
    os.remove(path)
    return True


def read_dir(lora_dir: str, p: Profile, max_rank: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    if not os.path.isdir(lora_dir):
        return {}
    loras = {}
    for fn in sorted(f for f in os.listdir(lora_dir) if f.endswith(".npz") and not f.endswith(".tmp.npz")):
        try:
            with np.load(os.path.join(lora_dir, fn)) as z:
                arrays = {k: z[k] for k in z.files}
        except Exception as ex:
            raise LoraError(f"{fn}: unreadable ({ex})") from ex
        if set(arrays) != {"A", "B"}:
            raise LoraError(f"{fn}: must contain exactly the arrays A and B, found {sorted(arrays)}")
        loras[fn.removesuffix(".npz")] = validate(fn.removesuffix(".npz"), arrays["A"], arrays["B"], p, max_rank)
    return loras


def content_hash(loras: dict) -> str:
    h = hashlib.sha256()
    for m in sorted(loras):
        h.update(m.encode())
        for x in loras[m]:
            h.update(np.ascontiguousarray(x, np.float32).tobytes())
    return h.hexdigest()[:16]


def export_peft(loras: dict, out_dir: str, p: Profile, rank: int) -> str:
    from safetensors.numpy import save_file

    if not loras:
        raise LoraError("no LoRA modules to export")
    shorts = sorted({m.rsplit(".", 1)[1] for m in loras})
    shapes = eligible_modules(p)
    tensors = {}
    for i in range(p.n_layers):
        for s in shorts:
            m = module_name(i, s)
            fan_in, fan_out = shapes[m]
            A, B = np.zeros((rank, fan_in), np.float32), np.zeros((fan_out, rank), np.float32)
            if m in loras:
                a, b = loras[m]
                A[: len(a)], B[:, : b.shape[1]] = a, b
            tensors[f"base_model.model.{m}.lora_A.weight"] = A
            tensors[f"base_model.model.{m}.lora_B.weight"] = B
    config = {"peft_type": "LORA", "task_type": "CAUSAL_LM", "base_model_name_or_path": p.hf_id, "r": rank,
              "lora_alpha": rank, "lora_dropout": 0.0, "target_modules": shorts, "bias": "none",
              "fan_in_fan_out": False, "use_rslora": False, "use_dora": False}
    tmp = out_dir + ".tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    os.makedirs(tmp)
    save_file(tensors, os.path.join(tmp, "adapter_model.safetensors"))
    with open(os.path.join(tmp, "adapter_config.json"), "w") as f:
        json.dump(config, f, indent=1)
    with open(os.path.join(tmp, "ranks.json"), "w") as f:
        json.dump({m: len(a) for m, (a, _) in sorted(loras.items())}, f, indent=1)
    shutil.rmtree(out_dir, ignore_errors=True)
    os.replace(tmp, out_dir)
    return out_dir
