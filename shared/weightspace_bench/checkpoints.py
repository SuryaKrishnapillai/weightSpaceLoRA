"""What to evaluate: a checkpoint spec, parsed into the model weights the evaluator loads.

    base                      Qwen3-0.6B at the protocol revision
    peft:<location>           a PEFT LoRA adapter directory (adapter_config.json + adapter_model.safetensors)
    full:<location>           a full Hugging Face checkpoint directory (config.json + *.safetensors)
    astra:<location>          an Astra edit: edited.safetensors (or the directory holding it), whose tensors replace
                              the base model's, exactly as Astra's forward server swapped them into vLLM

<location> is either <volume>/<path> on one of the Modal volumes in VOLUMES (e.g.
weightspace-lora-runs/runs/<run>/trainer/checkpoint-2000, weightspace-mezo-runs/<run>/step-0002000/model) or a local path, which
the CLI uploads to the results volume first.
"""

from dataclasses import dataclass
from pathlib import Path

KINDS = ("base", "peft", "full", "astra")

# Volumes the evaluator mounts read-only at /vol/<name>: lora_finetune's and mezo's artifact volumes.
# Official runs write only to the first three. The archived volumes (runs and results from before the shared training
# protocol; see shared/archive/pre-protocol/) stay mountable read-only so old checkpoints can still be scored.
LORA_VOLUME, MEZO_VOLUME = "weightspace-lora-runs", "weightspace-mezo-runs"
ARCHIVED_VOLUMES = ("weightspace-lora-artifacts", "kavish-mezo-results")
VOLUMES = (LORA_VOLUME, MEZO_VOLUME) + ARCHIVED_VOLUMES
RESULTS_VOLUME = "weightspace-eval-results"
ARCHIVED_RESULTS_VOLUME = "weightspace-bench-results"


@dataclass(frozen=True)
class Checkpoint:
    kind: str
    volume: str | None = None  # a name in VOLUMES or RESULTS_VOLUME; None for base or a not-yet-uploaded local path
    path: str | None = None  # path inside the volume, or a local path when volume is None

    @property
    def remote_path(self) -> str | None:
        return None if self.kind == "base" else f"/vol/{self.volume}/{self.path}"

    def label(self) -> str:
        return "base" if self.kind == "base" else f"{self.kind}:{self.volume or 'local'}/{self.path}"


def parse(spec: str) -> Checkpoint:
    if spec == "base":
        return Checkpoint("base")
    kind, sep, location = spec.partition(":")
    if not sep or kind not in KINDS or kind == "base" or not location:
        raise ValueError(f"checkpoint spec must be 'base' or <kind>:<location> with kind in "
                         f"{KINDS[1:]}; got {spec!r}")
    head, _, rest = location.partition("/")
    if head in VOLUMES + (RESULTS_VOLUME,) and rest:
        return Checkpoint(kind, head, rest.rstrip("/"))
    path = Path(location).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"{location!r} is neither <volume>/<path> on {VOLUMES} nor an existing local path")
    return Checkpoint(kind, None, str(path))


def check_local(ckpt: Checkpoint) -> None:
    """Fail early, before any GPU time, if a local checkpoint is not what its kind says."""
    p = Path(ckpt.path)
    if ckpt.kind == "peft":
        missing = [f for f in ("adapter_config.json",) if not (p / f).is_file()]
        if missing or not any((p / f).is_file() for f in ("adapter_model.safetensors", "adapter_model.bin")):
            raise FileNotFoundError(f"{p} is not a PEFT adapter directory")
    elif ckpt.kind == "full":
        if not (p / "config.json").is_file() or not list(p.glob("*.safetensors")):
            raise FileNotFoundError(f"{p} is not a full Hugging Face checkpoint directory")
    elif ckpt.kind == "astra":
        if not astra_file(p).is_file():
            raise FileNotFoundError(f"no edited.safetensors at {p}")


def astra_file(path: str | Path) -> Path:
    p = Path(path)
    return p / "edited.safetensors" if p.is_dir() else p


# astra_weight_edits/sandbox/lora_lab/edits.py: tensors Astra was never allowed to edit
FROZEN = ("model.norm.weight", "model.embed_tokens.weight", "lm_head.weight")


def load_astra_edit(path: str | Path) -> dict:
    """{tensor name: bfloat16 torch tensor} from an Astra edit export (edits.export writes edited.safetensors)."""
    from safetensors.torch import load_file

    tensors = load_file(str(astra_file(path)))
    frozen = sorted(set(tensors) & set(FROZEN))
    if frozen:
        raise ValueError(f"Astra edits may not touch {frozen}")
    return tensors
