"""Experiment settings and validation without importing the compute stack."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from .shared_data import TASKS, protocol


def positive(name: str, value: float) -> None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")


def positive_int(name: str, value: int | None, *, optional: bool = False) -> None:
    if optional and value is None:
        return
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def pinned_revision(name: str, revision: str) -> None:
    if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"{name} must be a full Hugging Face commit SHA")


def names(name: str, values: list[str]) -> None:
    if not isinstance(values, list) or not values or not all(
        isinstance(value, str) and value.strip() for value in values
    ):
        raise ValueError(f"{name} must be a nonempty list of names")
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must contain unique names")


@dataclass(frozen=True)
class ModelConfig:
    repo: str
    revision: str

    def __post_init__(self):
        pinned_revision("model.revision", self.revision)
        if (self.repo, self.revision) != (protocol.MODEL_ID, protocol.MODEL_REVISION):
            raise ValueError(f"model must be the shared protocol's {protocol.MODEL_ID}@{protocol.MODEL_REVISION}")


@dataclass(frozen=True)
class DataConfig:
    """Which shared practice pool to train on (shared/weightspace_bench.data). Training uses its "train" split
    or the pinned "train1k" subset; the "dev" split is reserved for validation."""
    task: str
    split: str = "train"  # "train" (practice minus dev) or "train1k" (pinned subset, <= 1,000 items, shared by all)
    limit: int | None = None  # a seeded random subset of the train split, for smoke tests
    fail_on_overlength: bool = False

    def __post_init__(self):
        if self.task not in TASKS:
            raise ValueError(f"data.task must be one of {TASKS}")
        if self.split not in ("train", "train1k"):
            raise ValueError('data.split must be "train" or "train1k"')
        positive_int("data.limit", self.limit, optional=True)


@dataclass(frozen=True)
class TrainingConfig:
    learning_rate: float
    epsilon: float
    batch_size: int
    max_length: int
    max_steps: int | None
    lora_rank: int | None = None
    lora_alpha: int | None = None
    target_modules: list[str] | None = None
    epochs: int | None = None
    parameterization: str = "lora"
    matmul_precision: str = "highest"

    def __post_init__(self):
        positive("training.learning_rate", self.learning_rate)
        positive("training.epsilon", self.epsilon)
        for name in ("batch_size", "max_length"):
            positive_int(f"training.{name}", getattr(self, name))
        positive_int("training.max_steps", self.max_steps, optional=True)
        positive_int("training.epochs", self.epochs, optional=True)
        if self.parameterization == "lora":
            positive_int("training.lora_rank", self.lora_rank)
            positive_int("training.lora_alpha", self.lora_alpha)
            names("training.target_modules", self.target_modules)
        elif self.parameterization != "full":
            raise ValueError("training.parameterization must be lora or full")
        elif any(value is not None for value in (self.lora_rank, self.lora_alpha, self.target_modules)):
            raise ValueError("Full-parameter training omits LoRA settings")
        if self.matmul_precision not in {"highest", "high"}:
            raise ValueError("training.matmul_precision must be highest or high")


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    budget_usd: float
    seed: int
    eval_steps: int  # dev-split loss every this many updates (and at step 0), for the curves
    checkpoint_steps: list[int]  # save weights at these updates and at the last one; all are scored on dev after
    dev_loss: bool = True  # validation loss on the task's shared dev split
    dev_limit: int | None = None  # first N dev items, for smoke tests
    grid: list | None = None  # [[lr, eps], ...] the launcher's --sweep runs one full run per pair (ignored by a run)

    def __post_init__(self):
        positive("budget_usd", self.budget_usd)
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        positive_int("eval_steps", self.eval_steps)
        if (not isinstance(self.checkpoint_steps, list) or not all(type(s) is int and s > 0 for s in self.checkpoint_steps)
                or self.checkpoint_steps != sorted(set(self.checkpoint_steps))):
            raise ValueError("checkpoint_steps must be a strictly increasing list of positive integers")
        if type(self.dev_loss) is not bool:
            raise ValueError("dev_loss must be a boolean")
        positive_int("dev_limit", self.dev_limit, optional=True)

    @classmethod
    def from_dict(cls, values: dict):
        values = values.copy()
        for key, schema in (("model", ModelConfig), ("data", DataConfig), ("training", TrainingConfig)):
            if values.get(key) is not None:
                values[key] = schema(**values[key])
        return cls(**values)

    @classmethod
    def load(cls, path: Path):
        return cls.from_dict(json.loads(path.read_text()))
