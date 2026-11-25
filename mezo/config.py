"""Experiment settings and validation without importing the compute stack."""

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path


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


@dataclass(frozen=True)
class DataConfig:
    repo: str
    revision: str
    subset: str | None = None
    split: str = "train"
    format: str = "prompt_completion"
    prompt_field: str = "prompt"
    completion_field: str = "completion"
    limit: int | None = None
    fail_on_overlength: bool = False

    def __post_init__(self):
        pinned_revision("data.revision", self.revision)
        positive_int("data.limit", self.limit, optional=True)
        if self.format not in {"gsm8k", "prompt_completion", "messages"}:
            raise ValueError("data.format must be gsm8k, prompt_completion, or messages")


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
class EvalConfig:
    tasks: list[str]
    batch_size: int
    max_new_tokens: int
    max_length: int
    limit: int | None = None
    num_fewshot: int | None = None
    enable_thinking: bool = False
    dataset_revisions: dict[str, str] = field(default_factory=dict)
    completion_holdout_split: str | None = None
    defer_tasks: bool = False

    def __post_init__(self):
        for name in ("batch_size", "max_new_tokens", "max_length"):
            positive_int(f"eval.{name}", getattr(self, name))
        positive_int("eval.limit", self.limit, optional=True)
        if self.num_fewshot is not None and (type(self.num_fewshot) is not int or self.num_fewshot < 0):
            raise ValueError("eval.num_fewshot must be a nonnegative integer or null")
        names("eval.tasks", self.tasks)
        if type(self.defer_tasks) is not bool or (self.defer_tasks and self.completion_holdout_split is None):
            raise ValueError("eval.defer_tasks requires a completion holdout")
        if type(self.enable_thinking) is not bool:
            raise ValueError("eval.enable_thinking must be a boolean")
        if self.max_new_tokens >= self.max_length:
            raise ValueError("eval.max_new_tokens must be smaller than eval.max_length")
        for task, revision in self.dataset_revisions.items():
            if task not in self.tasks:
                raise ValueError(f"Dataset revision given for unselected eval task {task}")
            pinned_revision(f"eval.dataset_revisions.{task}", revision)


@dataclass(frozen=True)
class RunConfig:
    model: ModelConfig
    eval: EvalConfig
    budget_usd: float
    seed: int
    data: DataConfig | None = None
    training: TrainingConfig | None = None
    eval_every_usd: float | None = None

    def __post_init__(self):
        positive("budget_usd", self.budget_usd)
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if self.training is not None:
            if self.data is None or self.eval_every_usd is None:
                raise ValueError("Training requires data and eval_every_usd")
            if self.data.repo == "openai/gsm8k" and self.data.split != "train":
                raise ValueError("GSM8K training must use the official train split")
            positive("eval_every_usd", self.eval_every_usd)
            if self.eval_every_usd >= self.budget_usd:
                raise ValueError("eval_every_usd must be smaller than budget_usd")
        elif self.data is not None or self.eval_every_usd is not None:
            raise ValueError("Baseline-only runs omit data and eval_every_usd")
        holdout = self.eval.completion_holdout_split
        if holdout is not None:
            if self.data is None or not isinstance(holdout, str):
                raise ValueError("A completion holdout requires training data and a named split")
            if not all(re.fullmatch(r"[A-Za-z0-9_]+", split) for split in (self.data.split, holdout)):
                raise ValueError("A completion holdout requires single named train and evaluation splits")
            if self.data.split == holdout:
                raise ValueError("The completion holdout must use a different split from training")

    @classmethod
    def from_dict(cls, values: dict):
        values = values.copy()
        for key, schema in (("model", ModelConfig), ("eval", EvalConfig),
                            ("data", DataConfig), ("training", TrainingConfig)):
            if values.get(key) is not None:
                values[key] = schema(**values[key])
        return cls(**values)

    @classmethod
    def load(cls, path: Path):
        return cls.from_dict(json.loads(path.read_text()))
