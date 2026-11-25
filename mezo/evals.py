"""Evaluate the base or current adapter in memory with lm-eval."""

import hashlib
import json
import math
import time
from itertools import batched

import torch
from lm_eval import simple_evaluate
from lm_eval.tasks import TaskManager
from lm_eval.tasks._yaml_loader import load_yaml

from .config import EvalConfig
from .data import Completion
from .training import completion_batch, completion_loss


class EvaluationDeadline(Exception):
    """The next inference batch would start after the worker's soft deadline."""


@torch.inference_mode()
def evaluate_completions(model, tokenizer, rows: list[Completion], unseen: list[bool],
                         batch_size: int, deadline: float) -> dict:
    """Score reference-answer tokens, including EOS, over the full split and unseen prompts."""
    tokens = unseen_tokens = 0
    nll = unseen_nll = 0.0
    for items in batched(zip(rows, unseen, strict=True), batch_size):
        if time.monotonic() >= deadline:
            raise EvaluationDeadline("Completion evaluation exceeded the worker's soft deadline")
        batch_rows, flags = zip(*items)
        batch = completion_batch(batch_rows, tokenizer.pad_token_id, model.device)
        labels = batch[-1]
        losses = completion_loss(model, *batch, reduction="none").view_as(labels).sum(dim=1).tolist()
        for row, loss, is_unseen in zip(batch_rows, losses, flags, strict=True):
            tokens += row.completion_length
            nll += loss
            if is_unseen:
                unseen_tokens += row.completion_length
                unseen_nll += loss
    if not math.isfinite(nll):
        raise FloatingPointError("Completion evaluation returned a nonfinite loss")
    metrics = {"sample_len": len(rows), "completion_tokens": tokens,
               "token_nll,none": nll / tokens, "perplexity,none": math.exp(nll / tokens),
               "unseen_prompt_examples": sum(unseen), "unseen_prompt_completion_tokens": unseen_tokens}
    if unseen_tokens:
        metrics.update({
            "unseen_prompt_token_nll,none": unseen_nll / unseen_tokens,
            "unseen_prompt_perplexity,none": math.exp(unseen_nll / unseen_tokens),
        })
    return metrics


def task_specs(config: EvalConfig, manager: TaskManager) -> list:
    specs = []
    for name in config.tasks:
        if name not in manager.all_tasks:
            raise ValueError(f"Unknown lm-eval task, group, or tag: {name}")
        if name not in config.dataset_revisions:
            specs.append(name)
            continue
        path = manager.task_index[name].yaml_path
        if name not in manager.all_subtasks or path is None:
            raise ValueError(f"Dataset revision overrides require a YAML leaf task: {name}")
        spec = load_yaml(path, resolve_func=True)
        spec["dataset_kwargs"] = {
            **(spec.get("dataset_kwargs") or {}), "revision": config.dataset_revisions[name],
        }
        specs.append(spec)
    return specs


def sample_fingerprints(samples: dict) -> dict[str, str]:
    fingerprints = {}
    for task, records in samples.items():
        identities = sorted(
            (row["doc_id"], row["filter"], row["doc_hash"], row["prompt_hash"], row["target_hash"])
            for row in records
        )
        fingerprints[task] = hashlib.sha256(json.dumps(identities).encode()).hexdigest()
    return fingerprints


class EvalSuite:
    def __init__(self, config: EvalConfig, seed: int):
        self.config, self.seed = config, seed
        self.manager = TaskManager()
        self.tasks = task_specs(config, self.manager)
        self.baseline_fingerprints = None

    def evaluate(self, model, tokenizer, deadline: float) -> tuple[dict, dict]:
        from lm_eval.models.huggingface import HFLM

        class TimedHFLM(HFLM):
            def _model_call(self, *args, **kwargs):
                check_time()
                return super()._model_call(*args, **kwargs)

            def _model_generate(self, *args, **kwargs):
                check_time()
                return super()._model_generate(*args, **kwargs)

        def check_time():
            if time.monotonic() >= deadline:
                raise EvaluationDeadline("Evaluation exceeded the worker's soft deadline")

        config = self.config
        lm = TimedHFLM(
            pretrained=model, tokenizer=tokenizer, backend="causal",
            batch_size=config.batch_size, max_length=config.max_length,
            enable_thinking=config.enable_thinking,
            think_end_token="</think>" if config.enable_thinking else None,
        )
        check_time()
        result = self.evaluate_lm(lm)
        check_time()
        return result

    def evaluate_lm(self, lm) -> tuple[dict, dict]:
        config = self.config
        if "ifeval" in config.tasks:
            from langdetect import DetectorFactory

            DetectorFactory.seed = self.seed
        result = simple_evaluate(
            model=lm, tasks=self.tasks, task_manager=self.manager, limit=config.limit,
            apply_chat_template=True, num_fewshot=config.num_fewshot, bootstrap_iters=0,
            gen_kwargs={"do_sample": False, "max_gen_toks": config.max_new_tokens},
            random_seed=self.seed, numpy_random_seed=self.seed,
            torch_random_seed=self.seed, fewshot_random_seed=self.seed,
            log_samples=True,
        )
        samples = result.pop("samples")
        fingerprints = sample_fingerprints(samples)
        if self.baseline_fingerprints is None:
            self.baseline_fingerprints = fingerprints
        elif fingerprints != self.baseline_fingerprints:
            raise RuntimeError("Evaluation examples, targets, or prompts changed since baseline")
        result["sample_fingerprints"] = fingerprints
        if "ifeval" in config.tasks:
            result["config"]["ifeval_language_detection_seed"] = self.seed
        return result, samples
