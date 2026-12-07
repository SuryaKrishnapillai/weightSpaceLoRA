"""Tokenize shared/'s practice pools for completion-only training. Rows, prompt format and the train/dev split all
come from weightspace_bench.data; nothing here downloads or filters datasets."""

import hashlib
import json
import random
from dataclasses import dataclass

from .config import DataConfig
from .shared_data import data as shared, protocol


@dataclass(frozen=True)
class Completion:
    input_ids: list[int]
    completion_length: int


def tokenize_completion(tokenizer, prompt: str, answer: str) -> Completion:
    context = tokenizer.apply_chat_template(
        [{"role": "user", "content": prompt}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=protocol.ENABLE_THINKING,
    )
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return Completion(context_ids + answer_ids, len(answer_ids))


def prepare_completions(config: DataConfig, split: str, tokenizer, *, seed: int,
                        max_length: int, limit: int | None = None) -> tuple[list[Completion], dict]:
    """Tokenized prompt/completion pairs of one split ("train", "train1k" or "dev") of the task's practice pool."""
    pairs = shared.sft_pairs(config.task, split)
    if limit is not None:
        if limit > len(pairs):
            raise ValueError(f"limit {limit} exceeds {len(pairs)} {config.task}/{split} rows")
        pairs = [pairs[i] for i in sorted(random.Random(seed).sample(range(len(pairs)), limit))]
    examples, kept, skipped = [], [], []
    checksum = hashlib.sha256()
    for pair in pairs:
        encoded = tokenize_completion(tokenizer, pair["prompt"], pair["completion"])
        if len(encoded.input_ids) > max_length:
            if config.fail_on_overlength:
                raise ValueError(f"{pair['id']} has {len(encoded.input_ids)} tokens, "
                                 f"above training.max_length={max_length}")
            skipped.append(pair["id"])
            continue
        examples.append(encoded)
        kept.append(pair["id"])
        checksum.update(json.dumps([pair["id"], pair["prompt"], pair["completion"]],
                                   ensure_ascii=False).encode("utf-8") + b"\n")
    if not examples:
        raise ValueError("No examples fit training.max_length")
    files = shared.manifest()["files"]
    return examples, {
        "task": config.task, "split": split, "practice_sha256": files[f"practice/{config.task}.jsonl"]["sha256"],
        "dev_split": shared.manifest()["dev"][config.task],
        "train1k_split": shared.manifest()["train1k"][config.task] if split == "train1k" else None, "kept_ids": kept, "overlength_ids": skipped,
        "sha256": checksum.hexdigest(),
    }


def unseen_prompts(training: list[Completion], holdout: list[Completion]) -> list[bool]:
    """Mark holdout examples whose formatted prompt tokens never occur in training."""
    train_prompts = {tuple(row.input_ids[:-row.completion_length]) for row in training}
    return [tuple(row.input_ids[:-row.completion_length]) not in train_prompts for row in holdout]
