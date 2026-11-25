"""Dataset loading, explicit prompt/completion formatting, and tokenization."""

import hashlib
import json
import random
import re
from dataclasses import dataclass

from .config import DataConfig


@dataclass(frozen=True)
class Completion:
    input_ids: list[int]
    completion_length: int


def gsm8k_example(row: dict) -> tuple[str, str]:
    prompt = f"Q: {row['question']}\nA: Let's think step by step."
    rationale, answer = row["answer"].rsplit("####", 1)
    rationale = re.sub(r"<<[^>]*>>", "", rationale).strip()
    return prompt, f"{rationale}\nThe answer is {answer.strip()}.".strip()


def tokenize_completion(tokenizer, prompt: str | list[dict], answer: str, *,
                        enable_thinking: bool) -> Completion:
    messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
    context = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    )
    context_ids = tokenizer.encode(context, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
    return Completion(context_ids + answer_ids, len(answer_ids))


def split_messages(messages: list[dict]) -> tuple[list[dict], str]:
    if not isinstance(messages, list) or len(messages) < 2 or not all(
        isinstance(message, dict) and message.get("role") in {"system", "user", "assistant"}
        and isinstance(message.get("content"), str) and message["content"].strip()
        for message in messages
    ):
        raise ValueError("Expected a conversation with nonempty text messages")
    if [message["role"] for message in messages[-2:]] != ["user", "assistant"]:
        raise ValueError("Expected the conversation to end with a user and assistant turn")
    return messages[:-1], messages[-1]["content"]


def prepare_completions(config: DataConfig, tokenizer, *, seed: int, max_length: int,
                        enable_thinking: bool) -> tuple[list[Completion], dict]:
    from datasets import load_dataset

    dataset = load_dataset(config.repo, config.subset, split=config.split, revision=config.revision)
    if config.limit is not None:
        if config.limit > len(dataset):
            raise ValueError(f"data.limit exceeds {len(dataset)} rows in {config.split}")
        indices = sorted(random.Random(seed).sample(range(len(dataset)), config.limit))
    else:
        indices = list(range(len(dataset)))
    examples, kept, skipped = [], [], []
    checksum = hashlib.sha256()
    for index in indices:
        row = dataset[index]
        if config.format == "messages":
            try:
                prompt, answer = split_messages(row["messages"])
            except (ValueError, KeyError) as error:
                raise ValueError(f"Invalid conversation at dataset row {index}") from error
        elif config.format == "gsm8k":
            prompt, answer = gsm8k_example(row)
        else:
            prompt, answer = row[config.prompt_field], row[config.completion_field]
            if not all(isinstance(s, str) and s.strip() for s in (prompt, answer)):
                raise ValueError(f"Expected a nonempty prompt and completion at dataset row {index}")
        encoded = tokenize_completion(tokenizer, prompt, answer, enable_thinking=enable_thinking)
        if len(encoded.input_ids) > max_length:
            if config.fail_on_overlength:
                raise ValueError(f"Dataset row {index} has {len(encoded.input_ids)} tokens, "
                                 f"above training.max_length={max_length}")
            skipped.append(index)
            continue
        examples.append(encoded)
        kept.append(index)
        checksum.update(json.dumps([index, prompt, answer], ensure_ascii=False).encode("utf-8") + b"\n")
    if not examples:
        raise ValueError("No training examples fit training.max_length")
    return examples, {
        "kept_rows": kept, "overlength_rows": skipped, "sha256": checksum.hexdigest(),
    }


def unseen_prompts(training: list[Completion], holdout: list[Completion]) -> list[bool]:
    """Mark holdout examples whose formatted prompt tokens never occur in training."""
    train_prompts = {tuple(row.input_ids[:-row.completion_length]) for row in training}
    return [tuple(row.input_ids[:-row.completion_length]) not in train_prompts for row in holdout]
