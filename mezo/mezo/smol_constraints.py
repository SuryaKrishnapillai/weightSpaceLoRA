"""Match Smol-Constraints rows to their upstream IFEval annotations."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from .data import split_messages


def prepare_holdout(data: dict, holdout: dict, upstream: Path, seed: int) -> tuple[list[dict], list[dict]]:
    return prepare_split(data, holdout, upstream, seed)


def has_fixed_arguments(ids: list[str], kwargs: list[dict]) -> bool:
    """Reject annotations that make IFEval invent grading arguments."""
    state = random.getstate()
    try:
        from lm_eval.tasks.ifeval.instructions_registry import INSTRUCTION_DICT

        random.setstate(state)
        for name, arguments in zip(ids, kwargs, strict=True):
            instruction = INSTRUCTION_DICT[name](name)
            instruction.build_description(**arguments)
        return random.getstate() == state
    except (TypeError, ValueError, IndexError):
        return False
    finally:
        random.setstate(state)


def prepare_split(data: dict, manifest: dict, upstream: Path, seed: int, *,
                  allow_unusable: bool = False) -> tuple[list[dict], list[dict]]:
    from datasets import load_dataset
    from pyarrow.parquet import ParquetFile

    dataset = load_dataset(data["repo"], data["subset"], revision=data["revision"],
                           split=manifest["split"])
    if manifest["kept_rows"] != list(range(len(dataset))):
        raise ValueError(f"Expected the full published {manifest['split']} split")
    examples = []
    checksum = hashlib.sha256()
    for index, row in enumerate(dataset):
        messages, reference = split_messages(row["messages"])
        if len(messages) != 1:
            raise ValueError(f"Expected a single user prompt in row {index}")
        examples.append((messages[0]["content"], reference))
        checksum.update(json.dumps([index, messages, reference], ensure_ascii=False).encode() + b"\n")
    if checksum.hexdigest() != manifest["sha256"]:
        raise ValueError(f"Rows differ from the saved {manifest['split']} manifest")

    keys = set(examples)
    annotations = defaultdict(set)
    columns = ["prompt", "response", "instruction_id_list", "kwargs"]
    for batch in ParquetFile(upstream).iter_batches(columns=columns):
        for row in batch.to_pylist():
            key = row["prompt"], row["response"]
            if key in keys:
                ids, kwargs = row["instruction_id_list"], json.loads(row["kwargs"])
                if not ids or len(ids) != len(kwargs):
                    raise ValueError("Invalid IFEval annotation in matched upstream row")
                annotations[key].add(json.dumps([ids, kwargs], sort_keys=True))

    unseen = set(manifest.get("unseen_prompt_rows", ()))
    rows, excluded = [], []
    for index, (prompt, reference) in enumerate(examples):
        matches = annotations[prompt, reference]
        if allow_unusable:
            # Ignore ordering differences and incomplete alternatives for the same pair.
            complete = set()
            has_present_arguments = False
            for match in matches:
                ids, kwargs = json.loads(match)
                if all(value for arguments in kwargs for value in arguments.values()):
                    has_present_arguments = True
                    if not has_fixed_arguments(ids, kwargs):
                        continue
                    canonical = sorted(zip(ids, kwargs, strict=True), key=lambda entry: entry[0])
                    ordered_ids, ordered_kwargs = zip(*canonical)
                    complete.add(json.dumps([ordered_ids, ordered_kwargs], sort_keys=True))
            if len(complete) != 1:
                reason = ("conflicting_annotations" if complete else
                          "invalid_grader_arguments" if has_present_arguments else
                          "incomplete_arguments" if matches else "missing_annotation")
                excluded.append({"key": index, "reason": reason})
                continue
            matches = complete
        if len(matches) != 1:
            raise ValueError(f"Row {index} has {len(matches)} distinct upstream annotations")
        ids, kwargs = json.loads(next(iter(matches)))
        row = {"key": index, "prompt": prompt, "instruction_id_list": ids,
               "kwargs": kwargs, "unseen_in_train": index in unseen}
        # The stock grader drops falsy arguments and can substitute random requirements.
        if any(not value for arguments in kwargs for value in arguments.values()) or (
            not allow_unusable and not has_fixed_arguments(ids, kwargs)
        ):
            excluded.append(row)
        else:
            rows.append(row)

    configure_grader(seed)
    verified = []
    for row in rows:
        _, reference = examples[row["key"]]
        if not grade(row, reference)["prompt_level_strict_acc"]:
            if allow_unusable:
                excluded.append({"key": row["key"], "reason": "reference_fails_grader"})
                continue
            raise ValueError(f"Published reference for row {row['key']} fails its annotation")
        verified.append(row)
    return verified, excluded


def tokenize_prompts(rows, model, options):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model["repo"], revision=model["revision"])
    for row in rows:
        chat = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["prompt"]}], tokenize=False,
            add_generation_prompt=True, enable_thinking=options["enable_thinking"],
        )
        row["input_ids"] = tokenizer.encode(chat, add_special_tokens=False)
        if len(row["input_ids"]) + options["max_new_tokens"] > options["max_length"]:
            raise ValueError(f"Prompt {row['key']} would be truncated")


def configure_grader(seed: int):
    from langdetect import DetectorFactory

    random.seed(seed)
    DetectorFactory.seed = seed


def grade(row: dict, response: str) -> dict:
    from lm_eval.tasks.ifeval.utils import process_results

    return process_results(row, [response])


def accuracy(rows: list[dict]) -> dict:
    prompt_field = "prompt_level_strict_acc"
    instruction_field = "inst_level_strict_acc"
    prompts_passed = sum(row[prompt_field] for row in rows)
    instructions_passed = sum(sum(row[instruction_field]) for row in rows)
    instructions_total = sum(len(row[instruction_field]) for row in rows)
    return {
        "prompts": len(rows), "prompts_passed": prompts_passed,
        "strict_prompt_accuracy": prompts_passed / len(rows),
        "instructions": instructions_total, "instructions_passed": instructions_passed,
        "strict_instruction_accuracy": instructions_passed / instructions_total,
        "responses_at_token_limit": sum(row["at_token_limit"] for row in rows),
    }
