"""Score answer letters under the original five-shot MMLU prompt format."""

import hashlib
import math
import statistics
import time
from collections import defaultdict
from itertools import batched


DATASET = "cais/mmlu"
REVISION = "c30699e8356da336a370243923dbaf21066bb9fe"
LETTERS = "ABCD"
COUNTS = {"dev": 285, "validation": 1531, "test": 14042}
METRICS = ("correct", "logp_correct", "option_normalized_logp_correct", "letter_probability_mass")


def question_prompt(row):
    options = "\n".join(f"{letter}. {text}" for letter, text in zip(LETTERS, row["choices"], strict=True))
    return f"{row['question']}\n{options}\nAnswer:"


def fewshot_prefixes(dev):
    examples = defaultdict(list)
    for row in dev:
        examples[row["subject"]].append(f"{question_prompt(row)} {LETTERS[row['answer']]}\n\n")
    if len(examples) != 57 or any(len(rows) != 5 for rows in examples.values()):
        raise ValueError("Expected five MMLU dev examples in each of 57 subjects")
    return {subject: f"The following are multiple choice questions (with answers) about "
            f" {subject.replace('_', ' ')}.\n\n" + "".join(rows) for subject, rows in examples.items()}


def answer_tokens(tokenizer):
    suffix = tokenizer.encode("Answer:", add_special_tokens=False)
    ids = []
    for letter in LETTERS:
        tokens = tokenizer.encode(f" {letter}", add_special_tokens=False)
        joined = tokenizer.encode(f"Answer: {letter}", add_special_tokens=False)
        if len(tokens) != 1 or joined != suffix + tokens:
            raise ValueError(f"Expected a single, separable answer token for {letter}")
        ids.append(tokens[0])
    if len(set(ids)) != 4:
        raise ValueError("The answer choices must map to distinct tokens")
    return ids


def score_split(model, tokenizer, rows, prefixes, split, deadline, *, batch_size=32):
    import torch

    if len(rows) != COUNTS[split] or {row["subject"] for row in rows} != prefixes.keys():
        raise ValueError(f"Incomplete MMLU {split} split")
    option_ids = answer_tokens(tokenizer)
    prompts = [prefixes[row["subject"]] + question_prompt(row) for row in rows]
    tokens = tokenizer(prompts, add_special_tokens=False)["input_ids"]
    max_length = max(map(len, tokens))
    if max_length >= model.config.max_position_embeddings:
        raise ValueError(f"MMLU {split} prompt exceeds the supported context")
    sorted_indices = sorted(range(len(tokens)), key=lambda index: len(tokens[index]))
    outputs = [None] * len(tokens)
    choices = torch.tensor(option_ids, device=model.device)
    with torch.inference_mode():
        for indices in batched(sorted_indices, batch_size):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"MMLU {split} evaluation reached its worker deadline")
            batch = tokenizer.pad({"input_ids": [tokens[index] for index in indices]},
                                  return_tensors="pt").to(model.device)
            mask = batch["attention_mask"]
            position_ids = (mask.cumsum(dim=1) - 1).clamp_min(0)
            logits = model(**batch, position_ids=position_ids, use_cache=False,
                           logits_to_keep=1).logits[:, -1].float()
            option_logits = logits.index_select(-1, choices)
            full = option_logits - logits.logsumexp(dim=-1, keepdim=True)
            normalized = option_logits.log_softmax(dim=-1)
            probability_mass = full.logsumexp(dim=-1).exp()
            predictions = option_logits.argmax(dim=-1)
            for index, raw, norm, mass, prediction in zip(
                    indices, full.tolist(), normalized.tolist(), probability_mass.tolist(),
                    predictions.tolist(), strict=True):
                row = rows[index]
                target = row["answer"]
                outputs[index] = {
                    "id": f"{split}/{index}", "subject": row["subject"],
                    "prompt_sha256": hashlib.sha256(prompts[index].encode()).hexdigest(),
                    "answer": LETTERS[target], "prediction": LETTERS[prediction],
                    "correct": prediction == target, "option_logprobs_abcd": raw,
                    "logp_correct": raw[target], "option_normalized_logp_correct": norm[target],
                    "letter_probability_mass": mass,
                }
    return outputs, {"questions": len(outputs), "max_prompt_tokens": max_length, "answer_token_ids": option_ids}


def mean_metrics(rows):
    return {key: statistics.fmean(row[key] for row in rows) for key in METRICS}


def validation_subjects(validation):
    by_subject = defaultdict(list)
    for row in validation:
        by_subject[row["subject"]].append(row)
    result = {}
    for subject, rows in sorted(by_subject.items()):
        n_correct = sum(row["correct"] for row in rows)
        result[subject] = {"validation_n": len(rows), "validation_correct": n_correct,
                           "validation_accuracy": n_correct / len(rows),
                           "selected": 10 * n_correct > 3 * len(rows)}
    return result


def paired_results(base, model):
    pairs = list(zip(base, model, strict=True))
    for original, scored in pairs:
        if any(original[field] != scored[field] for field in ("id", "subject", "answer", "prompt_sha256")):
            raise ValueError("MMLU questions or prompts do not match the baseline")
    result = mean_metrics(model)
    for key in METRICS:
        differences = [scored[key] - original[key] for original, scored in pairs]
        result[f"delta_{key}"] = statistics.fmean(differences)
        result[f"delta_{key}_ci95_half_width"] = 1.96 * statistics.stdev(differences) / math.sqrt(len(differences))
    return result
