"""IFEval-style format following, graded with IFEval's official checkers (strict, prompt level)."""

import random

from instruction_following_eval import get_examples
from instruction_following_eval.evaluation import test_instruction_following
from langdetect import DetectorFactory

DetectorFactory.seed = 0  # langdetect is random by default; the language/case checkers must grade deterministically

from .core import Task

def check(item: dict, response: str) -> list[bool]:
    example = {"key": 0, "prompt": item["prompt"], "instruction_id_list": item["instruction_id_list"],
               "kwargs": item["kwargs"]}
    state = random.getstate()  # letter_frequency with a non-letter draws a random letter: same draw for every model
    random.seed(f"grade/{item.get('id') or item['prompt'][:80]}")
    try:
        return list(test_instruction_following(example, response, strict=True).follow_instruction_list)
    except Exception:  # a checker crashing on a pathological response counts as not followed
        return [False] * len(item["instruction_id_list"])
    finally:
        random.setstate(state)


def grade(item: dict, text: str, finish_reason: str, n_tokens: int) -> dict:
    followed = check(item, text)
    correct = all(followed)
    failure = None if correct else "cut_at_max_tokens" if finish_reason == "length" else "instruction_not_followed"
    return {"correct": correct, "failure": failure, "instruction_id_list": item["instruction_id_list"],
            "instructions_followed": followed}


def metrics(rec: dict) -> dict[str, float]:
    followed = rec["instructions_followed"]
    return {"accuracy": float(rec["correct"]), "instruction_accuracy": sum(followed) / len(followed)}


def compliance_by_instruction(graded: list[dict]) -> dict:
    counts: dict[str, list[int]] = {}
    for r in graded:
        for iid, ok in zip(r["instruction_id_list"], r["instructions_followed"]):
            counts.setdefault(iid, []).append(int(ok))
    return {"compliance_by_instruction": {k: f"{sum(v)}/{len(v)}" for k, v in sorted(counts.items())}}


def load_test() -> list[dict]:
    return [{"id": f"ifeval_test_{ex['key']}", "source": "ifeval", "prompt": ex["prompt"],
             "instruction_id_list": ex["instruction_id_list"],
             "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in ex["kwargs"]]}
            for ex in get_examples()]


def ifeval_task() -> Task:
    return Task(name="ifeval", practice_file="ifeval_train.jsonl", max_tokens=2048, test_samples=8,
                primary="accuracy", user_message=lambda item: item["prompt"], grade=grade, metrics=metrics,
                extra_summary=compliance_by_instruction)
