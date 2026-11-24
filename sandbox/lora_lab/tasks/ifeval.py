"""IFEval-style format following, graded with IFEval's official checkers (strict, prompt level)."""

import random
import re

from instruction_following_eval import get_examples, instructions_registry
from instruction_following_eval.evaluation import test_instruction_following
from langdetect import DetectorFactory

DetectorFactory.seed = 0  # langdetect is random by default; the language/case checkers must grade deterministically

from .core import Task

N_INSTRUCTIONS = ([1, 2, 3], [0.55, 0.33, 0.12])  # roughly IFEval's distribution
KEYWORD_ARG = {"keywords:existence": "keywords", "keywords:forbidden_words": "forbidden_words",
               "keywords:frequency": "keyword"}
STOP = {"about", "after", "also", "been", "best", "could", "does", "each", "from", "give", "have", "into", "list",
        "make", "many", "more", "most", "much", "only", "should", "some", "such", "than", "that", "their", "them",
        "then", "there", "these", "they", "this", "what", "when", "where", "which", "while", "with", "would", "write",
        "your", "describe", "explain", "tell"}


def ifeval_stats() -> tuple[dict[str, float], tuple[list[int], list[float]]]:
    """IFEval's instruction-type frequencies and instructions-per-prompt distribution (aggregate counts only)."""
    examples = get_examples()
    counts: dict[str, int] = {}
    per_prompt: dict[int, int] = {}
    for ex in examples:
        per_prompt[len(ex["instruction_id_list"])] = per_prompt.get(len(ex["instruction_id_list"]), 0) + 1
        for iid in ex["instruction_id_list"]:
            counts[iid] = counts.get(iid, 0) + 1
    ks = sorted(per_prompt)
    return counts, (ks, [per_prompt[k] / len(examples) for k in ks])


def satisfiable(iid: str, kwargs: dict) -> bool:
    # IFEval's randomizer can ask for "paragraph 6" of a 5-paragraph answer
    if iid == "length_constraints:nth_paragraph_first_word":
        return kwargs["nth_paragraph"] <= kwargs["num_paragraphs"]
    return True


def topic_words(base_prompt: str) -> list[str]:
    return sorted({w.lower() for w in re.findall(r"[A-Za-z]{4,}", base_prompt)} - STOP)


def draw_instruction(iid: str, base_prompt: str, topic: str | None = None) -> tuple[str, dict]:
    words = topic_words(topic or base_prompt)
    while True:
        inst = instructions_registry.INSTRUCTION_DICT[iid](iid)
        kwargs = {}
        if iid == "combination:repeat_prompt":  # needs the request it asks the model to repeat
            kwargs = {"prompt_to_repeat": base_prompt.strip()}
        elif iid in KEYWORD_ARG and words:  # IFEval's keywords come from the request's topic, not a random list
            arg = KEYWORD_ARG[iid]
            kwargs = {arg: random.choice(words)} if arg == "keyword" else {arg: random.sample(words, min(2, len(words)))}
        description = inst.build_description(**kwargs)
        kwargs = {k: v for k, v in (inst.get_instruction_args() or {}).items() if v is not None}
        if satisfiable(iid, kwargs):
            return description, kwargs


def make_practice_item(base_prompt: str, idx: int, seed: int = 0, weights: dict[str, float] | None = None,
                       n_dist: tuple[list[int], list[float]] = N_INSTRUCTIONS, topic: str | None = None) -> dict:
    """topic: the request without any long-form frame, so keywords come from its own words."""
    rng = random.Random(f"ifeval-practice/{seed}/{idx}")
    conflicts = instructions_registry.conflict_make(
        {k: set(v) for k, v in instructions_registry.INSTRUCTION_CONFLICTS.items()})
    pool = sorted(instructions_registry.INSTRUCTION_DICT)
    ids = []
    for _ in range(rng.choices(*n_dist)[0]):
        candidates = [c for c in pool if c not in ids and not any(c in conflicts[i] for i in ids)]
        if candidates:
            w = [weights.get(c, 0) + 0.5 for c in candidates] if weights else None
            ids.append(rng.choices(candidates, weights=w)[0])
    state = random.getstate()  # build_description draws from the global `random`
    random.seed(f"ifeval-practice-params/{seed}/{idx}")
    try:
        drawn = [draw_instruction(iid, base_prompt, topic) for iid in ids]
    finally:
        random.setstate(state)
    base = base_prompt.strip()
    base = base if base[-1:] in ".?!:" else base + "."
    return {"id": f"ifeval_train_{idx}", "source": "ifeval_practice",
            "prompt": base + " " + " ".join(d.strip() for d, _ in drawn),
            "instruction_id_list": ids, "kwargs": [kw for _, kw in drawn]}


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
