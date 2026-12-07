"""The evaluation protocol every technique is scored with. It is the weight-space-programming (Astra) protocol,
copied setting for setting from astra_weight_edits/sandbox (profiles.py, engines.py, fwd_server.py, tasks/), so that
the Astra results stay comparable without being re-run. Change anything here only with a PROTOCOL_VERSION bump."""

import hashlib
from dataclasses import dataclass

PROTOCOL_VERSION = "astra-v1"

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
ENABLE_THINKING = False

# profiles.QWEN3_0P6B.sampling (Qwen3 model card, non-thinking mode)
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0}

# engines.load_vllm, with fwd_server's --gpu-memory-utilization default and the Dockerfile's vLLM pin
VLLM_VERSION = "0.33.0"
ENGINE = {"dtype": "bfloat16", "max_model_len": 16384, "seed": 0, "enable_prefix_caching": False,
          "gpu_memory_utilization": 0.55}


@dataclass(frozen=True)
class EvalSet:
    """One held-out set: which file, which grader, and how many samples of how many tokens."""
    name: str  # held-out sets: the file data/test/<name>.jsonl; dev sets: <task>_dev
    task: str  # grader in weightspace_bench.tasks
    samples: int
    max_tokens: int
    dev: bool = False  # True: the validation slice of the task's practice pool (data.split(task, "dev"))


# Task.test_samples / Task.max_tokens of gsm8k_task, ifeval_task, concise_task. "smoltalk" is the second IFEval-style
# held-out set (SmolTalk smol-constraints test split), graded by the IFEval checkers with the IFEval card.
EVAL_SETS = {
    "gsm8k": EvalSet("gsm8k", "gsm8k", samples=4, max_tokens=4096),
    "ifeval": EvalSet("ifeval", "ifeval", samples=8, max_tokens=2048),
    "smoltalk": EvalSet("smoltalk", "ifeval", samples=8, max_tokens=2048),
    "concise": EvalSet("concise", "concise", samples=1, max_tokens=1024),
}
# Validation sets for hyperparameter tuning and checkpoint selection: same cards, scored on the dev slice of each
# practice pool, which no technique trains on. Report final numbers on the held-out sets above, once per config.
# IFEval's dev set draws 4 responses per prompt instead of 8 to keep checkpoint selection affordable; every other
# dev set matches its held-out card.
EVAL_SETS |= {f"{t}_dev": EvalSet(f"{t}_dev", t, 4 if t == "ifeval" else EVAL_SETS[t].samples,
                                  EVAL_SETS[t].max_tokens, dev=True)
              for t in ("gsm8k", "ifeval", "concise")}

# SuperGLUE classification tasks (tasks/superglue.py): held-out = the official validation split, 4 samples, <=256
# tokens; plus a dev set each. Not part of the Astra study, but scored with the identical engine and sampling.
SUPERGLUE = ("boolq", "cb", "copa", "rte", "wic", "wsc")
EVAL_SETS |= {t: EvalSet(t, t, samples=4, max_tokens=256) for t in SUPERGLUE}
EVAL_SETS |= {f"{t}_dev": EvalSet(f"{t}_dev", t, samples=4, max_tokens=256, dev=True) for t in SUPERGLUE}

# MMLU (tasks/mmlu.py): evaluation-only knowledge guard for forgetting; 14,042 questions, 1 sample, <=1,024 tokens.
EVAL_SETS["mmlu"] = EvalSet("mmlu", "mmlu", samples=1, max_tokens=1024)

# --sets names that stand for several sets
SET_GROUPS = {"superglue": list(SUPERGLUE), "superglue_dev": [f"{t}_dev" for t in SUPERGLUE]}


def primary_metric(task: str) -> str:
    """The score a task is reported, selected and early-stopped on (tasks/<task>.py's Task.primary)."""
    return "concise_accuracy" if task == "concise" else "accuracy"


def expand_sets(names: str | list[str]) -> list[str]:
    """Comma-separated or listed set names, with groups (superglue, superglue_dev) expanded, order kept."""
    names = [n for n in (names.split(",") if isinstance(names, str) else names) if n]
    out = []
    for name in names:
        for s in SET_GROUPS.get(name, [name]):
            if s not in out:
                out.append(s)
    unknown = [s for s in out if s not in EVAL_SETS]
    if unknown:
        raise ValueError(f"unknown sets {unknown}; known: {list(EVAL_SETS)} and groups {list(SET_GROUPS)}")
    return out


def superglue_average(scores: dict[str, float], dev: bool = False) -> float | None:
    """Macro average of per-task accuracy over the six SuperGLUE sets (held-out, or their _dev sets); None unless
    all six are present."""
    names = SET_GROUPS["superglue_dev" if dev else "superglue"]
    return sum(scores[n] for n in names) / len(names) if all(n in scores for n in names) else None

MAX_CONCISE_TOKENS = 32


def stable_seed(key: str, sample: int, offset: int = 0) -> int:
    """fwd_server.stable_seed: the same item and sample get the same seed for every model, so comparisons are paired."""
    text = f"{key}/{sample}" if not offset else f"{key}/{sample}/{offset}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def describe() -> dict:
    return {"version": PROTOCOL_VERSION, "model": MODEL_ID, "model_revision": MODEL_REVISION,
            "enable_thinking": ENABLE_THINKING, "sampling": SAMPLING, "vllm": VLLM_VERSION, "engine": ENGINE,
            "eval_sets": {k: vars(v) for k, v in EVAL_SETS.items()}, "max_concise_tokens": MAX_CONCISE_TOKENS,
            "seed": "sha256(f'{item_id}/{sample}')[:8] as int"}
