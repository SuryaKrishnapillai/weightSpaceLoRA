import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class Task:
    name: str
    practice_file: str
    max_tokens: int
    test_samples: int
    primary: str  # headline metric, higher is better
    user_message: Callable[[dict], str]
    grade: Callable[[dict, str, str, int], dict]  # (item, text, finish_reason, n_tokens) -> {correct, failure, ...}
    metrics: Callable[[dict], dict[str, float]]  # graded record -> per-answer numbers (must include `primary`)
    extra_summary: Callable[[list[dict]], dict] | None = None


def accuracy_metrics(rec: dict) -> dict[str, float]:
    return {"accuracy": float(rec["correct"])}


def summarize(task: Task, records: list[dict]) -> dict:
    graded = [r for r in records if r.get("graded")]
    tokens = [r["n_tokens"] for r in records]
    out = {
        "generations": len(records),
        "graded": len(graded),
        "mean_tokens": round(statistics.fmean(tokens), 1) if tokens else 0.0,
        "median_tokens": statistics.median(tokens) if tokens else 0,
        "cut_share": round(sum(r["finish_reason"] == "length" for r in records) / max(len(records), 1), 4),
    }
    if not graded:
        return out
    rows = [task.metrics(r) for r in graded]
    for k in rows[0]:
        out[k] = round(statistics.fmean(row[k] for row in rows), 4)
    # Standard errors over items: each item's samples are averaged first (they share a prompt, so they are not
    # independent), then SE = sd(item means) / sqrt(items). Same convention as paired().
    by_item = defaultdict(list)
    for r, row in zip(graded, rows):
        by_item[r.get("key", r.get("id"))].append(row)
    if len(by_item) > 1:
        out["items"] = len(by_item)
        for k in rows[0]:
            means = [statistics.fmean(row[k] for row in item) for item in by_item.values()]
            out[f"{k}_se"] = round(statistics.stdev(means) / math.sqrt(len(means)), 4)
    by_source = defaultdict(list)
    for r, row in zip(graded, rows):
        by_source[r.get("source")].append(row[task.primary])
    if len(by_source) > 1:
        out[f"{task.primary}_by_source"] = {s: round(statistics.fmean(v), 4) for s, v in by_source.items()}
    out["failures"] = dict(sorted(Counter(r["failure"] for r in graded if r.get("failure")).items()))
    if task.extra_summary:
        out |= task.extra_summary(graded)
    return out


def paired(task: Task, original: list[dict], edited: list[dict]) -> dict:
    """edited - original, matched on (key, sample); samples of one item are averaged; SE over items.
    Rates are in percentage points, n_tokens in tokens."""
    o = {(r["key"], r["sample"]): r for r in original if r.get("graded")}
    e = {(r["key"], r["sample"]): r for r in edited if r.get("graded")}
    common = sorted(o.keys() & e.keys())
    if not common:
        return {"items": 0}
    diffs = defaultdict(lambda: defaultdict(list))
    flips = Counter()
    for key, s in common:
        mo = task.metrics(o[key, s]) | {"n_tokens": o[key, s]["n_tokens"]}
        me = task.metrics(e[key, s]) | {"n_tokens": e[key, s]["n_tokens"]}
        for k in mo:
            diffs[key][k].append(me[k] - mo[k])
        was, now = mo[task.primary] >= 0.5, me[task.primary] >= 0.5
        if was != now:
            flips["wrong_to_right" if now else "right_to_wrong"] += 1
    out = {"items": len(diffs), "samples": len(common)}
    for k in diffs[common[0][0]]:
        per_item = [statistics.fmean(d[k]) for d in diffs.values()]
        se = statistics.stdev(per_item) / math.sqrt(len(per_item)) if len(per_item) > 1 else float("nan")
        scale = 1.0 if k == "n_tokens" else 100.0
        out[f"delta_{k}"] = round(statistics.fmean(per_item) * scale, 2)
        out[f"delta_{k}_se"] = round(se * scale, 2)
    return out | {"wrong_to_right": flips["wrong_to_right"], "right_to_wrong": flips["right_to_wrong"]}


def read_jsonl(path: str) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str, rows) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
