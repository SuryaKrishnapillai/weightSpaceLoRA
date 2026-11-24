"""Collect experiment results from Inspect logs and run outputs into report/data.json for the HTML report.

    uv run python scripts/report_data.py"""

import glob
import json
import math
import os
import statistics
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "data.json"
sys.path.insert(0, str(ROOT / "sandbox"))
from lora_lab.tasks.concise import is_correct  # noqa: E402

LABELS = {"arith": "Arith (procedural math)", "ifeval": "IFEval (format following)", "concise": "Concise (TriviaQA)"}


def paired_by(original: list[dict], edited: list[dict], field: str, metric: str) -> dict:
    """Paired change (pp) of `metric` per value of `field` (samples of one item averaged first; SE over items)."""
    o = {(r["key"], r["sample"]): r for r in original}
    e = {(r["key"], r["sample"]): r for r in edited}
    groups: dict[str, dict[str, list[float]]] = {}
    for k, ro in o.items():
        if k not in e or metric not in ro:
            continue
        groups.setdefault(ro.get(field) or "?", {}).setdefault(k[0], []).append(float(e[k][metric]) - float(ro[metric]))
    out = {}
    for g, items in sorted(groups.items()):
        diffs = [statistics.fmean(v) for v in items.values()]
        base = [float(o[k][metric]) for k in o if (o[k].get(field) or "?") == g]
        out[g] = {"n": len(diffs), "base": statistics.fmean(base), "delta_pp": 100 * statistics.fmean(diffs),
                  "se_pp": 100 * statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else None}
    return out


def trajectory(sample) -> list[dict]:
    """Every successful forward pass, in order, with its headline result."""
    rows = []
    for ev in sample.events:
        if type(ev).__name__ != "ToolEvent" or ev.function != "forward_pass":
            continue
        text = str(ev.result or "")
        if not text.lstrip().startswith("{"):
            continue
        try:
            res = json.loads(text[: text.rfind("}") + 1])
        except json.JSONDecodeError:
            continue
        req = ev.arguments.get("request")
        try:
            req = json.loads(req) if isinstance(req, str) else req or {}
        except json.JSONDecodeError:
            req = {}
        row = {"pass": len(rows) + 1, "type": res.get("type"), "model": res.get("model"),
               "items": len(req.get("problems") or req.get("prompts") or req.get("texts") or req.get("chats") or [])
               or None, "n": req.get("n", 1)}
        if res.get("paired"):
            p = res["paired"]
            key = next(k for k in p if k.startswith("delta_") and not k.endswith("_se") and k != "delta_n_tokens")
            row |= {"items": p.get("items"), "delta_pp": p[key], "se_pp": p.get(f"{key}_se"), "metric": key[6:]}
        elif res.get("type") == "generate":
            row["accuracy"] = res.get("concise_accuracy", res.get("accuracy"))
        rows.append(row)
    return rows


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def concise_regrade(original: list[dict], edited: list[dict]) -> dict:
    """Re-grade with the fixed alias rule (aliases found in the question, stopwords and single characters don't
    count) from the saved outputs; items left with no usable alias are dropped."""
    test = {r["id"]: r for r in map(json.loads, open(ROOT / "data" / "test" / "concise.jsonl"))}
    o, e = {r["key"]: r for r in original}, {r["key"]: r for r in edited}
    rows = []
    for k, ro in o.items():
        t = test[k]
        if not is_correct(" ".join(t["aliases"]), t["aliases"], t["question"]):  # no usable alias left
            continue
        acc = [float(is_correct(r["text"], t["aliases"], t["question"])) for r in (ro, e[k])]
        con = [a * float(r["n_tokens"] <= 32) for a, r in zip(acc, (ro, e[k]))]
        rows.append((acc, con))

    def stat(i):
        d = [r[i][1] - r[i][0] for r in rows]
        return {"base": statistics.fmean(r[i][0] for r in rows), "edited": statistics.fmean(r[i][1] for r in rows),
                "delta_pp": 100 * statistics.fmean(d), "se_pp": 100 * statistics.stdev(d) / math.sqrt(len(d))}

    return {"n": len(rows), "accuracy": stat(0), "concise": stat(1)}


def run_record(log_path: str) -> dict | None:
    log = read_eval_log(log_path, resolve_attachments=True)
    if log.status != "success" or not log.samples:
        return None
    s = log.samples[0]
    score = next(iter(s.scores.values()))
    meta = score.metadata or {}
    out_dir = meta.get("output_dir")
    original = load_jsonl(f"{out_dir}/final/final_original.jsonl") if out_dir else []
    edited = load_jsonl(f"{out_dir}/final/final_edited.jsonl") if out_dir else []
    task = s.id.split("-")[0]
    rec = {
        "log": os.path.relpath(log_path, ROOT), "task": task, "model": log.eval.model, "sample": s.id,
        "label": LABELS[task] + (" · re-run" if "astra-v2" in log_path else ""),
        "minutes": round((s.total_time or 0) / 60, 1), "lab": s.metadata.get("lab", {}), "value": score.value,
        "primary": meta.get("primary"), "items": meta.get("items"), "original": meta.get("original"),
        "edited": meta.get("edited"), "paired": meta.get("paired"), "adapter": meta.get("adapter"),
        "final_answer": s.output.completion if s.output else "", "trajectory": trajectory(s),
        "usage": {k: {"input": v.input_tokens, "output": v.output_tokens, "cache_read": v.input_tokens_cache_read,
                      "reasoning": v.reasoning_tokens, "cost": v.total_cost} for k, v in (s.model_usage or {}).items()},
    }
    if original:
        rec["samples_per_item"] = round(len(original) / len({r["id"] for r in original}))
    if out_dir and os.path.exists(f"{out_dir}/adapter/ranks.json"):
        rec["ranks"] = json.load(open(f"{out_dir}/adapter/ranks.json"))
    if task == "arith":
        rec["by_source"] = paired_by(original, edited, "source", "correct")
    if task == "concise":
        for r in original + edited:
            r["concise_num"] = float(r.get("concise", False))
        rec["by_metric"] = {m: paired_by(original, edited, "source", m)["triviaqa"]
                            for m in ("concise_num", "correct", "n_tokens")}
        rec["tokens"] = {"original": [r["n_tokens"] for r in original], "edited": [r["n_tokens"] for r in edited]}
        rec["regrade"] = concise_regrade(original, edited)
    if task == "ifeval":
        per: dict[str, list[list[int]]] = {}
        for ro, re_ in zip(original, edited):
            for iid, a, b in zip(ro["instruction_id_list"], ro["instructions_followed"], re_["instructions_followed"]):
                per.setdefault(iid, []).append([int(a), int(b)])
        rec["by_instruction"] = {k: {"n": len(v), "base": statistics.fmean(x[0] for x in v),
                                     "edited": statistics.fmean(x[1] for x in v)} for k, v in sorted(per.items())}
    return rec


def latest(pattern: str) -> list[str]:
    return sorted(glob.glob(str(ROOT / pattern)), key=os.path.getmtime)


def main() -> None:
    runs = [r for r in map(run_record, latest("logs/astra/*.eval") + latest("logs/astra-v2/*.eval")) if r]
    luna = [r for r in map(run_record, latest("logs/agent-luna/*.eval")) if r]
    calib = {}
    for path in latest("logs/calibrate/*.eval"):
        log = read_eval_log(path)
        if log.status == "success" and log.samples:
            calib = log.samples[0].metadata.get("calibration", calib)
    smoke = {}
    for path in latest("logs/smoke-modal/*.eval"):
        log = read_eval_log(path)
        if log.status == "success" and log.samples:
            sc = next(iter(log.samples[0].scores.values()))
            smoke = {"checks": sc.metadata.get("checks"), "selftest": sc.metadata["smoke"]["selftest"],
                     "minutes": round((log.samples[0].total_time or 0) / 60, 1), "log": os.path.relpath(path, ROOT)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"runs": runs, "luna": luna, "calibration": calib, "smoke": smoke}, indent=1,
                              default=str))
    print(f"{len(runs)} Astra runs, {len(luna)} Luna runs -> {OUT}")


if __name__ == "__main__":
    main()
