"""Flat tables of the MeZO study (studies mezo-<task>-final) from the committed result files.

    uv run python analysis/mezo_tables.py        # from shared/; writes results/mezo/*.csv

Inputs (all under shared/results/):
  studies/mezo-<task>-final.json     candidates, dev scores, selection, test result, study cost
  mezo/runs/<run id>/                 training logs copied from the weightspace-mezo-runs volume
  <checkpoint out>/<set>.json         evaluator summaries (dev for every checkpoint; test + MMLU for the pick)
  base-astra-v1/<set>.json            the base model on the same sets
"""

import csv
import json
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
OUT = RESULTS / "mezo"
TASKS = ["gsm8k", "ifeval", "concise", "boolq", "rte"]
TEST_SETS = {"gsm8k": ["gsm8k"], "ifeval": ["ifeval", "smoltalk"], "concise": ["concise"],
             "boolq": ["boolq"], "rte": ["rte"]}
EXTRA_METRICS = {"concise": ["accuracy", "short_share"], "ifeval": ["instruction_accuracy"],
                 "smoltalk": ["instruction_accuracy"]}


def load(path):
    return json.loads(Path(path).read_text())


def training_rows(run_id):
    rows = {}
    for line in (OUT / "runs" / run_id / "training.jsonl").read_text().splitlines():
        r = json.loads(line)
        rows[r["step"]] = r
    return rows


def dev_loss(run_id, task):
    """Dev-split completion NLL logged during training, by step."""
    out = {}
    for p in load(OUT / "runs" / run_id / "points.json"):
        scores = p.get("scores", {}).get(f"{task}/dev")
        if scores:
            out[p["step"]] = scores["token_nll,none"]
    return out


def test_trajectory():
    """Test score at every checkpoint of each task's selected run, with the run's cumulative cost to that point.
    Selection used dev scores only. The unselected checkpoints were scored on test afterwards, for the cost curves."""
    rows = []
    for task in TASKS:
        study = load(RESULTS / "studies" / f"mezo-{task}-final.json")
        run_id = study["selection"]["run"].split("/")[-1]
        metric = "concise_accuracy" if task == "concise" else "accuracy"
        cost = {c["step"]: c for c in load(OUT / "runs" / run_id / "dev_evaluation.json")["checkpoints"]}
        for step in sorted(cost):
            res = load(RESULTS / f"full_weightspace-mezo-runs_{run_id}_step-{step:07d}_model" / f"{task}.json")
            pair = res["paired_vs_base"]
            rows.append({"task": task, "run_id": run_id, "step": step, "selected": step == study["selection"]["step"],
                         "wall_seconds": round(cost[step]["wall_seconds"], 1),
                         "adaptation_usd": round(cost[step]["adaptation_usd"], 4),
                         "worker_usd": round(cost[step]["worker_usd"], 4), "metric": metric,
                         "test_score": res["summary"][metric], "test_se": res["summary"].get(f"{metric}_se"),
                         "delta_pp": pair[f"delta_{metric}"], "delta_se_pp": pair[f"delta_{metric}_se"],
                         "mean_tokens": res["summary"]["mean_tokens"]})
    return rows


def write(name, rows):
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / name} ({len(rows)} rows)")


def main():
    checkpoints, runs, selected, tasks = [], [], [], []
    for task in TASKS:
        study = load(RESULTS / "studies" / f"mezo-{task}-final.json")
        metric = next(k for k in study["selection"]["dev"] if k not in
                      ("se", "mean_tokens", "cut_share", "failures", "validation_usd", "delta_pp", "delta_se", "base"))
        base_dev = load(RESULTS / "base-astra-v1" / f"{task}_dev.json")["summary"]
        checkpoints.append({"task": task, "run_id": "base", "learning_rate": "", "epsilon": "", "step": 0,
                            "examples_seen": 0, "wall_seconds": "", "adaptation_seconds": 0,
                            "adaptation_usd": 0, "worker_usd": "", "dev_metric": metric,
                            "dev_score": base_dev[metric], "dev_se": base_dev.get(f"{metric}_se"),
                            "dev_delta_pp": 0, "dev_delta_se_pp": "", "dev_mean_tokens": base_dev["mean_tokens"],
                            "dev_loss": "", "validation_usd": "", "selected": False})
        for run in study["runs"]:
            run_id = run.split("/")[-1]
            cfg = load(OUT / "runs" / run_id / "run.json")["config"]["training"]
            status = load(OUT / "runs" / run_id / "status.json")
            dev_eval = load(OUT / "runs" / run_id / "dev_evaluation.json")
            wall = {c["step"]: c["wall_seconds"] for c in dev_eval["checkpoints"]}
            train, loss = training_rows(run_id), dev_loss(run_id, task)
            cands = sorted((c for c in study["candidates"] if c["run"] == run), key=lambda c: c["step"])
            for c in cands:
                t = train[c["step"]]
                checkpoints.append({
                    "task": task, "run_id": run_id, "learning_rate": cfg["learning_rate"],
                    "epsilon": cfg["epsilon"], "step": c["step"], "examples_seen": t["training_examples_seen"],
                    "wall_seconds": round(wall[c["step"]], 1), "adaptation_seconds": round(t["adaptation_seconds"], 1),
                    "adaptation_usd": round(c["adaptation_usd"], 4), "worker_usd": round(c["worker_usd"], 4),
                    "dev_metric": metric, "dev_score": c["dev"][metric], "dev_se": c["dev"]["se"],
                    "dev_delta_pp": c["dev"]["delta_pp"], "dev_delta_se_pp": c["dev"]["delta_se"],
                    "dev_mean_tokens": c["dev"]["mean_tokens"], "dev_loss": loss.get(c["step"], ""),
                    "validation_usd": c["dev"]["validation_usd"],
                    "selected": c["spec"] == study["selection"]["spec"]})
            runs.append({
                "task": task, "run_id": run_id, "learning_rate": cfg["learning_rate"], "epsilon": cfg["epsilon"],
                "steps": status["steps"], "stop_reason": status["status"],
                "examples_seen": status["training_examples_seen"],
                "adaptation_seconds": round(status["adaptation_seconds"], 1),
                "worker_seconds": round(status["worker_seconds"], 1),
                "adaptation_usd": round(status["adaptation_usd"], 4),
                "worker_usd": round(status["estimated_worker_usd"], 4),
                "validation_usd": round(sum(c["dev"]["validation_usd"] for c in cands), 4),
                "best_dev_score": max(c["dev"][metric] for c in cands),
                "gpu": dev_eval.get("gpu", "")})

        sel = study["selection"]
        sel_run = sel["run"].split("/")[-1]
        cfg = load(OUT / "runs" / sel_run / "run.json")["config"]["training"]
        for set_name in TEST_SETS[task] + ["mmlu"]:
            res = load(RESULTS / sel["out"] / f"{set_name}.json")
            base = load(RESULTS / "base-astra-v1" / f"{set_name}.json")["summary"]
            pair = res["paired_vs_base"]
            set_metric = metric if set_name == task else "accuracy"
            for m in [set_metric] + EXTRA_METRICS.get(set_name, []):
                if f"delta_{m}" not in pair:
                    continue
                selected.append({
                    "task": task, "run_id": sel_run, "learning_rate": cfg["learning_rate"],
                    "epsilon": cfg["epsilon"], "step": sel["step"],
                    "role": "forgetting" if set_name == "mmlu" else "test",
                    "eval_set": set_name, "metric": m, "items": pair["items"], "generations": pair["samples"],
                    "base": base[m], "mezo": res["summary"][m],
                    "delta_pp": pair[f"delta_{m}"], "delta_se_pp": pair[f"delta_{m}_se"],
                    "base_mean_tokens": base["mean_tokens"], "mezo_mean_tokens": res["summary"]["mean_tokens"],
                    "mezo_cut_share": res["summary"].get("cut_share"),
                    "eval_usd": (res.get("cost") or {}).get("usd")})
        cost = study["cost"]
        tasks.append({"task": task, "selected_run": sel_run, "selected_step": sel["step"], "dev_metric": metric,
                      "selected_dev_score": sel["dev"][metric], "base_dev_score": base_dev[metric],
                      "selected_adaptation_usd": round(sel["adaptation_usd"], 4),
                      "training_steps_usd_all_runs": cost["training_steps_usd_all_runs"],
                      "training_worker_usd_all_runs": cost["training_worker_usd_all_runs"],
                      "validation_usd_all_checkpoints": cost["validation_usd_all_checkpoints"],
                      "test_usd": round(sum(r["eval_usd"] or 0 for r in selected
                                            if r["task"] == task and r["role"] == "test"
                                            and r["metric"] == (metric if r["eval_set"] == task else "accuracy")), 4)})
    write("checkpoints.csv", checkpoints)
    write("test_trajectory.csv", test_trajectory())
    write("runs.csv", runs)
    write("selected.csv", selected)
    write("tasks.csv", tasks)


if __name__ == "__main__":
    main()
