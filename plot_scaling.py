"""Join training-only cost records with evaluation JSON and plot spend/performance."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", help="Local directories downloaded from the artifact Volume")
    parser.add_argument("--metric", default="prompt_level_strict_acc")
    parser.add_argument("--output", default="scaling_curve.png")
    args = parser.parse_args()
    points = []
    for run_path in args.run_dirs:
        run = Path(run_path)
        run_id = run.name
        with (run / "training_cost.csv").open(newline="", encoding="utf-8") as f:
            costs = list(csv.DictReader(f))
        eval_dir = run / "evals"
        for result_path in sorted(eval_dir.glob("*.json")):
            payload = json.loads(result_path.read_text(encoding="utf-8"))
            meta = payload.get("metadata", {})
            checkpoint = meta.get("checkpoint", "")
            step = int(checkpoint.removeprefix("checkpoint-")) if checkpoint.startswith("checkpoint-") else None
            cost_row = next((r for r in reversed(costs) if r["event"] == "final"), None) if step is None else next(
                (r for r in reversed(costs) if int(r["step"]) == step), None)
            if cost_row is None:
                continue
            metrics = next(iter(payload.get("results", {}).values()), {})
            metric_key = next((key for key in metrics if key.split(",")[0] == args.metric), None)
            if metric_key is None:
                continue
            points.append((run_id, checkpoint or "final", float(cost_row["estimated_training_usd"]),
                           float(metrics[metric_key])))
    if not points:
        raise SystemExit("No matching evaluation/cost pairs found. Check eval metadata and metric name.")
    points.sort(key=lambda p: p[2])
    with Path(args.output).with_suffix(".csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["run_id", "checkpoint", "training_usd_estimate", args.metric])
        writer.writerows(points)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.scatter([p[2] for p in points], [p[3] for p in points])
    for run_id, checkpoint, cost, score in points:
        ax.annotate(f"{run_id}:{checkpoint}", (cost, score), fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set(xlabel="Estimated training compute spend (USD)", ylabel=args.metric, title="Training spend vs. evaluation")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    print(f"Wrote {args.output} and {Path(args.output).with_suffix('.csv')}")


if __name__ == "__main__":
    main()
