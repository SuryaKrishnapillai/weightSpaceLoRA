"""Plot a multi-task SuperGLUE LoRA run: dev loss, dev accuracy (macro average and per task) vs step, and print the
held-out table (per task + macro average, change vs base with 95% CI).

    uv run --with matplotlib python analysis/plot_superglue_run.py --lora analysis/runs/lora/<run-id>

--lora: a lora_finetune run directory (training_cost.csv, eval_before_training.json). Accuracies come from the shared
evaluator's results/ (base: results/base-astra-v1; checkpoints: results/peft_weightspace-lora-artifacts_runs_<run-id>_
trainer_checkpoint-<step>), for the superglue and superglue_dev sets.
"""

import argparse
import csv
import json
import math
import re
from pathlib import Path

from plot_ifeval_runs import GRAY, INK, INK_2, style

ROOT = Path(__file__).resolve().parents[1]
TASKS = ("boolq", "cb", "copa", "rte", "wic", "wsc")
# reference palette, categorical slots 1-6 in fixed order (validated on the adjacent pairlist used by line charts)
COLORS = dict(zip(TASKS, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17")))
BLUE = COLORS["boolq"]


def result(out: str, set_name: str) -> dict | None:
    path = ROOT / "results" / out / f"{set_name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def checkpoints(run_id: str) -> list[tuple[int, str]]:
    found = []
    for path in (ROOT / "results").glob(f"peft_weightspace-lora-artifacts_runs_{run_id}_trainer_checkpoint-*"):
        found.append((int(re.search(r"checkpoint-(\d+)$", path.name).group(1)), path.name))
    return sorted(found)


def macro(out: str, dev: bool) -> tuple[float, float] | None:
    """Macro-average accuracy (%) and the 95% CI of its paired change vs base (tasks independent)."""
    rows = [result(out, f"{t}_dev" if dev else t) for t in TASKS]
    if not all(rows):
        return None
    acc = 100 * sum(r["summary"]["accuracy"] for r in rows) / len(rows)
    pairs = [r.get("paired_vs_base") for r in rows]
    ci = (1.96 * math.sqrt(sum(p["delta_accuracy_se"] ** 2 for p in pairs)) / len(rows)
          if all(pairs) else 0.0)
    return acc, ci


def main():
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "superglue_lora.png")
    args = ap.parse_args()
    run_id, base = args.lora.name, "base-astra-v1"
    ckpts = checkpoints(run_id)

    dev_loss = [(0, json.loads((args.lora / "eval_before_training.json").read_text())["eval_loss"])]
    dev_loss += [(int(r["step"]), float(r["eval_loss"])) for r in csv.DictReader(open(args.lora / "training_cost.csv"))
                 if r.get("eval_loss") and int(r["step"]) > 0]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor="white")
    xs, ys = zip(*sorted(set(dev_loss)))
    axes[0].plot(xs, ys, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                 markeredgewidth=2)
    style(axes[0], "Dev loss (1,370 dev items, 6 tasks)", "token NLL")

    points = [(0, *macro(base, True)[:1], 0.0)] + [(s, *macro(o, True)) for s, o in ckpts if macro(o, True)]
    px, py, pci = zip(*points)
    axes[1].errorbar(px, py, yerr=pci, color=BLUE, linewidth=2, marker="o", markersize=8, markeredgecolor="white",
                     markeredgewidth=2, capsize=3, label="LoRA · AdamW")
    axes[1].axhline(py[0], color=GRAY, linewidth=1, linestyle=(0, (4, 3)), label=f"base {py[0]:.1f}%")
    style(axes[1], "SuperGLUE dev accuracy, macro average", "% correct")
    axes[1].legend(frameon=False, fontsize=8, labelcolor=INK)

    for task in TASKS:
        series = [(0, 100 * result(base, f"{task}_dev")["summary"]["accuracy"])]
        series += [(s, 100 * r["summary"]["accuracy"]) for s, o in ckpts if (r := result(o, f"{task}_dev"))]
        tx, ty = zip(*series)
        axes[2].plot(tx, ty, color=COLORS[task], linewidth=2, label=task)
        axes[2].annotate(task, (tx[-1], ty[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                         fontsize=8, color=INK)
    style(axes[2], "Dev accuracy per task", "% correct")
    axes[2].legend(frameon=False, fontsize=8, labelcolor=INK, ncol=2)
    for ax in axes:
        ax.set_xlabel("training step (batch 16)", color=INK_2, fontsize=9)
    fig.text(0.01, 0.01, "Error bars: 95% CI of the paired change vs the base model (same items and seeds). "
             "Dev = 1,370 items carved from SuperGLUE train; held-out = official validation splits.",
             color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}\n")

    final_step, final = ckpts[-1] if ckpts else (None, None)
    print(f"held-out (validation) at checkpoint {final_step}:")
    print(f"| task | items | base | LoRA | change (95% CI) |\n|---|---:|---:|---:|---:|")
    for task in TASKS:
        b, r = result(base, task), result(final, task) if final else None
        if not (b and r):
            continue
        p = r["paired_vs_base"]
        print(f"| {task} | {r['items']} | {100 * b['summary']['accuracy']:.1f} | {100 * r['summary']['accuracy']:.1f} | "
              f"{p['delta_accuracy']:+.1f} ± {1.96 * p['delta_accuracy_se']:.1f} |")
    mb, mf = macro(base, False), macro(final, False) if final else None
    if mb and mf:
        print(f"| **macro avg** | | {mb[0]:.1f} | {mf[0]:.1f} | {mf[0] - mb[0]:+.1f} ± {mf[1]:.1f} |")


if __name__ == "__main__":
    main()
