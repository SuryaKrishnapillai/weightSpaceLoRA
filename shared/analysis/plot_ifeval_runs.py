"""Plot a LoRA (AdamW) run against a MeZO run on IFEval: training loss, dev loss and dev accuracy.

    uv run --with matplotlib python analysis/plot_ifeval_runs.py \
        --lora runs/lora/<run-id> --mezo runs/mezo/<run-id> --out analysis/ifeval_lora_vs_mezo.png

--lora: a lora_finetune run directory (training_cost.csv, from the weightspace-lora-artifacts volume).
--mezo: a mezo run directory (training.jsonl, points.json, from the kavish-mezo-results volume).
Accuracy comes from the shared evaluator's ifeval_dev results in results/ (base: results/base-astra-v1).
x is training examples seen, so the two optimizers are compared per example rather than per step.
"""

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"  # reference palette slots 1-2; neutral for the base model
INK, INK_2, GRID = "#191919", "#666666", "#e6e6e6"


def lora_curves(run: Path, batch: int):
    train, dev = [], []
    for row in csv.DictReader(open(run / "training_cost.csv")):
        step = int(row["step"])
        if row.get("loss"):
            train.append((step * batch, float(row["loss"])))
        if row.get("eval_loss"):
            dev.append((step * batch, float(row["eval_loss"])))
    before = run / "eval_before_training.json"
    if before.exists():
        dev.insert(0, (0, json.loads(before.read_text())["eval_loss"]))
    return train, sorted(set(dev))


def mezo_curves(run: Path, window: int = 50):
    steps = [json.loads(line) for line in open(run / "training.jsonl")]
    losses = [(s["loss_plus"] + s["loss_minus"]) / 2 for s in steps]
    train = [(steps[i]["training_examples_seen"], statistics.fmean(losses[max(0, i - window + 1):i + 1]))
             for i in range(window - 1, len(steps), max(1, window // 5))]
    dev = []
    for point in json.loads((run / "points.json").read_text()):
        scores = next((v for k, v in point["scores"].items() if k.endswith("/dev")), None)
        if scores:
            dev.append((point["training_examples_seen"], scores["token_nll,none"]))
    return train, dev


def accuracy(name: str):
    path = ROOT / "results" / name / "ifeval_dev.json"
    if not path.exists():
        return None
    result = json.loads(path.read_text())
    acc = 100 * result["summary"]["accuracy"]
    pair = result.get("paired_vs_base")
    ci = 1.96 * pair["delta_accuracy_se"] if pair else None
    return acc, ci


def lora_accuracy(run_id: str, batch: int):
    points = []
    for path in sorted((ROOT / "results").glob(f"peft_weightspace-lora-artifacts_runs_{run_id}_trainer_checkpoint-*")):
        step = int(re.search(r"checkpoint-(\d+)", path.name).group(1))
        if (a := accuracy(path.name)):
            points.append((step * batch, *a))
    return sorted(points)


def mezo_accuracy(run: Path):
    by_dir = {p["directory"]: p["training_examples_seen"] for p in json.loads((run / "points.json").read_text())}
    points = []
    for path in sorted((ROOT / "results").glob(f"peft_kavish-mezo-results_{run.name}_step-*_adapter")):
        directory = re.search(r"(step-\d+)", path.name).group(1)
        if directory in by_dir and (a := accuracy(path.name)):
            points.append((by_dir[directory], *a))
    return sorted(points)


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK, pad=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=9)
    ax.set_xlabel("training examples seen", color=INK_2, fontsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bdbdbd")
    ax.tick_params(colors=INK_2, labelsize=8)


def line(ax, points, color, label, marker=None):
    if points:
        xs, ys = zip(*points)
        ax.plot(xs, ys, color=color, linewidth=2, label=label, marker=marker, markersize=8 if marker else 0,
                markeredgecolor="white", markeredgewidth=2)


def main():
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lora", type=Path, required=True)
    ap.add_argument("--lora-batch", type=int, default=16)
    ap.add_argument("--mezo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "ifeval_lora_vs_mezo.png")
    args = ap.parse_args()

    lora_train, lora_dev = lora_curves(args.lora, args.lora_batch)
    mezo_train, mezo_dev = mezo_curves(args.mezo)
    base = accuracy("base-astra-v1")
    lora_acc = [(0, base[0], 0)] + lora_accuracy(args.lora.name, args.lora_batch) if base else []
    mezo_acc = [(0, base[0], 0)] + mezo_accuracy(args.mezo) if base else []

    plt.rcParams["font.family"] = "sans-serif"
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), facecolor="white")
    line(axes[0], lora_train, BLUE, "LoRA · AdamW")
    line(axes[0], mezo_train, ORANGE, "MeZO · LoRA r8 (50-step mean)")
    style(axes[0], "Training loss", "token NLL")
    line(axes[1], lora_dev, BLUE, "LoRA · AdamW", "o")
    line(axes[1], mezo_dev, ORANGE, "MeZO · LoRA r8", "o")
    style(axes[1], "Dev loss (500 held-back practice items)", "token NLL")
    for points, color, label in ((lora_acc, BLUE, "LoRA · AdamW"), (mezo_acc, ORANGE, "MeZO · LoRA r8")):
        if len(points) > 1:
            xs, ys, cis = zip(*points)
            axes[2].errorbar(xs, ys, yerr=cis, color=color, linewidth=2, marker="o", markersize=8,
                             markeredgecolor="white", markeredgewidth=2, capsize=3, label=label)
    if base:
        axes[2].axhline(base[0], color=GRAY, linewidth=1, linestyle=(0, (4, 3)), label=f"base {base[0]:.1f}%")
    style(axes[2], "IFEval dev accuracy (strict, 8 samples)", "% prompts fully followed")
    for ax in axes:
        ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.text(0.01, 0.01, "Error bars: 95% CI of the paired change vs the base model (same prompts and seeds).",
             color=INK_2, fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=160)
    print(f"wrote {args.out}")
    for name, pts in (("lora", lora_acc), ("mezo", mezo_acc)):
        print(name, [(x, round(y, 2), round(c, 2)) for x, y, c in pts])


if __name__ == "__main__":
    main()
