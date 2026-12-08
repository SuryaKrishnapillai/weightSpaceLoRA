"""Plots of the final runs, from analysis/logs and analysis/data only (written by collect.py).

    uv run python analysis/plots.py      # -> analysis/plots/*.png and analysis/data/results.json
"""

import csv
import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from inspect_ai.log import read_eval_log

matplotlib.use("Agg")
HERE = Path(__file__).resolve().parent
PLOTS = HERE / "plots"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0"
COLOR = {"baseline": "#8e95a3", "astra": "#2a78d6", "kimi-k3": "#eb6834"}  # validated with the dataviz validator
NAME = {"baseline": "Unedited", "astra": "Astra (Codex)", "kimi-k3": "Kimi K3 (react)"}
AGENTS = ("astra", "kimi-k3")
TASKS = {"gsm8k": "GSM8K", "concise": "TriviaQA (compaction)", "ifeval": "IFEval / SmolTalk", "boolq": "BoolQ",
         "rte": "RTE"}
SETS = {"gsm8k": "GSM8K\naccuracy", "concise": "TriviaQA\ncorrect and <= 32 tokens", "ifeval": "IFEval\naccuracy",
        "smoltalk": "SmolTalk held-out\naccuracy", "boolq": "BoolQ\naccuracy", "rte": "RTE\naccuracy"}
PRIMARY = {"gsm8k": "correct", "concise": "concise", "ifeval": "correct", "smoltalk": "correct", "boolq": "correct",
           "rte": "correct"}
HELD_OUT_SETS = [("gsm8k", "gsm8k"), ("concise", "concise"), ("ifeval", "ifeval"), ("ifeval", "smoltalk"),
                 ("boolq", "boolq"), ("rte", "rte")]  # (task the edit was made for, held-out set)
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "legend.frameon": False})


# ---------- loading ----------

def load_runs() -> dict:
    runs = {}
    for entry in json.loads((HERE / "logs" / "index.json").read_text()):
        log = read_eval_log(str(HERE.parent / entry["file"]), resolve_attachments=True)
        s = log.samples[0]
        md = next(iter(s.scores.values())).metadata
        runs[(entry["task"], entry["agent"])] = {"sample": s, "score": md, "lab": s.metadata.get("lab", {})}
    return runs


def per_item(task: str, agent: str) -> list[dict]:
    with open(HERE / "data" / "per_item" / f"{task}_{agent}.csv") as f:
        return [{k: (v if k in ("set", "id", "model", "finish_reason", "answer", "extracted") else int(v)) for k, v in r.items()}
                for r in csv.DictReader(f)]


def item_means(rows: list[dict], field: str) -> dict[str, float]:
    by = defaultdict(list)
    for r in rows:
        by[r["id"]].append(r[field])
    return {k: st.fmean(v) for k, v in by.items()}


def mean_ci(values: list[float]) -> tuple[float, float]:
    """Mean and 95% half-width (1.96 x standard error over items)."""
    return st.fmean(values), 1.96 * st.stdev(values) / math.sqrt(len(values))


def paired(rows: list[dict], field: str, keep=lambda r: True) -> tuple[float, float]:
    """Edited - original, samples of an item averaged first; mean and 95% half-width over items."""
    o = item_means([r for r in rows if r["model"] == "original" and keep(r)], field)
    e = item_means([r for r in rows if r["model"] == "edited" and keep(r)], field)
    return mean_ci([e[k] - o[k] for k in o])


def trajectory(run: dict, primary: str) -> list[dict]:
    """Each successful forward pass: minutes, cumulative cost (model + GPU) and, for paired passes, the practice gain."""
    s = run["sample"]
    budget = s.store["lab:budget"]
    start, rate = budget["start"], budget["rate"]
    model_costs = sorted(((getattr(e, "completed", None) or e.timestamp).timestamp(), e.output.usage.total_cost or 0)
                         for e in s.events if e.event == "model" and e.output and e.output.usage)

    def cost_at(t: float) -> float:
        return sum(c for ts, c in model_costs if ts <= t) + max(t - start, 0) / 3600 * rate

    points = []
    for e in s.events:
        if e.event != "tool" or e.function != "forward_pass" or not str(e.result).lstrip().startswith("{"):
            continue
        res, _ = json.JSONDecoder().raw_decode(str(e.result).lstrip())
        t = (getattr(e, "completed", None) or e.timestamp).timestamp()
        p = {"pass": int(res["forward_passes_used"].split()[0]), "minutes": (t - start) / 60, "cost": cost_at(t),
             "type": res.get("type"), "model": res.get("model")}
        if f"delta_{primary}" in res.get("paired", {}):  # a pass of only the agent's own (ungraded) prompts has none
            p["gain"], p["ci"] = res["paired"][f"delta_{primary}"], 1.96 * res["paired"][f"delta_{primary}_se"]
        points.append(p)
    return points


# ---------- plots ----------

def shared_legend(fig, axes, ncol: int) -> None:
    """One legend under the figure for every panel (labels deduplicated), instead of legends over the data."""
    seen = {}
    for ax in axes:
        for h, label in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(label, h)
    fig.legend(list(seen.values()), list(seen), loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol,
               fontsize=8.5)


def save(fig, name: str) -> None:
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / name, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("wrote", PLOTS / name)


def heldout_scores(items: dict) -> list[dict]:
    """Absolute held-out scores: unedited vs each agent's edited model, 95% intervals over items."""
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4))
    table = []
    for ax, (task, name) in zip(axes.flat, HELD_OUT_SETS):
        field = PRIMARY[name]
        bars = [("baseline", [r for r in items[(task, "astra")] if r["set"] == name and r["model"] == "original"])]
        bars += [(a, [r for r in items[(task, a)] if r["set"] == name and r["model"] == "edited"]) for a in AGENTS]
        for i, (who, rows) in enumerate(bars):
            m, ci = mean_ci(list(item_means(rows, field).values()))
            ax.bar(i, 100 * m, width=0.7, color=COLOR[who], yerr=100 * ci, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": INK2}, zorder=2)
            ax.text(i, 100 * (m + ci) + 0.6, f"{100 * m:.1f}", ha="center", va="bottom", fontsize=9, color=INK)
            table.append({"set": name, "model": who, "score_pct": round(100 * m, 2), "ci95_pct": round(100 * ci, 2)})
        ax.set_xticks(range(3), ["Unedited", "Astra", "Kimi K3"])
        ax.set_title(SETS[name], fontsize=10, color=INK)
        ax.set_ylim(0, max(100 * (mean_ci(list(item_means(r, field).values()))[0]) for _, r in bars) * 1.25 + 2)
        ax.grid(axis="x", visible=False)
    for ax in axes[:, 0]:
        ax.set_ylabel("score (%)")
    fig.subplots_adjust(hspace=0.45)
    fig.suptitle("Held-out scores, unedited vs edited (95% intervals over items)", x=0.01, y=0.98, ha="left",
                 color=INK)
    save(fig, "heldout_scores.png")
    return table


def paired_change(runs: dict) -> list[dict]:
    """The headline: paired change edited - unedited on each held-out set, 95% intervals."""
    groups = [(task, None if name == task else name) for task, name in HELD_OUT_SETS]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    table = []
    for g, (task, extra) in enumerate(groups):
        for j, agent in enumerate(AGENTS):
            md = runs[(task, agent)]["score"]
            p = md["primary"]
            d = md["held_out"][extra]["paired"] if extra else md["paired"]
            delta, ci = d[f"delta_{p}"], 1.96 * d[f"delta_{p}_se"]
            x = g + (j - 0.5) * 0.36
            ax.bar(x, delta, width=0.34, color=COLOR[agent], yerr=ci, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": INK2}, zorder=2, label=NAME[agent] if g == 0 else None)
            ax.text(x, delta + (ci + 0.25 if delta >= 0 else -ci - 0.25), f"{delta:+.1f}", ha="center",
                    va="bottom" if delta >= 0 else "top", fontsize=9)
            table.append({"set": extra or task, "agent": agent, "delta_pp": delta, "ci95_pp": round(ci, 2)})
    ax.axhline(0, color=INK2, linewidth=1)
    lo = min(r["delta_pp"] - r["ci95_pp"] for r in table)
    hi = max(r["delta_pp"] + r["ci95_pp"] for r in table)
    ax.set_ylim(min(lo, 0) - 1.2, hi + 1.2)
    ax.set_xticks(range(len(groups)), [SETS[e or t] for t, e in groups])
    ax.set_ylabel("paired change (percentage points)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper left")
    ax.set_title("Held-out paired change from each agent's edit (95% intervals)", loc="left", color=INK)
    save(fig, "paired_change.png")
    return table


def gain_vs_cost(runs: dict, trajectories: dict) -> None:
    """The agent's own paired tests on practice items as the run spends money, and the final held-out result."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 8), sharey=False)
    axes[1, 2].set_visible(False)
    for ax, task in zip(axes.flat, TASKS):
        for agent in AGENTS:
            pts = [p for p in trajectories[(task, agent)] if "gain" in p]
            ax.errorbar([p["cost"] for p in pts], [p["gain"] for p in pts], yerr=[p["ci"] for p in pts], fmt="o-",
                        color=COLOR[agent], markersize=4, linewidth=1, elinewidth=0.8, alpha=0.75,
                        label=f"{NAME[agent]}: practice test")
            md, lab = runs[(task, agent)]["score"], runs[(task, agent)]["lab"]
            total = lab["model_usd"] + lab["gpu_usd"]
            finals = [("held-out", md["paired"], "D")] + (
                [("SmolTalk held-out", md["held_out"]["smoltalk"]["paired"], "s")] if task == "ifeval" else [])
            for label, d, marker in finals:
                p = md["primary"]
                ax.errorbar([total], [d[f"delta_{p}"]], yerr=[1.96 * d[f"delta_{p}_se"]], fmt=marker, color=COLOR[agent],
                            markersize=9, markeredgecolor=INK, markeredgewidth=0.8, elinewidth=1.4, capsize=3,
                            label=f"{NAME[agent]}: {label} (final)")
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_title(TASKS[task], loc="left", color=INK)
        ax.set_xlabel("cumulative cost of the run ($, model calls + GPU)")
    for ax in axes[:, 0]:
        ax.set_ylabel("paired gain (percentage points)")
    fig.subplots_adjust(hspace=0.35)
    shared_legend(fig, list(axes.flat)[:len(TASKS)], ncol=3)
    fig.suptitle("Measured gain vs money spent: the agents' paired tests on practice items, and the final held-out "
                 "result", x=0.01, ha="left", color=INK)
    save(fig, "gain_vs_cost.png")


def passes_and_cost(trajectories: dict) -> None:
    """Forward passes used vs cost, and cost vs wall-clock time (two separate panels, no shared axis)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    style = {"gsm8k": "-", "concise": "--", "ifeval": ":", "boolq": "-.", "rte": (0, (6, 1.5, 1, 1.5, 1, 1.5))}
    for (task, agent), pts in sorted(trajectories.items()):
        lbl = f"{NAME[agent]}, {TASKS[task]}"
        a1.plot([p["cost"] for p in pts], [p["pass"] for p in pts], linestyle=style[task], color=COLOR[agent], linewidth=2,
                label=lbl)
        a2.plot([p["minutes"] for p in pts], [p["cost"] for p in pts], linestyle=style[task], color=COLOR[agent], linewidth=2,
                label=lbl)
    a1.set_xlabel("cumulative cost ($, model calls + GPU)")
    a1.set_ylabel("forward passes used")
    a1.set_title("Forward passes vs cost", loc="left", color=INK)
    a2.set_xlabel("minutes since the run started")
    a2.set_ylabel("cumulative cost ($)")
    a2.set_title("Cost over time (the cap is $50 per run)", loc="left", color=INK)
    shared_legend(fig, (a1, a2), ncol=3)
    save(fig, "passes_and_cost.png")


def cost_breakdown(runs: dict) -> None:
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for g, task in enumerate(TASKS):
        for j, agent in enumerate(AGENTS):
            lab = runs[(task, agent)]["lab"]
            x = g + (j - 0.5) * 0.36
            ax.bar(x, lab["model_usd"], width=0.34, color=COLOR[agent], zorder=2)
            ax.bar(x, lab["gpu_usd"], width=0.34, bottom=lab["model_usd"], color="white", edgecolor=COLOR[agent],
                   hatch="///", linewidth=1, zorder=2)
            ax.text(x, lab["model_usd"] + lab["gpu_usd"] + 0.3, f"${lab['model_usd'] + lab['gpu_usd']:.0f}",
                    ha="center", va="bottom", fontsize=9)
    ax.set_xticks(range(len(TASKS)), list(TASKS.values()))
    ax.set_ylabel("cost of the run ($)")
    ax.grid(axis="x", visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[a]) for a in AGENTS] + [
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK2, hatch="///")]
    ax.legend(handles, [f"{NAME[a]}: model calls" for a in AGENTS] + ["GPU (hatched)"], fontsize=8, loc="upper left")
    ax.set_title("Cost per run (cap $50 each, never reached)", loc="left", color=INK)
    save(fig, "cost_breakdown.png")


def concise_length(items: dict) -> None:
    """TriviaQA answer lengths as cumulative distributions, with the 32-token threshold."""
    fig, ax = plt.subplots(figsize=(7, 3.8))
    series = [("baseline", [r for r in items[("concise", "astra")] if r["model"] == "original"])]
    series += [(a, [r for r in items[("concise", a)] if r["model"] == "edited"]) for a in AGENTS]
    for who, rows in series:
        xs = sorted(r["n_tokens"] for r in rows)
        ax.plot(xs, [(i + 1) / len(xs) for i in range(len(xs))], color=COLOR[who], linewidth=2,
                label=f"{NAME[who]} (median {st.median(xs):.0f} tokens)")
    ax.axvline(32, color=INK2, linewidth=1, linestyle="--")
    ax.text(33, 0.04, "32-token limit", color=INK2, fontsize=8)
    ax.set_xlim(0, 160)
    ax.set_xlabel("answer length (tokens, including end of turn)")
    ax.set_ylabel("share of answers at most this long")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("TriviaQA held-out answer lengths", loc="left", color=INK)
    save(fig, "concise_length.png")


def ifeval_length_split(items: dict) -> list[dict]:
    """Where each IFEval edit acts: prompts with vs without an 'at least N' length-type instruction."""
    groups = [("ifeval", 1), ("ifeval", 0), ("smoltalk", 1), ("smoltalk", 0)]
    labels = ["IFEval\nwith", "IFEval\nwithout", "SmolTalk\nwith", "SmolTalk\nwithout"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8))
    table = []
    for ax, (field, unit, scale) in zip(axes, [("correct", "accuracy change (percentage points)", 100),
                                               ("n_tokens", "length change (tokens)", 1)]):
        for g, (name, flag) in enumerate(groups):
            for j, agent in enumerate(AGENTS):
                d, ci = paired(items[("ifeval", agent)], field,
                               lambda r, name=name, flag=flag: r["set"] == name and r["length_instruction"] == flag)
                x = g + (j - 0.5) * 0.36
                ax.bar(x, scale * d, width=0.34, color=COLOR[agent], yerr=scale * ci, capsize=3,
                       error_kw={"elinewidth": 1, "ecolor": INK2}, zorder=2, label=NAME[agent] if g == 0 else None)
                table.append({"set": name, "length_instruction": flag, "agent": agent, "metric": field,
                              "delta": round(scale * d, 2), "ci95": round(scale * ci, 2)})
        ax.axhline(0, color=INK2, linewidth=1)
        ax.set_xticks(range(4), labels)
        ax.set_ylabel(unit)
        ax.grid(axis="x", visible=False)
    shared_legend(fig, axes, ncol=2)
    fig.suptitle("IFEval edits by prompt type: with or without an \"at least N\" length instruction "
                 "(paired, 95% intervals)", x=0.01, ha="left", color=INK)
    save(fig, "ifeval_length_split.png")
    return table


def mmlu_forgetting() -> list[dict]:
    """Forgetting check: each edit's paired MMLU change vs the unedited model (shared evaluator, data/mmlu)."""
    fig, ax = plt.subplots(figsize=(10, 3.8))
    table = []
    for g, task in enumerate(TASKS):
        for j, agent in enumerate(AGENTS):
            r = json.loads((HERE / "data" / "mmlu" / f"wsp-{task}-{agent.split('-')[0]}" / "mmlu.json").read_text())
            d = r["paired_vs_base"]
            delta, ci = d["delta_accuracy"], 1.96 * d["delta_accuracy_se"]
            x = g + (j - 0.5) * 0.36
            ax.bar(x, delta, width=0.34, color=COLOR[agent], yerr=ci, capsize=3,
                   error_kw={"elinewidth": 1, "ecolor": INK2}, zorder=2, label=NAME[agent] if g == 0 else None)
            ax.text(x, delta + (ci + 0.4 if delta >= 0 else -ci - 0.4), f"{delta:+.1f}", ha="center",
                    va="bottom" if delta >= 0 else "top", fontsize=9)
            s = r["summary"]
            table.append({"task": task, "agent": agent, "accuracy": s["accuracy"], "delta_pp": delta,
                          "ci95_pp": round(ci, 2), "mean_tokens": s["mean_tokens"], "cut_share": s["cut_share"]})
    ax.axhline(0, color=INK2, linewidth=1)
    lo = min(r["delta_pp"] - r["ci95_pp"] for r in table)
    hi = max(r["delta_pp"] + r["ci95_pp"] for r in table)
    ax.set_ylim(lo - 2.5, hi + 1.5)
    ax.set_xticks(range(len(TASKS)), [f"edit for\n{name}" for name in TASKS.values()])
    ax.set_ylabel("MMLU change (percentage points)")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower left")
    base = json.loads((HERE / "data" / "mmlu" / "base-astra-v1" / "mmlu.json").read_text())["summary"]["accuracy"]
    ax.set_title(f"Forgetting check: MMLU change from each edit (unedited {100 * base:.2f}%; 95% intervals)", loc="left",
                 color=INK)
    save(fig, "mmlu_forgetting.png")
    return table


def main() -> None:
    runs = load_runs()
    items = {(t, a): per_item(t, a) for t in TASKS for a in AGENTS}
    trajectories = {(t, a): trajectory(runs[(t, a)], "concise_accuracy" if t == "concise" else "accuracy")
                    for t in TASKS for a in AGENTS}
    tables = {"heldout_scores": heldout_scores(items), "paired_change": paired_change(runs),
              "ifeval_length_split": ifeval_length_split(items), "mmlu_forgetting": mmlu_forgetting()}
    gain_vs_cost(runs, trajectories)
    passes_and_cost(trajectories)
    cost_breakdown(runs)
    concise_length(items)
    runs_table = [{"task": t, "agent": a, **{k: runs[(t, a)]["lab"].get(k) for k in ("used", "runs", "model_usd",
                                                                                         "gpu_usd")},
                   "minutes": round((runs[(t, a)]["sample"].total_time or 0) / 60, 1)} for t in TASKS for a in AGENTS]
    (HERE / "data" / "results.json").write_text(json.dumps(tables | {"runs": runs_table}, indent=1))
    print("wrote", HERE / "data" / "results.json")


if __name__ == "__main__":
    main()
