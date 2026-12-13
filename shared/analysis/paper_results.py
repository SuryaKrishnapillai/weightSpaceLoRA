"""Paper tables and figures comparing LoRA, MeZO and weight-space programming (WSP) on the five tasks.

    uv run --with matplotlib python analysis/paper_results.py     # from shared/; writes results/paper/

Sources (all committed):
  LoRA  results/studies/lora-b16-norft-<task>-r02.json, results/peft_*/<set>.json,
        results/experiment_checkpoints.csv (Surya's sweep, every checkpoint incl. MMLU)
  MeZO  results/studies/mezo-<task>-final.json, results/full_*/<set>.json, results/mezo/checkpoints.csv
  WSP   ../astra_weight_edits/analysis/data/results.json (paired changes and MMLU as 95% CIs; runs and costs)
Every change is paired against the same base generations (protocol astra-v1). SE = ci95 / 1.96 where only a CI is
stored.
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

SHARED = Path(__file__).resolve().parents[1]
RES = SHARED / "results"
WSP = SHARED.parent / "astra_weight_edits" / "analysis" / "data" / "results.json"
OUT = RES / "paper"

TASKS = ["gsm8k", "ifeval", "concise", "boolq", "rte"]
TASK_LABEL = {"gsm8k": "GSM8K", "ifeval": "IFEval", "concise": "TriviaQA (≤32 tok)", "boolq": "BoolQ", "rte": "RTE"}
TASK_TEX = {"gsm8k": "GSM8K", "ifeval": "IFEval", "concise": "TriviaQA", "boolq": "BoolQ", "rte": "RTE"}
LORA_STUDY = {"gsm8k": "gsm8k", "ifeval": "ifeval", "concise": "triviaqa", "boolq": "boolq", "rte": "rte"}
PRIMARY = {"concise": "concise_accuracy"}
METHODS = ["LoRA", "MeZO", "WSP (Astra)", "WSP (Kimi K3)"]
# Validated (dataviz validate_palette.js, light, all pairs): one hue per method family; the two WSP agents share a
# hue and differ by marker, so identity never rests on colour alone.
COLOR = {"LoRA": "#257de0", "MeZO": "#f47230", "WSP (Astra)": "#00b894", "WSP (Kimi K3)": "#00b894"}
MARKER = {"LoRA": "o", "MeZO": "s", "WSP (Astra)": "^", "WSP (Kimi K3)": "D"}
FILLED = {"LoRA": True, "MeZO": True, "WSP (Astra)": True, "WSP (Kimi K3)": False}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load(p):
    return json.loads(Path(p).read_text())


def primary(task):
    return PRIMARY.get(task, "accuracy")


# ---------------------------------------------------------------------------------------------------------------
# Collect one record per (method, task)
# ---------------------------------------------------------------------------------------------------------------

def gradient_method(method, task):
    if method == "LoRA":
        study = load(RES / "studies" / f"lora-b16-norft-{LORA_STUDY[task]}-r02.json")
    else:
        study = load(RES / "studies" / f"mezo-{task}-final.json")
    sel, cost = study["selection"], study["cost"]
    m = primary(task)
    test = load(RES / sel["out"] / f"{task}.json")
    mmlu = load(RES / sel["out"] / "mmlu.json")
    rec = {"method": method, "task": task, "run": sel["run"].split("/")[-1], "step": sel["step"],
           "base": test["paired_vs_base"]["base"][m], "score": test["summary"][m],
           "score_se": test["summary"][f"{m}_se"],
           "delta": test["paired_vs_base"][f"delta_{m}"], "se": test["paired_vs_base"][f"delta_{m}_se"],
           "mmlu": mmlu["summary"]["accuracy"], "mmlu_delta": mmlu["paired_vs_base"]["delta_accuracy"],
           "mmlu_se": mmlu["paired_vs_base"]["delta_accuracy_se"], "mmlu_tokens": mmlu["summary"]["mean_tokens"],
           "mmlu_cut": mmlu["summary"]["cut_share"],
           "cost_training": cost["training_worker_usd_all_runs"],
           "cost_validation": cost["validation_usd_all_checkpoints"],
           "cost_model_api": 0.0}
    rec["cost_total"] = rec["cost_training"] + rec["cost_validation"]
    if task == "concise":
        p = test["paired_vs_base"]
        rec |= {"any_delta": p["delta_accuracy"], "any_se": p["delta_accuracy_se"],
                "short_share": test["summary"]["short_share"]}
    if task == "ifeval":
        s = load(RES / sel["out"] / "smoltalk.json")["paired_vs_base"]
        rec |= {"smoltalk_delta": s["delta_accuracy"], "smoltalk_se": s["delta_accuracy_se"]}
    return rec


def wsp_records():
    d = load(WSP)
    agent_name = {"astra": "WSP (Astra)", "kimi-k3": "WSP (Kimi K3)"}
    scores = {(r["set"], r["model"]): r["score_pct"] for r in d["heldout_scores"]}
    ci = {(r["set"], r["model"]): r["ci95_pct"] for r in d["heldout_scores"]}
    change = {(r["set"], r["agent"]): r for r in d["paired_change"]}
    forget = {(r["task"], r["agent"]): r for r in d["mmlu_forgetting"]}
    runs = {(r["task"], r["agent"]): r for r in d["runs"]}
    out = []
    for agent, name in agent_name.items():
        for task in TASKS:
            c, f, r = change[(task, agent)], forget[(task, agent)], runs[(task, agent)]
            rec = {"method": name, "task": task, "run": f"{task}-{agent}", "step": "",
                   "base": scores[(task, "baseline")] / 100, "score": scores[(task, agent)] / 100,
                   "score_se": ci[(task, agent)] / 196,
                   "delta": c["delta_pp"], "se": c["ci95_pp"] / 1.96,
                   "mmlu": f["accuracy"], "mmlu_delta": f["delta_pp"], "mmlu_se": f["ci95_pp"] / 1.96,
                   "mmlu_tokens": f["mean_tokens"], "mmlu_cut": f["cut_share"],
                   "cost_training": r["gpu_usd"], "cost_validation": 0.0, "cost_model_api": r["model_usd"],
                   "agent_minutes": r["minutes"], "agent_runs": r["runs"]}
            rec["cost_total"] = rec["cost_training"] + rec["cost_model_api"]
            if task == "ifeval":
                s = change[("smoltalk", agent)]
                rec |= {"smoltalk_delta": s["delta_pp"], "smoltalk_se": s["ci95_pp"] / 1.96}
            out.append(rec)
    return out


def collect():
    recs = [gradient_method(m, t) for m in ("LoRA", "MeZO") for t in TASKS] + wsp_records()
    return sorted(recs, key=lambda r: (TASKS.index(r["task"]), METHODS.index(r["method"])))


# ---------------------------------------------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------------------------------------------

def fmt(delta, se, bold_if_sig=True):
    s = f"{delta:+.1f} $\\pm$ {1.96 * se:.1f}".replace("-", "$-$", 1) if delta < 0 else f"{delta:+.1f} $\\pm$ {1.96 * se:.1f}"
    return f"\\textbf{{{s}}}" if bold_if_sig and abs(delta) > 1.96 * se else s


def write_tables(recs):
    by = {(r["method"], r["task"]): r for r in recs}
    with open(OUT / "summary.csv", "w", newline="") as f:
        keys = sorted({k for r in recs for k in r}, key=lambda k: list(recs[0]).index(k) if k in recs[0] else 99)
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(recs)

    head = " & ".join(TASK_TEX[t] for t in TASKS)
    base_row = " & ".join(f"{100 * by[('LoRA', t)]['base']:.1f}" for t in TASKS)
    lines = [r"% Generated by shared/analysis/paper_results.py. Paired change vs base (pp), 95% CI;",
             r"% bold = CI excludes zero. TriviaQA = correct and <=32 tokens.",
             r"\begin{tabular}{l" + "r" * len(TASKS) + "}", r"\toprule", f"Method & {head} \\\\", r"\midrule",
             f"Base (accuracy, \\%) & {base_row} \\\\", r"\midrule"]
    for m in METHODS:
        lines.append(f"{m} & " + " & ".join(fmt(by[(m, t)]["delta"], by[(m, t)]["se"]) for t in TASKS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_main.tex").write_text("\n".join(lines) + "\n")

    lines = [r"% Generated by shared/analysis/paper_results.py. MMLU (14,042 questions, generated answer, 1 sample)",
             r"% paired change vs base 44.25%, 95% CI; bold = CI excludes zero. Rows: task the model was adapted to.",
             r"\begin{tabular}{l" + "r" * len(METHODS) + "}", r"\toprule",
             "Adapted to & " + " & ".join(METHODS) + r" \\", r"\midrule"]
    for t in TASKS:
        lines.append(f"{TASK_TEX[t]} & " + " & ".join(fmt(by[(m, t)]["mmlu_delta"], by[(m, t)]["mmlu_se"])
                                                      for m in METHODS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_mmlu.tex").write_text("\n".join(lines) + "\n")

    lines = [r"% Generated by shared/analysis/paper_results.py. USD to produce the reported model.",
             r"% LoRA/MeZO: all 3 training jobs (H100 list price, whole job) + validation scoring of all 15 checkpoints.",
             r"% WSP: agent model API + sandbox GPU for the session (50 passes).",
             r"\begin{tabular}{l" + "r" * len(METHODS) + "}", r"\toprule",
             "Task & " + " & ".join(METHODS) + r" \\", r"\midrule"]
    for t in TASKS:
        lines.append(f"{TASK_TEX[t]} & " + " & ".join(f"\\${by[(m, t)]['cost_total']:.2f}" for m in METHODS) + r" \\")
    lines.append(r"\midrule")
    lines.append("Total & " + " & ".join(f"\\${sum(by[(m, t)]['cost_total'] for t in TASKS):.2f}"
                                         for m in METHODS) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_cost.tex").write_text("\n".join(lines) + "\n")

    # Secondary metrics that qualify the headline numbers.
    lines = [r"% Generated by shared/analysis/paper_results.py. Paired change vs base (pp), 95% CI.",
             r"\begin{tabular}{l" + "r" * len(METHODS) + "}", r"\toprule",
             "Metric & " + " & ".join(METHODS) + r" \\", r"\midrule",
             "IFEval (test) & " + " & ".join(fmt(by[(m, 'ifeval')]["delta"], by[(m, 'ifeval')]["se"])
                                             for m in METHODS) + r" \\",
             "SmolTalk held-out & " + " & ".join(fmt(by[(m, 'ifeval')]["smoltalk_delta"],
                                                     by[(m, 'ifeval')]["smoltalk_se"]) for m in METHODS) + r" \\",
             "TriviaQA, correct and $\\le$32 tok & " + " & ".join(
                 fmt(by[(m, 'concise')]["delta"], by[(m, 'concise')]["se"]) for m in METHODS) + r" \\",
             "TriviaQA, correct at any length & " + " & ".join(
                 fmt(by[(m, 'concise')]["any_delta"], by[(m, 'concise')]["any_se"])
                 if "any_delta" in by[(m, 'concise')] else "--" for m in METHODS) + r" \\",
             r"\bottomrule", r"\end{tabular}"]
    (OUT / "table_secondary.tex").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def style(ax, xgrid=True):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=8, length=3, width=0.8)
    ax.grid(axis="x" if xgrid else "y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def step_axis(ax):
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_xticks([125, 250, 500, 1000, 2000])
    ax.set_xticklabels(["125", "250", "500", "1k", "2k"])


def point(ax, x, y, m, xerr=None, yerr=None, size=7):
    ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=COLOR[m], elinewidth=2, capsize=0, zorder=2)
    ax.plot(x, y, MARKER[m], ms=size, color=COLOR[m], mfc=COLOR[m] if FILLED[m] else "white", mew=2,
            mec=COLOR[m], zorder=3)


def legend(fig, y=1.02):
    handles = [plt.Line2D([], [], marker=MARKER[m], ls="", ms=7, color=COLOR[m], mew=2,
                          mfc=COLOR[m] if FILLED[m] else "white", label=m) for m in METHODS]
    fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, y),
               labelcolor=INK)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", dpi=200)
    plt.close(fig)


def grid_3_2(height=5.6, width=11):
    """Five panels: a row of 3 over a centred row of 2."""
    fig = plt.figure(figsize=(width, height))
    gs = fig.add_gridspec(2, 6, hspace=0.45, wspace=0.9)
    axes = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
            fig.add_subplot(gs[1, 1:3]), fig.add_subplot(gs[1, 3:5])]
    return fig, axes


def legend_handles(fig, handles, y=0.99, ncol=None):
    fig.legend(handles=handles, loc="upper center", ncol=ncol or len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, y), labelcolor=INK)


def method_handles(methods=METHODS):
    return [plt.Line2D([], [], marker=MARKER[m], ls="", ms=7, color=COLOR[m], mew=2,
                       mfc=COLOR[m] if FILLED[m] else "white", label=m) for m in methods]


def smooth(xs, ys, window):
    out_x, out_y = [], []
    for i in range(len(ys)):
        lo = max(0, i - window + 1)
        out_x.append(xs[i])
        out_y.append(sum(ys[lo:i + 1]) / (i + 1 - lo))
    return out_x, out_y


# ---------------------------------------------------------------------------------------------------------------
# Training logs: train loss, dev loss, dev accuracy and test accuracy per checkpoint, for every LoRA and MeZO run
# ---------------------------------------------------------------------------------------------------------------

def task_of(name):
    return "concise" if name == "triviaqa" else name


def load_runs():
    """{(method, task): [run, ...]}; each run has lr, selected, train [(step, loss)], dev_loss {step: loss},
    dev_acc {step: score}."""
    runs = {}
    meta = load(RES / "experiment_metadata.json")
    lora_acc = {}
    for r in csv.DictReader(open(RES / "experiment_checkpoints.csv")):
        lora_acc.setdefault(r["run_id"], {})[int(r["checkpoint_step"])] = float(r["dev_accuracy"])
    for r in meta["runs"]:
        hist = r["training_history"]
        runs.setdefault(("LoRA", task_of(r["task"])), []).append({
            "run": r["run_id"], "lr": r["config"]["learning_rate"] if "learning_rate" in r["config"] else None,
            "selected": r["is_sweep_winner"],
            "train": [(e["step"], e["loss"]) for e in hist if e["event"] == "log" and e["loss"] is not None],
            "dev_loss": {e["step"]: e["eval_loss"] for e in hist if e["event"] == "eval_log"},
            "dev_acc": lora_acc[r["run_id"]]})
    mezo_acc, mezo_sel = {}, {}
    for r in csv.DictReader(open(RES / "mezo" / "checkpoints.csv")):
        if r["run_id"] != "base":
            mezo_acc.setdefault(r["run_id"], {})[int(r["step"])] = float(r["dev_score"])
            if r["selected"] == "True":
                mezo_sel[r["task"]] = r["run_id"]
    for d in sorted((RES / "mezo" / "runs").iterdir()):
        cfg = load(d / "run.json")["config"]
        task = cfg["data"]["task"]
        train = []
        for line in (d / "training.jsonl").read_text().splitlines():
            e = json.loads(line)
            train.append((e["step"], (e["loss_plus"] + e["loss_minus"]) / 2))
        dev_loss = {p["step"]: p["scores"][f"{task}/dev"]["token_nll,none"] for p in load(d / "points.json")
                    if f"{task}/dev" in p.get("scores", {})}
        runs.setdefault(("MeZO", task), []).append({
            "run": d.name, "lr": cfg["training"]["learning_rate"], "eps": cfg["training"]["epsilon"],
            "selected": mezo_sel.get(task) == d.name, "train": train, "dev_loss": dev_loss,
            "dev_acc": mezo_acc[d.name]})
    return runs


def base_dev_scores():
    return {r["task"]: float(r["dev_score"]) for r in csv.DictReader(open(RES / "mezo" / "checkpoints.csv"))
            if r["run_id"] == "base"}


def test_curves():
    """{(method, task): [(cumulative whole-job USD of the selected run, test score), ...]} at its 5 checkpoints."""
    curves = {}
    lora_cost = {}
    for r in csv.DictReader(open(RES / "experiment_checkpoints.csv")):
        if r["is_sweep_winner"] == "True":
            lora_cost[(task_of(r["task"]), int(r["checkpoint_step"]))] = float(
                r["training_worker_estimate_usd_cumulative"])
    for r in csv.DictReader(open(RES / "plots" / "selected_lora_test_trajectories.csv")):
        t = task_of(r["task"])
        curves.setdefault(("LoRA", t), []).append((int(r["step"]), lora_cost[(t, int(r["step"]))],
                                                   float(r["lora_pct"]) / 100))
    for r in csv.DictReader(open(RES / "mezo" / "test_trajectory.csv")):
        curves.setdefault(("MeZO", r["task"]), []).append((int(r["step"]), float(r["worker_usd"]),
                                                           float(r["test_score"])))
    return {k: sorted(v) for k, v in curves.items()}


# ---------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------

def forest(recs, key, se_key, title_fmt, name, xlabel):
    """Paired change with 95% CI for each method (rows), one panel per task."""
    by = {(r["method"], r["task"]): r for r in recs}
    fig, axes = grid_3_2(height=5.2)
    for i, (ax, t) in enumerate(zip(axes, TASKS)):
        style(ax)
        ax.axvline(0, color=INK2, lw=1, zorder=1)
        for j, m in enumerate(METHODS):
            r = by[(m, t)]
            point(ax, r[key], -j, m, xerr=1.96 * r[se_key])
        ax.set_yticks(range(0, -len(METHODS), -1))
        ax.set_yticklabels(METHODS if i in (0, 3) else [], fontsize=8, color=INK)
        ax.set_ylim(-len(METHODS) + 0.5, 0.5)
        ax.set_title(title_fmt(t, by), fontsize=9, color=INK)
        lo = min(by[(m, t)][key] - 1.96 * by[(m, t)][se_key] for m in METHODS)
        hi = max(by[(m, t)][key] + 1.96 * by[(m, t)][se_key] for m in METHODS)
        pad = 0.12 * (hi - lo)
        ax.set_xlim(min(lo - pad, -pad), max(hi + pad, pad))
        ax.set_xlabel(xlabel, fontsize=8, color=INK2)
    legend_handles(fig, method_handles(), y=1.0)
    save(fig, name)


def fig_cost_accuracy(recs):
    """Test accuracy against USD spent. LoRA/MeZO: the selected run's 5 checkpoints at the run's cumulative cost,
    and a hollow marker at the full protocol cost (3 runs + validation scoring of 15 checkpoints). WSP: one point per agent
    at its session cost. Error bars: 95% CI of the reported model's test score."""
    by = {(r["method"], r["task"]): r for r in recs}
    curves = test_curves()
    fig, axes = grid_3_2(height=6.0)
    for ax, t in zip(axes, TASKS):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axhline(100 * by[("LoRA", t)]["base"], color=INK2, lw=1, ls="--", zorder=1)
        for m in ("LoRA", "MeZO"):
            r, pts = by[(m, t)], curves[(m, t)]
            ax.plot([p[1] for p in pts], [100 * p[2] for p in pts], color=COLOR[m], lw=1.5, marker=MARKER[m],
                    ms=4, zorder=3)
            sel = next(p for p in pts if p[0] == r["step"])
            assert abs(sel[2] - r["score"]) < 1e-9, (m, t, sel, r["score"])
            ax.plot([sel[1], r["cost_total"]], [100 * sel[2]] * 2, color=COLOR[m], lw=1, ls=":", zorder=2)
            ax.errorbar(r["cost_total"], 100 * r["score"], yerr=196 * r["score_se"], fmt="none", ecolor=COLOR[m],
                        elinewidth=2, zorder=2)
            ax.plot(r["cost_total"], 100 * r["score"], MARKER[m], ms=8, mfc="white", mec=COLOR[m], mew=2, zorder=4)
        for m in ("WSP (Astra)", "WSP (Kimi K3)"):
            r = by[(m, t)]
            point(ax, r["cost_total"], 100 * r["score"], m, yerr=196 * r["score_se"])
        ax.set_xlim(0, None)
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}"))
        ax.set_title(f"{TASK_LABEL[t]}", fontsize=9, color=INK)
        ax.set_xlabel("Cost (USD)", fontsize=8, color=INK2)
        ax.set_ylabel("Test accuracy (%)", fontsize=8, color=INK2)
    handles = method_handles() + [
        plt.Line2D([], [], color=INK2, lw=1.5, marker="o", ms=4, mfc=INK2, label="selected run, by checkpoint"),
        plt.Line2D([], [], color=INK2, ls="", marker="o", ms=8, mfc="white", mew=2,
                   label="full protocol cost (3 runs + validation scoring)"),
        plt.Line2D([], [], color=INK2, lw=1, ls="--", label="base")]
    legend_handles(fig, handles, y=1.03, ncol=4)
    save(fig, "fig_cost_accuracy")


def fig_loss_curves(runs, all_runs=False):
    """Training loss (smoothed, thin) and dev loss (every 125 steps, markers) against step."""
    fig, axes = grid_3_2(height=5.8)
    for ax, t in zip(axes, TASKS):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        for m in ("LoRA", "MeZO"):
            for run in runs[(m, t)]:
                if not (all_runs or run["selected"]):
                    continue
                alpha = 1 if run["selected"] else 0.35
                xs, ys = zip(*run["train"])
                window = 5 if m == "LoRA" else 50  # LoRA logs every 10 steps: both windows span 50 steps
                sx, sy = smooth(xs, ys, window)
                ax.plot(sx, sy, color=COLOR[m], lw=0.9, alpha=0.55 * alpha, zorder=2)
                steps = sorted(run["dev_loss"])
                ax.plot(steps, [run["dev_loss"][s] for s in steps], color=COLOR[m], lw=1.8 if run["selected"] else 1,
                        ls="--", marker=MARKER[m], ms=3.5, alpha=alpha, zorder=3)
        ax.set_xlim(0, 2000)
        ax.set_title(TASK_LABEL[t], fontsize=9, color=INK)
        ax.set_xlabel("Training step", fontsize=8, color=INK2)
        ax.set_ylabel("Completion cross-entropy", fontsize=8, color=INK2)
    handles = []
    for m in ("LoRA", "MeZO"):
        handles += [plt.Line2D([], [], color=COLOR[m], lw=0.9, alpha=0.6, label=f"{m} train (50-step mean)"),
                    plt.Line2D([], [], color=COLOR[m], lw=1.8, ls="--", marker=MARKER[m], ms=3.5,
                               label=f"{m} validation")]
    legend_handles(fig, handles, y=1.02)
    save(fig, "fig_loss_curves_all" if all_runs else "fig_loss_curves")


def fig_loss_and_accuracy(runs):
    """For each task, dev loss (top) and dev accuracy (bottom) against training step, sharing the step axis, for each
    method's selected setting. Both are measured on the same dev split; step 0 is the base model."""
    base = base_dev_scores()
    fig = plt.figure(figsize=(11, 8.8))
    gs = fig.add_gridspec(5, 6, height_ratios=[1, 1, 0.42, 1, 1], hspace=0.25, wspace=0.95)
    cells = [(0, 0), (0, 2), (0, 4), (3, 1), (3, 3)]  # row 2 is a spacer between the two rows of tasks
    for t, (row, col) in zip(TASKS, cells):
        ax_l = fig.add_subplot(gs[row, col:col + 2])
        ax_a = fig.add_subplot(gs[row + 1, col:col + 2], sharex=ax_l)
        for ax in (ax_l, ax_a):
            style(ax, xgrid=False)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax_a.axhline(100 * base[t], color=INK2, lw=1, ls="--", zorder=1)
        for m in ("LoRA", "MeZO"):
            run = next(r for r in runs[(m, t)] if r["selected"])
            ls = sorted(run["dev_loss"])
            ax_l.plot(ls, [run["dev_loss"][s] for s in ls], color=COLOR[m], lw=1.8, marker=MARKER[m], ms=3,
                      zorder=3)
            steps = [0] + sorted(run["dev_acc"])
            ax_a.plot(steps, [100 * (base[t] if s == 0 else run["dev_acc"][s]) for s in steps], color=COLOR[m],
                      lw=1.8, marker=MARKER[m], ms=5, zorder=3)
        ax_l.set_title(TASK_LABEL[t], fontsize=9, color=INK)
        ax_l.set_ylabel("Validation loss", fontsize=8, color=INK2)
        ax_a.set_ylabel("Validation accuracy (%)", fontsize=8, color=INK2)
        ax_a.set_xlabel("Training step", fontsize=8, color=INK2)
        ax_a.set_xlim(-40, 2040)
        ax_a.set_xticks([0, 500, 1000, 1500, 2000])
        plt.setp(ax_l.get_xticklabels(), visible=False)
    handles = [plt.Line2D([], [], color=COLOR[m], lw=1.8, marker=MARKER[m], ms=5, label=f"{m} (selected setting)")
               for m in ("LoRA", "MeZO")]
    handles.append(plt.Line2D([], [], color=INK2, lw=1, ls="--", label="base model accuracy"))
    legend_handles(fig, handles, y=0.95)
    save(fig, "fig_loss_and_accuracy")


def fig_loss_accuracy_indexed(runs, tasks, methods, name, width=None):
    """Validation loss and validation accuracy on one axis, each as % change from the base model (step 0), against
    training step, for each method's selected setting. Same split for both measures."""
    base = base_dev_scores()
    n = len(tasks) * len(methods)
    if n <= 3:
        fig, axes = plt.subplots(1, n, figsize=(width or 4.2 * n, 3.4), squeeze=False)
        axes = list(axes[0])
    else:
        fig, axes = grid_3_2(height=6.2)
    LOSS_C = INK2
    for ax, (t, m) in zip(axes, [(t, m) for t in tasks for m in methods]):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        run = next(r for r in runs[(m, t)] if r["selected"])
        l0 = run["dev_loss"][0]
        ls = sorted(run["dev_loss"])
        loss = [100 * (run["dev_loss"][s] / l0 - 1) for s in ls]
        steps = [0] + sorted(run["dev_acc"])
        acc = [100 * ((base[t] if s == 0 else run["dev_acc"][s]) / base[t] - 1) for s in steps]
        ax.plot(ls, loss, color=LOSS_C, lw=2, ls="--", zorder=3)
        ax.plot(steps, acc, color=COLOR[m], lw=2.2, marker=MARKER[m], ms=5, zorder=4)
        if n <= 3:  # direct labels: under the upper line, over the lower one, clear of the title
            acc_top = acc[-1] > loss[-1]
            ax.annotate("validation accuracy", (steps[-1], acc[-1]), xytext=(-4, -14 if acc_top else 7),
                        textcoords="offset points", ha="right", fontsize=8, color=INK)
            ax.annotate("validation loss", (ls[-1], loss[-1]), xytext=(-4, 7 if acc_top else -14),
                        textcoords="offset points", ha="right", fontsize=8, color=INK2)
        ax.set_xlim(-40, 2040)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
        title = TASK_LABEL[t] if len(methods) == 1 else f"{TASK_LABEL[t]}, {m}"
        ax.set_title(title, fontsize=9, color=INK)
        ax.set_xlabel("Training step", fontsize=8, color=INK2)
        ax.set_ylabel("Change from base model (%)", fontsize=8, color=INK2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+g}%" if abs(v) > 1e-9 else "0"))
    handles = [plt.Line2D([], [], color=LOSS_C, lw=2, ls="--", label="validation loss (lower is better)")]
    handles += [plt.Line2D([], [], color=COLOR[m], lw=2.2, marker=MARKER[m], ms=5,
                           label=f"validation accuracy, {m} (higher is better)") for m in methods]
    legend_handles(fig, handles, y=1.08 if n <= 3 else 1.0)
    save(fig, name)


# ---------------------------------------------------------------------------------------------------------------
# Version 2 main-text figures (FIGURES_v2.md)
# ---------------------------------------------------------------------------------------------------------------

V2_LOSS_ACC = [("gsm8k", "LoRA"), ("gsm8k", "MeZO"), ("ifeval", "LoRA"), ("rte", "LoRA")]


def fig_v2_cost(recs):
    """Test change vs base (paired 95% CI) against USD, linear and shared across panels. LoRA/MeZO: hollow marker at
    the selected run's own cost to its selected checkpoint, joined to a filled marker at the full protocol cost."""
    by = {(r["method"], r["task"]): r for r in recs}
    curves = test_curves()
    xmax = 1.05 * max(r["cost_total"] for r in recs)
    fig, axes = grid_3_2(height=6.0)
    for ax, t in zip(axes, TASKS):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        for m in ("LoRA", "MeZO"):
            r = by[(m, t)]
            single = next(p for p in curves[(m, t)] if p[0] == r["step"])[1]
            ax.plot([single, r["cost_total"]], [r["delta"]] * 2, color=COLOR[m], lw=1, zorder=2)
            ax.plot(single, r["delta"], MARKER[m], ms=7, mfc="white", mec=COLOR[m], mew=1.8, zorder=4)
            point(ax, r["cost_total"], r["delta"], m, yerr=1.96 * r["se"])
        for m in ("WSP (Astra)", "WSP (Kimi K3)"):
            r = by[(m, t)]
            point(ax, r["cost_total"], r["delta"], m, yerr=1.96 * r["se"])
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v:.0f}"))
        ax.set_title(f"{TASK_LABEL[t]} (base {100 * by[('LoRA', t)]['base']:.1f}%)", fontsize=9, color=INK)
        ax.set_xlabel("Cost to produce the model (USD)", fontsize=8, color=INK2)
        ax.set_ylabel("Test change vs base", fontsize=8, color=INK2)
    handles = method_handles() + [
        plt.Line2D([], [], color=INK2, ls="", marker="o", ms=7, mfc="white", mew=1.8,
                   label="LoRA/MeZO: selected run alone"),
        plt.Line2D([], [], color=INK2, ls="", marker="o", ms=7, label="... with 3-run sweep + validation scoring")]
    legend_handles(fig, handles, y=1.03, ncol=3)
    save(fig, "v2_fig1_cost")


def fig_v2_loss_accuracy(runs, pct=False):
    """Columns = (task, method) cases. Raw version: loss on top (train thin, validation markers), validation accuracy
    below with base dashed. pct version: both as % change from base on one axis (the earlier request)."""
    base = base_dev_scores()
    ncol = len(V2_LOSS_ACC)
    if pct:
        fig, axes = plt.subplots(1, ncol, figsize=(3.3 * ncol, 3.3))
        pairs = [(a, a) for a in axes]
    else:
        fig, grid = plt.subplots(2, ncol, figsize=(3.3 * ncol, 5.0), sharex="col")
        pairs = list(zip(grid[0], grid[1]))
    for (ax_l, ax_a), (t, m) in zip(pairs, V2_LOSS_ACC):
        run = next(r for r in runs[(m, t)] if r["selected"])
        for ax in {ax_l, ax_a}:
            style(ax, xgrid=False)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
        ls = sorted(run["dev_loss"])
        steps = [0] + sorted(run["dev_acc"])
        acc = [100 * (base[t] if s == 0 else run["dev_acc"][s]) for s in steps]
        if pct:
            l0, a0 = run["dev_loss"][0], acc[0]
            ax_l.axhline(0, color=INK2, lw=1, zorder=1)
            ax_l.plot(ls, [100 * (run["dev_loss"][s] / l0 - 1) for s in ls], color=INK2, lw=2, ls="--")
            ax_a.plot(steps, [100 * (a / a0 - 1) for a in acc], color=COLOR[m], lw=2.2, marker=MARKER[m], ms=5)
            ax_a.set_ylabel("Change from base model (%)", fontsize=8, color=INK2)
            ax_a.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
                lambda v, _: f"{v:+g}%" if abs(v) > 1e-9 else "0"))
            ax_a.set_xlabel("Training step", fontsize=8, color=INK2)
        else:
            xs, ys = zip(*run["train"])
            sx, sy = smooth(xs, ys, 5 if m == "LoRA" else 50)
            ax_l.plot(sx, sy, color=COLOR[m], lw=0.9, alpha=0.45)
            ax_l.plot(ls, [run["dev_loss"][s] for s in ls], color=COLOR[m], lw=1.8, ls="--", marker=MARKER[m], ms=3)
            ax_a.axhline(acc[0], color=INK2, lw=1, ls="--", zorder=1)
            ax_a.plot(steps, acc, color=COLOR[m], lw=2, marker=MARKER[m], ms=5)
            lo, hi = min(acc), max(acc)  # at least a 20-point range, so noise of a point or two looks like noise
            if hi - lo < 20:
                mid = (hi + lo) / 2
                ax_a.set_ylim(mid - 10, mid + 10)
            ax_l.set_ylabel("Loss (cross-entropy)", fontsize=8, color=INK2)
            ax_a.set_ylabel("Validation accuracy (%)", fontsize=8, color=INK2)
            ax_a.set_xlabel("Training step", fontsize=8, color=INK2)
        ax_l.set_title(f"{m}, {TASK_LABEL[t]}" + ("*" if t == "ifeval" else ""), fontsize=9, color=INK)
        ax_a.set_xlim(-40, 2040)
        ax_a.set_xticks([0, 1000, 2000])
    if pct:
        handles = [plt.Line2D([], [], color=INK2, lw=2, ls="--", label="validation loss")]
        handles += [plt.Line2D([], [], color=COLOR[m], lw=2.2, marker=MARKER[m], ms=5,
                               label=f"validation accuracy ({m})") for m in ("LoRA", "MeZO")]
    else:
        handles = []
        for m in ("LoRA", "MeZO"):
            handles += [plt.Line2D([], [], color=COLOR[m], lw=0.9, alpha=0.5, label=f"{m} train loss (50-step mean)"),
                        plt.Line2D([], [], color=COLOR[m], lw=1.8, ls="--", marker=MARKER[m], ms=3,
                                   label=f"{m} validation loss / accuracy")]
        handles.append(plt.Line2D([], [], color=INK2, lw=1, ls="--", label="base accuracy"))
    fig.tight_layout()
    legend_handles(fig, handles, y=1.1 if pct else 1.07, ncol=3)
    save(fig, "v2_fig2_loss_accuracy_pct" if pct else "v2_fig2_loss_accuracy")


def fig_v2_mmlu(recs, clip=-8.0):
    """MMLU change (paired 95% CI) per task, the 4 methods offset within each row. Values beyond `clip` become an
    arrow with the number. Points whose mean MMLU answer is under 20 tokens (base 145) are labelled with the length."""
    by = {(r["method"], r["task"]): r for r in recs}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style(ax)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    offsets = {m: 0.27 - 0.18 * i for i, m in enumerate(METHODS)}
    for row, t in enumerate(TASKS):
        y0 = -row
        for m in METHODS:
            r, y = by[(m, t)], y0 + offsets[m]
            if r["mmlu_delta"] < clip:
                ax.annotate("", xy=(clip + 0.05, y), xytext=(clip + 1.6, y),
                            arrowprops={"arrowstyle": "-|>", "color": COLOR[m], "lw": 2})
                ax.text(clip + 1.75, y, f"{r['mmlu_delta']:.1f} (answers loop \"no no no\")", va="center",
                        fontsize=7, color=INK)
                continue
            point(ax, r["mmlu_delta"], y, m, xerr=1.96 * r["mmlu_se"], size=6)
            if r["mmlu_tokens"] < 20:
                ax.text(r["mmlu_delta"] + 1.96 * r["mmlu_se"] + 0.15, y, f"{r['mmlu_tokens']:.0f}-token answers",
                        va="center", ha="left", fontsize=6.5, color=INK2)
    ax.set_yticks([-i for i in range(len(TASKS))])
    ax.set_yticklabels([TASK_LABEL[t] for t in TASKS], fontsize=8, color=INK)
    ax.set_ylim(-len(TASKS) + 0.5, 0.5)
    ax.set_xlim(clip, 4.5)
    ax.set_xlabel("MMLU change vs base 44.25% (paired 95% confidence interval)", fontsize=8, color=INK2)
    ax.set_ylabel("Task the model was adapted to", fontsize=8, color=INK2)
    fig.tight_layout()
    legend_handles(fig, method_handles(), y=1.05, ncol=4)
    save(fig, "v2_fig3_mmlu")


def fig_v2_test(recs):
    """Test change vs base (paired 95% CI) per task, the 4 methods offset within each row; same form as fig_v2_mmlu."""
    by = {(r["method"], r["task"]): r for r in recs}
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    style(ax)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    offsets = {m: 0.27 - 0.18 * i for i, m in enumerate(METHODS)}
    for row, t in enumerate(TASKS):
        for m in METHODS:
            r = by[(m, t)]
            point(ax, r["delta"], -row + offsets[m], m, xerr=1.96 * r["se"], size=6)
    ax.set_yticks([-i for i in range(len(TASKS))])
    ax.set_yticklabels([f"{TASK_LABEL[t]}\n(base {100 * by[('LoRA', t)]['base']:.1f}%)" for t in TASKS],
                       fontsize=8, color=INK)
    ax.set_ylim(-len(TASKS) + 0.5, 0.5)
    ax.set_xlabel("Test change vs base (paired 95% confidence interval)", fontsize=8, color=INK2)
    fig.tight_layout()
    legend_handles(fig, method_handles(), y=1.05, ncol=4)
    save(fig, "v2_fig_test")


def fig_v2_test_and_mmlu(recs, clip=-8.0):
    """Left: test change vs base on the target task. Right: MMLU change for the same model. Rows = task the model was
    adapted to, 4 methods offset within each row, paired 95% CIs, one shared key. MMLU values past `clip` are drawn as
    an arrow with the value."""
    by = {(r["method"], r["task"]): r for r in recs}
    fig, (ax_t, ax_m) = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True,
                                     gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.08})
    offsets = {m: 0.27 - 0.18 * i for i, m in enumerate(METHODS)}
    for ax in (ax_t, ax_m):
        style(ax)
        ax.axvline(0, color=INK2, lw=1, zorder=1)
        for row in range(1, len(TASKS), 2):  # light band behind every other task row
            ax.axhspan(-row - 0.5, -row + 0.5, color="#f0f0f0", lw=0, zorder=0)
    for row, t in enumerate(TASKS):
        for m in METHODS:
            r, y = by[(m, t)], -row + offsets[m]
            point(ax_t, r["delta"], y, m, xerr=1.96 * r["se"], size=6)
            if r["mmlu_delta"] < clip:
                ax_m.annotate("", xy=(clip + 0.05, y), xytext=(clip + 1.6, y),
                              arrowprops={"arrowstyle": "-|>", "color": COLOR[m], "lw": 2})
                ax_m.text(clip + 1.75, y, f"{r['mmlu_delta']:.1f}", va="center", fontsize=7.5, color=INK)
            else:
                point(ax_m, r["mmlu_delta"], y, m, xerr=1.96 * r["mmlu_se"], size=6)
    ax_t.set_yticks([-i for i in range(len(TASKS))])
    ax_t.set_yticklabels([f"{TASK_LABEL[t]}\n(base {100 * by[('LoRA', t)]['base']:.1f}%)" for t in TASKS],
                         fontsize=8, color=INK)
    ax_t.set_ylim(-len(TASKS) + 0.5, 0.5)
    ax_m.set_xlim(clip, 4.5)
    ax_m.tick_params(axis="y", length=0)
    ax_t.set_title("Target task (test)", fontsize=9, color=INK)
    ax_m.set_title("MMLU (forgetting)", fontsize=9, color=INK)
    ax_t.set_xlabel("Change vs base (paired 95% confidence interval)", fontsize=8, color=INK2)
    ax_m.set_xlabel("Change vs base 44.25% (paired 95% confidence interval)", fontsize=8, color=INK2)
    fig.tight_layout()
    legend_handles(fig, method_handles(), y=1.06, ncol=4)
    save(fig, "v2_fig_test_and_mmlu")


# ---------------------------------------------------------------------------------------------------------------
# Three options for "loss does not track accuracy" on GSM8K and IFEval (LOSS_ACCURACY_OPTIONS.md)
# ---------------------------------------------------------------------------------------------------------------

OPT_TASKS = ["gsm8k", "ifeval"]
TEST_STYLE = {"ls": ":", "lw": 1.6, "marker": "x", "ms": 5}


def _opt_series(runs, recs):
    """Per (method, task): validation loss {step}, validation accuracy and IFEval test accuracy at checkpoints
    (step 0 = base model), all in percent for accuracies."""
    base_val = base_dev_scores()
    by = {(r["method"], r["task"]): r for r in recs}
    curves = test_curves()
    out = {}
    for t in OPT_TASKS:
        for m in ("LoRA", "MeZO"):
            run = next(r for r in runs[(m, t)] if r["selected"])
            steps = [0] + sorted(run["dev_acc"])
            out[(m, t)] = {
                "loss": {s: run["dev_loss"][s] for s in sorted(run["dev_loss"])},
                "acc": {s: 100 * (base_val[t] if s == 0 else run["dev_acc"][s]) for s in steps},
                "test": {0: 100 * by[(m, t)]["base"], **{p[0]: 100 * p[2] for p in curves[(m, t)]}},
            }
    return out


def _opt_handles(include_test=True, loss_label="validation loss"):
    h = []
    for m in ("LoRA", "MeZO"):
        h.append(plt.Line2D([], [], color=COLOR[m], lw=2, marker=MARKER[m], ms=5, label=f"{m}"))
    h.append(plt.Line2D([], [], color=INK2, lw=2, label="validation accuracy"))
    h.append(plt.Line2D([], [], color=INK2, lw=1.6, ls="--", label=loss_label))
    if include_test:
        h.append(plt.Line2D([], [], color=INK2, **TEST_STYLE, label="IFEval test accuracy"))
    return h


def fig_opt_a(runs, recs):
    """Option A: per task, validation loss (top) and accuracy (bottom), sharing the step axis; raw units."""
    S = _opt_series(runs, recs)
    fig, grid = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex="col")
    for col, t in enumerate(OPT_TASKS):
        ax_l, ax_a = grid[0][col], grid[1][col]
        for ax in (ax_l, ax_a):
            style(ax, xgrid=False)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
        for m in ("LoRA", "MeZO"):
            d = S[(m, t)]
            ax_l.plot(list(d["loss"]), list(d["loss"].values()), color=COLOR[m], lw=2, ls="--", marker=MARKER[m],
                      ms=3)
            ax_a.plot(list(d["acc"]), list(d["acc"].values()), color=COLOR[m], lw=2, marker=MARKER[m], ms=5)
            if t == "ifeval":
                ax_a.plot(list(d["test"]), list(d["test"].values()), color=COLOR[m], **TEST_STYLE)
        ax_a.axhline(S[("LoRA", t)]["acc"][0], color=INK2, lw=1, ls="-", alpha=0.5, zorder=1)
        ax_l.set_title(TASK_LABEL[t] + (" (validation = SmolTalk)" if t == "ifeval" else ""), fontsize=9, color=INK)
        ax_l.set_ylabel("Validation loss", fontsize=8, color=INK2)
        ax_a.set_ylabel("Accuracy (%)", fontsize=8, color=INK2)
        ax_a.set_xlabel("Training step", fontsize=8, color=INK2)
        ax_a.set_xticks([0, 500, 1000, 1500, 2000])
    fig.tight_layout()
    legend_handles(fig, _opt_handles(), y=1.07, ncol=5)
    save(fig, "opt_a_stacked")


def fig_opt_a_test(runs, recs):
    """Option A with IFEval's accuracy panel showing only IFEval test accuracy (its validation split is SmolTalk):
    validation loss on top, accuracy below, sharing the step axis; raw units."""
    S = _opt_series(runs, recs)
    fig, grid = plt.subplots(2, 2, figsize=(8.2, 5.2), sharex="col")
    for col, t in enumerate(OPT_TASKS):
        ax_l, ax_a = grid[0][col], grid[1][col]
        for ax in (ax_l, ax_a):
            style(ax, xgrid=False)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
        acc_key = "test" if t == "ifeval" else "acc"
        for m in ("LoRA", "MeZO"):
            d = S[(m, t)]
            ax_l.plot(list(d["loss"]), list(d["loss"].values()), color=COLOR[m], lw=2, ls="--", marker=MARKER[m],
                      ms=3)
            ax_a.plot(list(d[acc_key]), list(d[acc_key].values()), color=COLOR[m], lw=2, marker=MARKER[m], ms=5)
        ax_a.axhline(S[("LoRA", t)][acc_key][0], color=INK2, lw=1, ls=":", zorder=1)
        ax_l.set_title(TASK_LABEL[t], fontsize=9, color=INK)
        ax_l.set_ylabel("Validation loss", fontsize=8, color=INK2)
        ax_a.set_ylabel("Test accuracy (%)" if t == "ifeval" else "Validation accuracy (%)", fontsize=8,
                        color=INK2)
        ax_a.set_xlabel("Training step", fontsize=8, color=INK2)
        ax_a.set_xticks([0, 500, 1000, 1500, 2000])
    handles = [plt.Line2D([], [], color=COLOR[m], lw=2, marker=MARKER[m], ms=5, label=m) for m in ("LoRA", "MeZO")]
    handles += [plt.Line2D([], [], color=INK2, lw=2, ls="--", label="loss"),
                plt.Line2D([], [], color=INK2, lw=2, label="accuracy"),
                plt.Line2D([], [], color=INK2, lw=1, ls=":", label="base model accuracy")]
    fig.tight_layout()
    legend_handles(fig, handles, y=1.07, ncol=5)
    save(fig, "opt_a_stacked_ifeval_test")


def fig_lora_loss_acc_shared(runs, recs, tasks=("gsm8k", "ifeval")):
    """LoRA's selected run: validation loss (nats) and accuracy (fraction correct) on one y axis, against training
    step. Accuracy is validation accuracy, except IFEval, which uses IFEval test accuracy (its validation split is
    SmolTalk). Step 0 is the base model."""
    by = {(r["method"], r["task"]): r for r in recs}
    base_val = base_dev_scores()
    curves = test_curves()
    LOSS_C, ACC_C = INK2, COLOR["LoRA"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.4 * len(tasks), 3.3), sharey=True)
    for ax, t in zip(axes, tasks):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        run = next(r for r in runs[("LoRA", t)] if r["selected"])
        ls = sorted(run["dev_loss"])
        if t == "ifeval":
            acc = {0: by[("LoRA", t)]["base"], **{p[0]: p[2] for p in curves[("LoRA", t)]}}
        else:
            acc = {0: base_val[t], **run["dev_acc"]}
        steps = sorted(acc)
        ax.axhline(acc[0], color=ACC_C, lw=1, ls=":", alpha=0.8, zorder=1)
        ax.plot(ls, [run["dev_loss"][s] for s in ls], color=LOSS_C, lw=2, ls="--", zorder=3)
        ax.plot(steps, [acc[s] for s in steps], color=ACC_C, lw=2.2, marker=MARKER["LoRA"], ms=5, zorder=4)
        ax.set_title(TASK_LABEL[t] + (" (test accuracy)" if t == "ifeval" else " (validation accuracy)"),
                     fontsize=9, color=INK)
        ax.set_xlabel("Training step", fontsize=8, color=INK2)
        ax.set_xlim(-40, 2040)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
    axes[0].set_ylim(0, 1.55)
    axes[0].set_ylabel("Loss (nats) / accuracy (fraction correct)", fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=LOSS_C, lw=2, ls="--", label="validation loss (cross-entropy, nats)"),
               plt.Line2D([], [], color=ACC_C, lw=2.2, marker=MARKER["LoRA"], ms=5, label="accuracy (fraction correct)"),
               plt.Line2D([], [], color=ACC_C, lw=1, ls=":", label="base model accuracy")]
    fig.tight_layout()
    if len(tasks) < 3:
        fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8,
                   bbox_to_anchor=(0.5, 1.09), labelcolor=INK)
    else:
        legend_handles(fig, handles, y=1.1, ncol=3)
    save(fig, "lora_loss_acc_shared")


def fig_lora_loss_acc_dual(runs, recs, tasks=("gsm8k", "ifeval")):
    """LoRA's selected run: validation loss (left axis, nats) and accuracy (right axis, %) against training step. Both
    axes start at zero so neither change is stretched; line crossings carry no meaning. Accuracy is test accuracy at
    every checkpoint of the selected run (computed after selection, which used validation only)."""
    by = {(r["method"], r["task"]): r for r in recs}
    base_val = base_dev_scores()
    curves = test_curves()
    LOSS_C, ACC_C = INK2, COLOR["LoRA"]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.4))
    for i, (ax, t) in enumerate(zip(axes, tasks)):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.grid(axis="y", visible=False)
        ax2 = ax.twinx()
        for sp in ("top", "left", "bottom"):
            ax2.spines[sp].set_visible(False)
        ax2.spines["right"].set_color(INK2)
        ax2.tick_params(colors=INK2, labelsize=8, length=3, width=0.8)
        run = next(r for r in runs[("LoRA", t)] if r["selected"])
        ls = sorted(run["dev_loss"])
        acc = {0: by[("LoRA", t)]["base"], **{p[0]: p[2] for p in curves[("LoRA", t)]}}  # test accuracy
        steps = sorted(acc)
        ax.plot(ls, [run["dev_loss"][s] for s in ls], color=LOSS_C, lw=2, ls="--", zorder=3)
        ax2.axhline(100 * acc[0], color=ACC_C, lw=1, ls=":", alpha=0.8, zorder=1)
        ax2.plot(steps, [100 * acc[s] for s in steps], color=ACC_C, lw=2.2, marker=MARKER["LoRA"], ms=5, zorder=4)
        ax.set_ylim(0, 1.6)
        ax2.set_ylim(0, 100)
        ax.set_ylabel("Validation loss (nats)", fontsize=8, color=INK2)
        ax2.set_ylabel("Test accuracy (%)", fontsize=8, color=INK2)
        ax.set_title(TASK_LABEL[t], fontsize=9, color=INK)
        ax.set_xlabel("Training step", fontsize=8, color=INK2)
        ax.set_xlim(-40, 2040)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
    handles = [plt.Line2D([], [], color=LOSS_C, lw=2, ls="--", label="validation loss (left axis)"),
               plt.Line2D([], [], color=ACC_C, lw=2.2, marker=MARKER["LoRA"], ms=5, label="test accuracy (right axis)"),
               plt.Line2D([], [], color=ACC_C, lw=1, ls=":", label="base model test accuracy")]
    fig.tight_layout(w_pad=3)
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.09),
               labelcolor=INK)
    save(fig, "lora_loss_acc_dual")


def fig_opt_b(runs, recs):
    """Option B: validation loss (x) against validation accuracy (y), one path per method from the base model through
    the checkpoints, labelled with the step."""
    S = _opt_series(runs, recs)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6))
    for ax, t in zip(axes, OPT_TASKS):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        base_acc = S[("LoRA", t)]["acc"][0]
        ax.axhline(base_acc, color=INK2, lw=1, ls="--", zorder=1)
        for m in ("LoRA", "MeZO"):
            d = S[(m, t)]
            steps = list(d["acc"])
            xs, ys = [d["loss"][s] for s in steps], [d["acc"][s] for s in steps]
            ax.plot(xs, ys, color=COLOR[m], lw=1.8, marker=MARKER[m], ms=5, zorder=3)
            for s, x, y in zip(steps, xs, ys):
                if s in (125, 2000) and not (m == "MeZO" and s == 125):
                    ax.annotate(f"step {s}", (x, y), xytext=(8, -3) if s == 125 else (5, -12),
                                textcoords="offset points", fontsize=7, color=INK2)
        bl = (S[("LoRA", t)]["loss"][0] + S[("MeZO", t)]["loss"][0]) / 2
        ax.plot(bl, base_acc, "*", ms=13, color=INK, mfc="white", mew=1.5, zorder=5)
        ax.annotate("base", (bl, base_acc), xytext=(-6, 8), textcoords="offset points", ha="right", fontsize=7,
                    color=INK)
        ax.invert_xaxis()  # lower loss to the right, so "better" is up and to the right
        ax.set_title(TASK_LABEL[t] + (" (validation = SmolTalk)" if t == "ifeval" else ""), fontsize=9, color=INK)
        ax.set_xlabel("Validation loss  (lower →)", fontsize=8, color=INK2)
        ax.set_ylabel("Validation accuracy (%)", fontsize=8, color=INK2)
    handles = [plt.Line2D([], [], color=COLOR[m], lw=1.8, marker=MARKER[m], ms=5, label=m) for m in ("LoRA", "MeZO")]
    handles.append(plt.Line2D([], [], color=INK, ls="", marker="*", ms=12, mfc="white", label="base model"))
    fig.tight_layout()
    legend_handles(fig, handles, y=1.08, ncol=3)
    save(fig, "opt_b_trajectory")


def fig_opt_c(runs, recs):
    """Option C: one axis per task, every series as relative change from the base model, signed so that up is better
    (loss reduction, accuracy gain)."""
    S = _opt_series(runs, recs)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.6), sharey=False)
    for ax, t in zip(axes, OPT_TASKS):
        style(ax, xgrid=False)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.axhline(0, color=INK2, lw=1, zorder=1)
        for m in ("LoRA", "MeZO"):
            d = S[(m, t)]
            l0, a0 = d["loss"][0], d["acc"][0]
            ax.plot(list(d["loss"]), [100 * (1 - v / l0) for v in d["loss"].values()], color=COLOR[m], lw=1.6,
                    ls="--")
            ax.plot(list(d["acc"]), [100 * (v / a0 - 1) for v in d["acc"].values()], color=COLOR[m], lw=2,
                    marker=MARKER[m], ms=5)
            if t == "ifeval":
                t0 = d["test"][0]
                ax.plot(list(d["test"]), [100 * (v / t0 - 1) for v in d["test"].values()], color=COLOR[m],
                        **TEST_STYLE)
        ax.set_title(TASK_LABEL[t] + (" (validation = SmolTalk)" if t == "ifeval" else ""), fontsize=9, color=INK)
        ax.set_xlabel("Training step", fontsize=8, color=INK2)
        ax.set_ylabel("Improvement over base model (%)", fontsize=8, color=INK2)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+g}%" if abs(v) > 1e-9 else "0"))
    fig.tight_layout()
    legend_handles(fig, _opt_handles(loss_label="validation loss reduction"), y=1.1, ncol=5)
    save(fig, "opt_c_improvement")


def fig_full_page(runs, recs, method):
    """Appendix, one page per method: a row per task, training and validation loss (left) and validation and test
    accuracy at each checkpoint (right) of the run that contains the selected checkpoint (starred). Step 0 is the base
    model."""
    by = {(r["method"], r["task"]): r for r in recs}
    base_val = base_dev_scores()
    curves = test_curves()
    c = COLOR[method]
    fig, grid = plt.subplots(len(TASKS), 2, figsize=(8.5, 11), sharex=True)
    for row, t in enumerate(TASKS):
        ax_l, ax_a = grid[row]
        for ax in (ax_l, ax_a):
            style(ax, xgrid=False)
            ax.grid(axis="x", color=GRID, linewidth=0.8)
        run = next(r for r in runs[(method, t)] if r["selected"])
        xs, ys = zip(*run["train"])
        window = 5 if method == "LoRA" else 50
        sx, sy = smooth(xs, ys, window)
        ax_l.plot(sx[window - 1:], sy[window - 1:], color=c, lw=1, alpha=0.5)  # only full 50-step windows
        ls = sorted(run["dev_loss"])
        ax_l.plot(ls, [run["dev_loss"][s] for s in ls], color=c, lw=1.8, ls="--", marker=MARKER[method], ms=3)
        val = {0: base_val[t], **run["dev_acc"]}
        test = {0: by[(method, t)]["base"], **{p[0]: p[2] for p in curves[(method, t)]}}
        ax_a.plot(sorted(val), [100 * val[s] for s in sorted(val)], color=c, lw=1.8, ls="--", marker=MARKER[method],
                  ms=4, mfc="white")
        ax_a.plot(sorted(test), [100 * test[s] for s in sorted(test)], color=c, lw=2, marker=MARKER[method], ms=4)
        vals = [100 * v for v in list(val.values()) + list(test.values())]
        if max(vals) - min(vals) < 10:  # at least a 10-point range, so noise of a point looks like noise
            mid = (max(vals) + min(vals)) / 2
            ax_a.set_ylim(mid - 5, mid + 5)
        sel = by[(method, t)]["step"]
        ax_a.plot(sel, 100 * val[sel], "*", ms=14, color=INK, mfc="#ec4647", mew=1, zorder=5)
        name = TASK_LABEL[t]
        ax_l.set_ylabel(f"{name}\n\nLoss (nats)", fontsize=8, color=INK)
        ax_a.set_ylabel("Accuracy (%)", fontsize=8, color=INK2)
        if row == 0:
            ax_l.set_title("Loss", fontsize=9, color=INK)
            ax_a.set_title("Accuracy", fontsize=9, color=INK)
    for ax in grid[-1]:
        ax.set_xlabel("Training step", fontsize=8, color=INK2)
        ax.set_xlim(-40, 2040)
        ax.set_xticks([0, 500, 1000, 1500, 2000])
    handles = [plt.Line2D([], [], color=c, lw=1, alpha=0.5, label="training loss (50-step mean)"),
               plt.Line2D([], [], color=c, lw=1.8, ls="--", marker=MARKER[method], ms=3, label="validation loss"),
               plt.Line2D([], [], color=c, lw=1.8, ls="--", marker=MARKER[method], ms=4, mfc="white",
                          label="validation accuracy"),
               plt.Line2D([], [], color=c, lw=2, marker=MARKER[method], ms=4, label="test accuracy"),
               plt.Line2D([], [], color=INK, ls="", marker="*", ms=12, mfc="#ec4647", mew=1,
                          label="selected checkpoint (best validation accuracy)")]
    fig.suptitle(f"{method} loss and accuracy curves", fontsize=11, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 0.982),
               labelcolor=INK, handlelength=4)  # long enough samples that the dashed lines read as dashed
    save(fig, f"appendix_{method.lower()}_curves")


def fig_gain_vs_forgetting(recs):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    style(ax)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.axhline(0, color=INK2, lw=1, zorder=1)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    for r in recs:
        point(ax, r["mmlu_delta"], r["delta"], r["method"], xerr=1.96 * r["mmlu_se"], yerr=1.96 * r["se"], size=6)
    notes = {("WSP (Kimi K3)", "rte"): "Kimi RTE edit:\nloops on MMLU", ("LoRA", "gsm8k"): "LoRA GSM8K",
             ("LoRA", "rte"): "LoRA RTE", ("LoRA", "boolq"): "LoRA BoolQ", ("MeZO", "concise"): "MeZO TriviaQA",
             ("WSP (Astra)", "rte"): "Astra RTE", ("LoRA", "ifeval"): "LoRA IFEval",
             ("WSP (Astra)", "gsm8k"): "Astra GSM8K"}
    for r in recs:
        if (r["method"], r["task"]) in notes:
            left = (r["method"], r["task"]) == ("MeZO", "concise")
            ax.annotate(notes[(r["method"], r["task"])], (r["mmlu_delta"], r["delta"]),
                        xytext=(-8, -12) if left else (6, 4), ha="right" if left else "left",
                        textcoords="offset points", fontsize=7, color=INK)
    ax.set_xlabel("MMLU change vs base (pp, 95% CI)  ← forgetting", fontsize=9, color=INK2)
    ax.set_ylabel("Target-task test change vs base (pp, 95% CI)", fontsize=9, color=INK2)
    legend(fig, 0.98)
    save(fig, "fig_gain_vs_forgetting")


# ---------------------------------------------------------------------------------------------------------------
# Hyperparameters
# ---------------------------------------------------------------------------------------------------------------

HPARAMS_TEX = r"""% Generated by shared/analysis/paper_results.py (values checked against the configs and code).
\begin{tabular}{@{}ll@{}}
\toprule
\multicolumn{2}{@{}l}{\textit{Shared by LoRA and MeZO}} \\
Base model & Qwen3-0.6B (revision \texttt{c1899de}), thinking disabled \\
Loss & next-token cross-entropy on the completion (prompt and padding masked) \\
Batch size / updates & 16 / 2{,}000 (fixed; no early stopping) \\
Checkpoints & steps 125, 250, 500, 1{,}000, 2{,}000 \\
Selection & best (setting, checkpoint) by validation score; ties to the earlier step; test once \\
Max sequence length & 1{,}536 (GSM8K, IFEval), 512 (TriviaQA), 1{,}024 (BoolQ, RTE) \\
Seed / hardware & 182 / one H100 80GB \\
\midrule
\multicolumn{2}{@{}l}{\textit{LoRA}} \\
Rank / $\alpha$ / dropout & 128 / 64 / 0 \\
Target modules & q, k, v, o, gate, up, down projections (all layers) \\
Optimizer & AdamW, weight decay 0, gradient-norm clip 1.0 \\
Learning rate & $\{3\times10^{-5},\ 10^{-4},\ 3\times10^{-4}\}$, cosine decay, 3\% warmup \\
Precision & bf16, gradient checkpointing \\
\midrule
\multicolumn{2}{@{}l}{\textit{MeZO}} \\
Parameters updated & all 596M (full-parameter) \\
Gradient estimate & two-point SPSA, one Gaussian direction per step, same batch for both losses \\
$(\eta, \epsilon)$ & $\{(10^{-6}, 10^{-3}),\ (10^{-7}, 10^{-3}),\ (10^{-7}, 3\times10^{-4})\}$, constant $\eta$ \\
Precision & fp32 weights, TF32 matmuls \\
Seeds & minibatch order 182, perturbation directions 183 \\
\midrule
\multicolumn{2}{@{}l}{\textit{Weight-space programming}} \\
Agents & Astra (GPT-6 Astra, Codex CLI 0.167.0); Kimi K3 (Inspect \texttt{react}) \\
Budget & 50 forward-pass calls, \$50 cap (model API + GPU), 300 kernel executions \\
Agent reasoning effort & xhigh \\
Edits & stored in bf16; no backward passes, autograd, optimizers or iterative fitting \\
\midrule
\multicolumn{2}{@{}l}{\textit{Evaluation (all methods)}} \\
Engine & vLLM 0.33.0, bf16 \\
Sampling & temperature 0.7, top-$p$ 0.8, top-$k$ 20 \\
Samples / max tokens & GSM8K 4 / 4{,}096; IFEval 8 / 2{,}048 (validation: 4); TriviaQA 1 / 1{,}024; \\
 & BoolQ, RTE 4 / 256; MMLU 1 / 1{,}024 \\
\bottomrule
\end{tabular}
"""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for old in ("fig_gain_vs_cost", "fig_dev_trajectories", "fig_loss_vs_accuracy"):
        for ext in ("pdf", "png"):
            (OUT / f"{old}.{ext}").unlink(missing_ok=True)
    recs = collect()
    write_tables(recs)
    (OUT / "table_hparams.tex").write_text(HPARAMS_TEX)
    runs = load_runs()
    forest(recs, "delta", "se", lambda t, by: f"{TASK_LABEL[t]} (base {100 * by[('LoRA', t)]['base']:.1f}%)",
           "fig_test_change", "Test change vs base (pp, 95% CI)")
    forest(recs, "mmlu_delta", "mmlu_se", lambda t, by: f"adapted to {TASK_LABEL[t]}", "fig_mmlu_change",
           "MMLU change vs base 44.25% (pp, 95% CI)")
    fig_gain_vs_forgetting(recs)
    fig_loss_curves(runs)
    fig_loss_curves(runs, all_runs=True)
    fig_loss_and_accuracy(runs)
    fig_loss_accuracy_indexed(runs, ["gsm8k", "rte"], ["LoRA"], "fig_loss_accuracy_main")
    fig_loss_accuracy_indexed(runs, TASKS, ["LoRA"], "fig_loss_accuracy_lora_all")
    fig_loss_accuracy_indexed(runs, TASKS, ["MeZO"], "fig_loss_accuracy_mezo_all")
    fig_v2_loss_accuracy(runs)
    fig_v2_loss_accuracy(runs, pct=True)
    fig_v2_mmlu(recs)
    fig_v2_test(recs)
    fig_v2_test_and_mmlu(recs)
    if (RES / "mezo" / "test_trajectory.csv").exists():
        fig_cost_accuracy(recs)
        fig_v2_cost(recs)
        fig_opt_a(runs, recs)
        fig_opt_a_test(runs, recs)
        fig_lora_loss_acc_shared(runs, recs)
        fig_lora_loss_acc_dual(runs, recs)
        fig_full_page(runs, recs, "LoRA")
        fig_full_page(runs, recs, "MeZO")
        fig_opt_b(runs, recs)
        fig_opt_c(runs, recs)
    else:
        print("results/mezo/test_trajectory.csv missing: run analysis/mezo_tables.py after the MeZO test evals")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
