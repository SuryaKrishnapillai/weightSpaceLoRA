"""Checkpoint selection: score every saved checkpoint of a study on the task's dev split, pick the best, and only
then score that one checkpoint on the held-out test set(s). The test set is never seen before the pick.

    # 1. dev accuracy for every checkpoint of every run in the study (spawned server-side; 2-hour cap per call)
    uv run python -m weightspace_bench.selection dev --study rte-lora --task rte \\
        --runs peft:weightspace-lora-runs/runs/rte-lora-lr3e-05-final peft:weightspace-lora-runs/runs/rte-lora-lr0.0001-final
    # 2. when those finish: pick the best (run, step) by dev accuracy, then spawn the test evaluation of that one
    uv run python -m weightspace_bench.selection pick --study rte-lora            # --no-test: pick only
    # 3. when the test evaluation finishes
    uv run python -m weightspace_bench.selection report --study rte-lora

A run is <kind>:<volume>/<run dir>. peft runs come from lora_finetune (their checkpoints.json lists the saved steps),
full runs from mezo (points.json). The study file shared/results/studies/<study>.json records every candidate, its
dev score and adaptation cost, the pick, and the test result.
"""

import argparse
import json
from pathlib import Path

from .checkpoints import RESULTS_VOLUME, Checkpoint, parse
from .protocol import EVAL_SETS, PROTOCOL_VERSION, primary_metric
from .submit import out_name

ROOT = Path(__file__).resolve().parents[1]
STUDIES = ROOT / "results" / "studies"
TEST_SETS = {"gsm8k": ["gsm8k"], "ifeval": ["ifeval", "smoltalk"], "concise": ["concise"]}  # else [task]


def _volume(name: str):
    import modal

    return modal.Volume.from_name(name)


def _not_found() -> tuple:
    import modal.exception

    return (FileNotFoundError, modal.exception.NotFoundError)


def _read_json(volume: str, path: str):
    """The JSON file, or None if it doesn't exist (yet). Any other failure (network, auth, a corrupt file) raises:
    treating it as "missing" would re-score checkpoints or misreport a run as unfinished."""
    try:
        blob = b"".join(_volume(volume).read_file(path))
    except _not_found():
        return None
    return json.loads(blob)


CHECKPOINT_STEPS = [125, 250, 500, 1000, 2000]  # the protocol's checkpoints; a run missing any is incomplete


def candidates(run_spec: str, allow_incomplete: bool = False) -> list[dict]:
    """Saved checkpoints of one finished training run, with step and cumulative cost. A run counts only if its job
    completed every update and saved every protocol checkpoint (its dev_evaluation.json says so); otherwise this
    refuses, so a run cut short by the time cap can't quietly enter selection."""
    run = parse(run_spec)
    if run.kind not in ("peft", "full"):
        raise SystemExit(f"{run_spec}: runs must be peft:... or full:...")
    done = _read_json(run.volume, f"{run.path}/dev_evaluation.json")
    if run.kind == "peft":
        saved = _read_json(run.volume, f"{run.path}/checkpoints.json") or []
        rows = [{"step": c["step"], "path": f"{run.path}/{c['checkpoint']}", "adaptation_usd": c["adaptation_usd"],
                 "worker_usd": c.get("worker_usd")} for c in saved]
    else:
        points = _read_json(run.volume, f"{run.path}/points.json") or []
        rows = [{"step": p["step"], "path": f"{run.path}/{p['directory']}/{p['checkpoint']}",
                 "adaptation_usd": p["adaptation_usd"], "worker_usd": p.get("worker_usd_after_eval")}
                for p in points if p.get("checkpoint")]
    rows = list({r["step"]: r for r in rows}.values())  # a step saved twice counts once
    problems = []
    if done is None:
        problems.append("no dev_evaluation.json (still training, failed, or hit the time cap)")
    elif not done.get("completed") or done.get("steps") != done.get("max_steps"):
        problems.append(f"stopped at step {done.get('steps')} of {done.get('max_steps')} ({done.get('stop_reason', '?')})")
    if sorted(r["step"] for r in rows) != CHECKPOINT_STEPS:
        problems.append(f"checkpoints {sorted(r['step'] for r in rows)} != {CHECKPOINT_STEPS}")
    if problems and not allow_incomplete:
        raise SystemExit(f"{run_spec} is not a complete protocol run: " + "; ".join(problems))
    out = []
    for row in rows:
        ckpt = Checkpoint(run.kind, run.volume, row["path"])
        out.append({"run": run_spec, "spec": f"{ckpt.kind}:{ckpt.volume}/{ckpt.path}", "out": out_name(ckpt),
                    "step": row["step"], "adaptation_usd": row["adaptation_usd"], "worker_usd": row["worker_usd"],
                    "run_worker_usd": (done or {}).get("worker_usd")})
    return sorted(out, key=lambda c: c["step"])


def check_result(result: dict, set_name: str) -> None:
    """Refuse a result file that isn't a full, current-protocol score of the right data (e.g. one left by a stale
    evaluator deployment, a --limit smoke test, or a changed dev split)."""
    from . import data

    card = EVAL_SETS[set_name]
    want_sha = (data.manifest()["dev"][card.task]["ids_sha256"] if card.dev
                else data.manifest()["files"][f"test/{set_name}.jsonl"]["sha256"])
    want_items = (data.manifest()["dev"][card.task]["items"] if card.dev
                  else data.manifest()["files"][f"test/{set_name}.jsonl"]["items"])
    problems = []
    if result.get("protocol", {}).get("version") != PROTOCOL_VERSION:
        problems.append(f"protocol {result.get('protocol', {}).get('version')} != {PROTOCOL_VERSION}")
    if result.get("protocol", {}).get("eval_sets", {}).get(set_name, {}).get("samples") != card.samples:
        problems.append("sampled a different number of responses per item than the current card")
    if result.get("limit") is not None:
        problems.append(f"limit={result['limit']} (a smoke test)")
    if result.get("items") != want_items:
        problems.append(f"{result.get('items')} items != {want_items}")
    if result.get("data_sha256") != want_sha:
        problems.append("data hash differs from the manifest")
    if problems:
        raise SystemExit(f"{result.get('checkpoint')} on {set_name}: " + "; ".join(problems))


def _spawn(specs: list[str], sets: list[str]) -> str:
    import modal

    ckpts = [parse(s) for s in specs]
    outs = [out_name(c) for c in ckpts]
    call = modal.Function.from_name("weightspace-bench-eval", "evaluate").spawn([vars(c) for c in ckpts], sets, None, outs)
    return call.object_id


def _base_cached(set_name: str) -> bool:
    try:
        return any(Path(e.path).name == f"{set_name}.jsonl.gz"
                   for e in _volume(RESULTS_VOLUME).listdir(f"base/{PROTOCOL_VERSION}"))
    except _not_found():  # no base directory yet; other failures raise
        return False


def _load(study: str) -> dict:
    path = STUDIES / f"{study}.json"
    if not path.exists():
        raise SystemExit(f"no study {study!r} (run `select dev` first)")
    return json.loads(path.read_text())


def _save(study: dict) -> None:
    STUDIES.mkdir(parents=True, exist_ok=True)
    (STUDIES / f"{study['study']}.json").write_text(json.dumps(study, indent=1))


def _primary(task: str) -> str:
    return primary_metric(task)


def cmd_base(args) -> None:
    """The base model's records on the task's dev and test sets, which every change-vs-base pairs against."""
    sets = [f"{args.task}_dev"] + TEST_SETS.get(args.task, [args.task])
    todo = [s for s in sets if not _base_cached(s)]
    if not todo:
        print(f"base results for {sets} are already on {RESULTS_VOLUME}")
        return
    print(f"spawned base evaluation of {todo}: {_spawn(['base'], todo)}")


def cmd_dev(args) -> None:
    dev_set = f"{args.task}_dev"
    if dev_set not in EVAL_SETS:
        raise SystemExit(f"no dev set for {args.task}")
    cands = [c for run in args.runs for c in candidates(run, args.allow_incomplete)]
    if not cands:
        raise SystemExit("no saved checkpoints in these runs")
    # checkpoints the training job already scored on dev (rundev.py) are not scored again
    todo = [c for c in cands if _read_json(RESULTS_VOLUME, f"runs/{c['out']}/{dev_set}.json") is None]
    calls = []
    if not _base_cached(dev_set):  # paired deltas need the base model's dev records
        calls.append({"specs": ["base"], "call": _spawn(["base"], [dev_set])})
    peft = [c["spec"] for c in todo if c["spec"].startswith("peft:")]
    for i in range(0, len(peft), args.per_call):  # several adapters share one engine
        calls.append({"specs": peft[i:i + args.per_call], "call": _spawn(peft[i:i + args.per_call], [dev_set])})
    for c in todo:
        if c["spec"].startswith("full:"):  # one engine per full checkpoint
            calls.append({"specs": [c["spec"]], "call": _spawn([c["spec"]], [dev_set])})
    _save({"study": args.study, "task": args.task, "dev_set": dev_set, "runs": args.runs, "candidates": cands,
           "dev_calls": calls})
    print(f"{len(cands)} checkpoints from {len(args.runs)} runs ({len(cands) - len(todo)} already scored on dev); "
          f"{len(calls)} evaluation calls spawned")
    for c in cands:
        print(f"  {c['run']}  step {c['step']}")
    print(f"when they finish: uv run python -m weightspace_bench.selection pick --study {args.study}")


def cmd_pick(args) -> None:
    study = _load(args.study)
    primary = _primary(study["task"])
    missing = []
    for c in study["candidates"]:
        result = _read_json(RESULTS_VOLUME, f"runs/{c['out']}/{study['dev_set']}.json")
        if result is None:
            missing.append(c)
            continue
        check_result(result, study["dev_set"])
        s = result["summary"]
        c["dev"] = {primary: s[primary], "se": s.get(f"{primary}_se"), "mean_tokens": s["mean_tokens"],
                    "cut_share": s.get("cut_share"), "failures": s.get("failures"),
                    "validation_usd": (result.get("cost") or {}).get("usd")}
        pair = result.get("paired_vs_base") or {}
        if f"delta_{primary}" in pair:
            c["dev"] |= {"delta_pp": pair[f"delta_{primary}"], "delta_se": pair[f"delta_{primary}_se"],
                         "base": pair["base"][primary]}
    if missing:
        _save(study)
        raise SystemExit(f"{len(missing)} dev evaluations not finished yet: " +
                         ", ".join(f"{m['run']}@{m['step']}" for m in missing[:6]))
    # best dev score; ties go to the earlier (cheaper) checkpoint
    best = min(study["candidates"], key=lambda c: (-c["dev"][primary], c["step"], c["run"]))
    print(f"{study['study']}: dev {primary} per checkpoint (base {100 * study['candidates'][0]['dev'].get('base', float('nan')):.2f})")
    for c in sorted(study["candidates"], key=lambda c: (c["run"], c["step"])):
        mark = "  <- best" if c is best else ""
        print(f"  {c['run']:70s} step {c['step']:5d}  {100 * c['dev'][primary]:6.2f}  ${c['adaptation_usd']:.3f}{mark}")
    # Cost of the whole study, which is what the method spent to produce its pick: every run's training (up to its
    # last checkpoint) plus every dev evaluation. The pick's own training cost is reported separately.
    # Two training costs: optimizer steps only (adaptation_usd), and the whole training job (worker_usd: setup, model
    # load, dev-loss passes, checkpoint writes), which is what was billed.
    steps_only, worker = {}, {}
    for c in study["candidates"]:
        steps_only[c["run"]] = max(steps_only.get(c["run"], 0.0), c["adaptation_usd"])
        worker[c["run"]] = c.get("run_worker_usd") or max(worker.get(c["run"], 0.0), c.get("worker_usd") or 0.0)
    validation = [c["dev"].get("validation_usd") for c in study["candidates"]]
    study["cost"] = {"training_steps_usd_all_runs": round(sum(steps_only.values()), 4),
                     "training_worker_usd_all_runs": round(sum(worker.values()), 4),
                     "validation_usd_all_checkpoints": round(sum(v for v in validation if v is not None), 4),
                     "checkpoints_without_validation_cost": sum(v is None for v in validation)}
    c = study["cost"]
    print(f"  study cost: training ${c['training_steps_usd_all_runs']:.3f} in steps / ${c['training_worker_usd_all_runs']:.3f}"
          f" whole jobs (all runs) + validation ${c['validation_usd_all_checkpoints']:.3f} ({len(validation)} dev evaluations)")
    study["selection"] = {"rule": f"max dev {primary}; ties -> earlier step", "run": best["run"],
                          "step": best["step"], "spec": best["spec"], "out": best["out"], "dev": best["dev"],
                          "adaptation_usd": best["adaptation_usd"]}
    if not args.no_test:
        sets = TEST_SETS.get(study["task"], [study["task"]])
        missing_base = [s for s in sets if not _base_cached(s)]
        if missing_base:  # the test result's change vs base needs the base model's records already on the volume
            _save(study)
            raise SystemExit(f"no base-model results for {missing_base} on {RESULTS_VOLUME}; run "
                             f"`uv run python -m weightspace_bench.selection base --task {study['task']}` first")
        study["test"] = {"sets": sets, "call": _spawn([best["spec"]], sets)}
        print(f"spawned the test evaluation of {best['spec']} on {sets}")
        print(f"when it finishes: uv run python -m weightspace_bench.selection report --study {args.study}")
    _save(study)


def cmd_report(args) -> None:
    study = _load(args.study)
    sel, test = study.get("selection"), study.get("test")
    if not sel or not test:
        raise SystemExit("nothing picked or no test evaluation spawned yet (run `select pick`)")
    primary = _primary(study["task"])
    test["results"] = {}
    for set_name in test["sets"]:
        result = _read_json(RESULTS_VOLUME, f"runs/{sel['out']}/{set_name}.json")
        if result is None:
            raise SystemExit(f"{set_name} test evaluation not finished yet")
        check_result(result, set_name)
        s, p = result["summary"], result.get("paired_vs_base") or {}
        if not p:
            raise SystemExit(f"{set_name}: the test result has no change vs base (base results were missing)")
        test["results"][set_name] = {"summary": s, "paired_vs_base": p, "test_usd": (result.get("cost") or {}).get("usd")}
        se = s.get(f"{primary}_se")
        line = f"  {set_name:9s} {primary} {100 * s[primary]:6.2f}%" + (f" ± {100 * se:.2f}" if se is not None else "")
        if p:
            line += f"  (base {100 * p['base'][primary]:.2f}%, change {p[f'delta_{primary}']:+.2f} ± {p[f'delta_{primary}_se']:.2f} pp)"
        print(line)
        for extra in ("accuracy", "short_share"):  # TriviaQA compaction: any-length accuracy and share <= 32 tokens
            if extra != primary and extra in s:
                print(f"            {extra} {100 * s[extra]:6.2f}%")
    print(f"  picked {sel['run']} step {sel['step']} (dev {100 * sel['dev'][primary]:.2f}%, "
          f"adaptation ${sel['adaptation_usd']:.3f})")
    _save(study)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dev")
    d.add_argument("--study", required=True)
    d.add_argument("--task", required=True)
    d.add_argument("--runs", nargs="+", required=True)
    d.add_argument("--per-call", type=int, default=6, help="peft adapters per evaluation call (2-hour cap each)")
    d.add_argument("--allow-incomplete", action="store_true", help="pilots only: accept runs cut short")
    b = sub.add_parser("base", help="score the base model on a task's dev and test sets (needed for paired deltas)")
    b.add_argument("--task", required=True)
    p = sub.add_parser("pick")
    p.add_argument("--study", required=True)
    p.add_argument("--no-test", action="store_true", help="only pick; no test evaluation")
    r = sub.add_parser("report")
    r.add_argument("--study", required=True)
    args = ap.parse_args()
    {"dev": cmd_dev, "pick": cmd_pick, "report": cmd_report, "base": cmd_base}[args.cmd](args)


if __name__ == "__main__":
    main()
