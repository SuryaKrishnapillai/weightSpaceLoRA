"""Checkpoint selection: score every saved checkpoint of a study on the task's dev split, pick the best, and only
then score that one checkpoint on the held-out test set(s). The test set is never seen before the pick.

    # 1. dev accuracy for every checkpoint of every run in the study (spawned server-side; 1-hour cap per call)
    uv run python -m weightspace_bench.selection dev --study rte-lora --task rte \\
        --runs peft:weightspace-lora-artifacts/runs/rte-lora-lr3e-05 peft:weightspace-lora-artifacts/runs/rte-lora-lr0.0001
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


def _read_json(volume: str, path: str):
    try:
        return json.loads(b"".join(_volume(volume).read_file(path)))
    except Exception:  # missing (not written yet)
        return None


def candidates(run_spec: str) -> list[dict]:
    """Saved checkpoints of one training run, with step and adaptation cost."""
    run = parse(run_spec)
    if run.kind == "peft":
        saved = _read_json(run.volume, f"{run.path}/checkpoints.json")
        if saved is None:
            raise SystemExit(f"{run_spec}: no checkpoints.json yet (still training, or not a lora_finetune run)")
        rows = [{"step": c["step"], "path": f"{run.path}/{c['checkpoint']}", "adaptation_usd": c["adaptation_usd"]}
                for c in saved]
    elif run.kind == "full":
        points = _read_json(run.volume, f"{run.path}/points.json")
        if points is None:
            raise SystemExit(f"{run_spec}: no points.json (not a mezo run?)")
        rows = [{"step": p["step"], "path": f"{run.path}/{p['directory']}/{p['checkpoint']}",
                 "adaptation_usd": p["adaptation_usd"]} for p in points if p.get("checkpoint")]
    else:
        raise SystemExit(f"{run_spec}: runs must be peft:... or full:...")
    out = []
    for row in {r["step"]: r for r in rows}.values():  # a step saved twice counts once
        ckpt = Checkpoint(run.kind, run.volume, row["path"])
        out.append({"run": run_spec, "spec": f"{ckpt.kind}:{ckpt.volume}/{ckpt.path}", "out": out_name(ckpt),
                    "step": row["step"], "adaptation_usd": row["adaptation_usd"]})
    return sorted(out, key=lambda c: c["step"])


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
    except Exception:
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


def cmd_dev(args) -> None:
    dev_set = f"{args.task}_dev"
    if dev_set not in EVAL_SETS:
        raise SystemExit(f"no dev set for {args.task}")
    cands = [c for run in args.runs for c in candidates(run)]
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
        c["dev"] = {primary: result["summary"][primary], "mean_tokens": result["summary"]["mean_tokens"],
                    "se": result["summary"].get(f"{primary}_se"),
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
    training = {}
    for c in study["candidates"]:
        training[c["run"]] = max(training.get(c["run"], 0.0), c["adaptation_usd"])
    validation = [c["dev"].get("validation_usd") for c in study["candidates"]]
    study["cost"] = {"training_usd_all_runs": round(sum(training.values()), 4),
                     "validation_usd_all_checkpoints": round(sum(v for v in validation if v is not None), 4),
                     "checkpoints_without_validation_cost": sum(v is None for v in validation)}
    print(f"  study cost: training ${study['cost']['training_usd_all_runs']:.3f} (all runs) + validation "
          f"${study['cost']['validation_usd_all_checkpoints']:.3f} ({len(validation)} dev evaluations)")
    study["selection"] = {"rule": f"max dev {primary}; ties -> earlier step", "run": best["run"],
                          "step": best["step"], "spec": best["spec"], "out": best["out"], "dev": best["dev"],
                          "adaptation_usd": best["adaptation_usd"]}
    if not args.no_test:
        sets = TEST_SETS.get(study["task"], [study["task"]])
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
        s, p = result["summary"], result.get("paired_vs_base") or {}
        test["results"][set_name] = {"summary": s, "paired_vs_base": p}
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
    d.add_argument("--per-call", type=int, default=6, help="peft adapters per evaluation call (1-hour cap each)")
    p = sub.add_parser("pick")
    p.add_argument("--study", required=True)
    p.add_argument("--no-test", action="store_true", help="only pick; no test evaluation")
    r = sub.add_parser("report")
    r.add_argument("--study", required=True)
    args = ap.parse_args()
    {"dev": cmd_dev, "pick": cmd_pick, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
