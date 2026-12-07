"""Preview or launch MeZO runs on the deployed Modal app (H100, at most two hours each).

    uv run modal deploy qwen_mezo_app.py                                   # once, and after changing mezo/
    uv run python qwen_mezo_app.py configs/rte.json                        # preview: config and cost plan
    uv run python qwen_mezo_app.py configs/rte.json --sweep --launch       # one full run per (lr, eps) in "grid"
    uv run python qwen_mezo_app.py configs/rte.json --learning-rate 1e-7 --epsilon 1e-3 --launch   # a single run

The launch spawns the job on the deployed app, so nothing local can cancel it; it runs until it finishes, stops
or hits the 2-hour cap. Checkpoints land on the weightspace-mezo-runs volume under <run id>/step-NNNNNNN/model.
"""

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import modal


def code_version() -> dict:
    """The git commit the launch came from, and whether the working tree had uncommitted changes."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}

from mezo.config import RunConfig
from mezo.cost import WORKER, Worker
from mezo.modal_runtime import RESULTS_VOLUME, cache, image, results


app = modal.App("qwen-mezo")


@app.function(
    image=image, gpu=WORKER.gpu,
    cpu=(WORKER.cpu_cores, WORKER.cpu_cores),
    memory=(WORKER.memory_mib, WORKER.memory_mib),
    startup_timeout=WORKER.startup_seconds, scaledown_window=WORKER.scaledown_seconds,
    timeout=WORKER.max_timeout_seconds, max_containers=3, retries=0,  # GPU budget: LoRA 4 + MeZO 3 + eval 3
    volumes={"/cache": cache, "/results": results},
)
def run_job(config: dict, run_id: str, worker_config: dict, version: dict | None = None):
    started = time.monotonic()
    from mezo.runner import execute

    plan = Worker(**worker_config).plan(config["budget_usd"])
    return execute(config, plan, f"/results/{run_id}", results.commit, started=started,
                   run_info={"run_id": run_id, "function_call_id": modal.current_function_call_id(),
                             "code_version": version})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", type=Path)
    parser.add_argument("--sweep", action="store_true", help="one run per (lr, eps) pair in the config's grid")
    parser.add_argument("--learning-rate", type=float, help="override training.learning_rate")
    parser.add_argument("--epsilon", type=float, help="override training.epsilon")
    parser.add_argument("--suffix", default="", help="appended to run IDs, e.g. r02 for a repeat")
    parser.add_argument("--launch", action="store_true", help="Start a paid Modal run")
    args = parser.parse_args()

    raw = json.loads(args.config.read_text())
    grid = raw.pop("grid", None)
    if args.sweep:
        if not grid:
            raise SystemExit("--sweep needs a \"grid\" of [lr, eps] pairs in the config")
        pairs = grid
    else:
        pairs = [[args.learning_rate if args.learning_rate is not None else raw["training"]["learning_rate"],
                  args.epsilon if args.epsilon is not None else raw["training"]["epsilon"]]]
    version = code_version()
    if version["dirty"] and args.launch:
        print("warning: uncommitted changes; run.json records the commit plus dirty=true")
    for lr, eps in pairs:
        raw["training"]["learning_rate"], raw["training"]["epsilon"] = lr, eps
        config = RunConfig.from_dict(raw)
        plan = WORKER.plan(config.budget_usd)
        run_id = f"{args.config.stem}-mezo-lr{lr:g}-eps{eps:g}" + (f"-{args.suffix}" if args.suffix else "")
        if not args.launch:
            print(json.dumps({"run_id": run_id, "config": asdict(config), "cost_plan": plan}, indent=2), flush=True)
            continue
        function = modal.Function.from_name("qwen-mezo", "run_job").with_options(timeout=plan["timeout_seconds"])
        call = function.spawn(asdict(config), run_id, asdict(WORKER), version)
        print(f"{run_id}  call {call.object_id}  checkpoints {RESULTS_VOLUME}/{run_id}/step-NNNNNNN/model", flush=True)


if __name__ == "__main__":
    main()
