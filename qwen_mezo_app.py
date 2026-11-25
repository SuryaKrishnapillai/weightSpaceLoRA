"""Preview or explicitly launch one budgeted Qwen MeZO run on Modal."""

import argparse
import json
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

from mezo.config import RunConfig
from mezo.cost import A100_WORKER, B200_WORKER, WORKER, Worker
from mezo.modal_runtime import RESULTS_VOLUME, cache, image, results


app = modal.App("qwen-mezo")


@app.function(
    image=image, gpu=WORKER.gpu,
    cpu=(WORKER.cpu_cores, WORKER.cpu_cores),
    memory=(WORKER.memory_mib, WORKER.memory_mib),
    startup_timeout=WORKER.startup_seconds, scaledown_window=WORKER.scaledown_seconds,
    max_containers=1, retries=0, volumes={"/cache": cache, "/results": results},
)
def run_job(config: dict, run_id: str, app_id: str, worker_config: dict):
    started = time.monotonic()
    from mezo.runner import execute

    plan = Worker(**worker_config).plan(config["budget_usd"])
    return execute(config, plan, f"/results/{run_id}", results.commit, started=started,
                   run_info={"run_id": run_id, "app_id": app_id,
                             "function_call_id": modal.current_function_call_id()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--launch", action="store_true", help="Start a paid Modal run")
    parser.add_argument("--detach", action="store_true", help="Return after submitting the job")
    workers = {worker.gpu: worker for worker in (WORKER, A100_WORKER, B200_WORKER)}
    parser.add_argument("--gpu", choices=workers, default=WORKER.gpu)
    args = parser.parse_args()

    config = RunConfig.load(args.config)
    worker = workers[args.gpu]
    plan = worker.plan(config.budget_usd)
    print(json.dumps({"config": asdict(config), "cost_plan": plan}, indent=2), flush=True)
    if not args.launch:
        return

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id = f"qwen-mezo-{timestamp}-{uuid4().hex[:8]}"
    with modal.enable_output(), app.run(detach=args.detach):
        app.set_tags({"mezo-run": run_id})
        function = run_job.with_options(gpu=worker.gpu, timeout=plan["timeout_seconds"])
        call = function.spawn(asdict(config), run_id, app.app_id, asdict(worker))
        print(f"Run {run_id}, app {app.app_id}, call {call.object_id}", flush=True)
        print(f"mkdir -p ./results && modal volume get {RESULTS_VOLUME} {run_id}/ ./results", flush=True)
        if not args.detach:
            print(json.dumps(call.get(), indent=2))


if __name__ == "__main__":
    main()
