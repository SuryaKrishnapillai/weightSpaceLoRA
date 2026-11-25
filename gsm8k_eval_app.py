"""Score every published GSM8K MeZO checkpoint on Modal as it becomes available."""

import argparse
import csv
import gzip
import json
import time
from dataclasses import replace
from pathlib import Path

import modal

from mezo.artifacts import write_json
from mezo.cost import WORKER
from mezo.modal_runtime import RESULTS_VOLUME, VLLM_VERSION, cache, results, vllm_image


app = modal.App("mezo-gsm8k-eval")
WORKER = replace(WORKER, gpu="L40S", gpu_usd_per_second=0.000542)
PLAN = WORKER.plan(0.85)
TASK = "gsm8k_cot_zeroshot"
TEST_SIZE = 1319
FILTERS = ("strict-match", "flexible-extract")
ACTIVE_STATUSES = {"running", "baseline_pending", "baseline_evaluated", "training"}


@app.function(
    image=vllm_image, gpu=WORKER.gpu,
    cpu=(WORKER.cpu_cores, WORKER.cpu_cores),
    memory=(WORKER.memory_mib, WORKER.memory_mib),
    startup_timeout=WORKER.startup_seconds, timeout=PLAN["timeout_seconds"],
    scaledown_window=WORKER.scaledown_seconds, max_containers=2, retries=0,
    volumes={"/cache": cache, "/results": results},
)
def evaluate_checkpoint(run_id: str, raw_config: dict, point: dict) -> dict:
    started = time.monotonic()
    from lm_eval.models.vllm_causallms import VLLM
    from lm_eval.utils import handle_non_serializable

    from mezo.config import RunConfig
    from mezo.evals import EvalSuite

    config = RunConfig.from_dict(raw_config)
    run = Path("/results") / run_id
    output = run / "gsm8k-generation" / point["directory"]
    output.mkdir(parents=True, exist_ok=True)
    weights, revision = config.model.repo, config.model.revision
    if point["step"]:
        if point["checkpoint"] != "model":
            raise ValueError("GSM8K full-parameter evaluation requires full model weights")
        weights, revision = str(run / point["directory"] / "model"), None

    lm = VLLM(
        pretrained=weights, revision=revision,
        tokenizer=config.model.repo, tokenizer_revision=config.model.revision,
        dtype="bfloat16", max_model_len=config.eval.max_length, max_num_seqs=256,
        enable_thinking=config.eval.enable_thinking, seed=config.seed,
        compilation_config={
            "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        },
    )
    report, samples = EvalSuite(config.eval, config.seed).evaluate_lm(lm)
    for name in FILTERS:
        ids = sorted(row["doc_id"] for row in samples[TASK] if row["filter"] == name)
        if ids != list(range(TEST_SIZE)):
            raise RuntimeError(f"GSM8K {name} did not score every official test example")
    with gzip.open(output / "rollouts.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as stream:
        for row in samples[TASK]:
            stream.write(json.dumps(row, ensure_ascii=False, default=handle_non_serializable) + "\n")
    summary = {
        "step": point["step"], "adaptation_usd": point["adaptation_usd"],
        "train_examples_seen": point["training_examples_seen"],
        "test_size": TEST_SIZE,
        **{name: float(report["results"][TASK][f"exact_match,{name}"]) for name in FILTERS},
        "test_token_nll": point["scores"]["main/test"]["token_nll,none"],
        "sample_sha256": report["sample_fingerprints"][TASK],
        "evaluation_usd_estimate": (time.monotonic() - started) * WORKER.usd_per_second,
        "function_call_id": modal.current_function_call_id(),
        "gpu": WORKER.gpu, "inference_dtype": "bfloat16", "vllm_version": VLLM_VERSION,
    }
    write_json(output / "score.json", summary)
    results.commit()
    return summary


def write_curve(path: Path, scores: dict[int, dict], points: list[dict]):
    rows = [
        {
            **scores[point["step"]],
            "trigger_usd": point["trigger_usd"],
            "estimated_training_worker_usd": point["worker_usd_before_eval"],
        }
        for point in points if point["step"] in scores
    ]
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def monitor(run_id: str, training_call_id: str):
    volume = modal.Volume.from_name(RESULTS_VOLUME)
    training_call = modal.FunctionCall.from_id(training_call_id)
    local = Path("results") / run_id
    output = local / "gsm8k-generation"
    output.mkdir(parents=True, exist_ok=True)

    def download(name: str) -> bytes:
        return b"".join(volume.read_file(f"{run_id}/{name}"))

    def finished_training():
        try:
            return training_call.get(timeout=0)
        except TimeoutError:
            return None

    scores, calls = {}, {}
    with app.run(detach=True):
        app.set_tags({"mezo-run": run_id, "eval": TASK})
        print(f"GSM8K evaluation app {app.app_id}", flush=True)
        while True:
            try:
                run = json.loads(download("run.json"))
                points = json.loads(download("points.json"))
            except FileNotFoundError:
                if finished_training() is not None:
                    raise RuntimeError("Training stopped before publishing its baseline")
                time.sleep(15)
                continue

            for point in points:
                step = point["step"]
                if step in calls:
                    continue
                relative = f"gsm8k-generation/{point['directory']}/score.json"
                try:
                    scores[step] = json.loads(download(relative))
                    continue
                except FileNotFoundError:
                    pass
                call = evaluate_checkpoint.spawn(run_id, run["config"], point)
                calls[step] = call
                write_json(output / "calls.json", {
                    "app_id": app.app_id,
                    "calls": {key: job.object_id for key, job in calls.items()},
                })
                print(f"Queued step {step} at ${point['adaptation_usd']:.4f}: {call.object_id}", flush=True)

            for step, call in calls.items():
                if step in scores:
                    continue
                try:
                    score = call.get(timeout=0)
                except TimeoutError:
                    continue
                scores[step] = score
                print(f"Step {step}: strict {score['strict-match']:.2%}, "
                      f"flexible {score['flexible-extract']:.2%}", flush=True)
            if len({score["sample_sha256"] for score in scores.values()}) > 1:
                raise RuntimeError("Test examples, prompts or targets differ between checkpoints")
            write_curve(output / "accuracy-vs-cost.csv", scores, points)

            status = json.loads(download("status.json"))
            if status["status"] in ACTIVE_STATUSES:
                status = finished_training() or status
            if status["status"] not in ACTIVE_STATUSES:
                if status["status"] not in {"budget_reached", "epochs_complete", "step_limit"}:
                    raise RuntimeError(f"Unexpected training status: {status}")
                if (len(scores) == len(points)
                        and points[-1]["step"] == status["last_evaluated_step"]):
                    break
            time.sleep(20)

    for name in ("run.json", "model.json", "status.json", "points.json", "training_data.json",
                 "holdout_data.json", "training.jsonl"):
        (local / name).write_bytes(download(name))
    for point in points:
        relative = Path("gsm8k-generation") / point["directory"]
        (local / relative).mkdir(exist_ok=True)
        for name in ("score.json", "rollouts.jsonl.gz"):
            (local / relative / name).write_bytes(download(str(relative / name)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("training_call_id")
    args = parser.parse_args()
    monitor(args.run_id, args.training_call_id)
