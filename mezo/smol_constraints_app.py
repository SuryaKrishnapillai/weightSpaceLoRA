"""Evaluate saved MeZO checkpoints on the Smol-Constraints test prompts."""

import argparse
import gzip
import hashlib
import json
import time
from dataclasses import replace
from importlib.metadata import version
from itertools import batched
from pathlib import Path
from uuid import uuid4

import modal

from mezo.artifacts import write_json
from mezo.cost import WORKER
from mezo.modal_runtime import VLLM_VERSION, cache, results, vllm_image as image
from mezo.smol_constraints import accuracy, configure_grader, grade, prepare_holdout, tokenize_prompts


app = modal.App("qwen-mezo-smol-constraints-eval")
CHUNK_SIZE = 512
WORKER_BUDGET_USD = 4.00
WORKERS = {"L4": WORKER, "A10": replace(WORKER, gpu="A10", gpu_usd_per_second=0.000306)}
EXECUTION_PLAN = WORKERS["A10"].plan(WORKER_BUDGET_USD)


def prepare_ifeval(revision):
    from datasets import load_dataset

    dataset = load_dataset("google/IFEval", split="train", revision=revision)
    return [{key: row[key] for key in ("key", "prompt", "instruction_id_list", "kwargs")}
            for row in dataset]


def worker_rate():
    import torch

    gpu = torch.cuda.get_device_name()
    return gpu, next(worker.usd_per_second for name, worker in WORKERS.items() if name in gpu)


def generation_metadata(annotations, config, gpu):
    options = config["eval"]
    return {
        "annotations_sha256": hashlib.sha256(annotations).hexdigest(),
        "function_call_id": modal.current_function_call_id(), "inference_dtype": "bfloat16",
        "vllm_version": VLLM_VERSION, "chunk_size": CHUNK_SIZE,
        "transformers_version": version("transformers"), "gpu": gpu,
        "max_new_tokens": options["max_new_tokens"], "do_sample": False,
        "enable_thinking": options["enable_thinking"], "seed": config["seed"],
    }


@app.function(
    image=image, gpu=list(WORKERS), cpu=(WORKER.cpu_cores, WORKER.cpu_cores),
    memory=(WORKER.memory_mib, WORKER.memory_mib), startup_timeout=WORKER.startup_seconds,
    timeout=EXECUTION_PLAN["timeout_seconds"],
    scaledown_window=WORKER.scaledown_seconds, max_containers=1, retries=0,
    volumes={"/cache": cache, "/results": results},
)
def evaluate_checkpoints(run_id: str, eval_id: str, config: dict, points: list[dict],
                         annotations: bytes) -> list[dict]:
    started = time.monotonic()
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    gpu, rate = worker_rate()
    deadline = started + EXECUTION_PLAN["execution_seconds"]
    run = Path("/results") / run_id
    rows = json.loads(gzip.decompress(annotations))
    options = config["eval"]
    model = config["model"]
    tokenize_prompts(rows, model, options)

    engine = LLM(
        model=model["repo"], revision=model["revision"], tokenizer_revision=model["revision"],
        dtype="bfloat16", max_model_len=options["max_length"], max_num_seqs=128,
        enable_lora=True, max_lora_rank=config["training"]["lora_rank"],
        seed=config["seed"], enforce_eager=True,
    )
    ready = time.monotonic()
    print(f"vLLM ready after {ready - started:.0f}s", flush=True)
    params = SamplingParams(temperature=0.0, max_tokens=options["max_new_tokens"])
    metadata = generation_metadata(annotations, config, gpu)
    summaries = []
    for point in points:
        adapter = None
        if point["step"]:
            adapter_path = run / point["directory"] / "adapter"
            adapter = LoRARequest(point["directory"], point["step"], str(adapter_path))
        output = run / eval_id / point["directory"]
        summary = score_checkpoint(output, point, metadata, rows, engine, params, adapter,
                                   deadline, rate)
        summaries.append(summary)

    write_json(run / eval_id / "cost.json", {
        "startup_usd_estimate": (ready - started) * rate,
        "total_worker_usd_estimate": (time.monotonic() - started) * rate,
    })
    results.commit()
    return summaries


@app.function(
    image=image, gpu="A10", cpu=(WORKER.cpu_cores, WORKER.cpu_cores),
    memory=(WORKER.memory_mib, WORKER.memory_mib), startup_timeout=WORKER.startup_seconds,
    scaledown_window=WORKER.scaledown_seconds, max_containers=4, retries=0,
    volumes={"/cache": cache, "/results": results},
)
def evaluate_full_checkpoint(run_id: str, eval_id: str, config: dict, point: dict,
                             annotations: bytes, ifeval_annotations: bytes, plan: dict) -> dict:
    started = time.monotonic()
    from vllm import LLM, SamplingParams

    gpu, rate = worker_rate()
    run = Path("/results") / run_id
    model, options = config["model"], config["eval"]
    rows = json.loads(gzip.decompress(annotations))
    ifeval = json.loads(gzip.decompress(ifeval_annotations))
    tokenize_prompts(rows + ifeval, model, options)
    if point["step"]:
        if point["checkpoint"] != "model":
            raise ValueError("Expected a full-weight checkpoint")
        weights = str(run / point["directory"] / point["checkpoint"])
        revision = None
    else:
        weights, revision = model["repo"], model["revision"]
    engine = LLM(
        model=weights, revision=revision, tokenizer=model["repo"], tokenizer_revision=model["revision"],
        dtype="bfloat16", max_model_len=options["max_length"], max_num_seqs=128,
        seed=config["seed"], enforce_eager=True,
    )
    params = SamplingParams(temperature=0.0, max_tokens=options["max_new_tokens"])
    metadata = {
        **generation_metadata(annotations, config, gpu),
        "ifeval_annotations_sha256": hashlib.sha256(ifeval_annotations).hexdigest(),
        "checkpoint": point.get("checkpoint"),
    }
    return score_checkpoint(run / eval_id / point["directory"], point, metadata, rows, engine,
                            params, None, started + plan["execution_seconds"], rate,
                            ifeval=ifeval, started=started)


def score_rollouts(path, rows, engine, params, adapter, deadline, label):
    started = time.monotonic()
    records = []
    with path.open("w") as handle:
        for batch in batched(rows, CHUNK_SIZE):
            if time.monotonic() >= deadline:
                raise TimeoutError("Evaluation reached the worker's budget deadline")
            prompts = [{"prompt_token_ids": row["input_ids"]} for row in batch]
            generated = engine.generate(prompts, params, lora_request=adapter, use_tqdm=False)
            for row, result in zip(batch, generated, strict=True):
                if result.prompt_token_ids != row["input_ids"]:
                    raise RuntimeError(f"vLLM response prompt differs from test row {row['key']}")
                answer = result.outputs[0]
                record = {key: value for key, value in row.items() if key != "input_ids"}
                record.update(response=answer.text, response_tokens=len(answer.token_ids),
                              at_token_limit=answer.finish_reason == "length",
                              **grade(row, answer.text))
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{label}: {len(records)}/{len(rows)} scored "
                  f"after {time.monotonic() - started:.0f}s", flush=True)
            handle.flush()
            results.commit()
    return records


def score_checkpoint(output, point, metadata, rows, engine, params, adapter, deadline, rate,
                     *, ifeval=None, started=None):
    started = time.monotonic() if started is None else started
    output.mkdir(parents=True, exist_ok=False)
    metadata = {**metadata, "step": point["step"], "adaptation_usd": point["adaptation_usd"]}
    write_json(output / "generation.json", metadata)
    results.commit()
    configure_grader(metadata["seed"])
    label = f"Step {point['step']}"
    records = score_rollouts(output / "rollouts.jsonl", rows, engine, params, adapter, deadline,
                             f"{label} Smol-Constraints")

    summary = {
        **metadata, "full_test": accuracy(records),
        "unseen_in_train": accuracy([row for row in records if row["unseen_in_train"]]),
    }
    if ifeval is not None:
        configure_grader(metadata["seed"])
        ifeval_records = score_rollouts(output / "ifeval-rollouts.jsonl", ifeval, engine, params,
                                        adapter, deadline, f"{label} IFEval")
        summary["ifeval"] = accuracy(ifeval_records)
    summary["worker_usd_estimate"] = (time.monotonic() - started) * rate
    write_json(output / "scores.json", summary)
    results.commit()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Local artifacts for the completed Modal run")
    parser.add_argument("upstream", type=Path, help="Filtered Argilla IFEval Parquet file")
    parser.add_argument("--launch", action="store_true", help="Score all checkpoints on Modal")
    args = parser.parse_args()
    run = json.loads((args.run / "run.json").read_text())
    points = json.loads((args.run / "points.json").read_text())
    config = run["config"]
    holdout = json.loads((args.run / "holdout_data.json").read_text())
    rows, excluded = prepare_holdout(config["data"], holdout, args.upstream, config["seed"])
    annotations = gzip.compress(json.dumps(rows, ensure_ascii=False).encode(), mtime=0)
    train = config["training"]
    full = train.get("parameterization") == "full"
    if full:
        ifeval = prepare_ifeval(config["eval"]["dataset_revisions"]["ifeval"])
        ifeval_annotations = gzip.compress(json.dumps(ifeval, ensure_ascii=False).encode(), mtime=0)
    print(f"Matched {len(rows) + len(excluded)} rows. Verified {len(rows)} gradeable references "
          f"and excluded {len(excluded)} incomplete or invalid annotations. "
          f"{sum(row['unseen_in_train'] for row in rows)} unseen during training. "
          f"Modal worker budget: ${WORKER_BUDGET_USD:.2f}.", flush=True)
    if not args.launch:
        return

    eval_id = f"smol-constraints-accuracy-{uuid4().hex[:8]}"
    output = args.run / eval_id
    output.mkdir()
    with args.upstream.open("rb") as handle:
        upstream_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
    write_json(output / "coverage.json", {
        "published_examples": len(rows) + len(excluded), "scored_examples": len(rows),
        "published_unseen_in_train": len(holdout["unseen_prompt_rows"]),
        "scored_unseen_in_train": sum(row["unseen_in_train"] for row in rows),
        "excluded": excluded,
        "upstream_parquet_sha256": upstream_sha256,
        "annotations_sha256": hashlib.sha256(annotations).hexdigest(),
        **({"ifeval_annotations_sha256": hashlib.sha256(ifeval_annotations).hexdigest()} if full else {}),
    })
    with modal.enable_output(), app.run(detach=True):
        app.set_tags({"mezo-run": run["run_id"], "smol-constraints-eval": eval_id})
        print(f"App {app.app_id}; volume path {run['run_id']}/{eval_id}/", flush=True)
        if full:
            plan = WORKERS["A10"].plan(WORKER_BUDGET_USD / len(points))
            job = evaluate_full_checkpoint.with_options(timeout=plan["timeout_seconds"])
            for point in points:
                call = job.spawn(run["run_id"], eval_id, config, point, annotations, ifeval_annotations, plan)
                print(f"Step {point['step']}: {call.object_id}", flush=True)
        else:
            call = evaluate_checkpoints.spawn(run["run_id"], eval_id, config, points, annotations)
            print(f"Evaluation call: {call.object_id}", flush=True)


if __name__ == "__main__":
    main()
