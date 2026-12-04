"""Evaluate Smol-Constraints train and test splits at saved full-weight checkpoints."""

import argparse
import gzip
import hashlib
import json
import time
from collections import Counter
from dataclasses import replace
from itertools import batched
from pathlib import Path

import modal

from mezo.artifacts import write_json
from mezo.cost import A100_WORKER, WORKER
from mezo.modal_runtime import VLLM_VERSION, cache, image, results, vllm_image
from mezo.smol_constraints import accuracy, configure_grader, grade, prepare_holdout, prepare_split, tokenize_prompts


app = modal.App("qwen-mezo-smol-constraints-splits")
LOSS_PLAN = A100_WORKER.plan(0.65)
GEN_WORKER = replace(WORKER, gpu="L40S", gpu_usd_per_second=0.000542)
GEN_PLAN = GEN_WORKER.plan(1.00)
GEN_SHARDS = 2
GEN_CHUNK_SIZE = 2048


@app.function(
    image=image, gpu=A100_WORKER.gpu, cpu=(A100_WORKER.cpu_cores, A100_WORKER.cpu_cores),
    memory=(A100_WORKER.memory_mib, A100_WORKER.memory_mib),
    startup_timeout=A100_WORKER.startup_seconds, timeout=LOSS_PLAN["timeout_seconds"],
    scaledown_window=A100_WORKER.scaledown_seconds, max_containers=4, retries=0,
    volumes={"/cache": cache, "/results": results},
)
def evaluate_loss(run_id: str, output_id: str, config: dict, point: dict) -> dict:
    started = time.monotonic()
    import torch

    from mezo.config import RunConfig
    from mezo.data import prepare_completions, unseen_prompts
    from mezo.evals import evaluate_completions
    from mezo.inference import load_model

    cfg = RunConfig.from_dict(config)
    run = Path("/results") / run_id
    checkpoint = run / point["directory"] / point["checkpoint"] if point["step"] else None
    model, tokenizer = load_model(cfg.model, "cuda", checkpoint=checkpoint)
    torch.set_float32_matmul_precision(cfg.training.matmul_precision)
    deadline = started + LOSS_PLAN["execution_seconds"]
    data_options = {"seed": cfg.seed, "max_length": cfg.training.max_length,
                    "enable_thinking": cfg.eval.enable_thinking}
    train, train_manifest = prepare_completions(cfg.data, tokenizer, **data_options)
    test, test_manifest = prepare_completions(
        replace(cfg.data, split=cfg.eval.completion_holdout_split), tokenizer, **data_options,
    )
    for name, new in (("training_data.json", train_manifest), ("holdout_data.json", test_manifest)):
        prior = json.loads((run / name).read_text())
        if any(prior[field] != new[field] for field in ("sha256", "kept_rows", "overlength_rows")):
            raise ValueError(f"Dataset differs from saved {name}")

    unseen = unseen_prompts(train, test)
    # Bucket training rows by length to reduce padding in the vocabulary projection.
    train.sort(key=lambda row: (row.completion_length, len(row.input_ids)))
    test_scores = evaluate_completions(model, tokenizer, test, unseen,
                                      cfg.training.batch_size, deadline)
    print(f"Step {point['step']} test NLL {test_scores['token_nll,none']:.5f}", flush=True)
    train_scores = evaluate_completions(model, tokenizer, train, [False] * len(train),
                                       cfg.training.batch_size, deadline)
    summary = {
        "step": point["step"], "adaptation_usd": point["adaptation_usd"],
        "function_call_id": modal.current_function_call_id(),
        "train": train_scores, "test": test_scores, "weights_dtype": "float32",
        "matmul_precision": cfg.training.matmul_precision,
        "worker_usd_estimate": (time.monotonic() - started) * A100_WORKER.usd_per_second,
    }
    output = run / output_id / point["directory"]
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "loss.json", summary)
    results.commit()
    print(f"Step {point['step']} train NLL {train_scores['token_nll,none']:.5f}", flush=True)
    return summary


@app.function(
    image=vllm_image, gpu=GEN_WORKER.gpu, cpu=(GEN_WORKER.cpu_cores, GEN_WORKER.cpu_cores),
    memory=(GEN_WORKER.memory_mib, GEN_WORKER.memory_mib),
    startup_timeout=GEN_WORKER.startup_seconds, timeout=GEN_PLAN["timeout_seconds"],
    scaledown_window=GEN_WORKER.scaledown_seconds, max_containers=8, retries=0,
    volumes={"/cache": cache, "/results": results},
)
def evaluate_accuracy(run_id: str, output_id: str, config: dict, point: dict,
                      shard: int, packed_rows: bytes) -> dict:
    started = time.monotonic()
    import torch
    from vllm import LLM, SamplingParams

    rows = json.loads(gzip.decompress(packed_rows))
    model, options = config["model"], config["eval"]
    run = Path("/results") / run_id
    output = run / output_id / point["directory"]
    output.mkdir(parents=True, exist_ok=True)
    tokenize_prompts(rows, model, options)
    prompt_groups = group_prompts(rows)
    if point["step"]:
        weights = str(run / point["directory"] / point["checkpoint"])
        revision = None
    else:
        weights, revision = model["repo"], model["revision"]

    engine = LLM(
        model=weights, revision=revision, tokenizer=model["repo"], tokenizer_revision=model["revision"],
        dtype="bfloat16", max_model_len=options["max_length"], max_num_seqs=256,
        seed=config["seed"], compilation_config={
            "mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY",
            "cudagraph_capture_sizes": [1, 2, 4, 8, 16, 32, 64, 128, 256],
        },
    )
    params = SamplingParams(temperature=0.0, max_tokens=options["max_new_tokens"])
    configure_grader(config["seed"])
    records = {"train": [], "test": []}
    deadline = started + GEN_PLAN["execution_seconds"]
    print(f"Step {point['step']} shard {shard} ready for {len(prompt_groups)} prompts", flush=True)
    for chunk_index, chunk in enumerate(batched(prompt_groups, GEN_CHUNK_SIZE)):
        if time.monotonic() >= deadline:
            raise TimeoutError("Generation worker reached its budget deadline")
        prompts = [{"prompt_token_ids": group[0]["input_ids"]} for group in chunk]
        generated = engine.generate(prompts, params, use_tqdm=False)
        destination = output / f"rollouts-{shard}-{chunk_index:03d}.jsonl.gz"
        with gzip.open(destination, "wt", encoding="utf-8", compresslevel=3) as handle:
            for group, response in zip(chunk, generated, strict=True):
                if response.prompt_token_ids != group[0]["input_ids"]:
                    raise RuntimeError("Generated response order differs from the submitted prompts")
                answer = response.outputs[0]
                for row in group:
                    scores = grade(row, answer.text)
                    record = {
                        "split": row["split"], "key": row["key"], "response": answer.text,
                        "unseen_in_train": row["unseen_in_train"],
                        "at_token_limit": answer.finish_reason == "length", **scores,
                    }
                    records[row["split"]].append(record)
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        results.commit()
        print(f"Step {point['step']} shard {shard}: "
              f"{sum(map(len, records.values()))}/{len(rows)} rows scored in "
              f"{time.monotonic() - started:.0f}s", flush=True)

    summary = {
        "step": point["step"], "adaptation_usd": point["adaptation_usd"], "shard": shard,
        "function_call_id": modal.current_function_call_id(),
        "input_sha256": hashlib.sha256(packed_rows).hexdigest(),
        "inference_dtype": "bfloat16", "vllm_version": VLLM_VERSION,
        "gpu": torch.cuda.get_device_name(), "max_new_tokens": options["max_new_tokens"],
        "max_model_len": options["max_length"], "enable_thinking": options["enable_thinking"],
        "unique_prompts": len(prompt_groups),
        **{split: accuracy(items) for split, items in records.items()},
        "test_unseen": accuracy([row for row in records["test"] if row["unseen_in_train"]]),
        "worker_usd_estimate": (time.monotonic() - started) * GEN_WORKER.usd_per_second,
    }
    write_json(output / f"accuracy-{shard}.json", summary)
    results.commit()
    return summary


def group_prompts(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["prompt"], []).append(row)
    return list(groups.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Local artifacts for the completed Modal run")
    parser.add_argument("output_id", help="New output directory name within the run")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--loss", action="store_true", help="Score reference tokens on both splits")
    modes.add_argument("--accuracy", action="store_true", help="Generate and score both splits")
    parser.add_argument("--upstream", type=Path, help="Filtered Argilla IFEval Parquet for accuracy")
    args = parser.parse_args()
    if args.accuracy and args.upstream is None:
        parser.error("--accuracy requires --upstream")
    run = json.loads((args.run / "run.json").read_text())
    points = json.loads((args.run / "points.json").read_text())
    config = run["config"]
    if config["training"]["parameterization"] != "full":
        raise ValueError("This evaluation expects full-weight checkpoints")
    root = args.run / args.output_id
    root.mkdir(exist_ok=True)
    if args.loss:
        launch_loss(run["run_id"], args.output_id, config, points, root)
    else:
        launch_accuracy(run["run_id"], args.output_id, config, points, args.run, root, args.upstream)


def launch_loss(run_id, output_id, config, points, local):
    path = local / "loss-calls.json"
    if path.exists():
        raise FileExistsError(f"Loss jobs are already recorded in {path}")
    with app.run(detach=True):
        calls = {}
        for point in points:
            step = point["step"]
            calls[step] = evaluate_loss.spawn(run_id, output_id, config, point).object_id
            write_json(path, {"app_id": app.app_id, "calls": calls})
            print(f"Loss step {step}: {calls[step]}", flush=True)
        print(f"Loss app {app.app_id}; volume path {run_id}/{output_id}", flush=True)


def launch_accuracy(run_id, output_id, config, points, run_path, local, upstream):
    path = local / "accuracy-calls.json"
    if path.exists():
        raise FileExistsError(f"Accuracy jobs are already recorded in {path}")
    train_manifest = json.loads((run_path / "training_data.json").read_text())
    train_manifest["split"] = config["data"]["split"]
    test_manifest = json.loads((run_path / "holdout_data.json").read_text())
    train, train_excluded = prepare_split(config["data"], train_manifest, upstream, config["seed"],
                                          allow_unusable=True)
    test, test_excluded = prepare_holdout(config["data"], test_manifest, upstream, config["seed"])
    rows = [{**row, "split": split} for split, items in (("train", train), ("test", test)) for row in items]
    # Raise the context window only if a complete prompt needs it. Preserve the generation cap.
    options = {**config["eval"], "max_length": 4096}
    tokenize_prompts(rows, config["model"], options)
    needed = max(len(row.pop("input_ids")) for row in rows) + options["max_new_tokens"]
    config = {**config, "eval": {**config["eval"], "max_length": max(config["eval"]["max_length"], needed)}}
    groups = group_prompts(rows)
    shards = [[row for group in groups[index::GEN_SHARDS] for row in group]
              for index in range(GEN_SHARDS)]
    packed = [gzip.compress(json.dumps(shard, ensure_ascii=False).encode(), mtime=0) for shard in shards]
    write_json(local / "coverage.json", {
        "train": {"gradeable": len(train), "exclusions": train_excluded},
        "test": {"gradeable": len(test), "unseen": sum(row["unseen_in_train"] for row in test),
                 "excluded_keys": [row["key"] for row in test_excluded]},
        "split_rows": [[{"split": row["split"], "key": row["key"]} for row in items] for items in shards],
        "input_sha256": [hashlib.sha256(data).hexdigest() for data in packed],
    })
    print(f"Gradeable train rows: {len(train)}, train exclusions: "
          f"{dict(Counter(row['reason'] for row in train_excluded))}; "
          f"gradeable test rows: {len(test)}. Generation context {config['eval']['max_length']} tokens.",
          flush=True)
    with app.run(detach=True):
        calls = {}
        for point in points:
            for shard, data in enumerate(packed):
                key = f"{point['step']}/{shard}"
                calls[key] = evaluate_accuracy.spawn(run_id, output_id, config, point, shard, data).object_id
                write_json(path, {"app_id": app.app_id, "calls": calls})
                print(f"Accuracy step/shard {key}: {calls[key]}", flush=True)
        print(f"Accuracy app {app.app_id}; volume path {run_id}/{output_id}", flush=True)


if __name__ == "__main__":
    main()
