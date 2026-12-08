"""Run full-parameter MeZO classification sweeps with online dev selection on Modal."""

import argparse
import gzip
import json
import os
import shutil
import time
from pathlib import Path

import modal

from mezo.artifacts import write_json
from mezo.config import RunConfig
from mezo.shared_data import data, protocol
from weightspace_bench import evaluate as bench
from weightspace_bench.checkpoints import MEZO_VOLUME as RUNS_NAME


COMMIT = "fb3aef64c6df3abdfb367551ca93b4d6dc1d7c00"
TASKS = ("boolq", "rte")
CHECKS = (10, 25, 50, 100, *range(200, 2001, 100))
PATIENCE = 3
H100_TIMEOUTS = {"fit": 1050, "generate": 850, "likelihood": 420}
STARTUP, SCALEDOWN = 180, 2
RATE = 0.001192 + 4 * 0.0000131 + 32 * 0.00000222
CPU_RATE = 0.0000131 + 4 * 0.00000222
SCHEDULED_USD = RATE * (6 * H100_TIMEOUTS["fit"] + 7 * H100_TIMEOUTS["generate"]
                        + 2 * H100_TIMEOUTS["likelihood"] + 15 * (STARTUP + SCALEDOWN)) + CPU_RATE * 3000
RUNS = bench.volumes[f"/vol/{RUNS_NAME}"]
ROOT = Path(f"/vol/{RUNS_NAME}")
PILOT_VOL = "kavish-mezo-results"
PILOT_BASE = (Path(f"/vol/{PILOT_VOL}") / "cloud-sweeps" /
              "shared-sweep-20261206T232119Z-cloud-v3" / "mmlu" / "base")
CONFIG_ROOT = Path(__file__).parent / "configs"
app = modal.App("cs182-mezo-boolq-rte")
resources = dict(gpu="H100!", cpu=(4, 4), memory=(32768, 32768), volumes=bench.volumes,
                 startup_timeout=STARTUP, scaledown_window=SCALEDOWN, retries=0)
fit_image = bench.image.add_local_python_source("mezo")
gen_image = fit_image
mmlu_image = (modal.Image.debian_slim(python_version="3.12")
              .pip_install("torch==2.15.0", "transformers==5.22.1", "datasets==5.1.0")
              .env({"HF_HOME": "/cache/huggingface", "TOKENIZERS_PARALLELISM": "false"})
              .add_local_python_source("priority_mmlu", "mezo", "weightspace_bench"))
mmlu_resources = resources | {"volumes": resources["volumes"] | {
    "/cache": modal.Volume.from_name("kavish-mezo-cache", create_if_missing=True),
}}


def check_path(run_id, label):
    output = ROOT / run_id / label
    output.mkdir(parents=True, exist_ok=False)
    return output


def load_live(llm, model):
    weights = [(name, tensor.detach()) for name, tensor in model.named_parameters()]

    def assign(target):
        loaded = set(target.load_weights(iter(weights)) or ())
        return sorted(set(dict(target.named_parameters())) - loaded)

    missing, = llm.apply_model(assign)
    if any(name != "lm_head.weight" for name in missing):
        raise RuntimeError(f"vLLM did not overwrite {missing[:10]}")
    llm.reset_prefix_cache()


@app.function(image=fit_image, timeout=H100_TIMEOUTS["fit"], max_containers=6, **resources)
def fit(run_id, task, index, config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from vllm import LLM
    from mezo.data import prepare_completions
    from mezo.training import Trainer
    from weightspace_bench.tasks import get_task, summarize

    start = time.monotonic()
    output = check_path(run_id, f"{task}-grid{index}")
    conf = RunConfig.from_dict(config)
    gpu = torch.cuda.get_device_name()
    write_json(output / "run.json", {"config": config, "commit": COMMIT, "gpu": gpu,
                                     "checks": CHECKS, "patience": PATIENCE, "timeout": H100_TIMEOUTS["fit"],
                                     "trainer_transformers": __import__("transformers").__version__})
    RUNS.commit()
    assert "H100" in gpu, gpu
    torch.set_float32_matmul_precision(conf.training.matmul_precision)
    torch.manual_seed(conf.seed)
    tokenizer = AutoTokenizer.from_pretrained("/model")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained("/model", dtype=torch.float32, attn_implementation="sdpa")
    model = model.to("cuda").eval().requires_grad_(True)
    parameters = sum(p.numel() for p in model.parameters())
    assert all(p.requires_grad and p.dtype == torch.float32 for p in model.parameters())
    rows, manifest = prepare_completions(conf.data, "train", tokenizer, seed=conf.seed,
                                        max_length=conf.training.max_length)
    write_json(output / "training_data.json", manifest)
    trainer = Trainer(model, tokenizer, rows, conf.training, conf.seed)
    name = f"{task}_dev"
    items, dev_hash = bench._items(name, None)
    card = get_task(task)
    llm = None
    best, last_eval_seconds, stale, adaptation_seconds = None, 45, 0, 0.0
    points = []
    step, reason = 0, "step_limit"
    with (output / "training.jsonl").open("w", buffering=1) as log:
        for step in range(1, conf.training.max_steps + 1):
            remaining = H100_TIMEOUTS["fit"] - (time.monotonic() - start)
            if remaining < max(45, 2 * last_eval_seconds + 20):
                step -= 1
                reason = "budget_reached"
                break
            before = time.monotonic()
            stats = trainer.step()
            torch.cuda.synchronize()
            adaptation_seconds += time.monotonic() - before
            log.write(json.dumps({"step": step, "examples_seen": trainer.examples_seen,
                                  "adaptation_seconds": adaptation_seconds, **stats}, allow_nan=False) + "\n")
            if step not in CHECKS:
                continue
            before = time.monotonic()
            torch.cuda.empty_cache()
            if llm is None:
                llm = LLM(model="/model", enable_sleep_mode=True, **protocol.ENGINE)
            else:
                llm.wake_up()
            load_live(llm, model)
            records = bench._sample(llm, tokenizer, name, items)
            llm.sleep(level=1)
            summary = summarize(card, records)
            samples = len(items) * protocol.EVAL_SETS[name].samples
            if len(records) != samples or summary["graded"] != samples:
                raise RuntimeError(f"{name}: graded coverage differs from {samples}")
            point = {"step": step, "correct": sum(int(r["correct"]) for r in records), "dev_sha256": dev_hash,
                     "summary": summary, "adaptation_usd": adaptation_seconds * RATE,
                     "worker_usd": (time.monotonic() - start) * RATE}
            points.append(point)
            if best is None or point["correct"] > best["correct"]:
                new_ckpt = output / "candidate"
                model.save_pretrained(new_ckpt)
                if (output / "best").exists():
                    shutil.rmtree(output / "best")
                new_ckpt.rename(output / "best")
                (output / "best-dev.jsonl.gz").write_bytes(bench._gz(records))
                best = point
                stale = 0
            elif step >= 100:
                stale += 1
            last_eval_seconds = time.monotonic() - before
            write_json(output / "points.json", points)
            write_json(output / "best.json", best)
            RUNS.commit()
            print(json.dumps({"task": task, "trial": index, "step": step, "dev_accuracy": summary["accuracy"],
                              "validations_without_improvement": stale}), flush=True)
            if stale >= PATIENCE:
                reason = "validation_patience"
                break
    if best is None:
        raise RuntimeError(f"{task} grid {index} did not reach a dev check")
    result = {"task": task, "trial": index, "learning_rate": conf.training.learning_rate,
              "epsilon": conf.training.epsilon, "step": step, "reason": reason, "base_commit": COMMIT,
              "best": best, "checkpoint": f"{run_id}/{task}-grid{index}/best",
              "parameters": parameters, "training_examples": len(rows),
              "worker_usd": (time.monotonic() - start) * RATE, "gpu": gpu}
    write_json(output / "status.json", result)
    RUNS.commit()
    return result


@app.function(image=gen_image, timeout=H100_TIMEOUTS["generate"], max_containers=9, **resources)
def generate(run_id, task, winner=None):
    from dataclasses import asdict
    start = time.monotonic()
    os.environ["WSB_CODE_COMMIT"] = COMMIT
    os.environ["WSB_CODE_DIRTY"] = "False"
    bench.results_volume.reload()
    sets = [task] if winner or task == "mmlu" else [f"{task}_dev", task]
    name = f"{run_id}-{'mezo-' + winner['task'] if winner else 'base'}-{task}"
    ckpt = bench.Checkpoint("full", RUNS_NAME, winner["checkpoint"]) if winner else bench.Checkpoint("base")
    scores = bench.evaluate.local([asdict(ckpt)], sets, None, [name])[name]
    for set_name, result in scores.items():
        expected = result["items"] * protocol.EVAL_SETS[set_name].samples
        if result["summary"]["graded"] != expected:
            raise RuntimeError(f"{set_name}: expected {expected} graded generations")
        if winner and (result.get("paired_vs_base") or {}).get("samples") != expected:
            raise RuntimeError(f"{set_name}: base pairing incomplete")
    return {"sets": {k: {field: value for field, value in score.items() if field != "records_gz"}
                     for k, score in scores.items()},
            "out": name, "worker_usd": (time.monotonic() - start) * RATE}


@app.function(image=mmlu_image, timeout=H100_TIMEOUTS["likelihood"], max_containers=2, **mmlu_resources)
def likelihood(run_id, winner):
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import priority_mmlu as mmlu

    def read_rows(split):
        with gzip.open(PILOT_BASE / f"{split}.jsonl.gz", "rt") as infile:
            return [json.loads(line) for line in infile]

    start = time.monotonic()
    RUNS.reload()
    output = check_path(run_id, f"{winner['task']}-mmlu-five-shot")
    base = json.loads((PILOT_BASE / "run.json").read_text())
    if base["job"]["model"] != {"repo": protocol.MODEL_ID, "revision": protocol.MODEL_REVISION}:
        raise RuntimeError("Cached five-shot base has a different model")
    model = AutoModelForCausalLM.from_pretrained(
        ROOT / winner["checkpoint"], dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(protocol.MODEL_ID, revision=protocol.MODEL_REVISION)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"
    prefixes = mmlu.fewshot_prefixes(load_dataset(mmlu.DATASET, "all", split="dev", revision=mmlu.REVISION))
    test_data = load_dataset(mmlu.DATASET, "all", split="test", revision=mmlu.REVISION)
    rows, _ = mmlu.score_split(model, tok, test_data, prefixes, "test",
                               start + H100_TIMEOUTS["likelihood"] - 20)
    base_rows = read_rows("test")
    subjects = mmlu.validation_subjects(read_rows("validation"))
    mask = {name for name, subject in subjects.items() if subject["selected"]}
    summary = {"all": {"n": len(rows), "base": mmlu.mean_metrics(base_rows),
                       "mezo": mmlu.paired_results(base_rows, rows)}}
    filtered = [r for r in rows if r["subject"] in mask]
    filtered_base = [r for r in base_rows if r["subject"] in mask]
    summary["base_validation_above_30pct"] = {"n": len(filtered), "subjects": len(mask),
                                            "base": mmlu.mean_metrics(filtered_base),
                                            "mezo": mmlu.paired_results(filtered_base, filtered)}
    payload = {"summary": summary, "worker_usd": (time.monotonic() - start) * RATE}
    write_json(output / "summary.json", payload)
    with gzip.open(output / "test.jsonl.gz", "wt") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    RUNS.commit()
    return payload


@app.function(image=fit_image, cpu=(1, 1), memory=(4096, 4096), volumes=bench.volumes, retries=0, timeout=3000)
def coordinate(run_id, configurations, resume_calls=None):
    start = time.monotonic()
    output = check_path(run_id, "study")
    state = {"phase": "launching", "commit": COMMIT, "calls": {}, "completed": {}, "errors": {},
             "scheduled_compute_ceiling_usd": SCHEDULED_USD}

    def persist(phase=None):
        if phase:
            state["phase"] = phase
        write_json(output / "status.json", state)
        RUNS.commit()

    def queue(label, fn, *args):
        call = fn.spawn(*args)
        state["calls"][label] = call.object_id
        persist()
        return call

    def collect(label, call):
        try:
            result = call.get()
        except Exception as exc:
            state["errors"][label] = repr(exc)
            persist()
            return None
        state["completed"][label] = result
        persist()
        return result

    persist()
    jobs = {}
    base = {}
    for task in TASKS:
        if resume_calls:
            labels = [f"{task}-grid{index}" for index in range(1, len(configurations[task]) + 1)]
            jobs[task] = [(label, modal.FunctionCall.from_id(resume_calls[label])) for label in labels]
            state["calls"].update({label: resume_calls[label] for label in labels})
        else:
            jobs[task] = [(f"{task}-grid{index}", queue(f"{task}-grid{index}", fit, run_id, task, index, config))
                          for index, config in enumerate(configurations[task], 1)]
        base[task] = queue(f"{task}-base", generate, run_id, task)
    base_mmlu = queue("mmlu-base", generate, run_id, "mmlu")
    persist("tuning")
    winners = {}
    finals = {}
    for task in TASKS:
        results = [collect(label, call) for label, call in jobs[task]]
        base_ok = collect(f"{task}-base", base[task])
        if all(results):
            winner = min(results, key=lambda x: (-x["best"]["correct"], x["best"]["step"], x["trial"]))
            winners[task] = winner
            write_json(output / "winners.json", winners)
            persist()
            finals[f"{task}-test"] = queue(f"{task}-test", generate, run_id, task, winner) if base_ok else None
            finals[f"{task}-five-shot-mmlu"] = queue(f"{task}-five-shot-mmlu", likelihood, run_id, winner)
    mmlu_ok = collect("mmlu-base", base_mmlu)
    if mmlu_ok:
        for task, winner in winners.items():
            label = f"{task}-generated-mmlu"
            finals[label] = queue(label, generate, run_id, "mmlu", winner)
    persist("evaluating")
    for label, call in finals.items():
        if call is not None:
            collect(label, call)
    state["estimated_worker_spend_usd"] = round(sum(r["worker_usd"] for r in state["completed"].values())
                                               + (time.monotonic() - start) * CPU_RATE, 4)
    persist("complete" if not state["errors"] else "needs_recovery")
    return state


def configs():
    result = {}
    for task in TASKS:
        raw = json.loads((CONFIG_ROOT / f"{task}.json").read_text())
        grid = raw.pop("grid")
        raw["dev_loss"] = False
        raw["checkpoint_steps"] = list(CHECKS)
        result[task] = []
        for lr, epsilon in grid:
            config = raw | {"training": raw["training"] | {"learning_rate": lr, "epsilon": epsilon}}
            RunConfig.from_dict(config)
            result[task].append(config)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id")
    parser.add_argument("--launch", action="store_true")
    parser.add_argument("--recover-from")
    args = parser.parse_args()
    configurations = configs()
    problems = data.verify()
    if problems:
        raise SystemExit("\n".join(problems))
    resume_calls = None
    if args.recover_from:
        prior = json.loads(b"".join(RUNS.read_file(f"{args.recover_from}/study/status.json")))
        resume_calls = prior["calls"]
    print(f"Six H100 trials, checks {CHECKS}, compute ceiling ${SCHEDULED_USD:.2f} before recovery reserve", flush=True)
    if args.launch:
        with modal.enable_output(), app.run(detach=True):
            call = coordinate.spawn(args.run_id, configurations, resume_calls)
            print(f"Modal app {app.app_id}, controller {call.object_id}", flush=True)
            print(f"Results: {RUNS_NAME}/{args.run_id}/study", flush=True)
