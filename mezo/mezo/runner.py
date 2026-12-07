"""Train with MeZO on a shared practice pool, recording dev-split loss and saving checkpoints at adaptation
spend milestones. Benchmark scores come from shared/'s evaluator, run on the saved checkpoints."""

import json
import math
import time
from importlib.metadata import version
from pathlib import Path

import torch

from .artifacts import Artifacts, write_json
from .config import RunConfig
from .data import prepare_completions, unseen_prompts
from .evals import EvaluationDeadline, evaluate_completions
from .inference import attach_lora, load_model
from .training import Trainer


def execute(raw_config: dict, plan: dict, directory: str, commit, *, started: float,
            run_info: dict, device: str = "cuda") -> dict:
    config = RunConfig.from_dict(raw_config)
    output = Path(directory)
    artifacts = Artifacts(output)
    rate = plan["usd_per_second"]
    deadline = started + plan["execution_seconds"]
    steps, adaptation_seconds = 0, 0.0
    examples_seen = 0

    def status(reason: str, **extra):
        elapsed_seconds = time.monotonic() - started
        record = {
            "status": reason, "steps": steps, "last_evaluated_step": (
                artifacts.points[-1]["step"] if artifacts.points else None
            ),
            "worker_seconds": elapsed_seconds, "estimated_worker_usd": elapsed_seconds * rate,
            "adaptation_seconds": adaptation_seconds, "adaptation_usd": adaptation_seconds * rate,
            "training_examples_seen": examples_seen,
            **extra,
        }
        write_json(output / "status.json", record)
        commit()
        return record

    try:
        write_json(output / "run.json", {
            **run_info, "config": raw_config, "cost_plan": plan, "device": device,
            "versions": {package: version(package) for package in
                         ("torch", "transformers", "peft", "modal")},
        })
        status("running")
        model, tokenizer = load_model(config.model, device)
        # Train on the shared "train" split; validation loss on the "dev" split, which is never trained on.
        rows, manifest = prepare_completions(config.data, config.data.split, tokenizer, seed=config.seed,
                                             max_length=config.training.max_length, limit=config.data.limit)
        write_json(output / "training_data.json", manifest)
        if config.dev_loss:
            dev_rows, dev_manifest = prepare_completions(
                config.data, "dev", tokenizer, seed=config.seed, max_length=config.training.max_length,
                limit=config.dev_limit,
            )
            unseen = unseen_prompts(rows, dev_rows)
            dev_name = f"{config.data.task}/dev"
            dev_manifest["unseen_prompt_ids"] = [
                item for item, is_unseen in zip(dev_manifest["kept_ids"], unseen, strict=True) if is_unseen
            ]
            write_json(output / "dev_data.json", dev_manifest)
        status("baseline_pending")

        checkpoint = "model" if config.training.parameterization == "full" else "adapter"

        def evaluate(trigger_usd=None, *, save_checkpoint=False):
            before = time.monotonic()
            results = {"results": {}, "n-samples": {}, "higher_is_better": {}}
            if config.dev_loss:
                dev_metrics = evaluate_completions(
                    model, tokenizer, dev_rows, unseen, config.training.batch_size, deadline,
                )
                print(json.dumps({"step": steps, "task": dev_name, **dev_metrics}), flush=True)
                results["results"][dev_name] = {"name": dev_name, **dev_metrics}
                results["n-samples"][dev_name] = {"original": len(dev_rows), "effective": len(dev_rows)}
                results["higher_is_better"][dev_name] = {
                    key.split(",")[0]: False for key in dev_metrics if "," in key
                }
            after = time.monotonic()
            point = {
                "step": steps, "training_forward_passes": 2 * steps,
                "training_examples_seen": examples_seen,
                "trigger_usd": trigger_usd, "adaptation_usd": adaptation_seconds * rate,
                "worker_usd_before_eval": (before - started) * rate,
                "worker_usd_after_eval": (after - started) * rate,
                "eval_seconds": after - before,
            }
            artifacts.record_evaluation(point, results, model=model,
                                        checkpoint=checkpoint if save_checkpoint else None)
            status("training" if save_checkpoint else "baseline_evaluated")
            print(json.dumps(point), flush=True)
            return time.monotonic() - before

        precision = config.training.matmul_precision
        torch.set_float32_matmul_precision(precision)
        last_eval_seconds = evaluate()

        # Reset the seed before parameter initialization.
        torch.manual_seed(config.seed)
        if checkpoint == "adapter":
            model = attach_lora(model, config.training)
        else:
            model.requires_grad_(True)
        trainer = Trainer(model, tokenizer, rows, config.training, config.seed)
        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if checkpoint == "model" and trainable != total:
            raise RuntimeError("Full-parameter MeZO requires every model parameter to be trainable")
        write_json(output / "model.json", {
            "total_parameters": total, "trainable_parameters": trainable,
            "parameterization": config.training.parameterization,
            "matmul_precision": precision,
        })
        status("training")

        interval = config.eval_every_usd
        next_eval = interval
        last_step_seconds = 0.0
        reason = "step_limit"
        step_limit = config.training.max_steps
        if config.training.epochs is not None:
            epoch_limit = config.training.epochs * math.ceil(len(rows) / config.training.batch_size)
            if step_limit is None or epoch_limit <= step_limit:
                step_limit, reason = epoch_limit, "epochs_complete"
        with (output / "training.jsonl").open("a", buffering=1) as history:
            while step_limit is None or steps < step_limit:
                # Reserve time for another full evaluation and its checkpoint.
                remaining = deadline - time.monotonic()
                if remaining <= last_eval_seconds * 1.25 + last_step_seconds:
                    reason = "budget_reached"
                    break
                before = time.monotonic()
                stats = trainer.step()
                if model.device.type == "cuda":
                    torch.cuda.synchronize(model.device)
                last_step_seconds = time.monotonic() - before
                adaptation_seconds += last_step_seconds
                steps += 1
                examples_seen = trainer.examples_seen
                adaptation_usd = adaptation_seconds * rate
                record = {
                    "step": steps, "adaptation_usd": adaptation_usd,
                    "training_examples_seen": examples_seen,
                    "estimated_worker_usd": (time.monotonic() - started) * rate, **stats,
                }
                history.write(json.dumps(record, allow_nan=False) + "\n")
                if steps % 250 == 0:
                    print(json.dumps(record, allow_nan=False), flush=True)
                if adaptation_usd >= next_eval:
                    last_eval_seconds = evaluate(next_eval, save_checkpoint=True)
                    next_eval = (math.floor(adaptation_usd / interval) + 1) * interval

        if steps != artifacts.points[-1]["step"]:
            evaluate(save_checkpoint=True)
        return status(reason)
    except EvaluationDeadline:
        return status("evaluation_timeout")
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise
