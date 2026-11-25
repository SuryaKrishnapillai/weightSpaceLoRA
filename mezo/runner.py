"""Run a baseline, train with MeZO, and evaluate at adaptation spend milestones."""

import json
import math
import time
from dataclasses import replace
from importlib.metadata import version
from pathlib import Path

import torch

from .artifacts import Artifacts, write_json
from .config import RunConfig
from .data import prepare_completions, unseen_prompts
from .evals import EvalSuite, EvaluationDeadline, evaluate_completions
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
                         ("torch", "transformers", "datasets", "peft", "lm-eval", "modal")},
        })
        status("running")
        suite = None if config.eval.defer_tasks else EvalSuite(config.eval, config.seed)
        model, tokenizer = load_model(config.model, device)
        holdout_split = config.eval.completion_holdout_split
        if config.training is not None:
            data_options = {"seed": config.seed, "max_length": config.training.max_length,
                            "enable_thinking": config.eval.enable_thinking}
            rows, manifest = prepare_completions(config.data, tokenizer, **data_options)
            write_json(output / "training_data.json", manifest)
            if holdout_split is not None:
                holdout_config = replace(config.data, split=holdout_split, limit=None, fail_on_overlength=True)
                holdout_rows, holdout_manifest = prepare_completions(holdout_config, tokenizer, **data_options)
                unseen = unseen_prompts(rows, holdout_rows)
                holdout_name = f"{config.data.subset or config.data.repo}/{holdout_split}"
                holdout_manifest["split"] = holdout_split
                holdout_manifest["unseen_prompt_rows"] = [
                    index for index, is_unseen in zip(holdout_manifest["kept_rows"], unseen, strict=True)
                    if is_unseen
                ]
                write_json(output / "holdout_data.json", holdout_manifest)
                status("baseline_pending")

        checkpoint = ("model" if config.training and config.training.parameterization == "full"
                      else "adapter")

        def evaluate(trigger_usd=None, *, save_checkpoint=False):
            before = time.monotonic()
            if holdout_split is not None:
                holdout_metrics = evaluate_completions(
                    model, tokenizer, holdout_rows, unseen, config.training.batch_size, deadline,
                )
                print(json.dumps({"step": steps, "task": holdout_name, **holdout_metrics}), flush=True)
            if suite is None:
                results = {"results": {}, "n-samples": {}, "higher_is_better": {}}
                samples = {}
            else:
                results, samples = suite.evaluate(model, tokenizer, deadline)
            if holdout_split is not None:
                results["results"][holdout_name] = {"name": holdout_name, **holdout_metrics}
                results["n-samples"][holdout_name] = {"original": len(holdout_rows),
                                                      "effective": len(holdout_rows)}
                results["higher_is_better"][holdout_name] = {
                    key.split(",")[0]: False for key in holdout_metrics if "," in key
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
            artifacts.record_evaluation(point, results, samples, model=model,
                                        checkpoint=checkpoint if save_checkpoint else None)
            status("training" if save_checkpoint else "baseline_evaluated")
            print(json.dumps(point), flush=True)
            return time.monotonic() - before

        precision = config.training.matmul_precision if config.training else "highest"
        torch.set_float32_matmul_precision(precision)
        last_eval_seconds = evaluate()
        if config.training is None:
            return status("baseline_complete")

        # lm-eval seeds its own RNGs. Reset the seed before parameter initialization.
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
