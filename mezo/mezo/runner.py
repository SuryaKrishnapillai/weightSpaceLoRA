"""Train with MeZO on a shared practice pool for all `max_steps` updates: dev-split loss every `eval_steps`, weights
saved at `checkpoint_steps` and at the last update, then one dev-set evaluation of every checkpoint with the shared
evaluator (weightspace_bench.rundev), the protocol shared with lora_finetune."""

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
from .modal_runtime import RESULTS_VOLUME
from .shared_data import SHARED  # noqa: F401  (puts weightspace_bench on the path locally)
from weightspace_bench.rundev import spawn_dev_evaluation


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

        def evaluate(*, save_checkpoint=False):
            """Dev loss (and optionally a checkpoint) at the current step; returns (seconds taken, dev token NLL)."""
            before = time.monotonic()
            dev_nll = None
            results = {"results": {}, "n-samples": {}, "higher_is_better": {}}
            if config.dev_loss:
                dev_metrics = evaluate_completions(
                    model, tokenizer, dev_rows, unseen, config.training.batch_size, deadline,
                )
                print(json.dumps({"step": steps, "task": dev_name, **dev_metrics}), flush=True)
                dev_nll = dev_metrics["token_nll,none"]
                results["results"][dev_name] = {"name": dev_name, **dev_metrics}
                results["n-samples"][dev_name] = {"original": len(dev_rows), "effective": len(dev_rows)}
                results["higher_is_better"][dev_name] = {
                    key.split(",")[0]: False for key in dev_metrics if "," in key
                }
            after = time.monotonic()
            point = {
                "step": steps, "training_forward_passes": 2 * steps,
                "training_examples_seen": examples_seen,
                "adaptation_seconds": adaptation_seconds, "adaptation_usd": adaptation_seconds * rate,
                "worker_usd_before_eval": (before - started) * rate,
                "worker_usd_after_eval": (after - started) * rate,
                "eval_seconds": after - before,
                "wall_seconds": after - started,  # everything since the function started, through this evaluation
            }
            artifacts.record_evaluation(point, results, model=model,
                                        checkpoint=checkpoint if save_checkpoint else None)
            status("training" if save_checkpoint else "baseline_evaluated")
            print(json.dumps(point), flush=True)
            return time.monotonic() - before, dev_nll

        precision = config.training.matmul_precision
        torch.set_float32_matmul_precision(precision)
        last_eval_seconds, _ = evaluate()
        checkpoint_steps = set(config.checkpoint_steps)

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
                    "step": steps, "step_seconds": round(last_step_seconds, 4),
                    "adaptation_seconds": round(adaptation_seconds, 3), "adaptation_usd": adaptation_usd,
                    "wall_seconds": round(time.monotonic() - started, 3),
                    "training_examples_seen": examples_seen,
                    "estimated_worker_usd": (time.monotonic() - started) * rate, **stats,
                }
                history.write(json.dumps(record, allow_nan=False) + "\n")
                if steps % 250 == 0:
                    print(json.dumps(record, allow_nan=False), flush=True)
                if steps % config.eval_steps == 0 or steps in checkpoint_steps:
                    last_eval_seconds, _ = evaluate(save_checkpoint=steps in checkpoint_steps)

        if not (artifacts.points[-1]["step"] == steps and artifacts.points[-1].get("checkpoint")):
            evaluate(save_checkpoint=True)  # the last update is always a checkpoint
        commit()
        saved = [p for p in artifacts.points if p.get("checkpoint")]
        dev = spawn_dev_evaluation(config.data.task, "full" if checkpoint == "model" else "peft", RESULTS_VOLUME,
                                   [f"{output.name}/{p['directory']}/{p['checkpoint']}" for p in saved])
        wall = time.monotonic() - started
        write_json(output / "dev_evaluation.json", {
            **dev, "steps": steps, "max_steps": config.training.max_steps, "completed": reason == "step_limit",
            "stop_reason": reason, "wall_seconds": wall, "worker_usd": wall * rate,
            "adaptation_seconds": adaptation_seconds, "adaptation_usd": adaptation_seconds * rate,
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "checkpoints": [{"step": p["step"], "adaptation_usd": p["adaptation_usd"],
                             "worker_usd": p["worker_usd_after_eval"], "wall_seconds": p["wall_seconds"]}
                            for p in saved]})
        return status(reason, dev_evaluation=dev)
    except EvaluationDeadline:
        return status("evaluation_timeout")
    except Exception as error:
        status("failed", error=f"{type(error).__name__}: {error}")
        raise
