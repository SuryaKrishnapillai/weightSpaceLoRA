"""Persistent Modal evaluation function for held-out dataset metrics and generation benchmarks."""
import json
import re
from pathlib import Path

import modal

VOLUME_NAME = "weightspace-lora-artifacts"
MOUNT = "/artifacts"
app = modal.App("weightspace-lora-eval")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.6", "transformers>=4.51", "datasets==3.6.0", "peft>=0.15",
                      "accelerate>=1.6", "trl>=0.21", "lm-eval[ifeval]>=0.4.13,<0.5", "PyYAML>=6.0")
         .add_local_file(str(Path(__file__).parent / "dataset.py"), remote_path="/root/dataset.py"))


@app.function(image=image, gpu="H100", cpu=4, memory=16384,
              volumes={MOUNT: volume}, timeout=12 * 60 * 60)
def evaluate(config, run_id):
    import gc
    import csv
    import torch
    import lm_eval
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from dataset import (normalize_record, sample_unique_triviaqa_indices,
                         load_task_dataset, to_prompt_completion)
    from datetime import datetime, timezone

    run_dir = Path(MOUNT) / "runs" / run_id
    trainer_dir = run_dir / "trainer"
    final_dir = run_dir / "final"
    eval_root = run_dir / "evals"
    eval_dir = eval_root / config["eval_output_name"] if config.get("eval_output_name") else eval_root
    eval_dir.mkdir(parents=True, exist_ok=True)

    cost_csv = run_dir / "training_cost.csv"
    training_usd = None
    total_steps = None
    if cost_csv.exists():
        with cost_csv.open(newline="", encoding="utf-8") as f:
            cost_rows = list(csv.DictReader(f))
        final_rows = [row for row in cost_rows if row.get("event") == "final"]
        if final_rows:
            training_usd = float(final_rows[-1]["estimated_training_usd"])
            total_steps = int(final_rows[-1]["step"])

    if total_steps is None:
        states = sorted(trainer_dir.glob("checkpoint-*/trainer_state.json"))
        if states:
            state = json.loads(states[-1].read_text(encoding="utf-8"))
            total_steps = int(state["global_step"])
    if total_steps is None:
        raise FileNotFoundError(f"No completed training ledger or checkpoint state for {run_id}")

    checkpoint_candidates = [(int(m.group(1)), str(path.parent))
                             for path in trainer_dir.glob("checkpoint-*/trainer_state.json")
                             if (m := re.fullmatch(r"checkpoint-(\d+)", path.parent.name))]
    if final_dir.is_dir():
        checkpoint_candidates.append((total_steps, str(final_dir)))
    if not checkpoint_candidates:
        raise FileNotFoundError(f"No checkpoints found for {run_id}")

    planned_epochs = float(config["num_train_epochs"])
    steps_per_epoch = total_steps / planned_epochs
    points = [(0.0, "base")]
    points.extend((float(epoch), f"epoch-{epoch:g}") for epoch in (0.5, 1.0, 1.5, 2.0))
    test_split = config.get("dataset_eval_split", "test")
    test_data = load_task_dataset(config, test_split)
    eval_data_limit = config.get("dataset_eval_limit")
    eval_sample_indices = None
    if config.get("dataset_format") == "triviaqa" and eval_data_limit is not None:
        eval_sample_indices = sample_unique_triviaqa_indices(
            test_data, seed=int(config.get("dataset_eval_sample_seed", 1)),
            count=min(int(eval_data_limit), len(test_data)))
        test_data = test_data.select(eval_sample_indices)
    elif eval_data_limit is not None:
        test_data = test_data.select(range(min(int(eval_data_limit), len(test_data))))
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("model_revision"))
    test_data = test_data.map(
        normalize_record, fn_kwargs={"dataset_format": config.get("dataset_format", "auto")},
        remove_columns=test_data.column_names)
    test_data = test_data.map(to_prompt_completion, fn_kwargs={"tokenizer": tokenizer},
                              remove_columns=test_data.column_names)

    point_records = []
    print(f"Starting held-out validation for all {len(points)} checkpoints.", flush=True)
    for epoch, label in points:
        if label == "base":
            checkpoint_step, adapter_path = 0, None
            actual_epoch = 0.0
        else:
            target_step = round(steps_per_epoch * epoch)
            checkpoint_step, adapter_path = min(
                checkpoint_candidates, key=lambda candidate: abs(candidate[0] - target_step))
            actual_epoch = checkpoint_step / steps_per_epoch

        point_path = eval_dir / f"{label}-step-{checkpoint_step}.json"
        # A tagged evaluation reuses the old held-out scores but stores its
        # generation results separately so the prior protocol remains auditable.
        previous_point_path = eval_root / f"{label}-step-{checkpoint_step}.json"
        if not point_path.exists() and previous_point_path != point_path and previous_point_path.exists():
            previous_point = json.loads(previous_point_path.read_text(encoding="utf-8"))
            if (previous_point.get("global_step") == checkpoint_step
                    and previous_point.get("status") in {
                        "heldout_complete_generation_pending", "complete"}):
                point = dict(previous_point)
                point.update({
                    "generation_metrics": None,
                    "generation_samples": None,
                    "status": "heldout_complete_generation_pending",
                })
                point_path.write_text(json.dumps(point, indent=2, default=str), encoding="utf-8")
                volume.commit()
                print(json.dumps({"phase": "heldout_reused", "point": label,
                                  "global_step": checkpoint_step}), flush=True)
                point_records.append({"epoch": epoch, "label": label, "step": checkpoint_step,
                                      "adapter_path": adapter_path, "path": str(point_path)})
                continue
        if point_path.exists():
            existing_point = json.loads(point_path.read_text(encoding="utf-8"))
            if (existing_point.get("global_step") == checkpoint_step
                    and existing_point.get("status") in {
                        "heldout_complete_generation_pending", "complete"}):
                point_records.append({"epoch": epoch, "label": label, "step": checkpoint_step,
                                      "adapter_path": adapter_path, "path": str(point_path)})
                print(json.dumps({"phase": "heldout_reused", "point": label,
                                  "global_step": checkpoint_step}), flush=True)
                continue

        base_model = AutoModelForCausalLM.from_pretrained(
            config["model"], revision=config.get("model_revision"), dtype="bfloat16",
            attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base_model, adapter_path) if adapter_path else base_model
        eval_args = SFTConfig(
            output_dir=f"/tmp/{run_id}-eval-{label}", max_length=config["max_seq_length"],
            per_device_eval_batch_size=config.get("eval_batch_size", 4),
            assistant_only_loss=config.get("assistant_only_loss", False),
            completion_only_loss=config.get("completion_only_loss", True),
            report_to="none", bf16=True,
            dataset_num_proc=4, packing=False, disable_tqdm=True)
        # TRL's SFTTrainer requires train_dataset even when only evaluate() is called.
        # Reuse the held-out data to satisfy construction; no training loop is run.
        evaluator = SFTTrainer(model=model, args=eval_args, train_dataset=test_data,
                               eval_dataset=test_data,
                               processing_class=tokenizer)
        heldout_metrics = evaluator.evaluate()
        heldout_loss = heldout_metrics.get("eval_loss")
        heldout_token_accuracy = heldout_metrics.get("eval_mean_token_accuracy")
        import hashlib
        heldout_indices_sha256 = (
            hashlib.sha256(json.dumps(eval_sample_indices).encode("utf-8")).hexdigest()
            if eval_sample_indices is not None else None
        )
        point = {
            "run_id": run_id,
            "point": label,
            "requested_epoch": epoch,
            "actual_epoch": actual_epoch,
            "global_step": checkpoint_step,
            "checkpoint": "base" if adapter_path is None else str(Path(adapter_path).relative_to(run_dir)),
            "dataset": config["dataset"],
            "dataset_config": config.get("dataset_config"),
            "heldout_split": test_split,
            "heldout_example_count": len(test_data),
            "heldout_sample_seed": config.get("dataset_eval_sample_seed"),
            "heldout_indices_sha256": heldout_indices_sha256,
            "heldout_assistant_token_loss": heldout_loss,
            "heldout_assistant_token_accuracy": heldout_token_accuracy,
            "heldout_metrics": heldout_metrics,
            "generation_metrics": None,
            "status": "heldout_complete_generation_pending",
            "training_compute_usd_estimate": training_usd,
            "eval_compute_excluded_from_training_cost": True,
        }
        point_path.write_text(json.dumps(point, indent=2, default=str), encoding="utf-8")
        volume.commit()
        point_records.append({"epoch": epoch, "label": label, "step": checkpoint_step,
                              "adapter_path": adapter_path, "path": str(point_path)})
        print(json.dumps({"phase": "heldout", "point": label, "global_step": checkpoint_step,
                          "heldout_assistant_token_loss": heldout_loss,
                          "heldout_assistant_token_accuracy": heldout_token_accuracy}), flush=True)
        del evaluator, model, base_model
        gc.collect()
        torch.cuda.empty_cache()

    heldout_summary = {
        "run_id": run_id,
        "phase": "heldout_complete_generation_pending",
        "planned_epochs": planned_epochs,
        "training_compute_usd_estimate": training_usd,
        "evaluation_compute_excluded_from_training_cost": True,
        "points": [json.loads(Path(record["path"]).read_text(encoding="utf-8"))
                   for record in point_records],
    }
    (eval_dir / "evaluation_matrix.json").write_text(
        json.dumps(heldout_summary, indent=2, default=str), encoding="utf-8")
    volume.commit()
    print(json.dumps({"phase": "heldout_complete", "points": [
        {"point": point["point"], "heldout_assistant_token_loss": point["heldout_assistant_token_loss"],
         "heldout_assistant_token_accuracy": point["heldout_assistant_token_accuracy"]}
        for point in heldout_summary["points"]]}, indent=2), flush=True)

    task_name = config.get("eval_task", "ifeval")
    eval_max_new_tokens = int(config.get("eval_max_new_tokens", 1024))
    generation_protocol = {
        "task": task_name,
        "dataset_revision": config.get("dataset_revision"),
        "max_length": int(config.get("eval_max_length", 2048)),
        "max_gen_toks": eval_max_new_tokens,
        "batch_size": int(config.get("eval_batch_size", 4)),
        "do_sample": False,
        "enable_thinking": bool(config.get("eval_enable_thinking", False)),
        "apply_chat_template": True,
        "num_fewshot": int(config.get("eval_num_fewshot", 0)),
    }
    print(f"Starting {task_name} generation evaluation for all {len(point_records)} checkpoints.", flush=True)
    results = []
    for record in point_records:
        epoch, label = record["epoch"], record["label"]
        checkpoint_step, adapter_path = record["step"], record["adapter_path"]
        point_path = Path(record["path"])
        point = json.loads(point_path.read_text(encoding="utf-8"))
        if (point.get("status") == "complete"
                and point.get("generation_protocol") == generation_protocol):
            results.append({key: point[key] for key in (
                "point", "requested_epoch", "actual_epoch", "global_step", "checkpoint",
                "heldout_assistant_token_loss", "heldout_assistant_token_accuracy",
                "generation_task", "generation_metrics", "training_compute_usd_estimate")})
            print(json.dumps({"phase": "generation_reused", "task": task_name,
                              "point": label, "metrics": point.get("generation_metrics", {})},
                             default=str), flush=True)
            continue
        revision_arg = f",revision={config['model_revision']}" if config.get("model_revision") else ""
        enable_thinking = bool(config.get("eval_enable_thinking", False))
        thinking_arg = f"enable_thinking={str(enable_thinking).lower()}"
        if adapter_path:
            model_args = (f"pretrained={config['model']}{revision_arg},peft={adapter_path},"
                          f"max_length={config.get('eval_max_length', 2048)},dtype=bfloat16,"
                          f"trust_remote_code=True,{thinking_arg}")
        else:
            model_args = (f"pretrained={config['model']}{revision_arg},"
                          f"max_length={config.get('eval_max_length', 2048)},dtype=bfloat16,"
                          f"trust_remote_code=True,{thinking_arg}")
        tasks = [task_name]
        task_manager = None
        if config.get("dataset_revision"):
            from lm_eval.tasks import TaskManager
            from lm_eval.tasks._yaml_loader import load_yaml

            task_manager = TaskManager()
            try:
                task_entry = task_manager.task_index[task_name]
            except KeyError:
                task_entry = None
            task_yaml = getattr(task_entry, "yaml_path", None)
            if task_yaml is None:
                raise ValueError(f"Cannot pin dataset revision for non-leaf lm-eval task {task_name}")
            task_config = load_yaml(task_yaml, resolve_func=True)
            if config.get("dataset_load_format") == "parquet":
                split = task_config.get("test_split") or task_config.get("validation_split")
                if not split:
                    raise ValueError(f"Task {task_name} has neither a test nor validation split")
                repo = config.get("dataset_parquet_repo", config["dataset"])
                config_name = config.get("dataset_parquet_config", config.get("dataset_config"))
                split_names = dict.fromkeys(filter(None, (
                    task_config.get("training_split"),
                    task_config.get("validation_split"),
                    task_config.get("test_split"),
                )))
                data_files = {
                    name: (f"https://huggingface.co/datasets/{repo}/resolve/{config['dataset_revision']}/"
                           f"{config_name}/{name}/0000.parquet")
                    for name in split_names
                }
                task_config["dataset_path"] = "parquet"
                task_config["dataset_name"] = None
                task_config["dataset_kwargs"] = {"data_files": data_files}
            else:
                task_config["dataset_kwargs"] = {
                    **(task_config.get("dataset_kwargs") or {}),
                    "revision": config["dataset_revision"],
                    **({"trust_remote_code": True} if config.get("trust_remote_code") else {}),
                }
            tasks = [task_config]
        sample_selection = ({task_name: eval_sample_indices}
                            if eval_sample_indices is not None else None)
        ifeval = lm_eval.simple_evaluate(
            model="hf", model_args=model_args, tasks=tasks, task_manager=task_manager,
            batch_size=config.get("eval_batch_size", 4), limit=config.get("eval_limit"),
            num_fewshot=int(config.get("eval_num_fewshot", 0)),
            gen_kwargs=(
                {"do_sample": False, "max_gen_toks": eval_max_new_tokens}
                if config.get("eval_max_new_tokens", 1024) is not None else {"do_sample": False}
            ),
            samples=sample_selection, log_samples=True, apply_chat_template=True)

        point["generation_task"] = task_name
        point["generation_metrics"] = ifeval.get("results", {})
        point["generation_samples"] = ifeval.get("samples", {})
        point["generation_protocol"] = generation_protocol
        # Retain the existing IFEval field names for older plotting workflows.
        if task_name == "ifeval":
            point["ifeval_metrics"] = point["generation_metrics"]
            point["ifeval_samples"] = point["generation_samples"]
        point["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
        point["status"] = "complete"
        point_path.write_text(json.dumps(point, indent=2, default=str), encoding="utf-8")
        results.append({key: point[key] for key in (
            "point", "requested_epoch", "actual_epoch", "global_step", "checkpoint",
            "heldout_assistant_token_loss", "heldout_assistant_token_accuracy",
            "generation_task", "generation_metrics", "training_compute_usd_estimate")})
        volume.commit()
        print(json.dumps({"phase": "generation", "task": task_name, "point": label,
                          "metrics": point["generation_metrics"]}, default=str), flush=True)
        del ifeval
        gc.collect()
        torch.cuda.empty_cache()

    summary = {"run_id": run_id, "planned_epochs": planned_epochs,
               "training_compute_usd_estimate": training_usd,
               "evaluation_compute_excluded_from_training_cost": True, "points": results}
    (eval_dir / "evaluation_matrix.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    volume.commit()
    return summary
