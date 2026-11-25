"""Persistent Modal evaluation function for held-out SmolTalk and IFEval."""
import json
import re
from pathlib import Path

import modal

VOLUME_NAME = "weightspace-lora-artifacts"
MOUNT = "/artifacts"
app = modal.App("weightspace-lora-eval")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.6", "transformers>=4.51", "datasets>=3.5", "peft>=0.15",
                      "accelerate>=1.6", "trl>=0.21", "lm-eval[ifeval]>=0.4.8", "PyYAML>=6.0")
         .add_local_file(str(Path(__file__).parent / "dataset.py"), remote_path="/root/dataset.py"))


@app.function(image=image, gpu="H100", cpu=4, memory=16384,
              volumes={MOUNT: volume}, timeout=12 * 60 * 60)
def evaluate(config, run_id):
    import gc
    import csv
    import torch
    import lm_eval
    from datasets import load_dataset
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import SFTConfig, SFTTrainer
    from dataset import normalize_record
    from datetime import datetime, timezone

    run_dir = Path(MOUNT) / "runs" / run_id
    trainer_dir = run_dir / "trainer"
    final_dir = run_dir / "final"
    eval_dir = run_dir / "evals"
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
    test_data = load_dataset(config["dataset"], config.get("dataset_config"),
                             split=test_split, revision=config.get("dataset_revision"))
    test_data = test_data.map(normalize_record, remove_columns=test_data.column_names)
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("model_revision"))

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

        base_model = AutoModelForCausalLM.from_pretrained(
            config["model"], revision=config.get("model_revision"), dtype="bfloat16",
            attn_implementation="sdpa")
        model = PeftModel.from_pretrained(base_model, adapter_path) if adapter_path else base_model
        eval_args = SFTConfig(
            output_dir=f"/tmp/{run_id}-eval-{label}", max_length=config["max_seq_length"],
            per_device_eval_batch_size=config.get("eval_batch_size", 4),
            assistant_only_loss=True, report_to="none", bf16=True,
            dataset_num_proc=4, packing=False, disable_tqdm=True)
        # TRL's SFTTrainer requires train_dataset even when only evaluate() is called.
        # Reuse the held-out data to satisfy construction; no training loop is run.
        evaluator = SFTTrainer(model=model, args=eval_args, train_dataset=test_data,
                               eval_dataset=test_data,
                               processing_class=tokenizer)
        heldout_metrics = evaluator.evaluate()
        heldout_loss = heldout_metrics.get("eval_loss")
        heldout_token_accuracy = heldout_metrics.get("eval_mean_token_accuracy")
        point_path = eval_dir / f"{label}-step-{checkpoint_step}.json"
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
            "heldout_assistant_token_loss": heldout_loss,
            "heldout_assistant_token_accuracy": heldout_token_accuracy,
            "heldout_metrics": heldout_metrics,
            "ifeval_metrics": None,
            "status": "heldout_complete_ifeval_pending",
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
        "phase": "heldout_complete_ifeval_pending",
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

    print(f"Starting IFEval generation for all {len(point_records)} checkpoints.", flush=True)
    results = []
    for record in point_records:
        epoch, label = record["epoch"], record["label"]
        checkpoint_step, adapter_path = record["step"], record["adapter_path"]
        point_path = Path(record["path"])
        point = json.loads(point_path.read_text(encoding="utf-8"))
        if adapter_path:
            model_args = (f"pretrained={config['model']},peft={adapter_path},dtype=bfloat16,"
                          "trust_remote_code=True,enable_thinking=False")
        else:
            model_args = (f"pretrained={config['model']},dtype=bfloat16,"
                          "trust_remote_code=True,enable_thinking=False")
        ifeval = lm_eval.simple_evaluate(
            model="hf", model_args=model_args, tasks=[config.get("eval_task", "ifeval")],
            batch_size=config.get("eval_batch_size", 4), limit=config.get("eval_limit"),
            log_samples=True, apply_chat_template=True)

        point["ifeval_metrics"] = ifeval.get("results", {})
        point["ifeval_samples"] = ifeval.get("samples", {})
        point["evaluated_at_utc"] = datetime.now(timezone.utc).isoformat()
        point["status"] = "complete"
        point_path.write_text(json.dumps(point, indent=2, default=str), encoding="utf-8")
        results.append({key: point[key] for key in (
            "point", "requested_epoch", "actual_epoch", "global_step", "checkpoint",
            "heldout_assistant_token_loss", "heldout_assistant_token_accuracy",
            "ifeval_metrics", "training_compute_usd_estimate")})
        volume.commit()
        print(json.dumps({"phase": "ifeval", "point": label,
                          "ifeval_metrics": point["ifeval_metrics"]}, default=str), flush=True)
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
