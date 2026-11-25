"""Persistent Modal training function; deploy with `modal deploy train.py`."""
import csv
import json
import math
import os
import time
from pathlib import Path

import modal
import yaml

ROOT = Path(__file__).parent
VOLUME_NAME = "weightspace-lora-artifacts"
MOUNT = "/artifacts"
app = modal.App("weightspace-lora-train")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (modal.Image.debian_slim(python_version="3.11")
         .pip_install("torch>=2.6", "transformers>=4.51", "datasets>=3.5", "peft>=0.15",
                      "accelerate>=1.6", "trl>=0.21", "wandb>=0.19", "PyYAML>=6.0")
         .add_local_file(str(ROOT / "dataset.py"), remote_path="/root/dataset.py"))
wandb_secrets = ([modal.Secret.from_dict({"WANDB_API_KEY": os.environ["WANDB_API_KEY"]})]
                 if os.environ.get("WANDB_API_KEY") else [])


@app.function(image=image, gpu="H100!", cpu=4, memory=16384,
              volumes={MOUNT: volume}, secrets=wandb_secrets, timeout=24 * 60 * 60)
def train(config, run_id, resume_from_checkpoint=""):
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
    from trl import SFTConfig, SFTTrainer
    from dataset import normalize_record

    run_dir = Path(MOUNT) / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    if config.get("wandb_enabled"):
        os.environ["WANDB_PROJECT"] = config["wandb_project"]
        os.environ["WANDB_RUN_ID"] = run_id
        os.environ["WANDB_RESUME"] = "allow"
    started = time.monotonic()
    gpu_rate = config["cost_rates"]["gpu"] * int(config.get("gpu_count", 1))
    cpu_rate = config["cost_rates"]["cpu_core"] * float(config["cpu"])
    mem_rate = config["cost_rates"]["memory_gib"] * (float(config["memory"]) / 1024)
    total_rate = gpu_rate + cpu_rate + mem_rate
    csv_path = run_dir / "training_cost.csv"
    jsonl_path = run_dir / "training_cost.jsonl"
    prior_rows = []
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as f:
            prior_rows = list(csv.DictReader(f))
    prior_elapsed = float(prior_rows[-1]["elapsed_seconds"]) if prior_rows else 0.0
    prior_usd = float(prior_rows[-1]["estimated_training_usd"]) if prior_rows else 0.0

    def record(step, loss=None, event="log"):
        elapsed = prior_elapsed + time.monotonic() - started
        row = {"run_id": run_id, "event": event, "step": int(step), "loss": loss,
               "elapsed_seconds": round(elapsed, 3),
               "estimated_training_usd": round(prior_usd + (elapsed - prior_elapsed) * total_rate, 6),
               "gpu_rate_per_second": gpu_rate, "cpu_rate_per_second": cpu_rate,
               "memory_rate_per_second": mem_rate, "rate_source": "config list prices"}
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        exists = csv_path.exists()
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        volume.commit()

    class CostAndCommitCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            record(state.global_step, (logs or {}).get("loss"), "log")
        def on_save(self, args, state, control, **kwargs):
            record(state.global_step, event="checkpoint")

    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("model_revision"))
    tokenizer.padding_side = "right"
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config.get("model_revision"), dtype="bfloat16",
        attn_implementation="sdpa")
    ds = load_dataset(config["dataset"], config.get("dataset_config"),
                      split=config.get("dataset_split", "train"), revision=config.get("dataset_revision"))
    ds = ds.map(normalize_record, remove_columns=ds.column_names)
    if config["max_steps"] > 0:
        total_steps = config["max_steps"]
    else:
        steps_per_epoch = math.ceil(
            len(ds) / (config["per_device_train_batch_size"] * config["gradient_accumulation_steps"])
        )
        total_steps = math.ceil(steps_per_epoch * config["num_train_epochs"])
    warmup_steps = math.ceil(total_steps * config["warmup_ratio"])
    args = SFTConfig(
        output_dir=str(run_dir / "trainer"), max_length=config["max_seq_length"],
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        learning_rate=config["learning_rate"], warmup_steps=warmup_steps,
        weight_decay=config["weight_decay"], num_train_epochs=config["num_train_epochs"],
        optim=config["optim"],
        lr_scheduler_type=config["lr_scheduler_type"],
        assistant_only_loss=config["assistant_only_loss"],
        max_steps=config["max_steps"], logging_steps=config["logging_steps"],
        save_steps=config["save_steps"], save_strategy="steps", save_total_limit=None,
        report_to=["wandb"] if config.get("wandb_enabled") else "none",
        run_name=run_id, disable_tqdm=False, bf16=True, gradient_checkpointing=True, seed=config["seed"],
        dataset_num_proc=4, packing=False)
    lora = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                      lora_dropout=config["lora_dropout"], bias="none", task_type="CAUSAL_LM",
                      target_modules=config["lora_target_modules"])
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds,
                         processing_class=tokenizer, peft_config=lora,
                         callbacks=[CostAndCommitCallback()])
    resume_path = None
    if resume_from_checkpoint:
        resume_path = str(run_dir / "trainer" / resume_from_checkpoint)
        if not Path(resume_path).is_dir():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (run_dir / "run_metadata.json").write_text(json.dumps({"run_id": run_id, "model": config["model"],
        "dataset": config["dataset"], "dataset_config": config.get("dataset_config"),
        "eval_task": config.get("eval_task"), "optimizer": config["optim"],
        "cost_scope": "training function only"}, indent=2), encoding="utf-8")
    volume.commit()
    try:
        trainer.train(resume_from_checkpoint=resume_path)
        final_dir = run_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(final_dir)
        record(trainer.state.global_step, event="final")
    finally:
        volume.commit()
    return {"run_id": run_id, "steps": trainer.state.global_step, "artifact_path": f"runs/{run_id}"}
