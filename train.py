"""Persistent Modal training function; deploy with `modal deploy train.py`."""
import csv
import hashlib
from importlib.metadata import PackageNotFoundError, version as package_version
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
         .pip_install("torch>=2.6", "transformers>=4.51", "datasets==3.6.0", "peft>=0.15",
                      "accelerate>=1.6", "trl>=0.21", "wandb>=0.19", "PyYAML>=6.0")
         .add_local_file(str(ROOT / "dataset.py"), remote_path="/root/dataset.py"))
wandb_secrets = ([modal.Secret.from_dict({"WANDB_API_KEY": os.environ["WANDB_API_KEY"]})]
                 if os.environ.get("WANDB_API_KEY") else [])


@app.function(image=image, gpu="H100!", cpu=4, memory=16384,
              volumes={MOUNT: volume}, secrets=wandb_secrets, timeout=24 * 60 * 60,
              max_containers=2)
def train(config, run_id, resume_from_checkpoint=""):
    import torch
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback, set_seed
    from trl import SFTConfig, SFTTrainer
    from dataset import (normalize_record, triviaqa_training_indices, gsm8k_training_indices,
                         gsm8k_hparam_split_indices,
                         load_task_dataset, to_prompt_completion)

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
            reader = csv.DictReader(f)
            prior_fieldnames = list(reader.fieldnames or [])
            prior_rows = list(reader)
        for field in ("eval_loss", "learning_rate", "grad_norm", "epoch",
                      "wall_elapsed_seconds", "validation_eval_seconds_excluded"):
            if field not in prior_fieldnames:
                prior_fieldnames.append(field)
        if len(prior_fieldnames) != len(reader.fieldnames or []):
            with csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=prior_fieldnames)
                writer.writeheader()
                writer.writerows(prior_rows)
    prior_elapsed = float(prior_rows[-1]["elapsed_seconds"]) if prior_rows else 0.0
    prior_usd = float(prior_rows[-1]["estimated_training_usd"]) if prior_rows else 0.0
    prior_eval_seconds = (float(prior_rows[-1].get("validation_eval_seconds_excluded") or 0.0)
                          if prior_rows else 0.0)
    current_eval_seconds = 0.0

    def record(step, loss=None, eval_loss=None, learning_rate=None, grad_norm=None,
               epoch=None, event="log"):
        wall_elapsed = prior_elapsed + prior_eval_seconds + time.monotonic() - started
        elapsed = prior_elapsed + max(0.0, time.monotonic() - started - current_eval_seconds)
        total_eval_seconds_excluded = prior_eval_seconds + current_eval_seconds
        row = {"run_id": run_id, "event": event, "step": int(step), "loss": loss,
               "eval_loss": eval_loss, "learning_rate": learning_rate,
               "grad_norm": grad_norm, "epoch": epoch,
               "elapsed_seconds": round(elapsed, 3),
               "wall_elapsed_seconds": round(wall_elapsed, 3),
               "validation_eval_seconds_excluded": round(total_eval_seconds_excluded, 3),
               "estimated_training_usd": round(prior_usd + (elapsed - prior_elapsed) * total_rate, 6),
               "gpu_rate_per_second": gpu_rate, "cpu_rate_per_second": cpu_rate,
               "memory_rate_per_second": mem_rate, "rate_source": "config list prices"}
        with jsonl_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        exists = csv_path.exists()
        if exists:
            with csv_path.open(newline="", encoding="utf-8") as f:
                fieldnames = next(csv.reader(f))
        else:
            fieldnames = list(row.keys())
        with csv_path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            if not exists:
                writer.writeheader()
            writer.writerow(row)
        volume.commit()

    class CostAndCommitCallback(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step in set(config.get("extra_save_steps", [])):
                control.should_save = True
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            nonlocal current_eval_seconds
            logs = logs or {}
            event = "eval_log" if "eval_loss" in logs else "log"
            if event == "eval_log":
                current_eval_seconds += float(logs.get("eval_runtime", 0.0))
            record(
                state.global_step,
                loss=logs.get("loss"),
                eval_loss=logs.get("eval_loss"),
                learning_rate=logs.get("learning_rate"),
                grad_norm=logs.get("grad_norm"),
                epoch=state.epoch,
                event=event,
            )
        def on_save(self, args, state, control, **kwargs):
            record(state.global_step, event="checkpoint")

    # Seed before PEFT injection so schedule ablations share the same initial adapter tensors.
    set_seed(int(config["seed"]))
    finetuning_mode = config.get("finetuning_mode", "lora")
    if finetuning_mode not in {"lora", "full"}:
        raise ValueError("finetuning_mode must be 'lora' or 'full'")
    if finetuning_mode == "full" and config.get("verify_lora_setup"):
        raise ValueError("verify_lora_setup cannot be enabled for full fine-tuning")
    tokenizer = AutoTokenizer.from_pretrained(config["model"], revision=config.get("model_revision"))
    tokenizer.padding_side = "right"
    model_dtype = torch.float32 if finetuning_mode == "full" else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        config["model"], revision=config.get("model_revision"), dtype=model_dtype,
        attn_implementation="sdpa")
    ds = load_task_dataset(config, config.get("dataset_split", "train"))
    train_examples_before_filter = len(ds)
    train_limit = config.get("dataset_train_limit")
    hparam_validation_indices = None
    diagnostic_eval_ds = None
    if config.get("dataset_format") == "toy_mapping" and config.get("diagnostic_eval_validation"):
        diagnostic_eval_ds = load_task_dataset(config, config.get("dataset_eval_split", "test"))
    elif (config.get("dataset_format") == "gsm8k"
            and config.get("dataset_hparam_validation_size")):
        test_data = load_task_dataset(
            config, config.get("dataset_train_decontamination_split", "test"))
        train_indices, hparam_validation_indices = gsm8k_hparam_split_indices(
            ds, test_data,
            validation_count=int(config["dataset_hparam_validation_size"]),
            seed=int(config.get("dataset_hparam_validation_seed", config["seed"])),
        )
        if config.get("diagnostic_eval_validation"):
            diagnostic_eval_ds = ds.select(hparam_validation_indices)
        ds = ds.select(train_indices)
    elif config.get("dataset_format") == "gsm8k" and config.get("dataset_train_decontamination_split"):
        test_data = load_task_dataset(config, config["dataset_train_decontamination_split"])
        ds = ds.select(gsm8k_training_indices(ds, test_data))
    elif config.get("dataset_format") == "triviaqa" and train_limit is not None:
        validation_data = load_task_dataset(config, config.get("dataset_eval_split", "validation"))
        train_indices, _ = triviaqa_training_indices(
            ds, validation_data, train_count=int(train_limit),
            validation_count=int(config["dataset_eval_limit"]),
            train_seed=int(config.get("dataset_train_seed", 0)),
            validation_seed=int(config.get("dataset_eval_sample_seed", 1)),
            candidate_count=int(config.get("dataset_train_candidate_limit", 9000)),
        )
        ds = ds.select(train_indices)
    elif train_limit is not None and len(ds) > int(train_limit):
        ds = ds.shuffle(seed=config["seed"]).select(range(int(train_limit)))
    ds = ds.map(normalize_record, fn_kwargs={"dataset_format": config.get("dataset_format", "auto")},
                remove_columns=ds.column_names)
    ds = ds.map(to_prompt_completion, fn_kwargs={"tokenizer": tokenizer},
                remove_columns=ds.column_names)
    if diagnostic_eval_ds is not None:
        diagnostic_eval_ds = diagnostic_eval_ds.map(
            normalize_record,
            fn_kwargs={"dataset_format": config.get("dataset_format", "auto")},
            remove_columns=diagnostic_eval_ds.column_names,
        )
        diagnostic_eval_ds = diagnostic_eval_ds.map(
            to_prompt_completion,
            fn_kwargs={"tokenizer": tokenizer},
            remove_columns=diagnostic_eval_ds.column_names,
        )
    if config.get("diagnostic_eval_validation") and diagnostic_eval_ds is None:
        raise ValueError("diagnostic_eval_validation requires a GSM8K hyperparameter validation split")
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
        data_seed=int(config.get("data_seed", config["seed"])),
        learning_rate=config["learning_rate"], warmup_steps=warmup_steps,
        weight_decay=config["weight_decay"], num_train_epochs=config["num_train_epochs"],
        optim=config["optim"],
        lr_scheduler_type=config["lr_scheduler_type"],
        eval_strategy=("steps" if diagnostic_eval_ds is not None else "no"),
        eval_steps=(int(config.get("diagnostic_eval_steps", config["save_steps"]))
                    if diagnostic_eval_ds is not None else None),
        per_device_eval_batch_size=int(config.get("per_device_eval_batch_size", 16)),
        prediction_loss_only=True,
        assistant_only_loss=config.get("assistant_only_loss", False),
        completion_only_loss=config.get("completion_only_loss", True),
        max_steps=config["max_steps"], logging_steps=config["logging_steps"],
        save_steps=config["save_steps"], save_strategy="steps", save_total_limit=None,
        save_only_model=bool(config.get("save_only_model", False)),
        report_to=["wandb"] if config.get("wandb_enabled") else "none",
        run_name=run_id, disable_tqdm=False, bf16=True, gradient_checkpointing=True, seed=config["seed"],
        dataset_num_proc=4, packing=False)
    lora = None
    if finetuning_mode == "lora":
        lora = LoraConfig(r=config["lora_r"], lora_alpha=config["lora_alpha"],
                          lora_dropout=config["lora_dropout"], bias="none", task_type="CAUSAL_LM",
                          target_modules=config["lora_target_modules"],
                          init_lora_weights=config.get("init_lora_weights", True))
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    trainer_kwargs = {"peft_config": lora} if lora is not None else {}
    trainer = SFTTrainer(model=model, args=args, train_dataset=ds,
                         eval_dataset=diagnostic_eval_ds,
                         processing_class=tokenizer,
                         callbacks=[CostAndCommitCallback()], **trainer_kwargs)

    completion_mask_diagnostics = None
    if config.get("verify_completion_label_mask"):
        if not config.get("completion_only_loss", True):
            raise RuntimeError("Label-mask audit requires completion_only_loss=true")
        if config.get("assistant_only_loss", False):
            raise RuntimeError(
                "This audit expects completion-only loss without an additional assistant mask"
            )
        if not len(trainer.train_dataset):
            raise RuntimeError("Cannot audit completion labels on an empty training dataset")

        audit_indices = sorted({0, len(trainer.train_dataset) // 2, len(trainer.train_dataset) - 1})
        audited_examples = []
        for index in audit_indices:
            feature = trainer.train_dataset[index]
            if "completion_mask" not in feature:
                raise RuntimeError(
                    "TRL did not produce a completion_mask for this prompt/completion dataset; "
                    f"feature keys are {sorted(feature)}"
                )
            batch = trainer.data_collator([feature])
            input_ids = batch["input_ids"][0].detach().cpu()
            labels = batch["labels"][0].detach().cpu()
            attention_mask = batch.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            else:
                attention_mask = attention_mask[0].detach().cpu()
            completion_mask = torch.as_tensor(feature["completion_mask"], dtype=torch.bool)
            expected_mask = torch.zeros_like(labels, dtype=torch.bool)
            if len(completion_mask) > len(expected_mask):
                raise RuntimeError("TRL completion mask is longer than the collated input")
            expected_mask[:len(completion_mask)] = completion_mask
            expected_mask &= attention_mask.bool()
            actual_mask = (labels != -100) & attention_mask.bool()
            if not torch.equal(actual_mask, expected_mask):
                mismatch_count = int((actual_mask != expected_mask).sum().item())
                raise RuntimeError(
                    "Collated labels do not match TRL's completion mask for training example "
                    f"{index}: {mismatch_count} token positions disagree"
                )

            input_token_ids = torch.as_tensor(feature["input_ids"], dtype=torch.long).tolist()
            supervised_token_ids = input_ids[actual_mask].tolist()
            prompt_text = ds[index]["prompt"]
            completion_text = ds[index]["completion"]
            # Match TRL's prompt/completion tokenization call (tokenizer(text)),
            # including its add-special-tokens default for this tokenizer.
            prompt_token_ids = tokenizer(prompt_text)["input_ids"]
            full_token_ids = tokenizer(prompt_text + completion_text)["input_ids"]
            if input_token_ids != full_token_ids:
                raise RuntimeError(
                    "TRL's processed input IDs do not match joint tokenization of the source "
                    f"prompt and completion for training example {index}"
                )
            prompt_token_count = len(prompt_token_ids)
            completion_start = next(
                (position for position, value in enumerate(feature["completion_mask"]) if value),
                None,
            )
            if completion_start != prompt_token_count:
                raise RuntimeError(
                    "TRL completion mask starts at a different token than the prompt boundary "
                    f"for training example {index}: mask={completion_start}, "
                    f"prompt={prompt_token_count}"
                )
            expected_supervised_ids = full_token_ids[prompt_token_count:]
            if supervised_token_ids != expected_supervised_ids:
                raise RuntimeError(
                    "Supervised label token IDs do not equal the source completion token IDs "
                    f"for training example {index}"
                )
            audited_examples.append({
                "dataset_index": index,
                "input_tokens": len(input_token_ids),
                "prompt_tokens_masked": prompt_token_count,
                "completion_tokens_supervised": len(supervised_token_ids),
                "completion_mask_starts_at_prompt_boundary": True,
                "all_prompt_labels_ignored": bool(torch.all(labels[:prompt_token_count] == -100)),
                "supervised_text": tokenizer.decode(
                    supervised_token_ids, skip_special_tokens=False
                ),
                "source_completion": completion_text,
            })

        completion_mask_diagnostics = {
            "passed": True,
            "trl_version": package_version("trl"),
            "transformers_version": package_version("transformers"),
            "completion_only_loss": True,
            "packing": False,
            "max_seq_length": int(config["max_seq_length"]),
            "audited_examples": audited_examples,
        }
        (run_dir / "completion_label_mask_audit.json").write_text(
            json.dumps(completion_mask_diagnostics, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        volume.commit()
        print(json.dumps({
            "completion_label_mask_audit": {
                "passed": True,
                "trl_version": completion_mask_diagnostics["trl_version"],
                "examples": len(audited_examples),
                "supervised_tokens": [
                    example["completion_tokens_supervised"] for example in audited_examples
                ],
            }
        }), flush=True)

    lora_diagnostics = None
    parameter_diagnostics = None
    if config.get("verify_lora_setup") and finetuning_mode == "lora":
        wrapped = trainer.model
        target_modules = list(config["lora_target_modules"])
        module_counts = {
            target: sum(
                1 for name, module in wrapped.named_modules()
                if name.endswith("." + target) and hasattr(module, "lora_A")
            )
            for target in target_modules
        }
        if any(count == 0 for count in module_counts.values()):
            raise RuntimeError(f"Configured LoRA targets were not injected: {module_counts}")

        adapter_parameters = [(name, parameter) for name, parameter in wrapped.named_parameters()
                              if "lora_A" in name or "lora_B" in name]
        b_parameters = [(name, parameter) for name, parameter in adapter_parameters
                        if "lora_B" in name]
        non_adapter_trainables = [name for name, parameter in wrapped.named_parameters()
                                  if parameter.requires_grad and "lora_" not in name]
        if not b_parameters:
            raise RuntimeError("No LoRA B parameters were found after PEFT injection")
        if non_adapter_trainables:
            raise RuntimeError(
                "Found trainable non-adapter parameters: "
                + ", ".join(non_adapter_trainables[:10])
            )
        b_max_abs = max(float(parameter.detach().abs().max().cpu())
                        for _, parameter in b_parameters)
        if b_max_abs != 0.0:
            raise RuntimeError(f"Expected zero-initialized LoRA B; observed max abs {b_max_abs}")
        a_digest = hashlib.sha256()
        for name, parameter in sorted(adapter_parameters):
            if "lora_A" in name:
                a_digest.update(name.encode("utf-8"))
                a_digest.update(
                    parameter.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
                )

        # Compare active and disabled-adapter logits at initialization. With B=0,
        # the active adapter must be functionally identical to the frozen base.
        probe_text = ds[0]["prompt"] + ds[0]["completion"]
        probe = tokenizer(
            probe_text, return_tensors="pt", add_special_tokens=False,
            truncation=True, max_length=min(int(config["max_seq_length"]), 64),
        )["input_ids"].to(trainer.args.device)
        was_training = wrapped.training
        wrapped.eval()
        with torch.inference_mode():
            active_logits = wrapped(input_ids=probe).logits.float()
            with wrapped.disable_adapter():
                base_logits = wrapped(input_ids=probe).logits.float()
            initial_logit_max_abs_diff = float(
                (active_logits - base_logits).abs().max().cpu()
            )
        if was_training:
            wrapped.train()
        if initial_logit_max_abs_diff > float(config.get("init_logit_tolerance", 1e-5)):
            raise RuntimeError(
                "New LoRA adapter changed initial logits beyond tolerance: "
                f"{initial_logit_max_abs_diff}"
            )
        trainable_count = sum(parameter.numel() for _, parameter in adapter_parameters
                              if parameter.requires_grad)
        total_count = sum(parameter.numel() for parameter in wrapped.parameters())
        lora_diagnostics = {
            "init_lora_weights": config.get("init_lora_weights", True),
            "r": int(config["lora_r"]),
            "lora_alpha": int(config["lora_alpha"]),
            "lora_dropout": float(config["lora_dropout"]),
            "configured_target_modules": target_modules,
            "lora_b_max_abs_at_init": b_max_abs,
            "lora_a_initialization_sha256": a_digest.hexdigest(),
            "base_vs_adapter_initial_logits_max_abs_diff": initial_logit_max_abs_diff,
            "target_module_counts": module_counts,
            "trainable_adapter_parameters": trainable_count,
            "total_parameters": total_count,
            "trainable_parameter_fraction": trainable_count / total_count,
            "all_non_adapter_parameters_frozen": not non_adapter_trainables,
            "validation_examples_for_token_loss": (
                len(diagnostic_eval_ds) if diagnostic_eval_ds is not None else 0
            ),
        }
        print(json.dumps({"lora_setup_verification": lora_diagnostics}), flush=True)
    elif finetuning_mode == "full":
        total_parameters = sum(parameter.numel() for parameter in trainer.model.parameters())
        trainable_parameters = sum(
            parameter.numel() for parameter in trainer.model.parameters()
            if parameter.requires_grad
        )
        parameter_diagnostics = {
            "finetuning_mode": "full",
            "total_parameters": total_parameters,
            "trainable_parameters": trainable_parameters,
            "all_model_parameters_trainable": trainable_parameters == total_parameters,
        }
        if trainable_parameters != total_parameters:
            raise RuntimeError("Full fine-tuning requested but some model parameters are frozen")
        print(json.dumps({"full_finetuning_verification": parameter_diagnostics}), flush=True)

    toy_generation_history = []

    def evaluate_toy_generation(stage):
        nonlocal current_eval_seconds
        if config.get("dataset_format") != "toy_mapping" or diagnostic_eval_ds is None:
            return None
        import re

        eval_started = time.monotonic()
        wrapped = trainer.model
        was_training = wrapped.training
        wrapped.eval()
        results = []
        try:
            with torch.inference_mode():
                for example in diagnostic_eval_ds:
                    encoded = tokenizer(
                        example["prompt"], return_tensors="pt", add_special_tokens=False
                    ).to(trainer.args.device)
                    generated = wrapped.generate(
                        **encoded, do_sample=False, max_new_tokens=8,
                        pad_token_id=tokenizer.pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                    continuation = generated[0, encoded["input_ids"].shape[1]:]
                    generated_text = tokenizer.decode(
                        continuation, skip_special_tokens=True
                    ).strip()
                    expected = example["completion"].replace(
                        tokenizer.eos_token or "", ""
                    ).strip()
                    match = re.search(r"(?<!\d)\d{5}(?!\d)", generated_text)
                    predicted = match.group(0) if match else None
                    results.append({
                        "prompt": example["prompt"], "expected": expected,
                        "predicted": predicted, "correct": predicted == expected,
                        "generated_text": generated_text,
                    })
        finally:
            if was_training:
                wrapped.train()
            current_eval_seconds += time.monotonic() - eval_started
        accuracy = sum(item["correct"] for item in results) / len(results)
        record = {
            "stage": stage, "global_step": int(trainer.state.global_step),
            "n_examples": len(results), "exact_match_accuracy": accuracy,
            "results": results,
        }
        toy_generation_history.append(record)
        (run_dir / "toy_generation_metrics.json").write_text(
            json.dumps(toy_generation_history, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        volume.commit()
        trainer.log({"toy/exact_match_accuracy": accuracy})
        print(json.dumps({"toy_generation_eval": {
            "stage": stage, "global_step": record["global_step"],
            "accuracy": accuracy, "n_examples": len(results),
        }}), flush=True)
        return record

    initial_eval_metrics = None
    initial_eval_record = None
    if config.get("diagnostic_eval_at_start"):
        if diagnostic_eval_ds is None:
            raise ValueError("diagnostic_eval_at_start requires diagnostic_eval_validation=true")
        initial_eval_metrics = trainer.evaluate()
        initial_eval_record = {
            key: (float(value) if isinstance(value, (int, float)) else value)
            for key, value in initial_eval_metrics.items()
        }
        initial_eval_record["global_step"] = int(trainer.state.global_step)
        initial_eval_record["training_updates_applied"] = 0
        (run_dir / "eval_before_training.json").write_text(
            json.dumps(initial_eval_record, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        volume.commit()
        print(json.dumps({"eval_before_training": initial_eval_record}), flush=True)
    if config.get("dataset_format") == "toy_mapping":
        evaluate_toy_generation("before_training")

    resume_path = None
    if resume_from_checkpoint:
        resume_path = str(run_dir / "trainer" / resume_from_checkpoint)
        if not Path(resume_path).is_dir():
            raise FileNotFoundError(f"Checkpoint not found: {resume_path}")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    package_versions = {}
    for package in ("torch", "transformers", "trl", "peft", "datasets", "accelerate"):
        try:
            package_versions[package] = package_version(package)
        except PackageNotFoundError:
            package_versions[package] = "not-installed"
    (run_dir / "run_metadata.json").write_text(json.dumps({"run_id": run_id, "model": config["model"],
        "dataset": config["dataset"], "dataset_config": config.get("dataset_config"),
        "dataset_format": config.get("dataset_format", "auto"),
        "train_examples_before_filter": train_examples_before_filter,
        "train_examples_filtered": train_examples_before_filter - len(ds),
        "train_examples": len(ds),
        "hparam_validation_examples": len(hparam_validation_indices or []),
        "hparam_validation_seed": config.get("dataset_hparam_validation_seed"),
        "eval_task": config.get("eval_task"), "optimizer": config["optim"],
        "finetuning_mode": finetuning_mode,
        "package_versions": package_versions,
        "cost_scope": "training function time with in-function validation evaluation time excluded",
        "lora_diagnostics": lora_diagnostics,
        "parameter_diagnostics": parameter_diagnostics,
        "completion_label_mask_diagnostics": (
            {key: value for key, value in completion_mask_diagnostics.items()
             if key != "audited_examples"}
            if completion_mask_diagnostics is not None else None
        ),
        "initial_validation_metrics_before_training": initial_eval_record,
        "training_eval_examples": len(diagnostic_eval_ds) if diagnostic_eval_ds is not None else 0},
        indent=2), encoding="utf-8")
    volume.commit()
    try:
        trainer.train(resume_from_checkpoint=resume_path)
        final_dir = run_dir / "final"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(final_dir)
        evaluate_toy_generation("final")
        record(trainer.state.global_step, event="final")
    finally:
        volume.commit()
    return {"run_id": run_id, "steps": trainer.state.global_step, "artifact_path": f"runs/{run_id}"}
