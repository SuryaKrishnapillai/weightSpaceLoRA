"""Run GSM8K generation using the held-out protocol from origin/prakrat/v1."""
from pathlib import Path

import modal

VOLUME_NAME = "weightspace-lora-artifacts"
MOUNT = "/artifacts"
APP_NAME = "weightspace-lora-gsm8k-eval"

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

# Match the vLLM generation engine/version used by prakrat/v1.
image = (
    modal.Image.from_registry(
        "nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.11"
    )
    .pip_install(
        "vllm==0.33.0",
        "transformers>=5.16.1,<5.21",
        "datasets==3.6.0",
        "peft>=0.15",
        "PyYAML>=6.0",
    )
    .add_local_file(str(Path(__file__).parent / "dataset.py"), remote_path="/root/dataset.py")
)


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=16384,
    volumes={MOUNT: volume},
    timeout=24 * 60 * 60,
    max_containers=2,
)
def evaluate_gsm8k(config: dict, run_id: str):
    import csv
    import gzip
    import hashlib
    import json
    import math
    import re
    import statistics
    from fractions import Fraction

    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.lora.request import LoRARequest
    from dataset import gsm8k_hparam_split_indices

    model_name = config["model"]
    model_revision = config["model_revision"]
    dataset_revision = config["dataset_revision"]
    finetuning_mode = config.get("finetuning_mode", "lora")
    if finetuning_mode not in {"lora", "full"}:
        raise ValueError("finetuning_mode must be 'lora' or 'full'")
    output_name = config.get("eval_output_name", "gsm8k-prakrat-v1")
    max_tokens = int(config.get("max_new_tokens", 4096))
    samples_per_question = int(config.get("samples_per_question", 4))
    if samples_per_question <= 0 or max_tokens <= 0:
        raise ValueError("samples_per_question and max_new_tokens must be positive")
    output_dir = Path(MOUNT) / "runs" / run_id / "evals" / output_name
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(MOUNT) / "runs" / run_id
    trainer_dir = run_dir / "trainer"
    final_dir = run_dir / "final"

    # Select the same five checkpoint positions as the existing evaluation matrix.
    cost_csv = run_dir / "training_cost.csv"
    total_steps = None
    checkpoint_candidates = [
        (int(match.group(1)), str(path.parent))
        for path in trainer_dir.glob("checkpoint-*/trainer_state.json")
        if (match := re.fullmatch(r"checkpoint-(\d+)", path.parent.name))
    ]
    if cost_csv.exists():
        with cost_csv.open(newline="", encoding="utf-8") as stream:
            cost_rows = list(csv.DictReader(stream))
        final_rows = [row for row in cost_rows if row.get("event") == "final"]
        if final_rows:
            total_steps = int(final_rows[-1]["step"])
    if total_steps is None and checkpoint_candidates:
        latest_state = json.loads(
            (trainer_dir / f"checkpoint-{max(step for step, _ in checkpoint_candidates)}"
             / "trainer_state.json").read_text(encoding="utf-8")
        )
        total_steps = int(latest_state["global_step"])
    if total_steps is None:
        raise FileNotFoundError(f"No completed training checkpoints found for {run_id}")
    if final_dir.is_dir():
        checkpoint_candidates.append((total_steps, str(final_dir)))
    if not checkpoint_candidates:
        raise FileNotFoundError(f"No adapter checkpoints found for {run_id}")

    planned_epochs = float(config.get("num_train_epochs", 2))
    steps_per_epoch = total_steps / planned_epochs
    points = [(0.0, "base", 0, None)]
    requested_steps = config.get("evaluation_checkpoint_steps")
    if requested_steps:
        for target_step in sorted({int(step) for step in requested_steps}):
            step, adapter_path = min(
                checkpoint_candidates, key=lambda candidate: abs(candidate[0] - target_step)
            )
            points.append((step / steps_per_epoch, f"step-{target_step}", step, adapter_path))
        if config.get("include_final_checkpoint", True):
            step, adapter_path = max(checkpoint_candidates, key=lambda candidate: candidate[0])
            if all(existing_step != step for _, _, existing_step, _ in points):
                points.append((step / steps_per_epoch, "final", step, adapter_path))
    else:
        for epoch in (0.5, 1.0, 1.5, 2.0):
            target_step = round(steps_per_epoch * epoch)
            step, adapter_path = min(
                checkpoint_candidates, key=lambda candidate: abs(candidate[0] - target_step)
            )
            points.append((epoch, f"epoch-{epoch:g}", step, adapter_path))

    if config.get("dataset_hparam_validation_size"):
        train_data = load_dataset(
            config.get("dataset", "openai/gsm8k"),
            config.get("dataset_config", "main"),
            split=config.get("dataset_split", "train"),
            revision=dataset_revision,
        )
        test_data = load_dataset(
            config.get("dataset", "openai/gsm8k"),
            config.get("dataset_config", "main"),
            split=config.get("dataset_train_decontamination_split", "test"),
            revision=dataset_revision,
        )
        _, validation_indices = gsm8k_hparam_split_indices(
            train_data, test_data,
            validation_count=int(config["dataset_hparam_validation_size"]),
            seed=int(config.get("dataset_hparam_validation_seed", 182)),
        )
        dataset = train_data.select(validation_indices)
        eval_split_name = "train-hparam-validation"
    else:
        dataset = load_dataset(
            config.get("dataset", "openai/gsm8k"),
            config.get("dataset_config", "main"),
            split="test",
            revision=dataset_revision,
        )
        if len(dataset) != 1319:
            raise ValueError(f"Expected the full 1,319-question GSM8K test split; found {len(dataset)}")
        eval_split_name = "test"

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_revision)
    rows = []
    prompt_ids = []
    source_rows = []
    for index, row in enumerate(dataset):
        solution, answer = row["answer"].split("####", 1)
        key = (f"gsm8k_test_{index}" if eval_split_name == "test"
               else f"gsm8k_hparam_validation_{index}")
        problem = row["question"].strip()
        source_rows.append({
            "id": key,
            "source": "gsm8k",
            "problem": problem,
            "answer": answer.strip().replace(",", ""),
            "solution": solution.strip(),
        })
        message = (
            f"{problem}\n"
            "Please reason step by step, and put your final answer within \\boxed{}."
        )
        rendered = tokenizer.apply_chat_template(
            [{"role": "user", "content": message}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        tokens = tokenizer(rendered, add_special_tokens=False)["input_ids"]
        rows.append({
            "key": key,
            "id": key,
            "question": problem,
            "reference_solution": solution.strip(),
            "answer": answer.strip().replace(",", ""),
            "message": message,
            "prompt_ids": tokens,
        })
        prompt_ids.append(tokens)

    # Fail before inference if the pinned test split is not byte-for-byte the
    # held-out JSONL used to produce prakrat/v1's reported baseline.
    source_jsonl = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in source_rows
    )
    dataset_hash = hashlib.sha256(source_jsonl.encode("utf-8")).hexdigest()
    expected_dataset_hash = "9bcbd8e4732e5f5b47d1546b85e743c2c8a1f10ff6b1764ae1c711b1e53a2967"
    if eval_split_name == "test" and dataset_hash != expected_dataset_hash:
        raise ValueError(
            "GSM8K test rows do not match origin/prakrat/v1's held-out data hash: "
            f"expected {expected_dataset_hash}, got {dataset_hash}"
        )

    # Match fwd_server.stable_seed(key, sample, offset=0) in prakrat/v1.
    jobs = [(row_index, sample_index) for row_index in range(len(rows))
            for sample_index in range(samples_per_question)]
    prompts = [TokensPrompt(prompt_token_ids=prompt_ids[row_index])
               for row_index, _ in jobs]
    seeds = [int(hashlib.sha256(
        f"{rows[row_index]['key']}/{sample_index}".encode("utf-8")
    ).hexdigest()[:8], 16) for row_index, sample_index in jobs]
    sampling = {
        "temperature": 0.7,
        "top_p": 0.8,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "max_tokens": max_tokens,
    }
    sampling_params = [SamplingParams(**sampling, seed=seed) for seed in seeds]

    llm = None
    engine_key = None

    def load_engine(engine_model, engine_revision, with_lora):
        engine_args = {
            "model": engine_model,
            "revision": engine_revision,
            "tokenizer": model_name,
            "tokenizer_revision": model_revision,
            "dtype": "bfloat16",
            "gpu_memory_utilization": 0.55,
            "max_model_len": 16384,
            "seed": 0,
            "enable_prefix_caching": False,
            "enable_lora": with_lora,
        }
        if with_lora:
            engine_args.update({
                "max_lora_rank": int(config.get("lora_r", 64)),
                "max_loras": 1,
                "max_cpu_loras": 1,
            })
        return LLM(**engine_args)

    def last_boxed(text):
        start = text.rfind(r"\boxed{")
        if start < 0:
            return None
        depth = 0
        for position in range(start + len(r"\boxed"), len(text)):
            depth += {"{": 1, "}": -1}.get(text[position], 0)
            if depth == 0:
                return text[start + len(r"\boxed{"):position]
        return None

    number_pattern = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)(/[-+]?(\d+(\.\d*)?|\.\d+))?")

    def parse_number(text):
        if text is None:
            return None
        value = re.sub(r"\\(?:text|textbf|mathrm|mbox|operatorname)\s*\{([^{}]*)\}", r" \1 ", text)
        value = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", value)
        value = re.sub(r"\\left|\\right|\\[,;:! ]|\\q?quad|\\\$|\$|\\%|%|\^\s*\{?\\circ\}?|\\circ|\{,\}", "", value)
        value = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", value)
        value = re.sub(r"^\s*[A-Za-z]\w*\s*=\s*", "", value.strip())
        value = re.sub(r"\s+", " ", value).strip()
        value = re.sub(r"^[A-Za-z ]+:?\s*(?=[-+.\d])", "", value)
        value = re.sub(r"(?<=[\d.])\s*[A-Za-z][A-Za-z ./]*$", "", value).rstrip(".").strip()
        if not number_pattern.fullmatch(value):
            return None
        numerator, _, denominator = value.partition("/")
        try:
            return Fraction(numerator) / (Fraction(denominator) if denominator else 1)
        except (ValueError, ZeroDivisionError):
            return None

    protocol = {
        "source_branch": "origin/prakrat/v1" if eval_split_name == "test" else "gsm8k_train_validation_hparam_sweep_v1",
        "evaluation_split": eval_split_name,
        "finetuning_mode": finetuning_mode,
        "model_revision": model_revision,
        "dataset_revision": dataset_revision,
        "heldout_jsonl_sha256": dataset_hash,
        "task_prompt_suffix": "Please reason step by step, and put your final answer within \\boxed{}.",
        "thinking": False,
        "samples_per_question": samples_per_question,
        "sampling": {key: value for key, value in sampling.items() if key != "max_tokens"},
        "max_new_tokens": max_tokens,
        "max_model_len": 16384,
        "grader": "last_boxed_exact_fraction",
        "engine": "vllm==0.33.0",
        "seed_strategy": "sha256(question_key/sample_index) first 8 hex digits",
        "evaluation_checkpoint_steps": requested_steps,
    }
    matrix = {
        "run_id": run_id,
        "phase": "generation_complete",
        "task": "gsm8k",
        "protocol": protocol,
        "points": [],
    }
    for point_index, (epoch, label, step, adapter_path) in enumerate(points):
        point_path = output_dir / f"{label}-step-{step}.json"
        if point_path.exists():
            cached = json.loads(point_path.read_text(encoding="utf-8"))
            if cached.get("protocol") == protocol:
                matrix["points"].append(cached)
                print(json.dumps({"phase": "generation_reused", "point": label,
                                  "accuracy_pct": cached["accuracy_pct"]}), flush=True)
                continue

        wants_lora = adapter_path is not None and finetuning_mode == "lora"
        adapter_metadata = None
        model_checkpoint_metadata = None
        if adapter_path is not None:
            adapter_dir = Path(adapter_path)
            if finetuning_mode == "lora":
                adapter_config_path = adapter_dir / "adapter_config.json"
                if not adapter_config_path.is_file():
                    raise FileNotFoundError(f"Missing PEFT adapter config: {adapter_config_path}")
                adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
                weight_files = [name for name in ("adapter_model.safetensors", "adapter_model.bin")
                                if (adapter_dir / name).is_file()]
                if not weight_files:
                    raise FileNotFoundError(f"No PEFT adapter weight file in {adapter_dir}")
                adapter_rank = int(adapter_config["r"])
                if adapter_rank != int(config.get("lora_r", adapter_rank)):
                    raise ValueError(
                        f"Adapter rank mismatch at {adapter_dir}: checkpoint has r={adapter_rank}, "
                        f"evaluator config has lora_r={config['lora_r']}"
                    )
                base_model_name = adapter_config.get("base_model_name_or_path")
                if base_model_name and base_model_name != model_name:
                    raise ValueError(
                        f"Adapter base model mismatch at {adapter_dir}: "
                        f"{base_model_name!r} != {model_name!r}"
                    )
                adapter_metadata = {
                    "checkpoint": str(Path(adapter_path).relative_to(run_dir)),
                    "base_model_name_or_path": base_model_name,
                    "r": adapter_rank,
                    "lora_alpha": adapter_config.get("lora_alpha"),
                    "target_modules": adapter_config.get("target_modules"),
                    "weight_files": weight_files,
                }
                print(json.dumps({"adapter_checkpoint_verified": adapter_metadata}), flush=True)
            else:
                weight_files = sorted(
                    path.name for path in adapter_dir.iterdir()
                    if path.name.endswith((".safetensors", ".bin"))
                )
                if not (adapter_dir / "config.json").is_file() or not weight_files:
                    raise FileNotFoundError(
                        f"Missing full-model config or weights in checkpoint: {adapter_dir}"
                    )
                model_checkpoint_metadata = {
                    "checkpoint": str(Path(adapter_path).relative_to(run_dir)),
                    "model_config": "config.json",
                    "weight_files": weight_files,
                }
                print(json.dumps({"full_model_checkpoint_verified": model_checkpoint_metadata}),
                      flush=True)

        engine_model = (str(adapter_path) if adapter_path is not None and finetuning_mode == "full"
                        else model_name)
        engine_revision = None if engine_model != model_name else model_revision
        next_engine_key = (engine_model, engine_revision, wants_lora)
        if llm is None or engine_key != next_engine_key:
            if llm is not None:
                if hasattr(llm, "shutdown"):
                    llm.shutdown()
                del llm
                import gc
                import torch
                gc.collect()
                torch.cuda.empty_cache()
            llm = load_engine(engine_model, engine_revision, wants_lora)
            engine_key = next_engine_key

        # Full-finetuning checkpoints are loaded as the engine model above;
        # only PEFT adapter checkpoints should be passed as a LoRARequest.
        lora_request = (
            LoRARequest(f"gsm8k-{label}", step + 1, adapter_path)
            if wants_lora else None
        )
        outputs = llm.generate(
            prompts,
            sampling_params,
            use_tqdm=True,
            lora_request=lora_request,
        )
        records = []
        item_correct = [[] for _ in rows]
        failure_counts = {}
        length_count = 0
        with gzip.open(output_dir / f"{label}-step-{step}.jsonl.gz", "wt",
                       encoding="utf-8", compresslevel=3) as stream:
            for (row_index, sample_index), output in zip(jobs, outputs, strict=True):
                row = rows[row_index]
                result = output.outputs[0]
                answer_box = last_boxed(result.text)
                predicted = parse_number(answer_box)
                reference = Fraction(row["answer"])
                correct = predicted == reference
                finish_reason = result.finish_reason or "stop"
                failure = (None if correct else
                           "cut_at_max_tokens" if finish_reason == "length" else
                           "no_answer_finished" if answer_box is None else "wrong_answer")
                if failure:
                    failure_counts[failure] = failure_counts.get(failure, 0) + 1
                length_count += finish_reason == "length"
                item_correct[row_index].append(float(correct))
                record = {
                    "key": row["key"],
                    "id": row["id"],
                    "sample": sample_index,
                    "question": row["question"],
                    "prompt": row["message"],
                    "answer": row["answer"],
                    "text": result.text,
                    "n_tokens": len(result.token_ids),
                    "finish_reason": finish_reason,
                    "graded": True,
                    "extracted": answer_box,
                    "correct": correct,
                    "failure": failure,
                }
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                records.append(record)

        per_item = [statistics.fmean(scores) for scores in item_correct]
        accuracy = statistics.fmean(per_item)
        standard_error = statistics.stdev(per_item) / math.sqrt(len(per_item))
        point_result = {
            "point": label,
            "requested_epoch": epoch,
            "global_step": step,
            "checkpoint": "base" if adapter_path is None else str(Path(adapter_path).relative_to(run_dir)),
            "n_examples": len(rows),
            "n_generations": len(records),
            "accuracy": accuracy,
            "accuracy_pct": round(accuracy * 100, 2),
            "accuracy_standard_error_pct": round(standard_error * 100, 2),
            "ci95_pct": round(1.96 * standard_error * 100, 2),
            "mean_tokens": round(statistics.fmean(record["n_tokens"] for record in records), 1),
            "cut_share": round(length_count / len(records), 4),
            "failures": dict(sorted(failure_counts.items())),
            "adapter_metadata": adapter_metadata,
            "model_checkpoint_metadata": model_checkpoint_metadata,
            "protocol": protocol,
        }
        point_path.write_text(json.dumps(point_result, indent=2), encoding="utf-8")
        matrix["points"].append(point_result)
        volume.commit()
        print(json.dumps({"phase": "generation", "point": label,
                          "accuracy_pct": point_result["accuracy_pct"],
                          "ci95_pct": point_result["ci95_pct"],
                          "n_generations": point_result["n_generations"],
                          "cut_share": point_result["cut_share"]}), flush=True)

    matrix_path = output_dir / "evaluation_matrix.json"
    matrix_path.write_text(json.dumps(matrix, indent=2), encoding="utf-8")
    volume.commit()
    return matrix
