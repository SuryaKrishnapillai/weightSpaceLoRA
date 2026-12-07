"""Generate task-graded rejection-SFT examples from the shared practice training splits."""
import hashlib
import json
from pathlib import Path

import modal

ROOT = Path(__file__).parent
SHARED = ROOT.parent / "shared"
SHARED_PACKAGE = SHARED / "weightspace_bench"
SHARED_DATA = SHARED / "data"
PRACTICE_DATA = SHARED_DATA / "local" / "practice"
VOLUME_NAME = "weightspace-lora-runs"
MOUNT = "/artifacts"
BENCHMARK_TASKS = {
    "gsm8k": ["gsm8k"],
    "ifeval": ["ifeval"],
    "triviaqa": ["concise"],
    # SuperGLUE's constituent tasks are separate training/evaluation runs.
    **{task: [task] for task in ("boolq", "cb", "copa", "rte", "wic", "wsc")},
}
IFEVAL_GRADER = ("instruction_following_eval @ git+https://github.com/josejg/instruction_following_eval"
                 "@0c495b2f95155e8b10acb919ae283bfb4d5be6e2")

if modal.is_local():
    import sys

    sys.path.insert(0, str(SHARED))
    from weightspace_bench.data import verify

    _problems = verify(files=[f"practice/{t}.jsonl" for t in ("gsm8k", "ifeval", "concise",
                                                                 "boolq", "cb", "copa", "rte", "wic", "wsc")])
    if _problems:
        raise SystemExit("shared practice data is not ready; build it from ../shared first:\n  "
                         + "\n  ".join(_problems))

app = modal.App("weightspace-lora-rejection")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.11")
    .apt_install("git")
    .pip_install(
        "vllm==0.33.0",
        "transformers>=5.16.1,<5.21",
        "datasets==3.6.0",
        "nltk==3.10.4",
        "langdetect==1.0.9",
        "immutabledict",
        IFEVAL_GRADER,
    )
    .run_commands("python -m nltk.downloader -d /opt/nltk_data punkt punkt_tab")
    .env({"NLTK_DATA": "/opt/nltk_data"})
    .add_local_dir(str(SHARED_PACKAGE), remote_path="/root/weightspace_bench")
    .add_local_file(str(SHARED_DATA / "manifest.json"), remote_path="/root/data/manifest.json")
    .add_local_dir(str(PRACTICE_DATA), remote_path="/root/data/local/practice")
)


@app.function(
    image=image,
    gpu="H100!",
    cpu=4,
    memory=16384,
    volumes={MOUNT: volume},
    timeout=4 * 60 * 60,
    max_containers=1,
)
def generate_rejection_data(config: dict, generation_run_id: str):
    import random
    import time

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    from weightspace_bench.data import manifest, split, user_message
    from weightspace_bench.tasks import get_task

    started = time.monotonic()
    benchmark = config["benchmark"]
    if benchmark not in BENCHMARK_TASKS:
        raise ValueError(f"benchmark must be one of {sorted(BENCHMARK_TASKS)}")
    tasks = BENCHMARK_TASKS[benchmark]
    output_dir = Path(MOUNT) / "runs" / generation_run_id / "rejection" / benchmark
    output_dir.mkdir(parents=True, exist_ok=True)
    accepted_path = output_dir / "accepted.jsonl"
    metadata_path = output_dir / "generation_metadata.json"
    if any(path.exists() for path in (accepted_path, metadata_path)):
        raise FileExistsError(f"Refusing to overwrite rejection artifacts in {output_dir}")

    # Shared train split excludes both official held-out data and the common dev reservation.
    eligible = [(task, row) for task in tasks for row in split(task, "train")]
    requested_count = config.get("source_question_count", "all")
    if requested_count == "all":
        selected = eligible
    else:
        count = int(requested_count)
        if count < 1 or count > len(eligible):
            raise ValueError(f"source_question_count must be 1..{len(eligible)} or 'all'")
        order = list(range(len(eligible)))
        random.Random(int(config["seed"])).shuffle(order)
        selected = [eligible[index] for index in order[:count]]

    model_name = config["model"]
    revision = config.get("model_revision")
    task_cards = {task: get_task(task) for task in tasks}
    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
    rendered_prompts = [tokenizer.apply_chat_template(
        [{"role": "user", "content": user_message(task_name, row)}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    ) for task_name, row in selected]
    llm = LLM(
        model=model_name,
        revision=revision,
        tokenizer=model_name,
        tokenizer_revision=revision,
        dtype="bfloat16",
        max_model_len=int(config.get("max_model_len", 8192)),
        gpu_memory_utilization=float(config.get("gpu_memory_utilization", 0.55)),
        enable_prefix_caching=False,
    )
    sampling = {
        "n": int(config.get("samples_per_question", 2)),
        "temperature": float(config["temperature"]),
        "top_p": float(config["top_p"]),
        "top_k": int(config["top_k"]),
    }

    accepted_count = 0
    correct_count = 0
    overlength_correct_count = 0
    sampled_count = 0
    batch_size = int(config.get("inference_batch_size", 32))
    max_new_tokens = config.get("max_new_tokens", {})
    if isinstance(max_new_tokens, int):
        max_new_tokens = {task: max_new_tokens for task in tasks}
    defaults = {"gsm8k": 1024, "ifeval": 2048, "concise": 64,
                **{task: 256 for task in tasks if task not in ("gsm8k", "ifeval", "concise")}}
    with accepted_path.open("w", encoding="utf-8") as accepted_stream:
        for start in range(0, len(selected), batch_size):
            end = min(start + batch_size, len(selected))
            params = [
                SamplingParams(
                    **sampling,
                    max_tokens=int(max_new_tokens.get(task_name, defaults[task_name])),
                    seed=int(hashlib.sha256(
                        f"{generation_run_id}/{task_name}/{row['id']}".encode()
                    ).hexdigest()[:8], 16),
                )
                for task_name, row in selected[start:end]
            ]
            outputs = llm.generate(rendered_prompts[start:end], params, use_tqdm=False)
            for offset, request_output in enumerate(outputs):
                task_name, row = selected[start + offset]
                task_card = task_cards[task_name]
                accepted_for_prompt = []
                for sample_index, result in enumerate(request_output.outputs):
                    verdict = task_card.grade(row, result.text, result.finish_reason or "stop",
                                              len(result.token_ids))
                    is_accepted = task_card.metrics(verdict).get(task_card.primary, 0.0) >= 1.0
                    sampled_count += 1
                    correct_count += int(is_accepted)
                    if is_accepted:
                        completion = result.text
                        eos = tokenizer.eos_token or ""
                        if eos and not completion.endswith(eos):
                            completion += eos
                        train_length = len(tokenizer(rendered_prompts[start + offset] + completion)["input_ids"])
                        max_train_length = int(config["max_train_seq_length"][task_name])
                        if train_length > max_train_length:
                            overlength_correct_count += 1
                            continue
                        accepted_for_prompt.append((sample_index, result.text))

                # Keep no more than one response per question so easy prompts do not dominate SFT.
                if accepted_for_prompt:
                    sample_index, response = accepted_for_prompt[0]
                    accepted_stream.write(json.dumps({
                        "messages": [
                            {"role": "user", "content": user_message(task_name, row)},
                            {"role": "assistant", "content": response},
                        ],
                        "task": task_name,
                        "source_id": row["id"],
                        "selected_sample": sample_index,
                    }, ensure_ascii=False) + "\n")
                    accepted_count += 1

            if end % 1024 == 0 or end == len(selected):
                accepted_stream.flush()
                volume.commit()
            print(json.dumps({
                "phase": "rejection_sampling",
                "processed_questions": end,
                "total_questions": len(selected),
                "accepted_questions": accepted_count,
                "correct_samples": correct_count,
                "sampled_completions": sampled_count,
            }), flush=True)

    elapsed = time.monotonic() - started
    rates = config["cost_rates"]
    cpu_count = int(config.get("cpu", 4))
    memory_gib = float(config.get("memory", 16384)) / 1024
    estimated_usd = elapsed * (
        float(rates["gpu"]) + float(rates["cpu_core"]) * cpu_count
        + float(rates["memory_gib"]) * memory_gib
    )
    data_manifest = manifest()
    accepted_sha256 = hashlib.sha256(accepted_path.read_bytes()).hexdigest()
    practice_hashes = {task: data_manifest["files"][f"practice/{task}.jsonl"]["sha256"] for task in tasks}
    dev_splits = {task: data_manifest["dev"][task] for task in tasks}
    metadata = {
        "benchmark": benchmark,
        "tasks": tasks,
        "generation_run_id": generation_run_id,
        "policy": "base",
        "model": model_name,
        "model_revision": revision,
        "dataset": "shared practice train splits",
        "practice_sha256_by_task": practice_hashes,
        "dev_split_by_task": dev_splits,
        "questions": len(selected),
        "samples_per_question": sampling["n"],
        "sampled_completions": sampled_count,
        "correct_completions": correct_count,
        "correct_completions_exceeding_train_length": overlength_correct_count,
        "accepted_unique_questions": accepted_count,
        "accepted_dataset_sha256": accepted_sha256,
        "accepted_fraction": accepted_count / max(1, len(selected)),
        "correct_sample_fraction": correct_count / max(1, sampled_count),
        "sampling": sampling,
        "max_train_seq_length_by_task": {task: int(config["max_train_seq_length"][task]) for task in tasks},
        "grader": "shared benchmark task grader; accepted only when the shared primary metric is 1",
        "runtime_seconds": round(elapsed, 3),
        "estimated_compute_usd": round(estimated_usd, 6),
        "resources": {"gpu": "H100!", "cpu": cpu_count, "memory_gib": memory_gib},
        "cost_rates": rates,
        "cost_includes_evaluation": False,
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    minimum = int(config.get("minimum_accepted_questions", 1))
    if accepted_count < minimum:
        raise RuntimeError(
            f"Only {accepted_count} correct unique prompts; expected at least {minimum}. "
            f"Artifacts are preserved in {output_dir}."
        )
    return {
        "generation_run_id": generation_run_id,
        "accepted_dataset": str(accepted_path.relative_to(Path(MOUNT))),
        "accepted_questions": accepted_count,
        "accepted_fraction": metadata["accepted_fraction"],
        "estimated_compute_usd": metadata["estimated_compute_usd"],
    }
