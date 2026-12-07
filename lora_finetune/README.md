# Qwen3 LoRA experiments on Modal

Modal-based LoRA fine-tuning (and full fine-tuning) for Qwen3-0.6B. `uv` manages the local CLI environment. Modal
runs training on H100s and stores checkpoints in the `weightspace-lora-artifacts` Volume.

**Data and scoring live in [`../shared`](../shared/README.md).** This folder only trains:
- **Data:** it trains on the `train` split of a shared practice pool (`gsm8k`, `ifeval` or `concise`) and tracks
  validation loss on that pool's `dev` split.
- **Scoring:** checkpoints are scored with the shared evaluator, the same protocol as every other technique.
- **No other path:** nothing here downloads datasets or computes benchmark scores.

## Start here

```bash
(cd ../shared && uv sync && uv run python -m weightspace_bench.data build)   # once; hash-checked
uv sync
uv run modal setup
export WANDB_API_KEY='your-wandb-api-key'
uv run modal deploy train.py     # refuses to deploy if the shared data is missing or modified
```

Submit a training job with a versioned run ID:

```bash
uv run python launch_train.py --config configs/train/ifeval.yaml --run-id qwen3-06b-ifeval-r01
```

The submission returns once the job is queued, and the job keeps running if the terminal closes. W&B logging is on
by default. Run artifacts and checkpoints live on the Volume under `runs/<run-id>/` (`trainer/checkpoint-*`, `final/`).

## Configs (`configs/train/`)

Each config names its data with `task:` (`gsm8k`, `ifeval` or `concise`). Rows, prompt format and the train/dev split
all come from `shared/`.
- **Validation loss:** `diagnostic_eval_validation: true` computes loss on the dev split every
  `diagnostic_eval_steps` (and at start with `diagnostic_eval_at_start`). Dev items are never trained on.
- **Fixed training subset:** `train_split: train1k` trains on shared's pinned subset (at most 1,000 items per task),
  the same rows MeZO uses with that setting. `configs/train/superglue_1k.yaml` uses it for all six SuperGLUE tasks.
- **Subsampling:** `train_limit: N` trains on a seeded random N of the train split.
- **GSM8K dev split:** it's the same 500 items as the earlier `dataset_hparam_validation_size: 500` slice (seed 182),
  so tuning results from that slice still hold.

## Scoring checkpoints

Use the shared evaluator:

```bash
cd ../shared
# tuning / checkpoint selection: the dev split
uv run modal run -m weightspace_bench.evaluate --sets gsm8k_dev --checkpoint peft:weightspace-lora-artifacts/runs/<run-id>/trainer/checkpoint-500
# final numbers: held-out sets, paired against the base model
uv run modal run -m weightspace_bench.evaluate --checkpoint peft:weightspace-lora-artifacts/runs/<run-id>/final
```

For full fine-tuning runs (`finetuning_mode: full`), use `full:` instead of `peft:`.

## Earlier results

[RESULTS.md](RESULTS.md) records runs from before the shared data and evaluator. Its GSM8K numbers used the protocol
now in `shared/`. Its IFEval and TriviaQA numbers came from lm-eval with greedy decoding and different prompts, so
they aren't comparable with shared-evaluator numbers.
