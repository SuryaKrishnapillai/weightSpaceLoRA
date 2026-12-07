# Qwen3 LoRA experiments on Modal

Modal-based LoRA fine-tuning (and full fine-tuning) for Qwen3-0.6B. `uv` manages the local CLI environment. Modal
runs training on H100s and stores checkpoints and generated RFT data in the `weightspace-lora-runs` Volume.

**Data and scoring live in [`../shared`](../shared/README.md).** This folder only trains:
- **Data:** it trains on the `train` split of a shared practice pool (`gsm8k`, `ifeval` or `concise`) and tracks
  validation loss on that pool's `dev` split.
- **Scoring:** checkpoints are scored with the shared evaluator, the same protocol as every other technique.
- **No other path:** nothing here downloads datasets or computes benchmark scores.

## Start here

```bash
(cd ../shared && uv sync && uv run python -m weightspace_bench.data build)   # once; hash-checked
(cd ../shared && uv run modal deploy --env main -m weightspace_bench.evaluate) # once; required for automatic dev scoring
uv sync
uv run modal setup
export WANDB_API_KEY='your-wandb-api-key'
uv run modal secret create --env main wandb WANDB_API_KEY="$WANDB_API_KEY"  # once; secret stays in Modal
uv run modal deploy --env main train.py     # refuses to deploy if shared data is missing or modified
uv run modal run --env main train.py       # CPU-only check that Modal can authenticate to W&B
```

Launch one run per learning rate in the config's grid:

```bash
uv run python launch_train.py --config configs/train/rte.yaml --sweep          # or --learning-rate 1e-4
```

The submission returns once the jobs are queued, and they keep running if the terminal closes; each is killed after
two hours. W&B logging is on by default; pass `--no-wandb` to disable it. Run IDs are `<task>-lora-lr<lr>`; checkpoints live on the
Volume under `runs/<run-id>/trainer/checkpoint-<step>`, listed with their adaptation cost in `checkpoints.json`.

The H100 batch-size profile selected batch 16 at sequence length 1,536 with rank 128 / alpha 64, leaving more than
10% memory headroom. All current training configs use batch 16.

## Rejection fine-tuning (RFT)

Generate accepted completions once from the base policy, then reuse that JSONL across all three learning rates. The
generator grades against the shared task grader and writes both the data and its source hashes/cost metadata to the
same Volume as training. Wait for generation to finish before submitting the RFT sweep.

```bash
uv run modal deploy rejection.py
uv run python launch_rejection.py --benchmark gsm8k --generation-run-id qwen3-06b-gsm8k-rft-data-v1
uv run python launch_train.py --config configs/train/gsm8k.yaml --sweep --suffix rft \
  --dataset-artifact runs/qwen3-06b-gsm8k-rft-data-v1/rejection/gsm8k/accepted.jsonl
```

Use `--benchmark ifeval`, `triviaqa`, or an individual SuperGLUE task (`boolq`, `cb`, `copa`, `rte`, `wic`, `wsc`)
to generate that task's data. RFT training refuses mismatched task/data hashes and records generation cost separately
from training cost and as part of total compute cost.

## Configs (`configs/train/`)

One config per task (`gsm8k`, `ifeval`, `concise`, `boolq`, `rte`), all following the training protocol in
[`../shared/README.md`](../shared/README.md#training-protocol-lora-and-mezo): rank 128 / alpha 64 on every attention
and MLP projection, batch 16, `learning_rates: [3e-5, 1e-4, 3e-4]`, 2,000 steps with adapters saved at
`checkpoint_steps: [125, 250, 500, 1000, 2000]`; when training ends the job spawns one dev-set evaluation of all of
them (`dev_evaluation.json`). Dev loss is logged every `diagnostic_eval_steps`. Rows, prompt format and the train/dev split all come from `shared/`.
- **Other options:** `train_split: train1k` trains on shared's pinned subset (at most 1,000 items per task);
  `train_limit: N` trains on a seeded random N of the train split.
- **GSM8K dev split:** it's the same 500 items as the earlier `dataset_hparam_validation_size: 500` slice (seed 182).

## Scoring checkpoints

Pick the reported checkpoint with `weightspace_bench.selection` (dev score over every learning rate and checkpoint,
then the test set once). To score a single checkpoint by hand, use the shared evaluator:

```bash
cd ../shared
# tuning / checkpoint selection: the dev split
uv run modal run -m weightspace_bench.evaluate --sets gsm8k_dev --checkpoint peft:weightspace-lora-runs/runs/<run-id>/trainer/checkpoint-500
# final numbers: held-out sets, paired against the base model
uv run modal run -m weightspace_bench.evaluate --checkpoint peft:weightspace-lora-runs/runs/<run-id>/final
```

For full fine-tuning runs (`finetuning_mode: full`), use `full:` instead of `peft:`.

## Earlier results

[RESULTS.md](RESULTS.md) records runs from before the shared data and evaluator. Its GSM8K numbers used the protocol
now in `shared/`. Its IFEval and TriviaQA numbers came from lm-eval with greedy decoding and different prompts, so
they aren't comparable with shared-evaluator numbers.
