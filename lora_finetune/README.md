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

Launch one run per learning rate in the config's grid:

```bash
uv run python launch_train.py --config configs/train/rte.yaml --sweep          # or --learning-rate 1e-4
```

The submission returns once the jobs are queued, and they keep running if the terminal closes; each is killed after
two hours. W&B logging is off unless you pass `--wandb`. Run IDs are `<task>-lora-lr<lr>`; checkpoints live on the
Volume under `runs/<run-id>/trainer/checkpoint-<step>`, listed with their adaptation cost in `checkpoints.json`.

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
uv run modal run -m weightspace_bench.evaluate --sets gsm8k_dev --checkpoint peft:weightspace-lora-artifacts/runs/<run-id>/trainer/checkpoint-500
# final numbers: held-out sets, paired against the base model
uv run modal run -m weightspace_bench.evaluate --checkpoint peft:weightspace-lora-artifacts/runs/<run-id>/final
```

For full fine-tuning runs (`finetuning_mode: full`), use `full:` instead of `peft:`.

## Earlier results

[RESULTS.md](RESULTS.md) records runs from before the shared data and evaluator. Its GSM8K numbers used the protocol
now in `shared/`. Its IFEval and TriviaQA numbers came from lm-eval with greedy decoding and different prompts, so
they aren't comparable with shared-evaluator numbers.
