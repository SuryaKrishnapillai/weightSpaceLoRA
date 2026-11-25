# Qwen3 LoRA experiments on Modal

Small reusable SFT and evaluation jobs for Qwen3-0.6B. Training and evaluation are separate Modal functions: training writes checkpoints and a training-only cost ledger; evaluation reads a selected checkpoint and never updates that ledger.

## First run

Install `uv` if needed, then sync the project environment and authenticate once:

```powershell
uv sync
uv run modal setup
```

`pyproject.toml` is the source for local tooling dependencies (`modal`, PyYAML, and matplotlib). `.python-version` selects Python 3.11, and `uv sync` creates `.venv` and a `uv.lock` on first use. Commit the generated lockfile so subsequent machines install the same local CLI/tool versions. The Modal training and evaluation containers remain separate remote environments built from the package lists in `train.py` and `evaluate.py`.

Deploy the training app once. If using W&B, set `WANDB_API_KEY` before deployment so Modal attaches it as a Secret. Deployment persists the app but does not allocate an H100. Then submit jobs to the deployed function using `launch_train.py`. It prints the run ID and Modal call ID, then exits; the job continues after Git Bash closes. Follow live logs in the Modal dashboard. W&B logs loss and learning rate every 10 steps; resumed runs continue the same W&B run ID.

```bash
export WANDB_API_KEY='your-wandb-api-key'
uv run modal deploy train.py
uv run python launch_train.py --config configs/smoltalk_ifeval.yaml --run-id qwen3-06b-smol-constraints-ifeval-v2-r01 --wandb
```

To run without W&B, omit `--wandb` (and deploy without the W&B key):

```bash
uv run python launch_train.py --config configs/smoltalk_ifeval.yaml --run-id qwen3-06b-smol-constraints-ifeval-v2-r01
```

If a run is interrupted after a committed checkpoint, resume it using the same run ID and a checkpoint directory such as `checkpoint-200`:

```bash
uv run python launch_train.py --config configs/smoltalk_ifeval.yaml --run-id qwen3-06b-smol-constraints-ifeval-v2-r01 --resume-from-checkpoint checkpoint-200 --wandb
```

Deploy the evaluation app once, then submit the five-point evaluation matrix. It measures assistant-token loss on the dataset's held-out `test` split and IFEval strict/loose metrics for the base model and checkpoints nearest 0.5, 1, 1.5, and 2 epochs. The exact selected step is recorded for each point. Evaluation runs on a separate L4 function and does not add to the training-cost ledger; the final training-cost estimate is copied from that ledger into the result summary.

```bash
uv run modal deploy evaluate.py
uv run python launch_eval.py --config configs/smoltalk_ifeval.yaml --run-id qwen3-06b-smol-constraints-ifeval-v2-r01
```

Results are saved in the Modal Volume at `runs/<run-id>/evals/evaluation_matrix.json` and as one JSON file per point. If only the nearest regular 100-step checkpoint was saved, the actual step may be a little before or after the requested fractional epoch.

The first command downloads the configured dataset/model inside the remote container. Artifacts are stored in the `weightspace-lora-artifacts` Modal Volume under `runs/<run-id>/`. Download or inspect them with `modal volume ls weightspace-lora-artifacts runs/` and `modal volume get ...`.

The defaults use one H100 for training, a per-device batch size of 16, and gradient accumulation of 1 (effective batch size 16). The SFT defaults are LR `3e-4`, cosine schedule, two epochs, 2,048-token max length, assistant-only loss, LoRA rank 64 / alpha 32 / dropout 0, targeting attention and MLP projections. The learning rate follows the SmolTalk card's published SmolLM2 recipe; model and LoRA differences mean it remains a starting value, not a proven optimum for Qwen3-0.6B. Evaluation uses one H100 with batch size 16. It runs held-out validation for all five checkpoints first and writes the metrics to Modal logs and the artifact volume before beginning IFEval generation. The SmolTalk `smol-constraints` subset is used because its dataset card says it was decontaminated against IFEval. Switching to `all` or another subset is supported but weakens that stated contamination protection. IFEval is evaluated with the `lm-evaluation-harness` `ifeval` task; its harness outputs include prompt-level and instruction-level strict/loose accuracy. Keep the same harness version and generation settings across runs.

## Spend vs. performance

Each training run writes `training_cost.jsonl` and `training_cost.csv`. Records are emitted at logging steps and checkpoints and include cumulative elapsed training-container seconds, cumulative estimated Modal compute dollars, optimizer step, and loss. At the configured rates, the estimate is about $4.26/hour total: H100 is $0.001097/second (about $3.95/hour), plus CPU and memory. Rates are in `configs/smoltalk_ifeval.yaml`; update them when Modal pricing changes. `H100!` requests an H100 without Modal's automatic upgrade to H200, making the hardware choice stable for comparisons. This estimate covers the function lifetime after startup, including checkpoint work, and is not invoice-level billing. Modal's dashboard remains authoritative. Dataset preprocessing, image build/pull, and other one-time/platform charges are not attributed. Eval uses its own L4 function and does not write training-cost records; its billed cost is deliberately excluded from the x-axis.

Checkpoints are written every 100 optimizer steps by default. Each checkpoint is committed to the Volume immediately so it survives container interruption. Set `save_steps`, `max_steps`, dataset subset, batch size, and sequence length in YAML or override supported options at invocation.

## Extending

Add a YAML config for a different model or dataset. Dataset rows may be chat `messages` or prompt/completion pairs; `dataset.py` normalizes both into the model chat template. Evaluation currently uses lm-evaluation-harness tasks and accepts any task name. Add an explicit `revision` for model and dataset snapshots when you need strict reproducibility.

LoRA target modules default to Qwen attention and MLP projections. Adapter checkpoints include the tokenizer and trainer state; evaluation loads the base model and selected adapter.
