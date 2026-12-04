# Qwen3 LoRA experiments on Modal

Modal-based LoRA fine-tuning for Qwen3-0.6B. `uv` manages the local CLI environment; Modal runs training and evaluation on H100s and stores run artifacts in the `weightspace-lora-artifacts` Volume. Experiment results and current conclusions are consolidated in [RESULTS.md](RESULTS.md).

## Start here

```bash
uv sync
uv run modal setup
export WANDB_API_KEY='your-wandb-api-key'
uv run modal deploy train.py
uv run modal deploy evaluate.py
uv run modal deploy gsm8k_eval.py
```

Submit a training job with a versioned run ID:

```bash
uv run python launch_train.py --config configs/train/smoltalk_ifeval.yaml --run-id qwen3-06b-smol-constraints-ifeval-v2-r01
```

Training submission returns after enqueueing; the Modal job continues if the local terminal closes. W&B is enabled by default. Evaluation is a separate job and does not count toward the training spend ledger.

## Configs

- `configs/train/`: LoRA training jobs for GSM8K, SmolTalk/IFEval, and TriviaQA.
- `configs/eval/`: standalone evaluation jobs, including IFEval, TriviaQA, and matched GSM8K evaluation.

`evaluate.py` provides held-out token metrics and lm-eval generation metrics for tasks such as IFEval and TriviaQA. `gsm8k_eval.py` implements the matched GSM8K generation protocol; keep it for results compared with the paper because its prompt, sampling, and boxed-answer grader differ from the generic lm-eval task. One launcher, `launch_eval.py`, routes to the correct deployed evaluator based on the config's `evaluator` field. For matched GSM8K evaluation, use `configs/eval/gsm8k_matched_eval.yaml` or `configs/eval/gsm8k_lora_low_lr.yaml`. Artifacts, checkpoints, logs, and evaluation outputs live on the Modal Volume under `runs/<run-id>/`; download them only when local analysis is needed.

For example, after a GSM8K training run finishes:

```bash
uv run python launch_eval.py --config configs/eval/gsm8k_matched_eval.yaml --run-id qwen3-06b-gsm8k-v2-r01
```

The low-LR LoRA evaluation config selects its early checkpoints and fixes the generation protocol without changing the training job.
