# Qwen3-0.6B MeZO

Zero-order (MeZO) fine-tuning of Qwen3-0.6B on Modal, with LoRA or full parameters.

**Data and scoring live in [`../shared`](../shared/README.md).** This folder only trains:
- **Data:** a run trains on the `train` split of a shared practice pool (`gsm8k`, `ifeval` or `concise`). Prompts and
  targets use the same format the evaluator scores, e.g. GSM8K answers end in `\boxed{n}`.
- **Validation:** each run tracks reference-answer loss on that pool's `dev` split, which is never trained on.
- **Scoring:** the saved checkpoints are scored with the shared evaluator, the same protocol as every other
  technique.
- **No other path:** nothing here downloads datasets or computes benchmark scores.

## Configs

Full-parameter MeZO only, under the training protocol in
[`../shared/README.md`](../shared/README.md#training-protocol-lora-and-mezo): fp32 weights (TF32 matmuls), batch 16,
constant step size, one H100.

Each `configs/<task>.json` carries a `grid` of (lr, eps) pairs; `--sweep` launches one run per pair: 2,000
updates, checkpoints at 125/250/500/1000/2000, then one dev-set evaluation of all of them. Tasks: `gsm8k`, `ifeval`, `concise`, `boolq`, `rte`. The pairs (1e-6, 1e-3), (1e-7, 1e-3) and (1e-7, 3e-4) come
from the MeZO paper's full-parameter grid; (1e-8, 1e-3) was dropped because it barely moves the model within 2,000
updates (RTE dev 56.7% after 250, vs 72-76% for the others), which also gives MeZO three runs per task like LoRA.
[MeZO paper, Table 16](https://papers.nips.cc/paper_files/paper/2023/file/a627810151be4d13f907ac898ff7e948-Paper-Conference.pdf#page=27)

- **`data`:** `task` names a shared practice pool; training uses its `train` split (`split: "train1k"` for the
  pinned subset). `fail_on_overlength` errors instead of skipping rows longer than `training.max_length`.
- **`eval_steps`, `checkpoint_steps`:** dev loss every `eval_steps` updates (and at step 0); weights saved at
  `checkpoint_steps` and the last update. When training ends the job spawns one evaluator call that scores every
  checkpoint on the dev set (`dev_evaluation.json` records it).
- **`budget_usd`:** sets the Modal timeout, which never exceeds two hours.
- **Model:** `model` must be the shared protocol's Qwen3-0.6B revision.

## Launch

```sh
(cd ../shared && uv sync && uv run python -m weightspace_bench.data build)   # once; hash-checked
uv sync
uv run modal deploy qwen_mezo_app.py                                         # once, and after changing mezo/
uv run python qwen_mezo_app.py configs/rte.json --sweep                       # preview every run and its cost plan
uv run python qwen_mezo_app.py configs/rte.json --sweep --launch              # one full run per grid pair
```

Launches spawn on the deployed app, so closing the terminal doesn't stop them. Pick the reported (pair, checkpoint) with `weightspace_bench.selection` (runs are `full:weightspace-mezo-runs/<run id>`).

## Cost curve and run outputs

- **`curve.csv`:** one row per checkpoint and metric, with the dev loss and its change from step 0.
- **Costs:** `adaptation_usd` is the measured time spent on MeZO updates, priced at the H100 worker's GPU, CPU and
  memory rates (step 0 costs nothing), the same definition lora_finetune uses. `worker_usd_before_eval` and
  `worker_usd_after_eval` add setup and evaluation time.
- **Budget:** the run checks all in-function time against the worker budget. Its Modal timeout allows for startup and
  scale-down, and it reserves time for a final evaluation based on how long the previous one took.

The estimates use Modal Function list rates. The Modal bill can also include image builds, storage, network and
credits. Each launch has its own budget, so repeated launches spend more of the workspace budget.
[Modal pricing](https://modal.com/pricing)

**Per-run files:**
- `run.json`: the configuration and cost plan.
- `status.json`: the number of updates and the last evaluated step.
- `training.jsonl`: the two perturbed losses of every update.
- `training_data.json` and `dev_data.json`: which shared rows were used, with hashes.
- `step-*/eval.json`: the dev loss at each checkpoint.

**Code:** it's under `mezo/`.
- `data.py` tokenizes the shared splits (`shared_data.py` links to `../shared`).
- `inference.py` loads the model and PEFT adapter.
- `training.py` builds the loss and calls the optimizer in `optimizer.py`.
- `evals.py` computes the dev loss.
- `runner.py` coordinates the run; `cost.py` and `artifacts.py` handle cost and outputs.

Results from before the shared data and evaluator (lm-eval greedy GSM8K and IFEval, and training on SmolTalk
train + test) aren't comparable with shared-evaluator numbers.

## Tests

```sh
pip install -e '.[compute,test]'
python -m pytest -q
```
