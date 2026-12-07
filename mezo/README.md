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

| Config | Task | Parameters | Budget |
|---|---|---|---|
| `configs/gsm8k_smoke.json` | gsm8k (16 rows, 4 dev rows, 2 steps) | LoRA r8 | $0.30 |
| `configs/gsm8k.json` | gsm8k | LoRA r8 on q/v | $12 |
| `configs/gsm8k_full.json` | gsm8k | full, lr 1e-6, eps 1e-3, batch 16 | $5 |
| `configs/ifeval.json` | ifeval (SmolTalk smol-constraints) | LoRA r8 on q/v, 1 epoch | $10 |
| `configs/ifeval_full.json` | ifeval | full, lr 1e-6, eps 1e-3, batch 16, 1 epoch | $6 |

The full-parameter settings follow the MeZO paper's full-parameter OPT grid.
[MeZO paper, Table 16](https://papers.nips.cc/paper_files/paper/2023/file/a627810151be4d13f907ac898ff7e948-Paper-Conference.pdf#page=27)

- **`data`:** `task` names a shared practice pool. `split: "train1k"` trains on shared's pinned subset (at most
  1,000 items per task, the same rows LoRA uses with that setting); the default is the full `train` split.
  Optional `limit` trains on a seeded subset, and
  `fail_on_overlength` errors instead of skipping rows longer than `training.max_length`.
- **Validation:** `dev_loss: true` (the default) records loss on the dev split at every checkpoint. `dev_limit` uses
  only the first N dev rows, for smoke tests.
- **Model:** `model` must be the shared protocol's Qwen3-0.6B revision.
- **Training:** `training.epochs` passes over shuffled minibatches; `training.max_steps` adds a step limit.

## Preview and launch

```sh
(cd ../shared && uv sync && uv run python -m weightspace_bench.data build)   # once; hash-checked
pip install -e .
python qwen_mezo_app.py configs/gsm8k_smoke.json                # validate and print the cost plan
python qwen_mezo_app.py configs/gsm8k_smoke.json --launch --detach
python qwen_mezo_app.py configs/gsm8k_full.json --gpu B200 --launch --detach
```

The image build refuses to start if the shared data is missing or modified. The launcher prints the run ID and a
`modal volume get` command for the results.

## Scoring checkpoints

Each run saves a checkpoint at every `eval_every_usd` of adaptation compute and at the end:
`<run>/step-NNNNNNN/adapter` (LoRA) or `<run>/step-NNNNNNN/model` (full). Score them with the shared evaluator:

```sh
cd ../shared
# tuning / checkpoint selection: the dev split
uv run modal run -m weightspace_bench.evaluate --sets gsm8k_dev --checkpoint full:kavish-mezo-results/<run>/step-0001234/model
# final numbers: held-out sets, paired against the base model
uv run modal run -m weightspace_bench.evaluate --checkpoint full:kavish-mezo-results/<run>/step-0001234/model
```

For LoRA runs, use `peft:kavish-mezo-results/<run>/step-…/adapter`.

## Cost curve and run outputs

- **`curve.csv`:** one row per checkpoint and metric, with the dev loss and its change from step 0.
- **Costs:** `adaptation_usd` is the measured time spent on MeZO updates, priced at the worker's GPU, CPU and memory
  rates (step 0 costs nothing). `worker_usd_before_eval` and `worker_usd_after_eval` add setup and evaluation time.
- **Budget:** the run checks all in-function time against the worker budget. Its Modal timeout allows for startup and
  scale-down, and it reserves time for a final evaluation based on how long the previous one took.

The estimates use Modal Function list rates. The Modal bill can also include image builds, storage, network and
credits. Use the app ID and the `mezo-run` billing tag to reconcile with Modal's usage data. Each launch has its own
budget, so repeated launches spend more of the workspace budget.
[Modal pricing](https://modal.com/pricing)

```sh
modal billing report --for "this month" --tag-names mezo-run --show-resources
```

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
