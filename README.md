# Qwen3-0.6B MeZO

This pipeline measures a single MeZO fine-tuning run against its own untuned
baseline. The example uses GSM8K train for supervision and the official GSM8K
test split for evaluation. Both use the same pinned dataset revision. The
benchmark suite, training data, and LoRA settings are selected in JSON.

The IFEval pilot in `configs/ifeval.json` trains for one shuffled pass over
all 36,236 Smol-Constraints examples from SmolTalk's published train and test
splits, or until its $10 estimated worker budget is reached. SmolTalk's
authors report filtering 10-gram overlaps with IFEval. The run uses the
full 541-prompt IFEval benchmark for evaluation, with its four code-graded
metrics and a 1,280-token generation limit.
[SmolLM2 paper](https://openreview.net/pdf?id=3JiCl2A14H)
[IFEval harness task](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.13/lm_eval/tasks/ifeval/ifeval.yaml)

`configs/ifeval_holdout.json` runs one shuffled epoch on the 34,424 published
Smol-Constraints train rows. It records full IFEval and reference-answer
negative log likelihood and perplexity on all 1,812 published test rows.
It also reports the test metrics for prompts whose formatted tokens never
occur in training. Every metric is evaluated at baseline, at each $1 of
adaptation compute, and at the end of the epoch.

## Full-parameter Smol-Constraints run

`configs/ifeval_full.json` updates all Qwen parameters for one epoch using
the same pinned training split. It uses batch size 16, a constant learning
rate of `1e-6`, and a perturbation radius of `1e-3` from the MeZO paper's
full-parameter OPT grid. The A100 worker stores and perturbs weights in
float32 and permits faster float32 matrix multiplication with PyTorch's
`high` precision setting. The run saves full model weights and measures
held-out loss every $0.25 of adaptation compute and at the end of the epoch.
The generation evaluator loads these weights and runs the Smol-Constraints
checks and full IFEval at each saved point on A10-family GPUs.
[MeZO paper, Table 16](https://papers.nips.cc/paper_files/paper/2023/file/a627810151be4d13f907ac898ff7e948-Paper-Conference.pdf#page=27)

```sh
python qwen_mezo_app.py configs/ifeval_full.json --gpu A100-40GB --launch --detach
```

## Full-parameter GSM8K run

`configs/gsm8k_full.json` uses the same Qwen revision, full-parameter MeZO
settings, and seed as the full Smol-Constraints run. It shuffles the 7,473
official GSM8K training rows each epoch and stops at the $5 worker budget.
It saves weights after each $1 spent on updates and again at the final step.

```sh
python qwen_mezo_app.py configs/gsm8k_full.json --gpu B200 --launch --detach
python gsm8k_eval_app.py RUN_ID TRAINING_CALL_ID
```

Use the IDs printed by the first command. The second watches for published
checkpoints and launches separately metered vLLM evaluation on all 1,319
official test examples. It uses the harness's zero-shot chain-of-thought
task with greedy decoding, thinking mode disabled, and a 512-token limit.
The CSV includes both exact-match filters, the test completion loss, and
the estimated cost of each evaluation. The per-example rollouts are saved
alongside the CSV.

## Smol-Constraints generation accuracy

The post-run evaluator uses the saved baseline and LoRA checkpoints. It
matches each test prompt and reference answer to the published filtered
Argilla annotations, checks that the references pass, and grades generated
answers with the IFEval rules. Rows with incomplete grading arguments are
recorded in `coverage.json` and excluded from every checkpoint. The worker
writes graded responses and strict prompt and instruction accuracy for the
scored split and the unseen-prompt subset. vLLM generates responses in
bfloat16 with greedy decoding, the original chat template, and the original
token limit.

```sh
pip install -e '.[compute]'
curl -fL 'https://huggingface.co/datasets/argilla/ifeval-like-data/resolve/56505d1771e36fa5aa07aa9a1b39008fe60a8487/filtered/train-00000-of-00001.parquet' -o argilla-filtered.parquet
python smol_constraints_app.py results/RUN_ID argilla-filtered.parquet
python smol_constraints_app.py results/RUN_ID argilla-filtered.parquet --launch
```

The launcher prints the results volume path. It budgets up to $4.00 of Modal
worker compute for the evaluation and uses the original run's adaptation
costs for the curve. For a full-parameter run, the local launcher needs
`run.json`, `points.json`, and `holdout_data.json`. The workers read the
saved model weights directly from the Modal volume.

To evaluate train and test splits on existing full-weight checkpoints, use a
shared output ID for both commands. Loss scores every saved reference answer
with the training objective. Accuracy generates greedy answers and scores
rows with usable upstream annotations. Identical prompts share a generated
answer and each row is graded against its own annotation.

```sh
python smol_constraints_split_app.py results/RUN_ID split-eval --loss
python smol_constraints_split_app.py results/RUN_ID split-eval --accuracy --upstream argilla-filtered.parquet
```

## Preview and launch

Install the local CLI with Python 3.12 and preview the run:

```sh
pip install -e .
python qwen_mezo_app.py configs/gsm8k_smoke.json
python qwen_mezo_app.py configs/gsm8k.json
python qwen_mezo_app.py configs/ifeval.json
python qwen_mezo_app.py configs/ifeval_holdout.json
```

The preview validates the configuration and prints the resource and cost plan.
To launch a paid run, configure Modal with `modal setup`, check the workspace's
available budget, then pass `--launch`:

```sh
python qwen_mezo_app.py configs/gsm8k_smoke.json --launch --detach
```

The smoke config allows about $0.30 in scheduled worker compute, uses four
evaluation rows, and ends after two updates. The pilot config uses a $12
worker budget and $1 adaptation-compute intervals. Set an integer
`training.max_steps` to add a step limit. A baseline-only config keeps
`model`, `eval`, `seed`, and `budget_usd` and omits the training fields.
The launcher prints the Modal app and call IDs and a `modal volume get`
command for the results.

## Training and benchmark configuration

- Training uses two forward passes per step with the existing seed-replayed
  MeZO optimizer. PEFT initializes the LoRA adapter and freezes the base
  parameters. Both use float32. The objective averages next-token NLL over
  the completion and EOS tokens. The example trains on GSM8K rationales and
  formats targets to match the harness's zero-shot chain-of-thought task.
- Set `data.format` to `prompt_completion` to use a supervised Hugging Face
  dataset with configurable `prompt_field` and `completion_field`. Pick a
  training split and check its overlap with the evaluation examples. The
  training manifest records selected rows, overlength exclusions, and a hash
  of the examples used.
- Set `data.format` to `messages` for chat data. The last assistant turn is
  scored as the completion. Set `training.epochs` to iterate through shuffled
  minibatches without replacement within each pass.
- Set `eval.tasks` to lm-eval task or group names. For example, `ifeval` can
  measure instruction following and `mmlu` can measure knowledge retention.
  Pick evaluation splits and scoring with the team before running a comparison.
  `eval.dataset_revisions` can pin the dataset for an individual YAML task.
  `eval.limit` uses a consistent prefix per task for smoke tests.
- Every point uses the same chat template, few-shot seed, and greedy decoding
  settings. The example turns Qwen's thinking mode off and records both harness
  GSM8K exact-match filters. Checkpoints are evaluated in chronological order
  and example, prompt, and target hashes must match the baseline.

## Cost curve and run outputs

`curve.csv` has one row per checkpoint, benchmark, and metric, with scores
and deltas from baseline in the metric's original units. Use
`adaptation_usd` for the measured time spent on MeZO updates, priced at the
worker's GPU, CPU, and memory rates. Step zero has zero adaptation cost.
`worker_usd_before_eval` and `worker_usd_after_eval` include setup and
evaluation already performed. The run estimates all in-function time against the
worker budget and uses a Modal timeout that also makes an allowance for
startup and scale-down. It reserves time for a final evaluation based on how
long the preceding evaluation took.

The estimates use Modal Function list rates. The Modal bill can also reflect
image builds, storage, network, and credits. Use the app ID and the
`mezo-run` billing tag to reconcile with Modal's usage data. A budget is
per invocation, so repeated launches use additional workspace budget.
[Modal pricing](https://modal.com/pricing)

```sh
modal billing report --for "this month" --tag-names mezo-run --show-resources
```

`run.json` contains the configuration and cost plan. `status.json` shows
the number of updates and the last fully evaluated step. `training.jsonl`
stores the two perturbed losses per update. Each completed evaluation stores
the metrics and samples, and each tuned point also saves a PEFT adapter.
Completed points are committed to the results volume as they finish.

The code is under `mezo/`. `data.py` handles supervision,
`inference.py` loads the Transformers model and PEFT adapter,
`training.py` builds the loss and calls MeZO, and `evals.py` wraps lm-eval.
`runner.py` coordinates the run, with cost and output handling in
`cost.py` and `artifacts.py`.

## Tests

```sh
pip install -e '.[test]'
python -m pytest -q
```
