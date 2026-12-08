# MeZO results (studies `mezo-<task>-final`, 2026-12-07)

Full-parameter MeZO on Qwen3-0.6B for GSM8K, IFEval, TriviaQA compaction (`concise`), BoolQ and RTE, run under the
shared training protocol (`shared/README.md`, "Training protocol").

- **Grid:** 3 runs per task, one for each (learning rate, ε) pair: (1e-6, 1e-3), (1e-7, 1e-3), (1e-7, 3e-4).
- **Training:** each run trains for exactly 2,000 updates at batch 16.
- **Checkpoints:** saved at 125, 250, 500, 1,000 and 2,000 steps; each is scored on the task's dev split.
- **Selection:** the best (run, checkpoint) on dev is picked, with ties going to the earlier step. That pick is
  then scored once on the test sets and on MMLU.
- **Code and hardware:** every job ran commit `81eecf3` on one H100 80GB HBM3.
- **Evaluation:** bf16 vLLM, protocol `astra-v1`.

Regenerate the CSVs with `uv run python analysis/mezo_tables.py` from `shared/`.

## Tables

All scores are fractions (0–1) except `*_pp`, which are percentage points. `*_se` is one standard error, clustered
by item. Deltas are paired against the base model on the same items and sample seeds.

| File | One row per | What it has |
|---|---|---|
| [tasks.csv](tasks.csv) | task | Selected run and step, dev score of the pick vs base, and the study's total cost |
| [selected.csv](selected.csv) | (task, eval set, metric) for the pick | Test results (`role=test`) and MMLU forgetting (`role=forgetting`), base vs MeZO, paired change, answer lengths, evaluation cost |
| [checkpoints.csv](checkpoints.csv) | checkpoint (75 + 5 base rows) | Learning rate, ε, step, examples seen, time and cost to reach the checkpoint, dev score and change vs base, dev loss, dev evaluation cost, whether selected |
| [runs.csv](runs.csv) | run (15) | Steps, stop reason, training and whole-job seconds and cost, total dev evaluation cost, best dev score, GPU |

### Time and cost columns

| Column | Meaning |
|---|---|
| `wall_seconds` | Seconds from the start of the training job to this checkpoint. Includes model loading, dev-loss passes and checkpoint saves. |
| `adaptation_seconds`, `adaptation_usd` | Optimizer steps only, up to this checkpoint (or the whole run in `runs.csv`). |
| `worker_usd` | The whole training job up to this point, at H100 list price. |
| `validation_usd` | Cost of scoring the checkpoint on dev. The first checkpoint scored in a call also carries the evaluator's startup cost. |
| `training_*_all_runs`, `validation_usd_all_checkpoints` (`tasks.csv`) | What the method spent to produce its pick: all 3 runs and all 15 dev evaluations. |
| `test_usd`, `eval_usd` | Cost of the test and MMLU evaluations. These are not part of the method's cost. |

MMLU uses all 14,042 test questions, 1 sample each, with at most 1,024 tokens. It is scored only on the 5 selected
checkpoints. WSP's forgetting check uses the same setting.

## Files

| Path | Contents |
|---|---|
| `runs/<run id>/run.json` | Effective config, Modal call ID, code version |
| `runs/<run id>/training.jsonl` | Every step: both perturbed losses, projected gradient, step seconds, cumulative seconds and cost |
| `runs/<run id>/points.json`, `curve.csv` | Dev loss every 125 steps, with time and cost |
| `runs/<run id>/dev_evaluation.json`, `status.json` | Checkpoint times and costs, stop reason, dev evaluation call |
| `runs/<run id>/training_data.json`, `dev_data.json`, `model.json` | Data hashes and split IDs, parameter counts |
| `../studies/mezo-<task>-final.json` | Selection study: every candidate's dev result, the pick, the test result, cost totals |
| `../full_weightspace-mezo-runs_<run id>_step-<step>_model/<set>.json` | Evaluator summaries: `<task>_dev` for every checkpoint; test sets and `mmlu` for the picks |
| `../base-astra-v1/<set>.json` | Base model on every dev, test and MMLU set |

Not in git:
- Per-response records (`*.jsonl.gz`) are on the `weightspace-eval-results` Modal volume, under
  `runs/<out>/`.
- Model weights are on `weightspace-mezo-runs`, under `<run id>/step-<step>/model`.
