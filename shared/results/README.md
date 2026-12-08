# LoRA experiment registry

`experiment_metadata.json` is the central record for the final LoRA sweep: 15 runs across GSM8K, IFEval, TriviaQA compaction, BoolQ, and RTE, with three learning rates per task and no RFT. It contains the saved training configuration and run metadata, every logged train/eval loss point, every checkpoint's held-out dev score and cost, and the winning runs' final benchmark and MMLU evaluations.

`experiment_checkpoints.csv` is a flattened 75-row view for tables and plots. Each row is one checkpoint. `dev_accuracy` is the selection metric (for TriviaQA, `concise_accuracy`, meaning correct and at most 32 generated tokens). The JSON preserves full metric summaries, paired comparisons, validation failure counts, dataset hashes, and per-step loss/cost histories.

## Cost fields

- `billing_calibrated_training_usd` is the run-level estimate allocated from Modal's observed billing windows. `cost_summary` records that about $15.80 was allocated to the 15 training calls out of the user-reported approximately $18.51 wider usage window; the difference is not assigned to individual calls.
- `optimizer_adaptation_usd` is the trainer's optimizer-step estimate at configured resource rates. `training_worker_estimate_usd` also includes worker wall time. Neither is an invoice-level per-call measurement.
- `billing_calibrated_checkpoint_cost_usd` allocates a run's billing estimate across checkpoints in proportion to cumulative optimizer-step cost, ending at the run-level allocation.
- `dev_evaluation_estimate_usd` is reported separately from training. Final benchmark and MMLU call costs were not individually allocated, so they are null.

## Regenerate

From this directory, run `uv run python scripts/collect_lora_metadata.py`. It reads the five study manifests, fetched evaluation summaries, the billing allocation CSV, and saved training logs/configs from Modal's `weightspace-lora-runs` volume. It does not submit jobs or launch compute.
