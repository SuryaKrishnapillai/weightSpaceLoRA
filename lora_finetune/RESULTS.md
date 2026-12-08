# Experiment results and takeaways

This file consolidates the durable findings from the Qwen3-0.6B fine-tuning investigation. Raw checkpoints, logs, generations, plots, and CSV exports are kept in the Modal Volume and can be downloaded again when needed.

## Experimental setup and evaluation

- Base model: `Qwen/Qwen3-0.6B`, revision `c1899de289a04d12100db370d81485cdf75e47ca`.
- Training uses completion-only next-token cross entropy, masking prompts and padding. LoRA uses AdamW, rank 64 by default for early tasks, and Qwen attention/MLP projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`). Full fine-tuning is also supported.
- The matched GSM8K evaluator uses the pinned 1,319-question `openai/gsm8k` test split; Qwen chat prompt with reasoning enabled in the user prompt and Qwen thinking disabled; 4 sampled completions per question at temperature 0.7, top-p 0.8, top-k 20; up to 4,096 new tokens; and exact numeric comparison against the final boxed answer. It uses vLLM 0.33.0 and deterministic per-question/sample seeds. The model revision, dataset revision, and held-out hash are recorded with results.
- The SmolTalk run used the `smol-constraints` subset (34,424 train rows and 1,812 held-out rows in the loaded dataset) and IFEval's 541 prompts. The GSM8K training source has 7,473 train rows before removing four test-overlap items and reserving 500 examples for loss/accuracy diagnostics. The planned TriviaQA compaction task uses 8,000 training questions.
- For IFEval, prompt-level strict accuracy is the primary reported score here: it asks whether all checks for each prompt pass under strict grading. Instruction-level accuracy counts individual checks, and loose grading is more permissive; these answer different questions and should not be mixed in the same headline result.

### H100 batch-size profile for the shared sweep

The profile used an H100 with 79.19 GiB reported memory, rank 128 / alpha 64, sequence length 1,536, and the longest real example across GSM8K, IFEval, TriviaQA, BoolQ, and RTE repeated to fill each probe batch. It ran three optimizer steps per candidate. The profiler's safety threshold was 90% of device memory (71.27 GiB reserved).

| Per-device batch | Result | Peak allocated | Peak reserved | Seconds per step |
| ---: | --- | ---: | ---: | ---: |
| 16 | accepted; 15.7% headroom | 44.96 GiB | 66.77 GiB | 1.669 |
| 20 | completed probe but rejected; only 7.4% headroom | 55.68 GiB | 73.29 GiB | 1.931 |
| 32 | CUDA out of memory | — | — | — |

Use batch 16 for the sweep. Batch 20 ran the probe but exceeded the 10% safety margin; batch 32 OOMed. Batch 18 was not tested. These are short, worst-case repeated-example probes, so step times are only approximate training throughput.

### Batch-16 learning-rate and rejection-SFT sweep (submitted 2026-12-07)

The current sweep covers GSM8K, IFEval, TriviaQA compaction, BoolQ, and RTE as separate tasks. Each task has three learning rates (`3e-5`, `1e-4`, `3e-4`) with rank 128 / alpha 64 LoRA, dropout 0, AdamW, cosine decay with 3% warmup, and per-device batch 16. Runs train for up to 2,000 optimizer updates and save checkpoints at steps 125, 250, 500, 1,000, and 2,000. Model selection uses the shared held-out dev split for that training task; only the selected configuration proceeds to benchmark evaluation.

Each task also has an RFT arm. Its accepted examples are regenerated from the shared training split by sampling two completions per question from the base policy, grading them with the shared task grader, and retaining at most one correct completion per question. The generated examples are filtered to the task's training sequence-length limit and checked against the shared data manifest before training. RFT generation and fine-tuning costs are tracked separately. Runs use distinct `b16-norft-v1-r02` and `b16-rft-v1-r02` suffixes; W&B display names match the run IDs. The Modal `main` W&B secret was verified from a CPU-only function before this batch was submitted.

#### Modal billing allocation for the 15 no-RFT runs

Modal showed **$15.80** usage over the batch window. The seven displayed usage bars were provided as $1.37, four bars at $3.07 each, $2.01, and $0.13 (sum $15.79; the chart total differs by $0.01 due to rounding). I treated these as consecutive 10-minute buckets beginning at 04:40 PST on Dec 7, 2026, and split each bucket among active calls in proportion to their overlap seconds. The displayed call start times and durations determine overlap. This gives a per-call allocation estimate that reflects the observed time-bucket spend and concurrent jobs; it is not a Modal per-call invoice amount.

The call table did not show task/run IDs. I matched calls to the 15 task/LR candidates by comparing their durations (including the few seconds of startup where present) with the candidate worker-time estimates. Therefore the task/LR assignment is inferred, while the bucket totals and call timings came from the Modal screenshots. Full per-call allocations are logged in `../shared/results/plots/training_run_cost_allocations.csv`.

| Task | LR 3e-5 | LR 1e-4 | LR 3e-4 | Task total |
| --- | ---: | ---: | ---: | ---: |
| GSM8K | $0.90 | $1.06 | $1.04 | $3.00 |
| IFEval | $1.43 | $1.27 | $1.37 | $4.08 |
| TriviaQA compaction | $0.91 | $1.12 | $0.90 | $2.93 |
| BoolQ | $0.87 | $1.05 | $1.05 | $2.97 |
| RTE | $1.03 | $0.88 | $0.91 | $2.81 |

The task totals use unrounded allocations; displayed per-run cents can differ by a cent when summed. The selected-run accuracy-versus-cost curves scale cumulative optimizer-step cost so each 2,000-step endpoint matches its bucket-allocated full-run cost. Intermediate checkpoint costs are calibrated estimates, not direct per-checkpoint billing measurements. The updated trajectory data and plots are in `../shared/results/plots/selected_lora_test_trajectories.csv`, `.png`, and `.pdf`; `sweep_run_cost_allocations.png` and `.pdf` show the 15 run allocations. `training_usage_buckets.csv` records the seven chart values and the one-cent reconciliation.

### MMLU forgetting check (evaluation only; submitted 2026-12-07)

The machine-readable registry for all 15 final sweep runs and all evaluated checkpoints is `../shared/results/experiment_metadata.json`; its flattened checkpoint table is `../shared/results/experiment_checkpoints.csv`. See `../shared/results/README.md` for field definitions and cost methodology.

No training is run for MMLU. The shared evaluator scores all five checkpoints (125, 250, 500, 1,000, 2,000) from each benchmark's sweep-winning learning rate, plus a single unchanged base reference. The base MMLU result already exists at **44.25%** and uses the same `astra-v1` protocol and pinned 14,042-item MMLU test hash; its generations were copied into the evaluator's paired-baseline cache rather than regenerated. The local MMLU file was reconstructed from those generations and verified against the pinned manifest SHA-256 before deployment.

| Task | Winning sweep run | LR | Checkpoints submitted |
| --- | --- | ---: | --- |
| GSM8K | `gsm8k-lora-lr3e-05-b16-norft-v1-r02` | 3e-5 | 125, 250, 500, 1,000, 2,000 |
| IFEval | `ifeval-lora-lr0.0003-b16-norft-v1-r02` | 3e-4 | 125, 250, 500, 1,000, 2,000 |
| TriviaQA compaction | `concise-lora-lr0.0001-b16-norft-v1-r02` | 1e-4 | 125, 250, 500, 1,000, 2,000 |
| BoolQ | `boolq-lora-lr3e-05-b16-norft-v1-r02` | 3e-5 | 125, 250, 500, 1,000, 2,000 |
| RTE | `rte-lora-lr0.0003-b16-norft-v1-r02` | 3e-4 | 125, 250, 500, 1,000, 2,000 |

The 25-adapter MMLU evaluation completed through the shared evaluator as Modal call `fc-01M99EJREMY4JKW2F4Q6G4K183`. Each adapter was scored on the same 14,042 pinned MMLU test items using the `astra-v1` protocol; its archived base generations were paired against each adapter, so base inference ran only once. The change column is the paired accuracy difference versus base, with one standard error over prompts. An asterisk marks the checkpoint used for that task's reported benchmark score.

| Training task | Step | MMLU accuracy | Paired change vs. base |
| --- | ---: | ---: | ---: |
| Base | — | 44.25% | — |
| GSM8K | 125 | 41.98% | −2.26 ± 0.46 pp |
| GSM8K | 250 | 42.90% | −1.35 ± 0.45 pp |
| GSM8K | 500 | 42.28% | −1.97 ± 0.45 pp |
| GSM8K | 1,000 | 42.32% | −1.92 ± 0.46 pp |
| GSM8K | 2,000* | 42.20% | −2.04 ± 0.46 pp |
| IFEval | 125 | 40.71% | −3.54 ± 0.46 pp |
| IFEval | 250 | 40.70% | −3.55 ± 0.46 pp |
| IFEval | 500 | 43.23% | −1.02 ± 0.45 pp |
| IFEval | 1,000 | 41.72% | −2.52 ± 0.46 pp |
| IFEval | 2,000* | 40.73% | −3.51 ± 0.47 pp |
| TriviaQA compaction | 125 | 42.27% | −1.98 ± 0.47 pp |
| TriviaQA compaction | 250 | 41.97% | −2.27 ± 0.48 pp |
| TriviaQA compaction | 500 | 37.13% | −7.11 ± 0.49 pp |
| TriviaQA compaction | 1,000 | 42.79% | −1.45 ± 0.47 pp |
| TriviaQA compaction | 2,000* | 42.53% | −1.72 ± 0.47 pp |
| BoolQ | 125 | 43.78% | −0.47 ± 0.44 pp |
| BoolQ | 250 | 43.41% | −0.84 ± 0.45 pp |
| BoolQ | 500 | 42.74% | −1.50 ± 0.46 pp |
| BoolQ | 1,000* | 45.04% | +0.79 ± 0.44 pp |
| BoolQ | 2,000 | 45.83% | +1.58 ± 0.43 pp |
| RTE | 125 | 42.38% | −1.87 ± 0.48 pp |
| RTE | 250 | 41.61% | −2.63 ± 0.49 pp |
| RTE | 500 | 39.55% | −4.69 ± 0.50 pp |
| RTE | 1,000* | 39.01% | −5.23 ± 0.50 pp |
| RTE | 2,000 | 35.44% | −8.81 ± 0.50 pp |

For the five benchmark-selected checkpoints, MMLU changes are: GSM8K −2.04 pp, IFEval −3.51 pp, TriviaQA compaction −1.72 pp, BoolQ +0.79 pp, and RTE −5.23 pp. The MMLU generation records and summaries are stored under `../shared/results/peft_*/mmlu.{json,jsonl.gz}`; they can be regenerated from the Modal results volume if needed.

The complete checkpoint trajectories are plotted in `../shared/results/plots/mmlu_forgetting_trajectories.png` and `.pdf`; paired accuracy changes with one-standard-error bars are in `mmlu_forgetting_delta.png` and `.pdf`. `mmlu_forgetting_trajectories.csv` contains the plotted data.

## Main results

### SmolTalk and IFEval

The SmolTalk `smol-constraints` run used 2 epochs, batch 16, LR `3e-4`, cosine decay with 3% warmup, LoRA rank 64 / alpha 32 / dropout 0, and saved regular checkpoints. Token metrics on the dataset held-out split improve throughout training, while IFEval prompt-level strict accuracy declines and then partially recovers:

| Checkpoint | Held-out assistant-token loss | Held-out assistant-token accuracy | IFEval prompt strict accuracy |
| --- | ---: | ---: | ---: |
| Base | 1.5273 | 64.37% | 59.15% |
| 0.5 epoch | 0.9022 | 73.61% | 49.17% |
| 1 epoch | 0.8474 | 75.04% | 49.17% |
| 1.5 epochs | 0.8204 | 75.73% | 51.39% |
| 2 epochs | 0.8110 | 75.98% | 52.68% |

Thus teacher-forced token loss/accuracy and instruction-following generation accuracy are different measures; improving the former did not preserve the latter. For IFEval reporting, use prompt-level strict accuracy as the primary metric and keep the harness/version fixed.

The run's base prompt-level strict result (**59.15%**) differs from the paper table's IFEval base (**56.84%**). Treat the run's IFEval trajectory as internally comparable across its own checkpoints; paper-to-run comparison needs a separate protocol parity check.

### TriviaQA compaction

Training used `mandarjoshi/trivia_qa` `rc.nocontext`, pinned to a Parquet export so the Modal job would not invoke the dataset repository's custom Python builder or download its large archive. The selected 8,000 unique train questions used seed 0 and were filtered against 1,000 unique validation questions sampled with seed 1. Prompts use `Question: ...\nAnswer:` and supervise the canonical answer string. The run config used rank 64 / alpha 32 LoRA, batch 16, AdamW at `1e-4`, cosine decay with 3% warmup, and two epochs.

Evaluation greedily decoded 1,000 validation questions with lm-eval's `triviaqa` exact match after whitespace removal. The observed trajectory was:

| Checkpoint | Exact match | Approx. 95% CI |
| --- | ---: | ---: |
| Base | 0.1% | ±0.20 pp |
| 0.5 epoch | 11.4% | ±1.97 pp |
| 1 epoch | 10.1% | ±1.87 pp |
| 1.5 epochs | 11.6% | ±1.99 pp |
| 2 epochs | 10.5% | ±1.90 pp |

### GSM8K LoRA

The pinned training split has 7,473 rows. Exact and 13-word overlap filtering removes 4 test-overlap rows; the 500-example training-derived validation slice is selected with seed 182, leaving 6,969 optimization rows. No exact normalized question overlap was found among train, validation, and test. Validation and test question/completion lengths are similar; length alone does not explain their base accuracy gap.

The matched full-test GSM8K trajectory for rank 128 / alpha 64 LoRA, LR `3e-4`, two epochs, cosine plus 3% warmup:

| Point | Step | Accuracy | 95% CI | Mean generated tokens |
| --- | ---: | ---: | ---: | ---: |
| Base | 0 | 62.81% | ±2.16 | 268.4 |
| 0.5 epoch | 200 | 37.19% | ±2.06 | 177.6 |
| 1 epoch | 400 | 42.19% | ±2.12 | 143.7 |
| 1.5 epochs | 700 | 49.17% | ±2.21 | 112.0 |
| 2 epochs | 872 | 49.13% | ±2.19 | 107.5 |

Most errors are wrong numeric answers, not answer-box formatting or generation cutoffs. Paired outputs show changes in arithmetic, units, and interpretation; shorter reasoning traces correlate with training but do not explain every error. The adapter is functionally active, initialized to preserve base logits, has the expected rank/targets, and its saved weights load in the evaluator.

The best matched GSM8K LoRA result so far is **58.32% (±2.14) at step 100**, 4.49 percentage points below the matched base score of 62.81% (±2.16). This constant-LR `1e-6` run used rank 128 / alpha 64 and batch 32. It fell to **40.92% (±2.00) at step 250**; 236/5,276 generations hit the output cap and 32 finished without an answer. Most errors were wrong numeric answers. The loaded adapter metadata confirmed rank 128, alpha 64, and the expected seven attention/MLP target modules. Batch size differs from earlier runs, so this does not isolate learning rate alone.

A 25-condition LR/rank sweep on the same 500-question validation slice never beat the base. Mean accuracy was **43.25% at 0.5 epoch** and **50.11% at 2 epochs**, versus a validation base around **67.9%**. Its best checkpoint was **56.1%** at LR `3e-4`, rank 128, 2 epochs. A schedule comparison tested cosine with and without 3% warmup. Both ended near 55% on the 500-question generation validation set; removing warmup changed little, so warmup is not the main cause. Constant-LR cells from that older schedule grid were not completed.

The step-0 LoRA adapter was checked to preserve base logits. This helps rule out a broken adapter initialization, but does not identify whether optimizer dynamics, update scale, or the train-objective/generation-metric gap drives the decline.

## Data, objective, and failure analysis

- Prompt construction and tokenized prompt prefixes match between GSM8K training and evaluation in the audited examples. No prompt/completion boundary mismatches or truncation were found; the longest training example was well under the 2,048-token cap.
- The trainer's completion-only labels, model/adapter initialization, and adapter loading were audited. These checks make gross formatting or initialization bugs unlikely, but do not rule out optimizer dynamics or a train-objective/generation-metric gap.
- The normalized training targets remove GSM8K `<<...>>` annotations in 98.7% of examples, but retain the readable arithmetic and result. This remains a possible formatting ablation, not an established cause.
- Validation loss improves as generation accuracy falls on the same held-out items. Output review found actual arithmetic/quantity mistakes and altered interpretation, not merely extraction or answer-box failures. Better next-token likelihood is therefore not sufficient evidence of better GSM8K solving.
- The toy LoRA task trained and evaluated successfully, validating the basic adapter training path; it does not prove that the GSM8K optimization setup is well-tuned.

Paired-output examples make the change concrete: on a mileage problem, the base correctly counts 27 four-month periods and answers 999,000, while the adapter treats the rate as yearly and answers 83,250; on a discount comparison, the adapter reverses the savings calculation and returns -110 instead of 110. There are also cases where the adapter fixes a base error, such as counting motorcycle wheels correctly. The change is not uniformly harmful; it is a policy shift that improves some examples and breaks others.

## Takeaways and unresolved questions

- **The GSM8K regression is not an evaluation-base discrepancy.**
- **The loss/accuracy divergence is behavioral, not just formatting.**

The main unresolved question is why a small number of gradient-based updates causes such a large GSM8K accuracy collapse. The evidence points away from data overlap, prompt mismatch, truncation, LoRA initialization, broken completion masks, or answer extraction as the primary cause; it does not yet distinguish optimizer dynamics from update magnitude or the mismatch between teacher-forced token loss and sampled answer accuracy.

