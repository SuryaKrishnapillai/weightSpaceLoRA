# shared: one dataset, one evaluator for every technique

Every technique in this repo is scored here, on the same frozen data, with the same protocol. That protocol is
the weight-space-programming (Astra) protocol. It is copied setting for setting from `astra_weight_edits/sandbox`, so
the Astra results stay valid as published and are directly comparable with everything scored here.

```bash
cd shared
uv sync --group dev
uv run python -m weightspace_bench.data build      # ~5 min; fails unless every file matches Astra's sha256
uv run pytest                                      # parity with the Astra graders, prompts, seeds, settings
uv run modal run -m weightspace_bench.evaluate --checkpoint base     # once; cached for paired deltas
uv run modal run -m weightspace_bench.evaluate --checkpoint <spec>   # any technique's checkpoint
```

## Data

`python -m weightspace_bench.data build` rebuilds the files Astra used, byte for byte. It checks each file against
the hashes Astra recorded (`data/manifest.json`, copied from `astra_weight_edits/analysis/data/datasets.json`).
Output goes to `data/local/`, which is gitignored.

| File | Items | Use |
|---|---:|---|
| `practice/gsm8k.jsonl` | 7,469 | GSM8K train, decontaminated against test (13-gram) |
| `practice/ifeval.jsonl` | 31,636 | SmolTalk smol-constraints train, with IFEval instruction ids + reference responses |
| `practice/concise.jsonl` | 8,000 | TriviaQA train questions + aliases |
| `test/gsm8k.jsonl` | 1,319 | GSM8K test |
| `test/ifeval.jsonl` | 541 | IFEval |
| `test/smoltalk.jsonl` | 1,766 | SmolTalk smol-constraints test (2nd instruction-following held-out set) |
| `test/concise.jsonl` | 1,000 | TriviaQA validation sample |

### SuperGLUE (classification)

The data covers BoolQ, CB, COPA, RTE, WiC and WSC, from `aps/super_glue` at a pinned revision. Practice is each
task's train split; held-out is its official validation split, because test labels are hidden. One BoolQ train row
that duplicated a held-out prompt was dropped. These files have no Astra reference: their fingerprints were recorded
once with `data build --tasks superglue --record`, which only ever adds manifest entries and never overwrites one.

| Task | Practice (train + dev) | Dev | Held out | Answer words |
|---|---:|---:|---:|---|
| boolq | 9,426 | 500 | 3,270 | yes / no |
| cb | 250 | 25 | 56 | entailment / contradiction / neutral |
| copa | 400 | 40 | 100 | A / B |
| rte | 2,490 | 250 | 277 | yes / no |
| wic | 5,428 | 500 | 638 | yes / no |
| wsc | 554 | 55 | 104 | yes / no |

**Scoring:**
- **Prompt:** each prompt ends with an explicit instruction, such as "Answer with one word: yes or no."
- **Grader:** it takes the last answer word in the response.
- **Protocol:** the same sampling as every other set, 4 samples per item, at most 256 tokens.
- **Accuracy only:** we report plain accuracy for every task, including CB (whose official metric also uses F1).
- **Evaluator sets:** `--sets superglue` (held-out) or `superglue_dev`; the output includes the macro average.
- **Training a mixture:** in LoRA configs, `task:` can be a list, e.g. `[boolq, cb, copa, rte, wic, wsc]`
  (`lora_finetune/configs/train/superglue_small.yaml`).

### MMLU (forgetting check, evaluation only)

`test/mmlu.jsonl` holds the full MMLU test split (`cais/mmlu`, all 57 subjects, 14,042 questions, pinned revision).
Nothing trains on it, so it has no practice or dev split. Score any checkpoint with `--sets mmlu` to see how much
general knowledge it kept; the paired change versus base is the forgetting number.

- **Prompt:** the subject, question and options A–D, then "Answer with one letter: A, B, C, or D."
- **Grader:** it reads the letter in order of explicitness: a bare letter, then "answer is X", then a line starting
  "X." / "X)", then the last standalone capital letter. A sentence-initial "A cell…" is never read as an answer.
- **Protocol:** 1 sample per question, at most 1,024 tokens (the model reasons before answering; 256 cut off 7.8% of
  base answers), same engine and sampling as every other set.
- **Per-subject:** summaries include accuracy by subject (`accuracy_by_source`).

### Train / dev split (validation)

Each practice pool has one fixed validation slice, `dev`: 500 items per task, seed 182, with its ids fingerprinted in
`data/manifest.json`. **Train on `train`, tune on `dev`, report on `test/`.**

| Task | train | dev |
|---|---:|---:|
| gsm8k | 6,969 | 500. Identical to lora_finetune's earlier GSM8K hparam slice |
| ifeval | 31,136 | 500 |
| concise | 7,500 | 500 |

- **`data.split(task, "train" | "train1k" | "dev" | "all")`** returns the verified items of one split.
- **`data.sft_pairs(task, which)` and `data.chat_pairs(task, which)`** return them as prompt/answer pairs in the
  evaluator's exact prompt format. Apply the chat template with `enable_thinking=False`. GSM8K answers end in
  `\boxed{answer}`.
- **Training:** `lora_finetune/` and `mezo/` train only on `train`, and track validation loss on `dev`. Both bake the
  verified practice files into their Modal images, and they refuse to deploy if the files are missing or modified.
- **Tuning by accuracy:** use the evaluator's `gsm8k_dev`, `ifeval_dev` and `concise_dev` sets, which apply the
  same grading as the held-out sets.
- **Astra:** its agents saw the whole practice pool, dev included. None of it touched `test/`.

### Fixed training subset (`train1k`)

For runs on a fixed training budget, `train1k` is a pinned subset of `train`: at most 1,000 items per task (the MeZO
paper's budget), sampled once with seed 182 and returned in file order. Its ids are hashed in `data/manifest.json`,
like `dev`, so every technique that uses it trains on the same rows.

| | gsm8k | ifeval | concise | boolq | wic | rte | wsc | copa | cb |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train1k | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 499 | 360 | 225 |

Tasks with fewer than 1,000 training items use all of them. The six SuperGLUE subsets total 4,084 items. Select it
with `train_split: train1k` (LoRA) or `"data": {"split": "train1k"}` (MeZO). If a new task is added, pin its subset
with `uv run python -m weightspace_bench.data record`, which never changes an existing entry.

## Training protocol (LoRA and MeZO)

Every reported LoRA and MeZO number follows the same rules, so the two differ only in the optimizer.

- **Data:** train on the task's `train` split (practice pool minus dev). Never retrain on train + dev.
- **Machine and cost:** one H100 at Modal list prices; `adaptation_usd` counts only time inside optimizer steps
  (setup and validation excluded). No job runs longer than two hours.
- **Batch size and objective:** 16 examples per update; next-token cross-entropy on the reference completion only
  (prompt and padding masked), chat template with thinking off.
- **Length and checkpoints:** every run trains 2,000 updates and saves checkpoints at 125, 250, 500, 1,000 and
  2,000. These are the selection candidates and the points on the cost curves. Dev-split loss is logged every 125
  updates, for the curves only.
- **Dev scores:** when a run finishes, its training job spawns one evaluator call that scores all of its checkpoints
  on the task's dev set in a single engine (`weightspace_bench/rundev.py`), so the engine starts once per run.
- **Selection:** the candidate (all hyperparameter settings x all checkpoints) with the highest dev score is the
  method's result (ties go to the earlier checkpoint). Only that checkpoint is then scored on the held-out test
  set(s), once. `selection.py` below does this; the test set plays no part in any choice.
- **Dev sets:** 500 items per task (RTE 250), the same responses per item as the test card, except IFEval dev, which
  draws 4 instead of 8. TriviaQA compaction is selected on `concise_accuracy` (correct and at most 32 tokens);
  any-length accuracy and the share of answers within 32 tokens are recorded too.
- **Cost:** a method's cost is its whole study: training of every run plus every dev evaluation (validation
  counts), at H100 list prices. Training is reported two ways: time inside optimizer steps only, and the whole
  training job (setup, model load, dev-loss passes, checkpoint writes), which is what was billed. Each run also logs
  per-step time (`steps.jsonl` / `training.jsonl`) and wall time and cost at every checkpoint. Each evaluation records its own cost (`cost` in its result), including container
  and engine startup; `selection.py pick` totals them.
- **Uncertainty:** every score carries a standard error over items (`<metric>_se`): each item's samples are averaged
  first, since they share a prompt, then SE = sd(item means) / sqrt(items). Changes vs base use the same convention on
  per-item paired differences. These cover test-item sampling only, not training-seed variance.
- **One seed** per configuration (seed 182), a stated limitation.
- **Integrity checks in `selection.py`:** a run enters selection only if it completed all 2,000 updates and saved
  every protocol checkpoint; a result file counts only if it is a full, current-protocol score of the right data
  (protocol version, samples per item, item count, data hash); test results must pair against base results.
- **Storage:** official runs write to the `weightspace-lora-runs`, `weightspace-mezo-runs` and
  `weightspace-eval-results` volumes; everything earlier is archived (`archive/README.md`).

| | LoRA (`lora_finetune/`) | MeZO (`mezo/`) |
|---|---|---|
| Parameters | rank 128, alpha 64, all attention and MLP projections | all parameters, fp32 (TF32 matmuls) |
| Optimizer | AdamW, cosine schedule over the 2,000 steps with 3% warmup, no weight decay | MeZO (SPSA), constant step size, no weight decay |
| Hyperparameters | learning rate in {3e-5, 1e-4, 3e-4}, one run each | (lr, eps) in {(1e-6, 1e-3), (1e-7, 1e-3), (1e-7, 3e-4)}, one run each |
| Configs | `configs/train/<task>.yaml` (`launch_train.py --sweep`) | `configs/<task>.json` (`qwen_mezo_app.py --sweep`) |

### Selection (`weightspace_bench/selection.py`)

```bash
uv run python -m weightspace_bench.selection dev --study rte-lora --task rte \
    --runs peft:weightspace-lora-runs/runs/rte-lora-lr3e-05-final peft:weightspace-lora-runs/runs/rte-lora-lr0.0001-final ...
uv run python -m weightspace_bench.selection base --task rte             # once per task: base dev + test records
uv run python -m weightspace_bench.selection pick --study rte-lora        # best by dev score, then test on it
uv run python -m weightspace_bench.selection report --study rte-lora      # test result of the pick
```

`dev` gathers a study's runs and scores any checkpoint their training jobs haven't already scored. MeZO runs are
`full:weightspace-mezo-runs/<run id>`. The study file `results/studies/<study>.json` keeps every candidate's dev score and cost, the pick and the test result.

The MeZO studies (`mezo-<task>-final`) are flattened into CSVs of checkpoint times, run costs, dev scores, test
results and MMLU forgetting in [results/mezo/](results/mezo/README.md).

## Protocol (`weightspace_bench/protocol.py`, version `astra-v1`)

| | |
|---|---|
| Model | Qwen/Qwen3-0.6B @ `c1899de`, chat template, thinking off |
| Engine | vLLM 0.33.0, bf16, max_model_len 16384, seed 0, no prefix caching (Astra's sandbox image) |
| Sampling | temperature 0.7, top-p 0.8, top-k 20; seed per (item, sample) = sha256(`id/sample`) |
| GSM8K | 4 samples, ≤4,096 tokens; prompt + "Please reason step by step, and put your final answer within \boxed{}."; last `\boxed{}` read as an exact number |
| IFEval, SmolTalk | 8 samples, ≤2,048 tokens; official IFEval checkers, strict prompt-level accuracy |
| Concise | 1 sample, ≤1,024 tokens; correct (alias match) **and** ≤32 tokens. Plain accuracy is reported too |
| Reported | score per set; paired change vs base (same seeds), samples averaged per item, SE over items |

## Evaluating a checkpoint

`--checkpoint` takes:

| Spec | For |
|---|---|
| `base` | the unmodified model (run once; later runs pair against it) |
| `peft:<location>` | `lora_finetune/` adapters, e.g. `peft:weightspace-lora-runs/runs/<run>/trainer/checkpoint-2000` |
| `full:<location>` | full-parameter checkpoints, e.g. MeZO `full:weightspace-mezo-runs/<run>/step-…/model` |
| `astra:<location>` | an Astra `edited.safetensors`. Its tensors are swapped into the running vLLM engine, as Astra's forward server did |

`--sets` defaults to the held-out sets (`gsm8k,ifeval,smoltalk,concise`). Use `gsm8k_dev,ifeval_dev,concise_dev` for
tuning and checkpoint selection. Run `--checkpoint base --sets gsm8k_dev,…` once to get paired deltas on dev too.

`<location>` is `<volume>/<path>` on `weightspace-lora-runs` or `weightspace-mezo-runs` (or the archived
`weightspace-lora-artifacts` / `kavish-mezo-results`), or a local path. Local paths are uploaded to the
`weightspace-eval-results` volume first. Other options: `--sets gsm8k,ifeval,smoltalk,concise`,
`--out <name>`, and `--limit N` (first N items, for smoke tests only; never cached as base).

Results land in `results/<out>/<set>.json`. Each file holds the summary, the paired change vs base, the full
protocol and the data hash. Per-sample records are in `<set>.jsonl.gz`, and both are also on the results volume.

## Checking against Astra

`uv run python -m weightspace_bench.compare_astra results/base-astra-v1` compares a base run sample by sample with
Astra's recorded baseline (`astra_weight_edits/analysis/data/per_item/*_astra.csv`). Astra's baselines are GSM8K
62.81%, IFEval 56.84%, SmolTalk 71.98% and concise 3.6%. The script fails if any set differs by more than 2 SE.

## Older results

This folder is now the only data and scoring path. The per-folder evaluators (LoRA's `evaluate.py` and
`gsm8k_eval.py`, MeZO's lm-eval suite and its GSM8K and Smol-Constraints apps) have been removed. Results produced
before that aren't comparable with numbers from here, except where noted:

- **MeZO:** its lm-eval numbers (greedy `gsm8k_cot_zeroshot`, greedy IFEval at 1,280 tokens) used a different
  protocol. Its old `configs/ifeval.json` also trained on SmolTalk test, which is `test/smoltalk.jsonl` here.
- **LoRA:** its IFEval numbers (greedy, 1,024 tokens) and TriviaQA numbers (lm-eval alias exact match) differ from
  the numbers here. Its GSM8K evaluator already followed this protocol.
- **Astra:** its published changes were measured inside its own engine and remain the record. Re-scoring an Astra
  edit here is a consistency check, not a replacement.
