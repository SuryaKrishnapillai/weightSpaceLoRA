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

- **Train and tune only on `practice/`.** That's all the Astra agents ever saw. For hyperparameter search, carve a dev
  slice out of a practice file by id. Never tune on `test/`.
- **`data.sft_pairs(task)`** returns practice items as `{id, prompt, completion}` in the evaluator's exact prompt
  format. Apply the chat template with `enable_thinking=False`. GSM8K completions end in `\boxed{answer}`.
- **`data.load("test/gsm8k.jsonl")`** returns rows only if the file's hash matches.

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
| `peft:<location>` | `lora_finetune/` adapters, e.g. `peft:weightspace-lora-artifacts/runs/<run>/final` |
| `full:<location>` | full-parameter checkpoints, e.g. MeZO `full:kavish-mezo-results/<run>/step-…/model` |
| `astra:<location>` | an Astra `edited.safetensors`. Its tensors are swapped into the running vLLM engine, as Astra's forward server did |

`<location>` is `<volume>/<path>` on `weightspace-lora-artifacts` or `kavish-mezo-results`, or a local path. Local
paths are uploaded to the `weightspace-bench-results` volume first. Other options: `--sets gsm8k,ifeval,smoltalk,concise`,
`--out <name>`, and `--limit N` (first N items, for smoke tests only; never cached as base).

Results land in `results/<out>/<set>.json`. Each file holds the summary, the paired change vs base, the full
protocol and the data hash. Per-sample records are in `<set>.jsonl.gz`, and both are also on the results volume.

## Checking against Astra

`uv run python -m weightspace_bench.compare_astra results/base-astra-v1` compares a base run sample by sample with
Astra's recorded baseline (`astra_weight_edits/analysis/data/per_item/*_astra.csv`). Astra's baselines are GSM8K
62.81%, IFEval 56.84%, SmolTalk 71.98% and concise 3.6%. The script fails if any set differs by more than 2 SE.

## What is (deliberately) not comparable

- **Older MeZO numbers:** MeZO's lm-eval numbers (greedy `gsm8k_cot_zeroshot`, greedy IFEval at 1,280 tokens) use a
  different protocol. Re-score its checkpoints here; there's no need to retrain.
- **`mezo/configs/ifeval.json`:** it trains on SmolTalk train + test, and SmolTalk test is held-out set
  `test/smoltalk.jsonl`. Report those runs on `ifeval` only.
- **Older LoRA TriviaQA and IFEval numbers:** `lora_finetune`'s TriviaQA (lm-eval alias exact match) and IFEval
  (greedy, 1,024 tokens) numbers differ from the numbers here. Its GSM8K evaluator (`gsm8k_eval.py`) already
  followed this protocol.
- **Astra's own deltas:** Astra's published changes were measured inside its own engine and remain the record.
  Re-scoring an Astra edit here is a consistency check, not a replacement.
