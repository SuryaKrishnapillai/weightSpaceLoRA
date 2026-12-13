# Comparing LLM-Driven Weight Editing to First- and Zeroth-Order Optimization

Code and results for our comparison of three ways to adapt Qwen3-0.6B to a task:

- **LoRA** (first-order): low-rank adapters trained with AdamW.
- **MeZO** (zeroth-order): full-parameter fine-tuning from forward passes only.
- **Weight-space programming** (LLM-driven): a frontier model (GPT-6 Astra or Kimi K3) reads and edits the weights
  directly, with a budget of forward passes and no gradients.

All methods are trained and evaluated on the same data splits with one shared evaluator, on five tasks (GSM8K,
IFEval, TriviaQA compaction, BoolQ, RTE), plus MMLU to measure forgetting.

## Repository layout

```
shared/                  data, evaluator, model selection and all reported results
  weightspace_bench/     dataset builder, graders, evaluator (Modal), checkpoint selection
  results/               per-checkpoint evaluation summaries, selection studies, cost records
    paper/               figures and tables used in the paper
    mezo/                MeZO run logs and summary tables
  analysis/              scripts that build the tables and figures
lora_finetune/           LoRA training on Modal (configs/train/<task>.yaml)
mezo/                    MeZO training on Modal (configs/<task>.json)
astra_weight_edits/      weight-space programming harness (Inspect + Modal sandbox)
  analysis/data/         per-session scores, costs, MMLU results and per-item results
```

Each folder has its own `pyproject.toml` (managed with [uv](https://docs.astral.sh/uv/)) and a README with details.

## Requirements

- [uv](https://docs.astral.sh/uv/), which installs the Python each folder pins (3.11 for `lora_finetune/`, 3.12 for
  the others).
- A [Modal](https://modal.com) account. Training and evaluation run on H100s.
- For weight-space programming: an OpenRouter API key (see `astra_weight_edits/.env.example`).
- Optional: a Weights & Biases key for LoRA logging (or pass `--no-wandb`).

## Reproducing the results

**1. Data and evaluator.** Build the hash-checked datasets and deploy the shared evaluator.

```bash
cd shared
uv sync --group dev
uv run python -m weightspace_bench.data build    # builds data/local/, checked against data/manifest.json
uv run pytest
uv run modal deploy -m weightspace_bench.evaluate
uv run python -m weightspace_bench.selection base --task gsm8k   # base-model scores; repeat for each task
```

**2. Train.** Each sweep launches one 2,000-step run per hyperparameter setting, saves checkpoints at steps 125, 250,
500, 1,000 and 2,000, and scores them on the validation split when the run ends.

```bash
cd lora_finetune && uv sync && uv run modal deploy --env main train.py
uv run python launch_train.py --config configs/train/gsm8k.yaml --sweep

cd mezo && uv sync && uv run modal deploy qwen_mezo_app.py
uv run python qwen_mezo_app.py configs/gsm8k.json --sweep --launch
```

**3. Select and test.** Pick the best (setting, checkpoint) on validation, then score it once on the test sets.

```bash
cd shared
uv run python -m weightspace_bench.selection dev --study <name> --task gsm8k --runs <run specs>
uv run python -m weightspace_bench.selection pick --study <name>
uv run python -m weightspace_bench.selection report --study <name>
uv run python -m weightspace_bench.submit --sets mmlu --checkpoint <selected spec>   # forgetting
```

**4. Weight-space programming.** See `astra_weight_edits/README.md`. For example:

```bash
cd astra_weight_edits && uv sync && cp .env.example .env   # add keys
uv run python scripts/build_data.py
uv run inspect eval lora_astra/edit_weights -T task=gsm8k -T budget=50 -T agent=codex --model openrouter/openai/gpt-6-astra
```

**5. Figures and tables.**

```bash
cd shared
uv run --with matplotlib python analysis/paper_results.py   # writes results/paper/
```

## Notes

- Every Modal job is capped at two hours. Run specs, volumes and the full training protocol are described in
  `shared/README.md`.
- Deploying the evaluator with recent Modal clients may require `MODAL_IMAGE_BUILDER_VERSION=2025.06`.
- Results come from a single seed per configuration.
