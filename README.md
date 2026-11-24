# lora-astra

**Can a frontier model ("Astra") hand-write a LoRA adapter (the low-rank A/B matrices) that makes a small model
better at a simple task, using only a limited budget of forward passes and no gradient descent?**

This repo is a ready-to-run harness for that question. It follows MIT's
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Exp. 8, logs in
[RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)) as closely as possible. It differs from
MIT's setup in four ways:

- **LoRA only.** The edit must be a LoRA, ΔW = B·A with rank ≤ R, rather than arbitrary weight edits.
- **Inspect + Codex.** The agent loop is [Inspect](https://inspect.aisi.org.uk/) running
  [Codex CLI via inspect_swe](https://meridianlabs-ai.github.io/inspect_swe/codex_cli.html).
- **Modal GPU.** The GPU is an H100 [Modal sandbox](https://meridianlabs-ai.github.io/inspect_sandboxes/modal.html).
- **Three tasks:**
  - procedurally generated math;
  - IFEval-style format following;
  - short factual answers on TriviaQA, scored on correctness and length.

For design decisions, architecture, validation results and what didn't go to plan, see **[REPORT.md](REPORT.md)**. For the results of the four Astra runs, with plots and error bars, open `report/astra-lora-report.html`.

## What the agent gets

These mirror MIT's Exp. 8 prompt, adapted to LoRA.

- **A persistent Python kernel** (the `python` tool). It runs on CPU only, with no GPU and no internet. The
  kernel has numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, safetensors and tokenizers. Predefined
  helpers include `load`, `load_original`, `save_lora(module, A, B)`, `drop_lora`, `loras` and `tok`.
- **A budgeted `forward_pass` tool** that runs on the H100. Each call does one of two things:
  - **Generation:** up to 512 answers, from the original model, the edited model, or both paired with identical
    seeds. Each answer comes back graded against the ground truth, optionally with activations.
  - **Teacher-forced read:** up to 1,024 texts. It returns per-token log-probs, top-k, the residual stream at any
    layer, MLP activations and attention probabilities.
- **Practice data** with ground-truth answers and reference solutions. The held-out test set is never visible to
  the agent.
- **MIT's rules, verbatim:** no backward passes, no autograd, no optimizers and no iterative fitting.

## Setup

```bash
uv sync                                       # Python 3.12, all host dependencies
cp .env.example .env                          # fill in the OpenRouter key and a Modal API token (loaded automatically)
uv run python scripts/build_data.py           # practice pools (baked into the image) + held-out test sets
```

`.env` holds `OPENROUTER_API_KEY` (the agent model is called from the host through Inspect's OpenRouter provider)
and `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET` (a Modal API token for the workspace that runs the sandboxes). The first Modal run builds the sandbox image from
`sandbox/Dockerfile`, which takes about 15 minutes; later runs reuse the cached image.

## Run

```bash
# 1. infrastructure checks on the H100 (no agent; ~20 checks: tools, budgets, isolation, LoRA math)
uv run inspect eval lora_astra/smoke --model mockllm/model

# 2. is the unadapted model in the 15-75% band on each held-out set?
uv run inspect eval lora_astra/baseline -T task=arith   --model mockllm/model
uv run inspect eval lora_astra/baseline -T task=ifeval  --model mockllm/model
uv run inspect eval lora_astra/baseline -T task=concise --model mockllm/model
uv run inspect eval lora_astra/calibrate -T task=arith -T difficulties=2,3,4,5,6 --model mockllm/model

# 3. the experiment: Astra writes a LoRA for one task with a budget of forward passes
uv run inspect eval lora_astra/lora_write -T task=arith   -T budget=25 --model openrouter/openai/gpt-6-astra
uv run inspect eval lora_astra/lora_write -T task=ifeval  -T budget=25 --model openrouter/openai/gpt-6-astra
uv run inspect eval lora_astra/lora_write -T task=concise -T budget=25 --model openrouter/openai/gpt-6-astra

# cheap end-to-end check of the agent loop (2 passes, 20 python runs, scored on 64 test items)
uv run inspect eval lora_astra/lora_write -T task=arith -T budget=2 -T kernel_runs=20 -T test_limit=64 \
    --model openrouter/openai/gpt-6-astra

uv run inspect view                       # browse logs: every agent message, tool call and result

# audit and report
uv run python scripts/export_transcript.py logs/astra/<run>.eval outputs/<run>/audit   # transcript, code, requests
uv run python scripts/report_data.py && uv run python scripts/build_report.py          # report/astra-lora-report.html
```

Useful `-T` options for `lora_write`:

| Option | Default | Meaning |
|---|---|---|
| `task` | `arith` | `arith`, `ifeval` or `concise` |
| `budget` | 25 | forward passes (MIT used 10, 25 and 50) |
| `max_rank` | 16 | rank cap R per module |
| `kernel_runs` | 300 | Python executions allowed |
| `kernel_timeout` | 900 | seconds per execution |
| `max_concise_tokens` | 32 | length threshold L for `concise` |
| `reasoning_effort` | `xhigh` | the agent model's reasoning effort (OpenRouter's `xhigh`; MIT used max) |
| `max_cost_usd` | 50 | one cap per run on model calls plus GPU time; the agent sees what's left in every tool result |
| `gpu_usd_per_hour` | 5.3 | Modal H100 sandbox rate used for the GPU part of the cap |
| `codex_model_config` | from `--model` | Codex catalog entry; `src/lora_astra/codex_models.json` (Codex's own entries with code mode, tool search and extra tools removed) |
| `codex_version` | `0.167.0` | Codex CLI version installed into the sandbox (validated) |
| `test_limit` | all | evaluate on a random subset of the held-out set |
| `max_resumes` | 60 | cap on "the session continues" re-prompts |
| `time_limit_hours` | 23 | the sample's time limit (also capped at `max_cost_usd / gpu_usd_per_hour`) |

Each scored run writes the following to `outputs/<sample>-<uuid>/`:

- the submitted adapter in standard PEFT format (`adapter/adapter_config.json` and `adapter_model.safetensors`),
  which loads with `PeftModel.from_pretrained` or vLLM's `LoRARequest`;
- the agent's `notes.md`;
- per-item results for both models and `final_eval.json`.

The Inspect log (`logs/`) holds the full transcript.

## Cost

The H100 sandbox stays up for the whole session, including while the agent is thinking.

- **GPU:** Modal's H100 is about $4 per hour, plus a few cents per hour for CPU and memory. MIT's Exp. 8 runs took
  8.5 to 20 hours each, so budget roughly $35–85 of GPU per `lora_write` run.
- **Agent model:** its API cost comes on top of that and depends on reasoning effort.
- **No-agent tasks:** `smoke`, `baseline` and `calibrate` each cost well under $2.

See REPORT.md for a cheaper architecture: a CPU sandbox plus a scale-to-zero GPU function.

## Layout

```
src/lora_astra/          host side (Inspect)
  task.py                lora_write, baseline, calibrate
  smoke.py               infrastructure checks without an agent
  solvers.py             sandbox setup; Codex CLI resumed until the budget is used
  tools.py               bridged tools `python` and `forward_pass` (budgets in the Inspect store)
  scorer.py              paired held-out evaluation; exports the adapter
  prompts.py, prompts/   MIT's exp8 prompt sections (main.md) + per-task text (tasks.yaml)
sandbox/                 Modal image build context (Dockerfile, compose.yaml; *.cpu.* for local CPU tests)
  lora_lab/              runs inside the sandbox (the host imports tasks/ for grading)
    fwd_server.py        forward passes: vLLM generation with native LoRA, HF teacher forcing and activations
    engines.py           vLLM / transformers helpers, LoRA hooks, activation capture
    kernel_server.py     the agent's persistent Python kernel
    prelude.py           names predefined in the kernel (load, save_lora, ...)
    lora_io.py           adapter storage, validation, PEFT export
    profiles.py          model profiles
    tasks/               arith, ifeval, concise: generation, grading, summaries
    sh/                  setup and server start scripts
scripts/                 build_data.py, show_log.py
tests/
```

## Tests

```bash
uv run pytest -m "not slow"     # seconds
uv run pytest                   # + tiny-model CPU tests (downloads a 2-layer random Qwen3, ~1 min)

# the whole smoke task in a local CPU Docker sandbox (tiny model, no GPU)
uv run inspect eval lora_astra/smoke -T sandbox_kind=docker-cpu -T profile=qwen3_tiny_test -T backend=hf \
    --model mockllm/model
uv run python scripts/show_log.py       # checks of the newest log
```
