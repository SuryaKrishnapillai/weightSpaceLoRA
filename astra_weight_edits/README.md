# lora-astra

**Can a frontier model ("Astra") make a small model better at a task by editing its weights directly, using only a
limited budget of forward passes and no gradient descent?**

This repo is a ready-to-run harness for that question. It follows MIT's
[Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/) (Exp. 8, logs in
[RikiyaT/lm_understand-logs](https://github.com/RikiyaT/lm_understand-logs)) as closely as possible:

- **Direct weight edits,** as in the blog: the agent replaces whole tensors with `save_edit(name, tensor)`.
  - The final norm and the embedding / output layer are refused, as is any edit that only multiplies a tensor by a
    constant.
  - Until 2026-11-24 the harness asked for a LoRA instead; the four LoRA runs are described in REPORT.md and
    `report/astra-lora-report.html`.
- **Inspect.** The agent loop is [Inspect](https://inspect.aisi.org.uk/)'s `react` agent with only the two lab tools
  and MIT's system message ("Answer the user's request."), so every agent model gets the same scaffold.
  - `-T agent=codex` runs [Codex CLI via inspect_swe](https://meridianlabs-ai.github.io/inspect_swe/codex_cli.html)
    instead, as in MIT's runs.
  - All Astra runs so far (GSM8K, TriviaQA, IFEval, BoolQ, RTE) used Codex; all Kimi K3 runs used `react`.
- **Modal GPU.** The GPU is an H100 [Modal sandbox](https://meridianlabs-ai.github.io/inspect_sandboxes/modal.html).
- **Target model:** Qwen3-0.6B, thinking off.
- **Tasks:**
  - `gsm8k` (math word problems);
  - `ifeval` (instruction following);
  - `concise` (short factual answers on TriviaQA);
  - `boolq` and `rte` (yes/no questions about a passage; entailment). Their data, prompts and grading are those of
    the shared evaluator (`shared/` on `main`), so they match the LoRA and MeZO runs.

  `arith` (procedural math) remains as a cheap development task.

The package names `lora_astra` / `lora_lab` are historical.

**Results of the direct-edit runs** (GSM8K, TriviaQA, IFEval/SmolTalk, BoolQ and RTE with Astra and Kimi K3, plus the
MMLU forgetting check): [analysis/README.md](analysis/README.md), with plots, logs and dataset details.

## What the agent gets

These mirror MIT's Exp. 8 prompt.

- **A persistent Python kernel** (the `python` tool).
  - It runs on CPU only, with no GPU and no internet.
  - Libraries: numpy, scipy, scikit-learn, PyTorch (CPU), pandas, sympy, safetensors and tokenizers.
  - Predefined helpers: `load`, `load_original`, `save_edit(name, tensor)`, `drop_edit`, `edited`, `tok`, `grade`
    and `eval_prompt`.
  - Edits are stored in bfloat16, the model's precision, in `/work/edited/<tensor>.npy`.
- **A budgeted `forward_pass` tool** that runs on the H100. Each call does one of two things:
  - **Generation:** up to 512 answers from the original model, the edited model, or both paired with identical
    seeds. Each answer comes back graded against the ground truth, optionally with activations.
  - **Teacher-forced read:** up to 1,024 texts. It returns per-token log-probs, top-k, the residual stream at any
    layer, MLP activations and attention probabilities.
- **Practice data** with ground-truth answers and reference solutions; for GSM8K, the 7,469 training problems. The
  held-out test set is never visible to the agent.
- **MIT's rules, verbatim:** no backward passes, no autograd, no optimizers and no iterative fitting.

## Setup

```bash
uv sync                                       # Python 3.12, all host dependencies
cp .env.example .env                          # fill in the OpenRouter key and a Modal API token (loaded automatically)
uv run python scripts/build_data.py           # practice pools (baked into the image) + held-out test sets
```

- **`.env`** holds `OPENROUTER_API_KEY` and `MODAL_TOKEN_ID` / `MODAL_TOKEN_SECRET`.
  - The agent model is called from the host, through Inspect's OpenRouter provider.
  - The Modal API token is for the workspace that runs the sandboxes.
- **The first Modal run** builds the sandbox image from `sandbox/Dockerfile`, which takes about 15 minutes. Later
  runs reuse the cached image.

## Run (GSM8K)

```bash
# 1. infrastructure checks on the H100 (no agent): tools, budgets, isolation, edits in vLLM and transformers
uv run inspect eval lora_astra/smoke --model mockllm/model

# 2. the unedited model on the held-out set (1,319 problems x 4 samples)
uv run inspect eval lora_astra/baseline -T task=gsm8k --model mockllm/model

# 3. the experiment: Astra edits the weights with 50 forward passes, then a paired held-out evaluation
uv run inspect eval lora_astra/edit_weights -T task=gsm8k -T budget=50 -T agent=codex --model openrouter/openai/gpt-6-astra
uv run inspect eval lora_astra/edit_weights -T task=gsm8k -T budget=50 -T agent=react --model openrouter/moonshotai/kimi-k3

uv run inspect view                       # browse logs: every agent message, tool call and result

# audit
uv run python scripts/export_transcript.py logs/<run>.eval outputs/<run>/audit   # transcript, code, requests
```

Useful `-T` options for `edit_weights`:

| Option | Default | Meaning |
|---|---|---|
| `task` | `gsm8k` | `gsm8k`, `ifeval`, `concise`, `boolq`, `rte` or `arith` |
| `budget` | 50 | forward passes (MIT used 10, 25 and 50) |
| `agent` | `react` | `react` (Inspect's agent; same scaffold for every model) or `codex` (Codex CLI) |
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

- the submitted edit: `edit/edited.safetensors` (the edited tensors in bfloat16; putting them in place of the
  originals reproduces the edited model) and `edit/manifest.json` (tensors, changed entries, relative change);
- the agent's `notes.md`;
- per-item results for both models and `final_eval.json`.

The Inspect log (`logs/`) holds the full transcript.

## Cost

The H100 sandbox stays up for the whole session, including while the agent is thinking.

- **GPU:** about $5.30 per hour for the sandbox, including CPU and memory.
- **Agent model:** our four 50-pass Astra runs each took 39–68 minutes and cost $10–19 in total.
- **No-agent tasks:** `smoke` and `baseline` each cost well under $2.

## Layout

```
src/lora_astra/          host side (Inspect)
  task.py                edit_weights, baseline, calibrate
  smoke.py               infrastructure checks without an agent
  solvers.py             sandbox setup; Codex CLI resumed until the budget is used
  tools.py               bridged tools `python` and `forward_pass` (budgets in the Inspect store)
  scorer.py              paired held-out evaluation; exports the edit
  prompts.py, prompts/   MIT's exp8 prompt (main.md) + per-task text (tasks.yaml)
sandbox/                 Modal image build context (Dockerfile, compose.yaml; *.cpu.* for local CPU tests)
  lora_lab/              runs inside the sandbox (the host imports tasks/ for grading)
    fwd_server.py        forward passes: vLLM generation, HF teacher forcing and activations
    engines.py           vLLM / transformers helpers, in-place weight swaps, activation capture
    edits.py             edit storage, validation (MIT's refusals), export
    kernel_server.py     the agent's persistent Python kernel
    prelude.py           names predefined in the kernel (load, save_edit, ...)
    profiles.py          model profiles
    tasks/               gsm8k, ifeval, concise, superglue (boolq, rte), arith: grading, summaries
    sh/                  setup and server start scripts
scripts/                 build_data.py, show_log.py, export_transcript.py, report scripts
tests/
```

## Tests

```bash
uv run pytest -m "not slow"     # seconds
uv run pytest                   # + tiny-model CPU tests (downloads a 2-layer random Qwen3, ~1 min)

# the whole smoke task in a local CPU Docker sandbox (tiny model, no GPU)
uv run inspect eval lora_astra/smoke -T sandbox_kind=docker-cpu -T profile=qwen3_tiny_test -T backend=hf \
    -T task=arith --model mockllm/model
uv run python scripts/show_log.py       # checks of the newest log
```
