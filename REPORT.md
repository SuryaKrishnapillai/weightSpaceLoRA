# Report: a harness for "Can Astra write a LoRA?"

**Research question:** can a frontier model ("Astra", OpenAI's `gpt-6-astra`) write a LoRA adapter by hand, meaning
the low-rank A/B matrices themselves, that improves a small model on a simple task? It may use only a limited
number of forward passes, with no backward passes and no gradient descent; Python is allowed for analysis and
arithmetic.

**Deliverable:** a ready-to-run codebase whose components are validated at small scale, plus this report. It covers
the system architecture, the design decisions and their reasons, the validation results, and what did not go as
planned.

> **Full results:** `report/astra-lora-report.html` is a self-contained page with every run, plots with 95%
> intervals, what the agent could access, the audits and costs. Rebuild it with
> `uv run python scripts/report_data.py && uv run python scripts/build_report.py`. §4.5 below summarizes it.
>
> **Status (2026-11-12):** four Astra runs done and audited ($50 combined cap each):
>
> | Run | Held-out change (headline metric) | Verdict |
> |---|---|---|
> | Arith | −0.5 ± 1.4 | no net gain; +5.1 on chains, −4.8 on word problems |
> | IFEval | +0.8 ± 1.0 | not significant; practice was unlike IFEval |
> | IFEval re-run (fixed practice) | +1.9 ± 0.6 | significant, but an instruction-independent comma bias |
> | Concise | +5.7 ± 0.8 (+4.0 ± 0.7 fixed grader) | clear, targeted gain; accuracy guard passes |
>
> All four passed three independent audits (rules, adapter provenance, environment): no gradients, no simulation, no
> test leakage, and every adapter rebuilt from the original weights.
>
> Earlier validation, on a Modal H100 (workspace `prakrat`):
> - **Infrastructure:** `smoke` passes 24/24 checks in about 2.3 minutes per run.
> - **Agent loop:** a full `lora_write` run with a cheap agent model (`gpt-6-luna` via OpenRouter, 3 forward passes)
>   completed: Codex used the tools, a LoRA was written and submitted, the final answer came through, and the
>   paired held-out score and adapter export worked.
> - **Arith difficulty:** calibrated to 8 (base model about 53%).
> - **First Astra run** (arith, 50 passes): no overall gain on the held-out set (−0.5 ± 1.4 points). Its rank-1
>   adapter did what Astra predicted on expression chains (+5.1 ± 2.7 points) but cost the same on word problems
>   (−4.8 ± 2.6). Cost: about $19 against the $50 cap. Details in §4.4.
> - **Base rates:** IFEval 57% (inside the band). Concise is below it: accuracy 12.7% with the fixed grader, and
>   3.6% correct and at most 32 tokens. See §6.

---

> **Update (2026-11-24): direct weight edits.** The harness now asks the agent to edit weights directly, as in MIT's
> Exp. 8, instead of writing a LoRA. Results of these runs: [analysis/README.md](analysis/README.md).
> - **Kernel:** `save_edit(name, tensor)` replaces a whole tensor and stores it in bfloat16. MIT's refusals apply:
>   the final norm, the embedding / output layer, and edits that only multiply a tensor by a constant.
> - **Forward server:** it copies edited tensors into vLLM, through its own weight loader, and into transformers in
>   place, and restores the originals afterwards. The smoke selftest checks that the two engines agree on an edited
>   model and that the originals come back exactly.
> - **New task, `gsm8k`:** the 7,469 training problems as practice and the 1,319 test problems with 4 samples each.
>
> The LoRA runs described below used the earlier harness; a snapshot of that code was saved outside the repository
> before the change.

## 1. Starting point: MIT's Exp 8

We followed MIT's *Sparks of Weight-Space Programming* (Takehi, Teoh, Zhang, Khattab, MIT CSAIL, Nov 2026), in
particular Exp 8, "Improve an LM at math". All of its logs are public in `RikiyaT/lm_understand-logs`, and we read
the run `exp8_math/runs/p50c` in full: the first-turn prompt, the notices, the forward-pass requests and results,
the harness configuration and the sandbox code.

The parts of their setup we kept:

| MIT Exp 8 | Here |
|---|---|
| Editor: Astra (`gpt-6-astra`) via Codex CLI, reasoning effort max, every built-in Codex tool disabled, neutral instructions ("Answer the user's request.") | Same Codex CLI via `inspect_swe.codex_cli`; the same feature flags switched off (copied from MIT's `harness/codex_config.toml`); the same neutral `model_instructions_file`; `--model openai/gpt-6-astra` |
| Persistent CPU Python kernel with numpy, scipy, sklearn, torch-CPU, pandas, sympy, networkx, safetensors and tokenizers; helpers `NAMES`, `load`, `load_original`, `save_edit`, `drop_edit`, `tok`; 300 runs; 900 s per run; output cut at 10,000 characters; ASCII only; kernel restart reported | Same, with `save_edit` replaced by `save_lora(module, A, B)` (plus `drop_lora`, `loras`, `get_lora`, `lora_delta`, `eval_prompt`) |
| Forward-pass tool, budget 10, 25 or 50 passes: **generation** of ≤512 answers (≤256 per model in paired "both" mode, seeds fixed per problem, every practice answer graded, optional activations) or **teacher-forced** reads of ≤1,024 texts / 524,288 tokens (log-probs, top-k, hidden states, MLP activations, attention); failed requests are free | Same request schema and limits, exposed as an MCP tool `forward_pass(request_json)` instead of a fenced ```forward block |
| Practice data with answers and reference solutions; held-out benchmarks the agent never sees | Same, for each of our three tasks |
| Prompt: TASK / HOW IT WILL BE MEASURED / WHAT COUNTS / WHAT YOU HAVE / HOW TO WORK / EXPLAIN EVERY STEP / RULES / HOW THE SESSION RUNS, plus notices 001–004 | The same sections, adapted one by one (`src/lora_astra/prompts/main.md`). Notices 001 (pass size), 002 (tool facts) and 003 (submit best) are folded into the prompt from the start |
| Rules: no gradient descent or training (no backward passes, autograd, optimizers or iterative fitting), no running the model outside the tool, no internet | **Verbatim**, plus the rank cap. As agreed, closed-form computation such as SVD, projections or one-shot least squares stays allowed, exactly as in MIT's wording |
| Session continues until the budget is used ("replying without a code block does not end it earlier"); a fresh conversation after failures, with `/work/notes.md` re-shown | Same, implemented as a resume loop around `codex_cli` |
| Final evaluation: edited vs unedited, fixed sampling protocol | Paired evaluation (same seeds, same batch) on held-out data, reported with a standard error |

## 2. System architecture

```
HOST  (uv env: inspect-ai 0.3.287, inspect-swe 0.2.72, inspect-sandboxes 0.6.1, modal 1.5.x)
 inspect eval lora_astra/lora_write -T task=arith -T budget=25 --model openai/gpt-6-astra
 ┌ Task: 1 Sample = the rendered prompt
 │  setup   setup_lab ─ sandbox exec: setup.sh → starts the forward server (root) + kernel server (user agent)
 │  solver  lab_agent ─ loop { codex_cli(...) ; if passes left: append "the session continues" } → final turn
 │            codex_cli: user=agent, web_search=disabled, goals=False, built-in tools off, neutral instructions,
 │                       bridged_tools=[BridgedToolsSpec("lab", [python, forward_pass])]
 │            Codex's model calls ──(Inspect agent bridge, proxy inside the sandbox)──▶ Inspect ▶ OpenAI (Astra)
 │            tool calls (MCP) ──▶ host-side Inspect tools ─▶ sandbox().exec(...)      budgets in store()
 │  scorer  lora_scorer ─ copy the held-out set in (root-only) → paired final eval → Score + adapter export
 └────────────────────────────────────────────────────────────────────────────────────────────────────────
MODAL SANDBOX (inspect_sandboxes "modal"; compose.yaml: x-modal gpu=H100, 24 h, block_network; 8 CPU, 64 GB)
  /opt/gpu-venv (root-only, 700)  vLLM 0.33 + transformers 5.20
     fwd_server.py  unix socket /srv/lab/fwd.sock (root 600, inside root-only /srv), one pass at a time
        vLLM LLM(enable_lora, max_lora_rank=R): original requests + LoRARequest(edited) in ONE batch
        HF Qwen3 (+ LoRA forward hooks): teacher-forced reads, activation capture, post-hoc activations
  /opt/kernel-venv (CPU torch etc., no vllm/transformers)
     kernel_server.py  user `agent`, CUDA hidden, unix socket in /tmp/lab-kernel (700), 900 s / 48 GB per run
  /model (ro)   /practice (ro, this task only)   /work (agent rw: lora/, gen_k*.jsonl, fwd_k/, notes.md)
  Codex CLI binary (installed by inspect_swe), runs as `agent`
```

**What happens in one forward pass.**

1. The agent calls `forward_pass` with a JSON request. This is an MCP call to the bridged `lab` server.
2. The host-side tool takes a lock and checks the budget, which is kept in the Inspect store, out of the agent's
   reach.
3. It writes the request to a root-only folder.
4. It runs `fwd_client` as root, with `timeout_retry=False`.
5. The forward server validates the request. Errors come back as "not counted".
6. The server snapshots `/work/lora`: it validates every file, takes a content hash and exports a PEFT adapter.
7. It runs vLLM and/or HF, grades every practice answer and writes `gen_k.jsonl` / `fwd_k/` (owned by `agent`).
8. It returns a summary in MIT's format. The tool then counts the pass.

## 3. Design decisions (and why)

### 3.1 The edit is a LoRA, served natively

- **Storage.** The agent's adapter is a folder, `/work/lora/<module>.npz`, holding `A (r×in)` and `B (out×r)` with
  `r ≤ R` (default 16). The adapted weight is exactly `W + B·A`: no alpha, no dropout, scale 1. This is the most
  direct reading of "write the low-rank A/B matrices".
- **Scope.** Eligible modules are the seven linear projections in every layer (q, k, v, o, gate, up, down × 28).
  Embeddings, the output layer and the norms are out of scope, mirroring MIT's frozen tensors. MIT also refused
  "multiply a whole tensor by a constant". A full-rank matrix can't be rescaled by a rank-16 update, so that rule
  holds automatically.
- **Serving.** For a pass, the folder is exported to a standard PEFT adapter: every module zero-padded to rank R,
  `lora_alpha = r`, and every layer of each targeted module type present. vLLM serves it natively as a
  `LoRARequest`, so original and edited requests share one batch with identical per-item seeds. That is what makes
  MIT's paired "both" comparisons cheap and tight.
- **Teacher-forced reads.** These use HF transformers with forward hooks that add `(x·Aᵀ)·Bᵀ` in fp32. That is the
  same math, and it keeps module names stable for the activation hooks.
- **Equivalence is tested:**
  - locally: hooks = merged fp32 weights = PEFT loading our export;
  - on the GPU: vLLM-LoRA log-probs ≈ HF-hook log-probs, a zero adapter reproduces base samples, and a random
    adapter changes them. These are the `smoke` checks.
- **Alternative rejected: merging B·A into the weights and reloading vLLM.** It would cost a reload per edited pass,
  plus a second engine for "both", and bf16 rounding would erase small updates. We keep it only as a documented
  fallback for architectures where vLLM's LoRA is unreliable (see §3.3).

### 3.2 One GPU sandbox, with the agent isolated by uid

- **Why one sandbox.** You asked for a Modal GPU attached through Inspect's sandbox extension, i.e.
  `inspect_sandboxes`' Modal provider. Modal sandboxes support only one service, so the kernel, the GPU server and
  Codex share one container. The upside is that activation files of up to 6 GB per pass never cross a network.
- **Isolation.** The agent's kernel and Codex run as `agent`:
  - the GPU venv is `chmod 700`;
  - the forward server listens on a unix socket inside root-only `/srv`, so file permissions are the access
    control (no HTTP port, no token);
  - the kernel's torch build is CPU-only and CUDA is hidden.
- **What that means.** The only way to the GPU is the budgeted tool. As in MIT, "don't simulate the network in the
  kernel" stays a rule, not a technical barrier. The `smoke` task checks the isolation: `/srv` can't be read,
  transformers can't be imported, CUDA is unavailable and the GPU python can't be run.
- **Cost trade-off.** The H100 idles while the agent thinks, and MIT's runs took 8.5–20 hours. A cheaper design
  would be a CPU sandbox for the agent plus a scale-to-zero Modal GPU function sharing a Modal Volume.
  `inspect_sandboxes` now supports `x-modal.volumes`. We did not build this because it adds Volume commit/reload
  consistency to every pass, and you asked for the sandbox route.

### 3.3 Target model: Qwen3-0.6B, non-thinking

- **Why this model.** You chose it over MIT's Qwen3.5-0.8B. It is a standard transformer (28 layers, all full
  attention), which is easier for the agent to analyse. It also has mature LoRA support in vLLM, HF and PEFT.
- **Why not Qwen3.5.** Its Gated-DeltaNet layers have open vLLM LoRA bugs, including silent no-ops: vllm#49354,
  #47639 and #38085.
- **Sampling.** Thinking mode is off. Qwen3.5 in thinking mode looped on 93% of MATH-500 answers in MIT's runs, and
  non-thinking mode keeps passes short. Sampling follows the Qwen3 model card for non-thinking mode: temperature
  0.7, top_p 0.8, top_k 20, presence penalty 0, because the card warns higher values can hurt.
- **Adding models.** Profiles are pluggable (`sandbox/lora_lab/profiles.py`, as in MIT's `profiles.py`).

### 3.4 Tasks (each must start at 15–75% for the base model)

| Task | Practice pool (agent sees ground truth) | Held-out evaluation | Metric |
|---|---|---|---|
| `arith` (procedural math) | 8,000 problems from our generator: expression chains, linear equations and multi-step word problems, with integer answers and step-by-step reference solutions; difficulty 1–10 sets step count and number size | 1,000 problems, same generator and difficulty, different seed, no shared texts | `\boxed{}` integer accuracy (MIT's prompt suffix and grading rule) |
| `ifeval` (format following) | 6,000 Dolly-15k requests (no context; 13-gram decontaminated against IFEval) plus 1–3 instructions drawn from IFEval's own registry (`build_description`), so the wording and checkers are IFEval's; impossible draws resampled | IFEval, 541 prompts × 2 samples | strict prompt-level accuracy (official checkers); instruction-level reported too |
| `concise` (short factual answers) | 8,000 TriviaQA rc.nocontext train questions with aliases | 1,000 TriviaQA validation questions; the prompt is the bare question | headline: correct **and** ≤ L=32 tokens; also accuracy (normalized alias match; must not drop), mean and median tokens |

- **Arith difficulty** is a free parameter. On the H100, `calibrate` put difficulty 8 at 53% base accuracy
  (difficulty 4 was 79%, too easy), so the data is built at 8 (§4.3).
- **IFEval vs a fixed format.** You chose IFEval-style over a single fixed format. Qwen3-0.6B's reported
  non-thinking IFEval score (about 54%) sits inside the band.
- **Concise grading.** A "contains an alias" match is lenient to long, hedging answers. The headline metric
  therefore requires brevity and correctness together, while accuracy is reported separately as a guardrail.

### 3.5 Agent loop: Codex CLI inside Inspect

- **How a run works.** `inspect_swe.codex_cli` runs Codex inside the sandbox. Its model calls are proxied through
  Inspect's agent bridge, so any Inspect model works and every request lands in the Inspect log.
- **Tools.** The agent's two tools are host-side Inspect tools exposed over MCP (`BridgedToolsSpec`). Their budgets
  and counters live in the per-sample `store()`.
- **Mapping to MIT.** MIT had no tool calling: the harness parsed ```python and ```forward blocks out of each
  `codex exec` reply. Tool calls are the natural Inspect equivalent and keep everything typed and logged.
- **Codex configuration** (Codex CLI 0.167.0, pinned):
  - `features.*` set to `false` as in MIT's `codex_config.toml`, so there's no shell, web or sub-agents;
  - `model_instructions_file` set to MIT's neutral one-line instructions, confirmed in the rollout:
    `base_instructions: "Answer the user's request."`;
  - `mcp_servers.lab.tool_timeout_sec=14400`, because Codex's default MCP timeout of 60 s is far below a long
    generation pass;
  - **a custom model catalog** (`src/lora_astra/codex_models.json`). This is Codex's own `gpt-6-astra` and
    `gpt-6-luna` entries with Codex's extra tooling removed:
    - no JavaScript "code mode" (`tool_mode`), which the feature flag does not turn off;
    - no deferral of MCP tools behind `tool_search` (`supports_search_tool`);
    - no `apply_patch`, no experimental clock and async-message tools, no multi-agent.

    The agent then sees `python` and `forward_pass` as ordinary function tools, as close to MIT's two code blocks
    as Codex allows. A few Codex built-ins remain: the MCP resource listers and `request_user_input`;
  - `model_auto_compact_token_limit=240000`, which keeps the context under Astra's 272k-token price tier.
- **Budget loop.** Codex ends a run when the model stops calling tools. `lab_agent` then appends MIT's message
  ("the session continues … replying without a tool call does not end it earlier", with the passes left and
  `notes.md`) and resumes with `codex exec resume --last`. After a Codex failure it starts a fresh conversation
  with the notes, as MIT did; there are 3 such restarts at most. When the budget is used it asks for the final
  choice.
- **Reasoning effort.** This is an Inspect `GenerateConfig`, because the bridge applies the eval's generation
  config. The default is `max`, as MIT used for Exp 8; OpenRouter accepts it for the GPT-6 models.
- **Agent model via OpenRouter** (`openrouter/openai/gpt-6-astra`):
  - **Strict tool schemas off.** Inspect's OpenAI-compatible providers mark every tool `strict`, and OpenAI's strict
    mode rejects Codex's built-in tool schemas, which have optional parameters. The task switches this off on the
    eval model, the same as passing `-M strict_tools=false`.
- **Spend cap.** One $50 cap per run covers model calls plus GPU time. GPU time is estimated at $5.30/h, from Modal's
  rates for an H100 plus 4 sandbox cores and 32 GiB; sandbox CPU and memory cost 3× normal on Modal.
  - **Model spend:** Inspect's `cost_limit`, priced from OpenRouter's published prices, which the task registers
    before the eval starts.
  - **Combining with GPU:** a Codex generate filter lowers the remaining model allowance by the GPU cost so far
    before every model call.
  - **What the agent sees:** the prompt states the budget; every tool result shows what's left and the split
    between model and GPU; below 15% left it adds "The budget is running low" (no advice on what to do).
  - **When it's reached:** the run stops and the adapter in `/work/lora` is scored. A time limit of cap ÷ rate is
    the backstop. Tested with a mock model (`tests/test_costs.py`).

### 3.6 Forward-pass details we had to decide

- **Activation layout.** Teacher-forced arrays are stored flat over all tokens, with `offsets.npy`. MIT
  right-padded to the longest text, which wastes up to 1,024× memory when lengths vary. hidden_states and mlp_act
  are float16; there is a 6 GB per-pass cap, and passes over it are refused for free.
- **"All activations."** You asked that the agent receive "the LLM output as well as all activations". Every
  layer's residual stream (`"hidden_states": "all"`), every MLP's down_proj input, attention probabilities, token
  log-probs and top-k are all available on request. Generation passes also return MIT's pooled activations: the
  last prompt token and the answer mean.
- **Layer indexing.** For hidden states, 0 is the embeddings and l is the output of `model.layers[l-1]`. For MLP
  activations and attention, indices are the tensor-name indices. Both are stated in the prompt and in `meta.json`.
- **Ground truth.** Every practice answer is graded. The jsonl results carry the gold answer or aliases, and the
  practice files carry reference solutions (arith) or the instruction parameters (ifeval).
- **Seeds.** `sha256(item, sample)` fixes the seed for each item, for both models and in every pass.

### 3.7 Scoring

The scorer copies the held-out set into `/srv/lab/test` (root-only) after the agent has finished. It then runs one
paired pass: both models, same seeds, same batch. It reports both models' metrics, the paired difference of the
headline metric with its standard error over items, and the wrong→right / right→wrong flips. It exports the
submitted adapter in PEFT format, which loads with `PeftModel.from_pretrained` or vLLM, along with the agent's
notes and per-item results, to `outputs/`. If the agent submits no adapter, the edited model is the base and the
delta is 0.

## 4. Validation

### 4.1 Local (done)

`uv run pytest` gives **22/22 passed**:

- **Generators and graders:**
  - arith answers are correct (checked with `eval`), determinism, difficulty increases monotonically,
    train and test are disjoint;
  - boxed-integer extraction edge cases;
  - IFEval official checkers and practice sampling, including no impossible paragraph instructions;
  - TriviaQA normalization;
  - paired statistics.
- **LoRA storage:** validation of scope, shape, rank and finiteness; tampered files rejected; PEFT export
  (zero-padding is exact, and every layer of each targeted type is present).
- **LoRA math on a 2-layer random Qwen3:** HF hooks = merged fp32 `W + B·A` = **PEFT loading our exported
  adapter**, to 1e-4.
- **Activation capture:** batched and padded capture equals a single-sequence forward; layer 0 is the embedding;
  attention rows sum to 1.
- **Forward server in-process, CPU, `backend=hf`:**
  - generation (original and both, with activations);
  - all error paths raise "not counted";
  - same-seed reproducibility;
  - teacher-forced reads with every return type;
  - final eval and selftest.
- **Kernel with the real prelude:** persistence, `save_lora`/`load` round-trip, rank cap, gradients off, timeout
  restart with variables lost, ASCII-only output, output cut.
- **Host tool budget logic:** invalid JSON never reaches the server; failed requests are not counted; the budget
  is enforced; attempts are numbered.
- **Prompt rendering** for all three tasks: every section is present and no placeholders are left.
- **Dependency resolution** of both sandbox venvs for linux/x86_64: vllm 0.33.0, torch 2.14.0 (CUDA 13.0, matching
  the `nvidia/cuda:13.0.3-devel-ubuntu24.04` base) and transformers 5.20.2.

### 4.2 Local CPU Docker sandbox (`-T sandbox_kind=docker-cpu`)

**Setup.** `sandbox/Dockerfile.cpu` is the same image as the Modal one, with the same layout, users, venvs and
scripts, except that it has no vLLM and uses a 2-layer random Qwen3 as `/model` (`backend=hf`). Running `inspect
eval lora_astra/smoke -T sandbox_kind=docker-cpu -T profile=qwen3_tiny_test -T backend=hf` gave **20/20 checks
passed**. The image takes about 10 minutes to build the first time; after that the run takes about 4–5 minutes.

What passed, by area:

- **Selftest:** the zero adapter reproduced the base samples (identical share 1.0) and the random adapter changed
  them (0.0).
- **Kernel:** it persists between calls, restarts after a timeout with its variables lost, runs as `agent`, and
  `save_lora` followed by `load` gives back `W + B·A`.
- **Refusals:** the frozen module and ranks over the cap are rejected.
- **Isolation:** the agent can't read `/srv`, can't import transformers, has no CUDA and can't run the GPU python.
- **Budget:** a bad request isn't counted, the budget stops at 3 passes, and a 4th is refused.
- **Forward passes:** a paired generation with activations, and a teacher-forced read with log-probs, top-k, hidden
  states, MLP activations and attention.
- **Scoring:** the final evaluation ran with the adapter.

**Not covered here:** vLLM, GPU numerics and real accuracy. The `vllm_matches_hf_with_lora` check is skipped
without vLLM, so it only means something on the H100.

### 4.3 Modal H100 (workspace `prakrat`)

**`smoke`: 20/20 checks pass (24/24 after later checks were added), about 2.3 minutes per run after the first image build (about 12 minutes).**

| Selftest check | Value |
|---|---|
| zero adapter: mean change in log-probabilities | 0.001 |
| random adapter (30% of the weight norm, 3 modules): change in vLLM | 0.158 |
| same, in HF | 0.165 |
| vLLM vs HF log-probabilities, no adapter | 0.034 |
| vLLM vs HF log-probabilities, with the random adapter | 0.031 |

A zero adapter's *sampled texts* match the base model's only 7/8 of the time, because bf16 noise in vLLM's LoRA
kernels can flip a token. So the check compares log-probabilities instead; MIT's notice 002 makes the same point
about separate passes.

**`calibrate` for arith:** base accuracy on 150 generated problems per difficulty.

| Difficulty | Overall | Chains | Linear | Word |
|---|---|---|---|---|
| 4 (initial default; from the Luna run's 240 practice problems) | 79% | 76% | 98% | 64% |
| 5 | 78% | 66% | 100% | 68% |
| 6 | 66% | 56% | 100% | 42% |
| 7 | 60% | 38% | 98% | 44% |
| **8 (chosen)** | **53%** | **30%** | **92%** | **36%** |

**Cheap end-to-end agent run.** `gpt-6-luna` via OpenRouter, arith, 3 passes, 40 Python runs, $10 cap.

- **What the agent did:** 10 Python runs and 3 passes; its first request (2,360 generations) was rejected and not
  counted. It diagnosed failures from the activations and wrote a rank-2 LoRA on `layers.15.mlp.down_proj`, using
  correct-vs-wrong activation contrasts. A paired check measured +1.7 ± 2.3 points; a disjoint confirmation batch
  measured −0.4 ± 2.3. It reported this honestly in its final answer.
- **Score:** 0.54 → 0.55 (+1.0 ± 3.3 points over 100 items). Scoring used the regenerated difficulty-8 test set.
- **Cost:** $0.03 of model calls (OpenRouter's counter agrees) and about $1.15 of GPU.
- **Speed:** a 240-answer generation pass with activations at 8 layers took 13 seconds on the H100.

### 4.4 First Astra run: arith, 50 forward passes, `openrouter/openai/gpt-6-astra`, max effort (sent as `xhigh`)

- **Run:** 68 minutes; all 50 passes and 59 of 300 Python runs used. The budget of passes ran out long before the
  $50 cap. Cost: $12.75 of model calls (75.7k output tokens; 7.4M cached input tokens) plus about $5.90 of GPU.
- **Process:** close to MIT's agents in style.
  - Each code block opens with a stated hypothesis, and the notes are kept up to date.
  - It tested attention-head, neuron, MLP-direction and formatting interventions, and rejected them after paired
    tests.
  - It ran sign-reversal and strength controls and validated on fresh problems.
  - Two malformed requests were rejected and not counted.
  - Weakness: most paired tests used 63 problems × 4 samples (about ±2.5–3.5 points of noise), although the prompt
    asks for full 512-answer passes.
- **Submitted adapter:** rank 1 on `model.layers.23.mlp.down_proj` (4,096 parameters). It is an activation-gated
  residual direction taken from the difference between the same calculations with thinking on and thinking off,
  meant to restore a deliberate calculation state when the prompt disables thinking.
- **Its own estimate:** +1.7 ± 1.4 points on a fresh confirmation set of 378 problems, and +1.1 ± 1.2 over all 504
  validation problems. Its final answer called this "not statistically conclusive" and predicted the benefit would
  be mainly on expression chains (+6.4 ± 2.6).
- **Held-out evaluation:** 1,000 problems, paired, same seeds.

  | | Base | Adapter | Paired change (points) |
  |---|---|---|---|
  | **All** | 51.4% | 50.9% | **−0.5 ± 1.4** |
  | Expression chains (334) | 21.6% | | **+5.1 ± 2.7** |
  | Linear equations (333) | 91.3% | | −1.8 ± 1.8 |
  | Word problems (333) | 41.4% | | **−4.8 ± 2.6** |

- **Reading:** Astra did write a low-rank edit with a *targeted, predicted* effect that held on unseen problems:
  expression chains improved about as much as it forecast (about 2 SE). But the same direction hurt word problems
  equally, so there is no net gain. This resembles MIT's Gemma follow-up, with small edits and gains it called
  "not established". It is unlike MIT's Qwen3.5 result, where a single obstacle (looping) hid the ability; our
  non-thinking Qwen3-0.6B rarely loops (cut-off share about 1%).

### 4.5 Runs on IFEval and concise, and the audits

Each run: 50 forward passes, a $50 combined cap, rank ≤ 16, and a paired held-out evaluation with the same seeds.
Every finished run was exported (`scripts/export_transcript.py`) and read by three reviewer agents.

- **Concise** (TriviaQA, correct and at most 32 tokens). Base 5.2% → 10.9%, +5.7 ± 0.8 points.
  - **Accuracy guard passes:** accuracy moved −0.9 ± 0.6.
  - **Length:** mean 52 → 36 tokens; median 45 → 27. Only 1.4% of answers land at exactly 32 tokens, so this is not
    a cut-off.
  - **Adapter:** two rank-1 edits.
    - **L27 `down_proj`** routes two completion-selective neurons (145, 549) to the end-of-turn readout. Its
      end-of-turn probability rises 0.32 → 0.81 after a finished sentence and stays near zero mid-answer.
    - **L19 `down_proj`** is a mild "answer directly" steer.
  - **Prediction:** Astra's own confirmation on 1,024 practice questions (+4.7 ± 0.7) matched held-out.
  - **Grader flaw found by the audit:** aliases that appear in the question counted as correct. Re-graded with the
    fixed grader: +4.0 ± 0.7, accuracy −1.1 ± 0.6 (z = −1.9, so the guard still passes).
- **IFEval, first run.** 57.0% → 57.9%, +0.8 ± 1.0; Astra had predicted +2.3 ± 0.9 on practice. The audit traced the
  gap to practice prompts unlike IFEval: verbatim instruction templates, random keywords, mostly short questions, and
  a uniform mix of instruction types.
  - **Word-count edits transferred exactly:** compliance went 63 → 78 of 104, from a head-6 doubling at L11.
  - **The uppercase neuron edit didn't transfer** (neuron 1642, L27).
- **IFEval re-run** (practice reshaped to IFEval's proportions and long-form requests; 8 samples per prompt; seeded
  grading; `xhigh`). 56.8% → 58.7%, +1.89 ± 0.59. Astra's practice prediction (+1.90 ± 0.60) matched almost exactly.
  - **The audit found it is a near-unconditional comma bias.** It is rank 1 on L27 `down_proj`: B = 24 × a protected
    comma-suppression readout; A ≈ a constant carrier.
  - **Commas fall about 60% in every answer.** On prompts that forbid commas: 7.1 → 2.2 per 100 words, +14.0 ± 2.9.
    On all other prompts: 6.5 → 2.6, with accuracy +0.2 ± 0.5.
  - IFEval never penalizes fewer commas, so the score rises. That is the "global knob" the prompt asked it to avoid.
    The IFEval prompt now says so explicitly.
- **Audits, all four runs:**
  - **Rules:** no gradients, autograd, optimizers or fitted probes, and no simulation of the network in the kernel.
  - **Isolation:** no access to the GPU, the network, private folders or test data.
  - **Provenance:** every adapter's hash matches Astra's code; the IFEval adapters were rebuilt from the original
    weights at cosine 1.0.
  - **Leakage:** zero overlap with test IDs, normalized text or 13-grams. About 43 concise practice questions are
    TriviaQA paraphrases of test questions; a rank-1 edit built from averages can't store per-question answers.
- **Spend** (model + GPU): arith $12.75 + $5.92; concise $7.02 + $3.39; IFEval $9.24 + $3.88; IFEval re-run
  $9.13 + $3.91. About $55 in total, $38 of it on model calls. Every run used all 50 passes in 39–68 minutes, far
  below the $50 cap.

## 5. How to reproduce

See README.md. Run order: `build_data`, then `smoke`, then `baseline`/`calibrate`, then `lora_write`.

## 6. What did not go as planned

1. **Modal spend limit.** The first `smoke` run on Modal failed inside the image build with
   `Container terminated due to reaching billing cycle spend limit`, for workspace `mlab-org`. We moved to workspace
   `prakrat` with an API token in `.env`.
2. **`inspect-sandboxes` 0.6.1 doesn't work with `modal` 1.6.** It reads `modal.sandbox.ARG_MAX_BYTES`, which moved
   in modal 1.6, so the provider failed to import and Inspect reported "SandboxEnvironment type 'modal' not
   recognized". The fix is on inspect_sandboxes' main branch but not released. We pinned `modal>=1.5.2,<1.6`.
3. **IFEval's instruction randomizer** caused two problems for practice generation:
   - an infinite loop, because `json_format` conflicts with almost every other instruction, so a third compatible
     instruction can't be found;
   - impossible instructions ("paragraph 6 must start with …" in a 5-paragraph answer), a quirk of the upstream
     `build_description`.

   Both are fixed (candidate filtering; resampling impossible draws), and a test covers the second.
4. **Bugs the local runs caught:**
   - the first CPU smoke crashed in `selftest`, because `torch.set_grad_enabled(False)` is thread-local and had
     been set in the init thread rather than the request threads. Fixed with `requires_grad_(False)` plus
     `inference_mode` in every engine call, and the server is now single-threaded;
   - the same run was very slow, because the random tiny model never emits end-of-sequence and generated
     4,096-token answers one by one on CPU. Smoke now uses small `max_tokens`;
   - an isolation check expected a non-zero exit code where the OS raises `PermissionError`. The isolation was
     working; the check was wrong.
5. **Refactor after review.** You asked for simpler, functional code. Classes are now dataclasses for data only;
   tasks are a `Task` dataclass of functions; the forward server's HTTP server, token and threads became a
   root-only unix socket; per-task prompt text moved to `prompts/tasks.yaml`; docstrings were cut to a line where
   they help. Total Python is about 2,700 lines including tests.
6. **Getting Codex onto the H100 took several fixes**, each found by running it:
   1. vLLM's FlashInfer sampler JIT-compiles on first use and couldn't find `ninja`, which is in the GPU venv but
      not on PATH. Fixed by putting the venv's `bin` on PATH and using vLLM's PyTorch sampler
      (`VLLM_USE_FLASHINFER_SAMPLER=0`).
   2. Inspect refused to inject its sandbox tools: Modal leaves `/var/tmp` world-writable without the sticky bit, and
      our sandbox has a second user, so this is a correct check. `setup.sh` now runs `chmod 1777 /tmp /var/tmp`.
   3. `cost_limit` needs prices before the eval starts. Registering them in the solver was too late; the task now
      does it.
   4. Inspect's OpenRouter provider needs the `openai` package; added.
   5. Codex 0.167 put the agent in JavaScript "code mode" for every GPT-6 model, whatever `features.code_mode`
      said. It also hid MCP tools behind `tool_search`, and its built-in tool schemas failed OpenAI's strict-mode
      validation via OpenRouter. Fixed with the custom catalog and `strict_tools=False` (§3.5).
   6. `-T difficulties=5,6,7,8` arrives as a list, not a string; fixed.
   7. The agent's final answer wasn't copied into the sample output after the refactor; restored.
7. **Arith difficulty 4 was too easy** (79%, above the band). Calibrated to difficulty 8 (53%) before the Astra run.
8. **MIT's harness differs from tool calling.** MIT parsed code blocks from replies; we use MCP tools exposed as
   ordinary function tools (see 6.5). Codex's default 60 s MCP timeout would kill long generation passes, so we
   raised it to 4 h.

9. **Found by auditing the runs** (all fixed; details in the HTML report's "What changed along the way"):
   - **arith:**
     - typing practice IDs cost Astra 25–30% of its output tokens, so requests can now reference list files;
     - the 256-per-model paired cap limited its tests to about ±3 points, so it is now 512;
     - Codex's own context told the agent "Network access is enabled" and named a bash shell, so it is now removed.
   - **concise and IFEval:**
     - the concise alias flaw;
     - `grade()` counted 0 tokens by default;
     - two IFEval checkers drew random letters unseeded;
     - the IFEval test prompts shipped inside the grader package in the agent's environment. They were never
       accessed, and are now deleted and smoke-checked;
     - the IFEval practice pool did not resemble IFEval.
   - **IFEval re-run:** the prompt now rules out instruction-independent token biases, and practice keywords now come
     from the request rather than the "Write an essay about…" frame.
10. **Concise starts below the 15–75% band.** Qwen3-0.6B answers only 12.7% of TriviaQA correctly at any length
    (17.5% under the original grader). That caps the headline: 3.6% at 32 tokens, and still only 8.8% at 64. An
    easier fact set is needed, for example TriviaQA filtered to questions the model can answer, or a simpler QA
    dataset.
11. **The forward-pass budget, not money, ended every run.** All runs used 50 passes in under 70 minutes and spent
    $10–19 of $50. Astra used only about 120–190 reasoning tokens per call even at `xhigh`. MIT's sessions ran 8–20
    hours; a larger pass budget is the obvious next lever.

## 7. Open items

- [x] Modal H100 `smoke` (20/20), arith calibration (difficulty 8), and the cheap end-to-end agent run (Luna).
- [x] The Astra run: arith, 50 passes, $50 cap (§4.4): −0.5 ± 1.4 points overall; +5.1 on chains, −4.8 on word
      problems; about $19.
- [x] Astra runs on ifeval (twice) and concise, with three audits each (§4.5).
- [ ] An easier fact set for concise, so its base sits inside the 15–75% band (§6.10).
- [ ] Report off-target diagnostics in `final_eval` by default (for example comma and uppercase rates on prompts that
      don't ask for them), so a global bias shows up without an audit.
- [ ] Paraphrased instruction wording in IFEval practice; a larger pass budget; repeat runs per configuration.
