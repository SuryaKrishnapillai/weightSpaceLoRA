# Standardizing the weight-space study

> **Decisions (2026-11-24):**
> - **Base model:** Qwen3-0.6B, thinking off.
> - **Benchmarks:** IFEval, GSM8K, and TriviaQA for compaction.
> - **Agent arms edit the weights directly,** as in the MIT blog (`save_edit`), instead of writing a LoRA.
> - **First experiment:** GSM8K only. It measures the base model, runs Astra with 50 forward passes and the 7,469
>   GSM8K training problems as practice, and evaluates on the 1,319 test problems with 4 samples each.
>
> The sections below are the earlier proposal; where they disagree, these decisions win.

**Goal.** We compare five ways of producing a LoRA for the same model on the same tasks:

- frontier agents writing the A/B matrices by hand (Astra, and Kimi or GLM);
- gradient training (AdamW, Muon);
- zero-order training (MeZO).

Everything below is fixed once, in code, so each arm can run in parallel and every result is comparable.

## 1. Base model: keep Qwen3-0.6B, thinking off

- **Already validated:** 24/24 smoke checks, calibrated tasks, four audited Astra runs.
- **Standard transformer:** attention maps in every layer, mature vLLM LoRA serving, plain PEFT for the optimizer arms.
- **Cheap passes:** non-thinking answers are short.
- **Base scores in or near the band** (Qwen3 report, non-thinking):

  | Eval | Base score |
  |---|---|
  | MMLU-Redux | 44.6 |
  | Multi-IF | 33.3 |
  | IFEval | 54.5 (57.0 in our run) |
  | MATH-500 | 55.2 |

**Why thinking off.** "Off" means the chat template inserts an empty thinking block, so the model answers directly. It still reasons when asked to, but in the visible answer: our arith answers averaged 485 tokens of step-by-step work. We chose off for three reasons:

- **Passes stay cheap,** and short enough to read activations over the whole answer.
- **Small thinking models often loop until the token limit,** which turns every task into loop repair.
- **Thinking pushes math above the band:** MATH-500 is 77.6 with thinking on, against 55.2 off.

The cost is that "compaction" then means shorter visible answers or visible reasoning, not shorter thinking traces.

**Why not the blog's model (Qwen3.5-0.8B, thinking on)?** Comparability with MIT is the only strong reason, and it costs a lot:

- **Its baseline was dominated by loops.** 93% of base answers hit the 32k-token limit. Most of MIT's gains (for example MATH-500 7.9 → 48.1) came from ending those loops, so we would mostly be measuring loop repair.
- **Thinking-on passes cost an order of magnitude more or worse.**
- **Harder architecture:** three of every four layers use linear attention (Gated DeltaNet), with no attention maps and less mature vLLM LoRA support.
- **With thinking off, it scores like Qwen3-0.6B** (IFEval 52.1, MMLU-Redux 48.5).

For a second model later: Qwen3.5-0.8B non-thinking as a replication anchor, or Qwen3-1.7B as a scale check (mostly above 50%, so it needs harder evals).

## 2. Evals

**Selection rules:** graded by code (no LLM judge), a training split disjoint from test, base model at 20–50% (a heuristic), short answers where possible, at least about 300 test items.

| Slot | Primary eval | Base, Qwen3-0.6B | Practice / training pool | Alternatives |
|---|---|---|---|---|
| Math | MATH-500 (the blog's headline eval) | 55.2 reported. Levels 4–5 only if we need it lower | MATH train (7.5k, with solutions) | **Procedural arith:** 53% at difficulty 8, tunable, unlimited fresh data, no contamination. Keep it as the dev and smoke task. **GSM8K:** used in the blog; the pretrained base checkpoint scores 59.6 (4-shot). |
| Instruction following | IFEval | 57.0 measured | Our IFEval-shaped pool from the Dolly dataset | **IFBench:** new constraint types, with a separate training set of constraints. Reported at 23% for 0.6B with thinking on. Score it on every adapter as a transfer check. |
| Concise / compaction | Concise answers to questions the model knows: TriviaQA filtered to items the base model answers correctly; score = correct and ≤ L tokens | Expect about 20–30%, since 28% of correct answers were ≤ 32 tokens in our run. Tune L to land in the band. | TriviaQA train, filtered the same way | **Concise reasoning:** GSM8K, correct within L tokens |
| General knowledge | MMLU-Redux | 44.6 | MMLU validation + auxiliary train | **MMLU-Pro** (10 options). Drop TriviaQA accuracy (12.7%) and GPQA (22.9, near chance). |

**Caveats:**
- **Knowledge gains will come from elicitation and format, not new facts.** Watch for a bias toward one answer letter on multiple-choice evals.
- **Use different seeds** for filtering on base-model correctness and for the evaluation.
- **"Compaction" as context summarization is out of scope for v1;** it would need an LLM judge.

## 3. What to standardize

1. **One versioned task card per eval, in code:** model revision, chat template, thinking off, sampling (temperature 0.7, top-p 0.8, top-k 20), max tokens, prompt format, grader, primary and guard metrics, and split files with hashes. Every arm imports it; any change bumps the version.
2. **Same data for every arm.** The practice pool is what agents see and what the optimizer arms train on. A dev slice of it serves early stopping and the agents' own checks. The test split is never seen, and each adapter is scored on it once.
3. **Same scorer.** Paired, k samples per item with fixed seeds, standard error over items.
   - **Agents** submit edited tensors (any tensor except the final norm and embeddings, in bfloat16).
   - **Optimizer arms** that train a LoRA produce a restricted kind of edit.
   - **Report** every arm's edit size: tensors touched, changed entries, relative change.
4. **Same objective for the optimizer arms.** IFEval and concise have no reference answers, so we build training targets once, by rejection sampling from the base model with the task grader. AdamW, Muon and MeZO all train on those same targets.
5. **A common compute unit.** Log target-model tokens processed (prompt + generated; a backward pass counts as 2 forward) and GPU-hours for every arm. Report score against budget at matched points (for example 10, 25 and 50 agent-pass equivalents), plus each optimizer run to convergence as its ceiling.
6. **Agent arms identical except for the model:** same Codex harness, prompt, two tools, pass budget and wall-clock cap. Record dollars and reasoning tokens rather than equalizing them. First check with a cheap run that Kimi and GLM handle tool calls through Codex.
7. **Score every adapter on every task plus the knowledge guard,** with off-target diagnostics (length, punctuation, answer-letter distribution). The IFEval comma bias was found only by audit; this makes catching it routine.
8. **Replicates:** at least 3 runs per agent × task × budget and 3 seeds per optimizer configuration. A single run is not a result.

## 4. Open decisions

- MATH-500 in full, or only its harder levels.
- IFEval or IFBench as the primary instruction-following task.
- Knowledge as a fourth task, or only as the guard.
- **What "compaction" means.** Three options:
  - shorter visible answers, with thinking off (the current concise task);
  - shorter visible reasoning on math, with thinking off (correct within L tokens);
  - shorter thinking traces, with thinking on for that task only. Measure the loop and truncation rates first.
- Pass budgets and the dollar cap for agent runs.

**First step:** add each candidate eval as a task module (grader + splits), then measure its base score under our protocol with the existing `baseline` task on Modal. That's about 1–2 H100-hours in total. Freeze the task cards after that.

---
Sources: [Qwen3 report](https://arxiv.org/abs/2505.09388) (tables 8, 19–20) · [MIT post](https://rikiyat.github.io/blog/weight-space-programming/) (Exp. 8) · Qwen3.5 [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [2B](https://huggingface.co/Qwen/Qwen3.5-2B) cards · [IFBench](https://arxiv.org/abs/2507.02833) · our runs (REPORT.md).
