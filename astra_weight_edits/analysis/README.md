# Results: direct weight edits on Qwen3-0.6B (2026-11-24/25)

Two agents edited Qwen3-0.6B's weights directly, as in MIT's Experiment 8 (`save_edit`). Each run was one task, with
a budget of 50 forward passes and $50 for model calls plus GPU. The edited model was then scored against the unedited
model on held-out sets the agent never saw.

**The agents:**
- **Astra** (`openai/gpt-6-astra`), run through Codex CLI, MIT's harness.
- **Kimi K3** (`moonshotai/kimi-k3`), run through Inspect's `react` agent with the same prompt and the same two tools.

The two agents ran under different harnesses: re-runs of Astra under `react` were started and then stopped. So every
Astra-vs-Kimi difference below mixes the model with the harness.

Datasets and held-out sets: [DATASETS.md](DATASETS.md).

## Held-out results

![paired change](plots/paired_change.png)

| Held-out set | Unedited | Astra | Kimi K3 | Astra: paired change | Kimi K3: paired change |
|---|---:|---:|---:|---:|---:|
| GSM8K accuracy | 62.8% | 65.1% | 63.0% | **+2.3 ± 0.7** | +0.2 ± 0.4 |
| TriviaQA, correct and ≤ 32 tokens | 3.6% | 8.7% | 6.9% | **+5.1 ± 0.9** | **+3.3 ± 0.6** |
| TriviaQA accuracy (guard) | 12.7% | 11.2% | 12.1% | −1.5 ± 0.9 | −0.6 ± 0.3 |
| IFEval accuracy | 56.8% | 57.4% | 57.4% | +0.6 ± 0.6 | +0.6 ± 0.6 |
| SmolTalk held-out accuracy | 72.0% | 71.7% | 74.3% | −0.3 ± 0.3 | **+2.3 ± 0.4** |

The ± values are one standard error of the paired change over items; the plots show 95% intervals. Bold marks a
change of at least 2 standard errors. Both TriviaQA edits pass the accuracy guard.

![held-out scores](plots/heldout_scores.png)

## What each edit changed

| Run | Edit | Weights changed |
|---|---|---:|
| GSM8K, Astra | Zeroed the output of two attention heads, layer 15 head 8 and layer 18 head 12. Both attended to the empty thinking block, and answers became slightly longer and more self-checking. | 262,144 |
| GSM8K, Kimi K3 | Scaled the outputs of 32 layer-23 MLP neurons by ×1.15. These fire where the model writes a computed number. Kimi's own estimate was −0.35 ± 0.38; it found that the failures are setup errors (wrong referent, operation or base quantity), not arithmetic. | 32,768 |
| TriviaQA, Astra | A layer-10 "brevity" direction that stops the model restating the question, plus one layer-27 "answer is done" neuron doubled (1371). | 5,110 |
| TriviaQA, Kimi K3 | Added the end-of-turn token's embedding direction to two layer-27 neurons (145 and 1574) that fire at the end of an answer sentence. Neuron 145 was also found by an earlier Astra run. | 2,039 |
| IFEval, Astra | Scaled one attention head's output by ×1.5 (layer 13, head 14); it attends to the instruction clauses. | 131,072 |
| IFEval, Kimi K3 | A rank-1 edit to layer 27's MLP that suppresses ending the turn where an "at least N" instruction isn't met yet. The direction that switches it on was fitted by closed-form ridge regression on activations from 2,560 practice prompts (see "Open questions"). | 2,364,882 |

## Where Kimi's IFEval edit acts

![ifeval split](plots/ifeval_length_split.png)

| Prompts | Kimi K3 accuracy change | Kimi K3 length change |
|---|---:|---:|
| SmolTalk, with an "at least N" length instruction (1,266) | +3.4 ± 0.5 | +255 tokens |
| SmolTalk, without one (500) | −0.6 ± 0.3 | +2 tokens |
| IFEval, with one (169) | +4.0 ± 1.2 | +149 tokens |
| IFEval, without one (372) | −0.9 ± 0.7 | +66 tokens |

- **On SmolTalk, the distribution of its practice prompts,** the edit acts only where an instruction asks for more.
  It is an instruction-conditional repair, not a general "write more" knob.
- **On IFEval it partly leaks.** It also lengthens answers to prompts without a length instruction, which cancels most
  of the gain on the prompts it targets.
- **Astra's IFEval edit** changes length very little on any prompt type.

## Answer lengths on TriviaQA

![concise lengths](plots/concise_length.png)

The median answer length fell from 45 tokens to 22 with Astra's edit and to 28 with Kimi's. Answers of at most 32
tokens went from 35% of answers to 75% (Astra) and 60% (Kimi).

## Cost and progress

![gain vs cost](plots/gain_vs_cost.png)

![passes and cost](plots/passes_and_cost.png)

![cost breakdown](plots/cost_breakdown.png)

| Run | Minutes | Model | GPU | Total | Python runs |
|---|---:|---:|---:|---:|---:|
| GSM8K, Astra | 46 | $8.42 | $3.86 | $12.28 | 54 |
| GSM8K, Kimi K3 | 80 | $5.32 | $6.91 | $12.23 | 123 |
| TriviaQA, Astra | 35 | $7.06 | $3.00 | $10.06 | 53 |
| TriviaQA, Kimi K3 | 29 | $4.78 | $2.52 | $7.30 | 93 |
| IFEval, Astra | 54 | $7.20 | $4.34 | $11.54 | 41 |
| IFEval, Kimi K3 | 114 | $6.74 | $9.35 | $16.09 | 134 |

- **Every run used all 50 forward passes,** and none came near the $50 cap.
- **Kimi K3 is cheaper per token but slower.** It ran 2 to 3 times as many Python cells, so its runs took longer and
  spent more on GPU time.
- **The `gain_vs_cost` plot** shows each agent's own paired tests on practice items as the run spends money, and the
  final held-out result as a large marker. On GSM8K and TriviaQA, Astra's late practice estimates sit close to its
  held-out result.

## Open questions and caveats

- **One run per configuration.** Selection noise inside a run is large.
- **The harness is confounded with the model** (see the top of this page).
- **Kimi's IFEval gate was fitted by closed-form ridge regression on activations.** The rules forbid gradients,
  optimizers and iterative fitting, but don't explicitly cover closed-form fits. This needs a decision, and the
  integrity audits of these six runs haven't been done yet.
- **GSM8K's base score (62.8%) is above the 20–50% guideline.**
- **TriviaQA is capped by knowledge.** The model knows 12.7% of the answers, so the correct-and-short score can't
  exceed that.

## Contents and how to reproduce

- **`logs/`:** the Inspect logs of the 9 final runs (3 baselines and 6 agent runs), after the fixes.
  - `index.json` maps each file to its original log.
  - Open them with `uv run inspect view --log-dir analysis/logs`.
  - The baselines score the unedited model with the same scorer and seeds as the agent runs.
- **`data/per_item/<task>_<agent>.csv`:** every held-out answer (set, id, sample, original or edited, correct, length;
  no texts).
- **`data/datasets.json` and `data/heldout_ids/`:** dataset sizes, hashes and held-out IDs.
- **`data/results.json`:** the numbers behind the plots.
- **`collect.py`:** run once, where the runs were made. It copies the logs after a secret scan and exports the
  per-item data and the dataset manifest.
- **`plots.py`:** `uv run python analysis/plots.py` regenerates every plot from the files above.
