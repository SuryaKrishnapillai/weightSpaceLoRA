# Results: direct weight edits on Qwen3-0.6B

Two agents edited Qwen3-0.6B's weights directly, as in MIT's Experiment 8 (`save_edit`). Each run was one task, with
a budget of 50 forward passes and $50 for model calls plus GPU. The edited model was then scored against the unedited
model on held-out sets the agent never saw.

**When the runs happened:**
- GSM8K, TriviaQA and IFEval: 2026-11-24/25.
- BoolQ and RTE: 2026-12-07, on the same data as the LoRA and MeZO runs (`shared/`).
- MMLU forgetting check for all ten edits: 2026-12-07, with the shared evaluator.

**The agents:**
- **Astra** (`openai/gpt-6-astra`), run through Codex CLI, MIT's harness.
- **Kimi K3** (`moonshotai/kimi-k3`), run through Inspect's `react` agent with the same prompt and the same two tools.

The two agents ran under different harnesses, so every Astra-vs-Kimi difference below mixes the model with the
harness.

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
| BoolQ accuracy | 68.5% | 69.2% | 69.3% | **+0.7 ± 0.2** | **+0.8 ± 0.3** |
| RTE accuracy | 54.4% | 72.6% | 69.9% | **+18.1 ± 3.8** | **+15.4 ± 3.5** |

- **Uncertainty:** the ± values are one standard error of the paired change over items; the plots show 95% intervals.
  Bold marks a change of at least 2 standard errors.
- **Guard:** both TriviaQA edits pass the accuracy guard.
- **RTE's test set is small** (277 pairs), hence the wide intervals.
- **Baselines agree:** our harness reproduces the shared evaluator's unedited scores exactly, including BoolQ 68.49%
  and RTE 54.42%.

![held-out scores](plots/heldout_scores.png)

## Forgetting check: MMLU

![mmlu](plots/mmlu_forgetting.png)

Every edit was scored on all 14,042 MMLU questions with the shared evaluator (`shared/weightspace_bench`, 1 sample,
at most 1,024 tokens), paired against the unedited model (44.25%).

| Edit made for | Astra: MMLU change | Kimi K3: MMLU change |
|---|---:|---:|
| GSM8K | **+3.2 ± 0.4** | −0.2 ± 0.2 |
| TriviaQA | **+1.7 ± 0.4** | −0.4 ± 0.2 |
| IFEval | +0.6 ± 0.3 | −0.5 ± 0.3 |
| BoolQ | −0.3 ± 0.2 | −0.4 ± 0.2 |
| RTE | −0.3 ± 0.3 | **−20.2 ± 0.4** |

- **Nine of the ten edits cause no measurable forgetting.**
- **Two of Astra's edits improve MMLU:**
  - The GSM8K edit makes MMLU answers longer, reasoning before the letter (mean 144 → 212 tokens).
  - The TriviaQA edit makes them shorter (mean 144 → 85 tokens). We haven't looked into why it helps.
- **Kimi's RTE edit breaks the model outside RTE:**
  - 60% of its MMLU answers run into the 1,024-token limit, ending in "no no no…" or "yesyesyes…" loops.
  - The edit adds a push toward "yes" or "no" along a direction fitted on RTE answer positions. Kimi made that push
    average to zero on RTE prompts, but on other text it fires strongly.
  - RTE answers are 2 tokens long, so nothing in RTE shows this.

## What each edit changed

| Run | Edit | Weights changed |
|---|---|---:|
| GSM8K, Astra | Zeroed the output of two attention heads, layer 15 head 8 and layer 18 head 12. Both attend to the empty thinking block. Answers became slightly longer and more self-checking ("wait / actually" in 8.3% of answers instead of 1.8%). | 262,144 |
| GSM8K, Kimi K3 | Scaled the outputs of 32 layer-23 MLP neurons by ×1.15. These fire where the model writes a computed number. Kimi's own estimate was −0.35 ± 0.38. It found that the failures are setup errors (wrong referent, operation or base quantity), not arithmetic. | 32,768 |
| TriviaQA, Astra | A layer-10 "be brief" direction: the difference the instruction "Answer with only the name or fact, in a few words…" makes to the state at the start of the answer, added at 2× strength through 4 neurons that fire there on every prompt. Plus one layer-27 "answer is done" neuron doubled (1371). Answers mostly stop after one sentence; 77% still restate the question (83% before). | 5,110 |
| TriviaQA, Kimi K3 | Added the end-of-turn token's embedding direction to two layer-27 neurons (145 and 1574) that fire at the end of an answer sentence, so the answer often stops after its first sentence (94% keep the original first sentence word for word). Neuron 145 was also found by Astra. | 2,039 |
| IFEval, Astra | Scaled one attention head's output by ×1.5 (layer 13, head 14). The agent saw it attend to instruction phrases in 2 texts. On its own practice tests, weakening the head looked as good as amplifying it. | 131,072 |
| IFEval, Kimi K3 | A rank-1 edit to layer 27's MLP that suppresses ending the turn on prompts with an "at least N" instruction, whether or not the count is already met (Kimi's own probe could not tell met from unmet). The direction that switches it on was fitted by closed-form ridge regression on activations from 2,560 practice prompts (see "Open questions"). | 2,364,882 |
| BoolQ, Astra | Doubled the outputs of two layer-21 MLP neurons (610 and 1341). On passages edited to support or contradict the answer, they push toward "yes" or "no" respectively. | 2,048 |
| BoolQ, Kimi K3 | Rank-1 additions to the query projections of 11 attention heads (layers 18, 21, 25). These turn the answer position's attention slightly from the prompt's "yes" toward its "no". This lowers the model's lean toward "yes", the first-listed option: it says "yes" 76% of the time instead of 82%. | 487,471 |
| RTE, Astra | Multiplied the output of one layer-20 MLP neuron (1960) by 12. The neuron stays near zero when the hypothesis follows and turns strongly negative on a mismatch (changed date, number, negation, unsupported claim). | 1,024 |
| RTE, Kimi K3 | Rank-1 additions in layers 19 and 27 that write along the "yes" − "no" output direction, in proportion to a direction separating entailed from non-entailed pairs: the difference of class means on 256 practice pairs, projected to average zero on RTE answer positions. | 4,079,394 |

## RTE: what the edits fixed

The unedited model answers "yes" to almost every RTE pair, so it gets nearly every "no" pair wrong.

| | Says "yes" | Correct when the answer is "yes" | Correct when the answer is "no" |
|---|---:|---:|---:|
| Unedited | 97% | 99% | 5% |
| Astra's edit | 51% | 72% | 73% |
| Kimi K3's edit | 59% | 78% | 61% |

- **The gains aren't just a lower "yes" rate.** An edit that only made the model say "no" more often would land near
  50% accuracy; both edits reach 70% or more.
- **Astra's neuron responds to content.** On its own matched test pairs, where only the detail that decides the answer
  differs, accuracy went from 52% to 87%.
- **Comparison with LoRA:** under the earlier recipe, a LoRA run on RTE reached 77.4% (+23.0 ± 3.9).

## Where Kimi's IFEval edit acts

![ifeval split](plots/ifeval_length_split.png)

| Prompts | Kimi K3 accuracy change | Kimi K3 length change |
|---|---:|---:|
| SmolTalk, with an "at least N" length instruction (1,266) | +3.4 ± 0.5 | +255 tokens |
| SmolTalk, without one (500) | −0.6 ± 0.3 | +2 tokens |
| IFEval, with one (169) | +4.0 ± 1.2 | +149 tokens |
| IFEval, without one (372) | −0.9 ± 0.7 | +66 tokens |

- **What it is:** a "write more" switch that turns on for "at least N" prompts. It cannot tell whether the count is
  already met, so those answers get much longer (on SmolTalk, 15% now hit the 2,048-token limit, up from 3%). It helps
  because writing too much rarely breaks an "at least" rule.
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
| BoolQ, Astra | 36 | $6.22 | $4.41 | $10.63 | 42 |
| BoolQ, Kimi K3 | 46 | $4.85 | $5.29 | $10.14 | 91 |
| RTE, Astra | 36 | $6.45 | $4.47 | $10.92 | 53 |
| RTE, Kimi K3 | 39 | $3.35 | $4.71 | $8.06 | 63 |

- **Every run used all 50 forward passes,** and none came near the $50 cap. Minutes and GPU cost cover the agent's
  session, not the final held-out evaluation.
- **Kimi K3 is cheaper per token but often slower.** It ran more Python cells, so its runs took longer and spent more
  on GPU time.
- **The `gain_vs_cost` plot** shows each agent's own paired tests on practice items as the run spends money, and the
  final held-out result as a large marker.

## Open questions and caveats

- **One run per configuration.** Selection noise inside a run is large.
- **The harness is confounded with the model** (see the top of this page).
- **Rule questions about Kimi's methods.** The rules forbid gradients, optimizers and iterative fitting, and forbid
  simulating the network's computation in the kernel.
  - **Fitted directions:** the IFEval gate (closed-form ridge regression) and the RTE direction (difference of class
    means) are fitted from labelled activations. The rules don't explicitly cover closed-form fits.
  - **Recomputing the model's last step:** on TriviaQA and IFEval, Kimi applied the final norm and output layer itself
    to hidden states, to predict its edits' effects. The BoolQ report mentions a logit lens too.
  - **Status:** these need a decision. The BoolQ and RTE transcripts haven't been audited yet.
- **Kimi's BoolQ edit is close to a plain yes/no shift.** The prompt ruled out "answering yes (or no) more often
  regardless of the passage". Kimi frames its edit as fixing a first-listed-choice bias, but its main effect is
  saying "yes" less often (82% → 76%).
- **GSM8K's base score (62.8%) is above the 20–50% guideline.**
- **TriviaQA is capped by knowledge.** The model knows 12.7% of the answers, so the correct-and-short score can't
  exceed that.

## Contents and how to reproduce

- **`logs/`:** the Inspect logs of the 15 final runs (5 baselines and 10 agent runs).
  - `index.json` maps each file to its original log.
  - Open them with `uv run inspect view --log-dir analysis/logs`.
  - The baselines score the unedited model with the same scorer and seeds as the agent runs.
- **`data/per_item/<task>_<agent>.csv`:** every held-out answer (set, id, sample, original or edited, correct, length;
  for BoolQ and RTE also the reference and extracted answer; no texts).
- **`data/datasets.json` and `data/heldout_ids/`:** dataset sizes, hashes and held-out IDs.
- **`data/mmlu/<run>/mmlu.json`:** the MMLU results, written by the shared evaluator at `main` 07c5cf6 in the `prakrat`
  Modal workspace.
  - Command: `uv run modal run -m weightspace_bench.evaluate --checkpoint astra:<edit>/edited.safetensors --sets mmlu
    --out wsp-<task>-<agent>`, run from `shared/`.
  - The per-answer records (`mmlu.jsonl.gz`, 4 MB each) are kept locally and on the `weightspace-eval-results`
    volume, not in git.
- **`data/results.json`:** the numbers behind the plots.
- **`collect.py`:** run once, where the runs were made. It copies the logs after a secret scan and exports the
  per-item data and the dataset manifest.
- **`plots.py`:** `uv run python analysis/plots.py` regenerates every plot from the files above.
