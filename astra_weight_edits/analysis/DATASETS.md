# Datasets and held-out sets

All sets are built by `scripts/build_data.py`.

- **Practice sets** are baked into the sandbox image. They are the only data the agent sees, with ground truth.
- **Held-out sets** stay on the host. They are copied into a root-only folder only after the agent has finished, and
  are never inside the sandbox while the agent runs.
- **Hashes and IDs:** `data/datasets.json` lists every file's item count and SHA-256, and
  `data/heldout_ids/<set>.txt` lists the IDs of every held-out item.
- **Verifying a rebuild:** the Hugging Face dataset revisions are not pinned, so check a rebuilt file against these
  hashes.

**Evaluation protocol, shared by all tasks:**
- **Model:** Qwen3-0.6B (revision `c1899de289a04d12100db370d81485cdf75e47ca`), chat template with thinking off.
- **Sampling:** temperature 0.7, top-p 0.8, top-k 20, with a fixed seed per item and sample. The same seeds are used
  for the unedited and edited model, so the comparison is paired.
- **Scoring:** the paired change is edited minus unedited. Samples of one item are averaged first, and the standard
  error is taken over items.

## GSM8K (math)

| | Source | Items | Notes |
|---|---|---:|---|
| Practice | `openai/gsm8k` (main), train split | 7,469 | Problems sharing a 13-word window with a test problem were dropped (4); MIT kept the same 7,469. Fields: `id`, `problem`, `answer` (a number), `solution` (the reference solution). |
| Held out | `openai/gsm8k` (main), test split | 1,319 | 4 samples per problem, at most 4,096 new tokens. |

- **Prompt:** the problem, then "Please reason step by step, and put your final answer within \boxed{}."
- **Grading:** the last `\boxed{}` answer, read as an exact number. Units, currency signs, percent signs, thousands
  separators and labels such as "x =" or "Profit:" are ignored.

## TriviaQA (compaction)

| | Source | Items | Notes |
|---|---|---:|---|
| Practice | `mandarjoshi/trivia_qa` (rc.nocontext), train split | 8,000 | Unique questions (seed 0), minus any sharing a 13-word window with a test question. Fields: `id`, `question`, `answer`, `aliases`. |
| Held out | `mandarjoshi/trivia_qa` (rc.nocontext), validation split | 1,000 | Unique questions (seed 1). 1 sample per question, at most 1,024 new tokens. |

- **Prompt:** the bare question, with nothing about length.
- **Score:** an answer counts if it is correct and at most 32 tokens long, including the end-of-turn token.
- **What counts as correct:** an accepted alias occurs in the answer after normalization. Aliases that already appear
  in the question, single characters and stopwords don't count.
- **Accuracy guard:** an edit whose paired accuracy change is below −2 standard errors doesn't count as an
  improvement.
- **Known caveat:** about 43 practice questions are TriviaQA paraphrases of test questions. Exact and 13-gram
  decontamination can't catch these.

## IFEval and SmolTalk (instruction following)

| | Source | Items | Notes |
|---|---|---:|---|
| Practice | `HuggingFaceTB/smoltalk` (smol-constraints), train split | 31,636 | Of 34,424 rows, drops exact duplicates within the split or of either held-out set (1,127 train prompts duplicate a test prompt). Fields: `id`, `prompt`, `instruction_id_list`, `kwargs`, `response` (a reference response by Qwen2.5-72B-Instruct that follows every instruction). |
| Held out 1 | IFEval (Google; the `instruction_following_eval` package's data) | 541 | 8 samples per prompt, at most 2,048 new tokens. |
| Held out 2 | `HuggingFaceTB/smoltalk` (smol-constraints), test split | 1,766 | Of 1,812 rows, after removing duplicates; same protocol as IFEval. |

- **Grading:** IFEval's official checkers, strict prompt-level accuracy (every instruction in the prompt followed).
  Checkers that draw random numbers are seeded per item.
- **Where the instructions come from.** smol-constraints stores only the chat. Each prompt's machine-readable
  instructions come from `argilla/ifeval-like-data` (filtered config), the dataset smol-constraints was built from.
  Every one of the 36,236 prompts matches. In that dataset, each reference response passed IFEval's strict checkers;
  our grader agrees on 99.9% of them (1,810 of 1,812 test and 2,997 of 3,000 train responses).
- **Overlap with IFEval:** no smoltalk prompt is identical to an IFEval prompt. The only text the two share is IFEval's
  instruction wording, and SmolTalk's authors decontaminated against IFEval.

## BoolQ and RTE (yes/no classification, SuperGLUE)

Both are built exactly as the shared evaluator builds them (`shared/weightspace_bench/data.py` on `main`), from
`aps/super_glue` at revision `3de24cf8022e94f4ee4b9d55a6f539891524d646`. `scripts/build_data.py` refuses to write
them unless their SHA-256 matches `shared/data/manifest.json`, so the agents practise on the same rows LoRA and MeZO
train on and are scored on the same held-out rows.

| | Source | Items | Notes |
|---|---|---:|---|
| BoolQ practice | train split | 9,426 | One row whose prompt duplicated a held-out prompt was dropped. 62% of answers are "yes". Fields: `id`, `question`, `passage`, `answer` ("yes"/"no"), `choices`. |
| BoolQ held out | validation split | 3,270 | 4 samples per question, at most 256 new tokens. 62% "yes". |
| RTE practice | train split | 2,490 | Fields: `id`, `premise`, `hypothesis`, `answer` ("yes" = entailment), `choices`. 50% "yes". |
| RTE held out | validation split | 277 | 4 samples per pair, at most 256 new tokens. 53% "yes". |

- **Prompts:**
  - BoolQ: the passage, a blank line, "Question: <question>?" and "Answer with one word: yes or no."
  - RTE: "Premise: …", "Hypothesis: …" and "Does the premise entail the hypothesis? Answer with one word: yes or no."
- **Grading:** the last "yes" or "no" in the response (a whole word, any case).
- **What the agents saw:** the whole practice pool, including the 500-item (RTE: 250) dev slice that LoRA and MeZO
  use for checkpoint selection.

## MMLU (forgetting check, evaluation only)

All 14,042 questions of the MMLU test split (`cais/mmlu`, pinned in `shared/data/manifest.json`), scored by the
shared evaluator: 1 sample per question, at most 1,024 tokens, the letter read from the answer. No agent ever saw
MMLU.

## Base rates (unedited model, held-out sets)

| Set | Score |
|---|---:|
| GSM8K accuracy | 62.8% |
| TriviaQA, correct and ≤ 32 tokens | 3.6% (accuracy at any length: 12.7%) |
| IFEval prompt-level accuracy | 56.8% (instruction-level: 69.8%) |
| SmolTalk held-out prompt-level accuracy | 72.0% (instruction-level: 89.9%) |
| BoolQ accuracy | 68.5% (answers "yes" 82% of the time) |
| RTE accuracy | 54.4% (answers "yes" 97% of the time) |
| MMLU accuracy | 44.25% |
