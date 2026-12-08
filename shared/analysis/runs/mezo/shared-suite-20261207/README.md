# CS182 full-parameter MeZO exports

Download the [complete reproducibility bundle](mezo-reproducibility.zip) to get the frozen datasets, step logs, per-example grades, and pinned source tree. The [sweep table](mezo-sweep.csv), [evaluation table](mezo-evaluations.csv), and [run manifest](run-manifest.json) are also available directly. The replay paths refer to the unpacked bundle.

The shared benchmark suite ran on December 7, 2026. Fifteen trials covered GSM8K, IFEval, TriviaQA compaction, BoolQ, and RTE. Each task had three learning-rate and perturbation-radius pairs. The five dev-selected checkpoints were evaluated on the held-out sets and MMLU. The source revision is [fb3aef6](https://github.com/Apgoldberg1/weightSpaceLoRA/commit/fb3aef64c6df3abdfb367551ca93b4d6dc1d7c00).

## Tables

- **mezo-sweep.csv** has one row per scored dev checkpoint and one base row per task. `trial_best` identifies the retained checkpoint for an individual trial. `task_selected` identifies the candidate used for the final held-out and forgetting evaluations. `examples_seen` counts examples presented during optimization, including repeats across epochs. All accuracy and SE fields with a `_fraction` suffix use 0–1 units.
- **mezo-evaluations.csv** has one row per metric, evaluation set, checkpoint, and reported subset. `unit` distinguishes fractions, token counts, and natural log probabilities. To convert a fraction-valued delta or SE to percentage points, multiply by 100. `delta_mezo_minus_base` is signed. Blank uncertainty fields indicate that the scorer did not report that statistic. Generated-answer pairs use the same prompt and sample seeds. Standard errors are over prompts. The five-shot file reports paired intervals over test items. Both describe prompt-level uncertainty from a single training seed.

The original Modal summaries provide scorer-specific breakdowns, including IFEval check counts, token cutoffs, and generated-answer MMLU accuracy by subject. The `records/` directory contains the per-response held-out records, paired base records, and per-question five-shot log probabilities. The study records preserve estimates of successful worker time at list prices, including online dev scoring inside the trial. `adaptation_usd_at_check` measures training step time through that checkpoint. `worker_usd_at_check` includes online dev scoring through that point. Whole-trial worker cost repeats across the trial's rows and should be counted once. These timings omit charges outside the measured worker intervals, including earlier evaluator startup failures.

## Training and selection

All trials used Qwen3-0.6B at Hugging Face revision `c1899de289a04d12100db370d81485cdf75e47ca`. They optimized every model parameter using two-point MeZO, batch size 16, fixed learning rate, FP32 stored weights, and PyTorch's `high` float32 matmul precision on a strict Modal H100 request. The loss is next-token cross entropy on the completion, including EOS, with the prompt and padding masked. MeZO uses the same batch for both losses and replays the seeded noise direction. The minibatch shuffle seed is 182 and the noise seed stream starts at 183. All training workers reported Transformers 5.20.2.

Trials optimized over the frozen practice-derived `train` split. The manifest pins the dataset revisions, file hashes, and ordered dev IDs. The evaluator checked steps 10, 25, 50, 100, then every 100 through 2,000 until the trial stopped. Starting at step 100, three consecutive checks without a strictly better primary score ended training. Within a task, the highest dev count of correct generations won. Ties favored fewer updates, then grid order. The primary metric was generation accuracy, with correct-within-32-tokens accuracy used for TriviaQA. IFEval selection used strict prompt accuracy on four generations per dev prompt. Held-out scoring used eight generations per prompt for IFEval and SmolTalk. Each final evaluation loaded the saved dev-selected checkpoint directly. The runners kept the best weight file from each trial, and the logged dev metrics cover every scored checkpoint.

`run-manifest.json` gives the effective config for every trial, the run and call identifiers, per-task winners, and the full shared sampling and per-set settings. Each original trial folder in `metadata/trials/` has its run config, ordered training IDs, per-step perturbed losses, dev metrics, and selected checkpoint configuration. Use the actual timeout field and runner options when reconstructing cost limits. The original BoolQ/RTE JSON contains the upstream budget default, and its Modal launcher imposed the shorter timeout captured in the trial record.

## MMLU protocols

- **Shared generated-answer** uses the common BF16 vLLM 0.33.0 evaluator, one generation per test question, and the shared answer-letter parser.
- **Five-shot A–D** uses five demonstrations from each subject's official dev split and scores the next-token probabilities of the four answer letters, with BF16 Transformers inference. The export includes argmax accuracy, raw vocabulary log probability of the correct answer, A–D-normalized log probability, and total probability mass assigned to A–D. The full test has 14,042 questions. The filtered test has 12,265 questions from the 50 subjects where the base model exceeded 30% on the separate MMLU validation split. The same subject filter applies to every model.

## Files and replay

`source/` contains the pinned MeZO and shared-evaluator source, the successful runner versions, lockfiles, and all 20 frozen benchmark files. `metadata/launchers/` contains the exact original launch archives, including the first BoolQ/RTE controller and the corrected evaluator recovery. The recovery reused all six original training calls. The remaining-task controller reused verified base rollouts, keeping samples 0–3 from the archived eight-sample IFEval dev run.

From `source/mezo`, these commands verify data and preview the two launch plans. The run IDs in the example are placeholders. Modal authentication is required for cloud submission. Adding `--launch` submits paid jobs.

```sh
uv sync --locked
PYTHONPATH="$PWD:$PWD/../shared" uv run python -m weightspace_bench.data verify
PYTHONPATH="$PWD:$PWD/../shared" uv run python priority_sweep.py <new-priority-id>
PYTHONPATH="$PWD:$PWD/../shared" uv run python remaining_sweep.py <new-remaining-id>
```

In the original Modal workspace the baseline dependencies are already present. To replay in another workspace, restore the bundled archived-generation and five-shot base inputs under the volume paths in `metadata/modal-file-index.json`. Restore the generated MMLU base from the priority study under its indexed output path before launching the remaining-task runner. The launchers define the images and package installation specifications. Some transitive GPU dependencies were resolved when Modal built the images. Exact historical package builds may require the original Modal images.

The export contains the observed records and configuration for independent analysis. The full model weight binaries live on `weightspace-mezo-runs`. Each CSV and the manifest identify the retained checkpoint directory. [Priority evaluator recovery](https://modal.com/apps/kavish-kondap/main/ap-8ZUOCEwwJgysYr9I0EaJOx) · [Remaining-task study](https://modal.com/apps/kavish-kondap/main/ap-JUmYYlC2bdjLTARWQcOE4F)
