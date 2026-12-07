# Archive

`pre-protocol/` holds everything from before the shared training protocol (commit 374a3fc and earlier): local result
files (`results/`, including the base-model scores that matched Astra sample for sample and the RTE pilot studies)
and the plots and run logs in `analysis/`. None of it is used by the official runs.

On Modal, the matching runs stay on the archived volumes `weightspace-lora-artifacts` (LoRA), `kavish-mezo-results`
(MeZO) and `weightspace-bench-results` (evaluations, including the base-model cache). Official runs write to
`weightspace-lora-runs`, `weightspace-mezo-runs` and `weightspace-eval-results`, and recompute the base model there.
