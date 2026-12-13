# Paper figures and tables

Built by `shared/analysis/paper_results.py` (run from `shared/` with `uv run --with matplotlib python
analysis/paper_results.py`) from the result files in `shared/results/` and
`astra_weight_edits/analysis/data/results.json`. Each figure is saved as PDF and PNG. The script also writes
exploratory figures that are not used in the paper.

| File | Content |
|---|---|
| `v2_fig_test_and_mmlu` | Test change vs. base on each task (left) and MMLU change (right), per method |
| `v2_fig1_cost` | Test change vs. cost to produce each model |
| `lora_loss_acc_dual` | LoRA validation loss and test accuracy by training step, GSM8K and IFEval |
| `fig_loss_curves`, `fig_loss_curves_all` | Training and validation loss: selected runs, and all 30 LoRA/MeZO runs |
| `appendix_lora_curves`, `appendix_mezo_curves` | Full page per method: training and validation loss, validation and test accuracy, per task |
| `table_main.tex` | Test change vs. base, 95% confidence intervals |
| `table_mmlu.tex` | MMLU change vs. base |
| `table_cost.tex` | Cost to produce each model |
| `table_hparams.tex` | Hyperparameters of all methods and the evaluation |
| `table_selected.tex` | Selected LoRA and MeZO configuration per task (written by hand from the study files) |
| `table_secondary.tex` | IFEval vs. SmolTalk held-out; TriviaQA short-and-correct vs. any-length accuracy |
| `summary.csv` | One row per (method, task) with every number in the tables |

Changes are paired against the base model on the same test items and sampling seeds; intervals are 1.96 × the
standard error across items.
