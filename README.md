# Weight-space edits of Qwen3-0.6B

Three ways to change a small model's weights for a task, scored on the same data with the same protocol.

| Folder | Technique | From branch |
|---|---|---|
| `astra_weight_edits/` | A frontier agent edits weight tensors directly, with a budget of forward passes (weight-space programming) | `prakrat/v1` |
| `lora_finetune/` | LoRA / full fine-tuning with AdamW on Modal | `surya` |
| `mezo/` | Zero-order (MeZO) fine-tuning on Modal | `kavish/mezo-qwen06b` |
| `shared/` | Frozen datasets and the one evaluator every technique is scored with | — |

`shared/` is the single source of data and scores:
- **Data:** LoRA and MeZO train only on its hash-checked practice pools (the `train` split) and track validation on
  its `dev` split.
- **Scores:** every checkpoint is scored with its evaluator. That evaluator uses the Astra protocol and reproduces
  Astra's baseline exactly, so the published Astra results need no re-run.
- **Rule of thumb:** train on `train`, tune on `dev`, report on the held-out test sets once.

Each technique keeps its own training code, environment and README. Start with `shared/README.md`.
