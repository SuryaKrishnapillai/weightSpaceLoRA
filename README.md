# Weight-space edits of Qwen3-0.6B

Three ways to change a small model's weights for a task, scored on the same data with the same protocol.

| Folder | Technique | From branch |
|---|---|---|
| `astra_weight_edits/` | A frontier agent edits weight tensors directly, with a budget of forward passes (weight-space programming) | `prakrat/v1` |
| `lora_finetune/` | LoRA / full fine-tuning with AdamW on Modal | `surya` |
| `mezo/` | Zero-order (MeZO) fine-tuning on Modal | `kavish/mezo-qwen06b` |
| `shared/` | Frozen datasets and the one evaluator every technique is scored with | — |

Each technique keeps its own code, environment and README. To compare techniques, score their checkpoints with
`shared/` (see `shared/README.md`). Its protocol is the Astra protocol, so the published Astra results need no
re-run. Numbers each folder produced with its own evaluator aren't directly comparable. `shared/README.md`
lists which ones.
