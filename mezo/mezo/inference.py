"""Load the shared Transformers model and attach standard PEFT LoRA weights."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import ModelConfig, TrainingConfig


def load_model(config: ModelConfig, device: str, *, checkpoint: Path | None = None):
    tokenizer = AutoTokenizer.from_pretrained(config.repo, revision=config.revision)
    if tokenizer.eos_token_id is None:
        raise ValueError("The tokenizer must define an EOS token")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint or config.repo, revision=config.revision if checkpoint is None else None,
        dtype=torch.float32, attn_implementation="sdpa",
    ).to(device).eval()
    return model, tokenizer


def attach_lora(model, config: TrainingConfig):
    from peft import LoraConfig, TaskType, get_peft_model

    return get_peft_model(model, LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=config.lora_rank,
        lora_alpha=config.lora_alpha,
        target_modules=config.target_modules,
        lora_dropout=0.0,
        bias="none",
    )).eval()
