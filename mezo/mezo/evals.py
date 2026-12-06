"""Validation loss on the shared dev split during training. Benchmark scores come from shared/'s evaluator."""

import math
import time
from itertools import batched

import torch

from .data import Completion
from .training import completion_batch, completion_loss


class EvaluationDeadline(Exception):
    """The next inference batch would start after the worker's soft deadline."""


@torch.inference_mode()
def evaluate_completions(model, tokenizer, rows: list[Completion], unseen: list[bool],
                         batch_size: int, deadline: float) -> dict:
    """Score reference-answer tokens, including EOS, over the full split and unseen prompts."""
    tokens = unseen_tokens = 0
    nll = unseen_nll = 0.0
    for items in batched(zip(rows, unseen, strict=True), batch_size):
        if time.monotonic() >= deadline:
            raise EvaluationDeadline("Completion evaluation exceeded the worker's soft deadline")
        batch_rows, flags = zip(*items)
        batch = completion_batch(batch_rows, tokenizer.pad_token_id, model.device)
        labels = batch[-1]
        losses = completion_loss(model, *batch, reduction="none").view_as(labels).sum(dim=1).tolist()
        for row, loss, is_unseen in zip(batch_rows, losses, flags, strict=True):
            tokens += row.completion_length
            nll += loss
            if is_unseen:
                unseen_tokens += row.completion_length
                unseen_nll += loss
    if not math.isfinite(nll):
        raise FloatingPointError("Completion evaluation returned a nonfinite loss")
    metrics = {"sample_len": len(rows), "completion_tokens": tokens,
               "token_nll,none": nll / tokens, "perplexity,none": math.exp(nll / tokens),
               "unseen_prompt_examples": sum(unseen), "unseen_prompt_completion_tokens": unseen_tokens}
    if unseen_tokens:
        metrics.update({
            "unseen_prompt_token_nll,none": unseen_nll / unseen_tokens,
            "unseen_prompt_perplexity,none": math.exp(unseen_nll / unseen_tokens),
        })
    return metrics
