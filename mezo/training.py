"""Completion-only NLL and a deterministic minibatch stream for MeZO."""

import random
from itertools import batched

import torch
from torch.nn import functional as F

from mezo.optimizer import MeZO
from .config import TrainingConfig
from .data import Completion


def completion_batch(rows: list[Completion], pad_token_id: int, device):
    # Left padding aligns completion ends. Only the last answer-width positions
    # need vocabulary logits, even if prompts are long.
    width = max(len(row.input_ids) for row in rows)
    answer_width = max(row.completion_length for row in rows)
    inputs = torch.full((len(rows), width), pad_token_id, dtype=torch.long)
    mask = torch.zeros_like(inputs)
    labels = torch.full((len(rows), answer_width), -100, dtype=torch.long)
    for index, row in enumerate(rows):
        ids = torch.tensor(row.input_ids)
        inputs[index, -len(ids):] = ids
        mask[index, -len(ids):] = 1
        labels[index, -row.completion_length:] = ids[-row.completion_length:]
    position_ids = (mask.cumsum(dim=1) - 1).clamp_min(0)
    return [tensor.to(device) for tensor in (inputs, mask, position_ids, labels)]


@torch.no_grad()
def completion_loss(model, inputs, mask, positions, labels, *, reduction="mean"):
    logits = model(
        input_ids=inputs, attention_mask=mask, position_ids=positions,
        use_cache=False, logits_to_keep=labels.shape[1] + 1,
    ).logits[:, :-1]
    return F.cross_entropy(logits.flatten(0, 1).float(), labels.flatten(), reduction=reduction)


class Trainer:
    def __init__(self, model, tokenizer, rows: list[Completion], config: TrainingConfig, seed: int):
        self.model, self.rows, self.config = model, rows, config
        self.pad_token_id = tokenizer.pad_token_id
        self.optimizer = MeZO(model.parameters(), config.learning_rate, config.epsilon)
        self.batch_rng = random.Random(seed)
        self.noise_rng = random.Random(seed + 1)
        self.examples_seen = 0
        self.batches = self.shuffled_batches() if config.epochs is not None else None

    def shuffled_batches(self):
        for _ in range(self.config.epochs):
            rows = self.rows.copy()
            self.batch_rng.shuffle(rows)
            yield from batched(rows, self.config.batch_size)

    def step(self) -> dict:
        rows = (next(self.batches) if self.batches is not None
                else self.batch_rng.choices(self.rows, k=self.config.batch_size))
        batch = completion_batch(rows, self.pad_token_id, self.model.device)
        stats = self.optimizer.step(
            lambda: completion_loss(self.model, *batch), self.noise_rng.randrange(2**63 - 1),
        )
        self.examples_seen += len(rows)
        return stats
