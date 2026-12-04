"""Regression checks for budget planning and completion-only batching."""

import json
import math
import random
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from mezo.cost import WORKER
from mezo.data import Completion, split_messages, unseen_prompts
from mezo.training import Trainer, completion_batch, completion_loss


def test_plan_charges_all_resources_and_reserves_overhead():
    plan = WORKER.plan(0.30)
    assert plan["usd_per_second"] == pytest.approx(0.00028372)
    assert plan["timeout_seconds"] == 755
    assert plan["execution_seconds"] < plan["timeout_seconds"]
    assert plan["scheduled_compute_usd"] <= 0.30
    with pytest.raises(ValueError, match="too small"):
        WORKER.plan(0.01)


def test_variable_length_completions_only_score_shifted_answer_tokens():
    inputs, mask, positions, labels = completion_batch(
        [Completion([1, 2, 3, 4], 2), Completion([5, 6], 1)], 0, "cpu",
    )
    assert inputs.tolist() == [[1, 2, 3, 4], [0, 0, 5, 6]]
    assert mask.tolist() == [[1, 1, 1, 1], [0, 0, 1, 1]]
    assert positions.tolist() == [[0, 1, 2, 3], [0, 0, 0, 1]]
    assert labels.tolist() == [[3, 4], [-100, 6]]

    class Model:
        def __call__(self, *, input_ids, logits_to_keep, **kwargs):
            assert logits_to_keep == 3
            # Make logits depend on each position so alignment affects the result.
            self.logits = F.one_hot(input_ids, 8).float().roll(1, dims=-1)
            return SimpleNamespace(logits=self.logits[:, -logits_to_keep:])

    model = Model()
    loss = completion_loss(model, inputs, mask, positions, labels)
    selected = model.logits[[0, 0, 1], [1, 2, 2]]
    torch.testing.assert_close(loss, F.cross_entropy(selected, torch.tensor([3, 4, 6])))


def test_messages_split_preserves_prompt_and_final_answer():
    prompt = [{"role": "user", "content": "Answer in five words."}]
    conversation = [*prompt, {"role": "assistant", "content": "Here are exactly five words."}]
    assert split_messages(conversation) == (prompt, "Here are exactly five words.")
    with pytest.raises(ValueError, match="end with a user and assistant"):
        split_messages([*prompt, *prompt])


def test_epoch_minibatches_cover_every_row_including_remainder():
    rows = [Completion([index, 9], 1) for index in range(5)]
    config = SimpleNamespace(epochs=2, batch_size=2, learning_rate=0.001, epsilon=0.001)
    trainer = Trainer(torch.nn.Linear(1, 1), SimpleNamespace(pad_token_id=0), rows, config, 42)
    batches = list(trainer.batches)
    assert [len(batch) for batch in batches] == [2, 2, 1, 2, 2, 1]
    for epoch in (batches[:3], batches[3:]):
        assert sorted(row.input_ids[0] for batch in epoch for row in batch) == list(range(5))


def test_holdout_scores_completion_tokens_and_splits_out_repeated_prompts():
    pytest.importorskip("lm_eval")
    from mezo.evals import evaluate_completions

    class Model:
        device = "cpu"

        def __call__(self, *, input_ids, logits_to_keep, **kwargs):
            predictions = ((input_ids + 1) % 5).long()
            logits = F.one_hot(predictions, 5).float()
            return SimpleNamespace(logits=logits[:, -logits_to_keep:])

    train = [Completion([1, 2, 3], 2)]
    test = [Completion([1, 2, 4], 2), Completion([3, 1], 1)]
    unseen = unseen_prompts(train, test)
    assert unseen == [False, True]
    metrics = evaluate_completions(Model(), SimpleNamespace(pad_token_id=0), test, unseen,
                                   batch_size=2, deadline=math.inf)
    wrong_nll = math.log(math.e + 4)
    assert metrics["completion_tokens"] == 3
    assert metrics["token_nll,none"] == pytest.approx(wrong_nll - 1 / 3)
    assert metrics["unseen_prompt_examples"] == 1
    assert metrics["unseen_prompt_token_nll,none"] == pytest.approx(wrong_nll)
    assert metrics["unseen_prompt_perplexity,none"] == pytest.approx(math.e + 4)


def test_full_parameter_run_saves_reloadable_weights(monkeypatch, tmp_path):
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("lm_eval")
    from mezo import runner

    source = Path(__file__).resolve().parents[1] / "configs" / "ifeval_full.json"
    config = json.loads(source.read_text())
    config["training"]["max_steps"] = 1
    config["training"]["matmul_precision"] = "highest"
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        pad_token_id=0, eos_token_id=31, tie_word_embeddings=True,
    )).eval().requires_grad_(False)
    original = model.get_input_embeddings().weight.detach().clone()
    train = Completion([1, 2, 9, 17, 31], 3)
    holdout = Completion([1, 4, 20, 31], 2)
    monkeypatch.setattr(runner, "load_model", lambda *_: (model, SimpleNamespace(pad_token_id=0)))
    monkeypatch.setattr(runner, "prepare_completions", lambda data, *_, **__: (
        [train if data.split == "train" else holdout], {"kept_rows": [0]},
    ))
    out = tmp_path / "run"
    old_precision = torch.get_float32_matmul_precision()
    try:
        status = runner.execute(config, WORKER.plan(config["budget_usd"]), str(out), lambda: None,
                                started=time.monotonic(), run_info={}, device="cpu")
    finally:
        torch.set_float32_matmul_precision(old_precision)

    assert status["steps"] == 1
    assert status["last_evaluated_step"] == 1
    metadata = json.loads((out / "model.json").read_text())
    assert metadata["trainable_parameters"] == metadata["total_parameters"]
    assert not torch.equal(model.get_input_embeddings().weight, original)
    points = json.loads((out / "points.json").read_text())
    assert points[1]["checkpoint"] == "model"
    restored = transformers.AutoModelForCausalLM.from_pretrained(out / points[1]["directory"] / "model")
    torch.testing.assert_close(restored.get_input_embeddings().weight, model.get_input_embeddings().weight)


def test_constraint_arguments_reject_random_letter_fallback():
    pytest.importorskip("lm_eval")
    from mezo.smol_constraints import has_fixed_arguments

    instruction = ["keywords:letter_frequency"]
    arguments = {"let_frequency": 5, "let_relation": "at least"}
    state = random.getstate()
    assert not has_fixed_arguments(instruction, [{**arguments, "letter": "[letter]"}])
    assert has_fixed_arguments(instruction, [{**arguments, "letter": "e"}])
    assert random.getstate() == state
