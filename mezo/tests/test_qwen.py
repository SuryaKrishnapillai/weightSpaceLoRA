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
from mezo.config import RunConfig
from mezo.data import Completion, prepare_completions, unseen_prompts
from mezo.shared_data import data as shared
from mezo.training import Trainer, completion_batch, completion_loss


def test_plan_charges_all_resources_and_reserves_overhead():
    plan = WORKER.plan(1.0)
    assert WORKER.gpu == "H100!"
    assert plan["usd_per_second"] == pytest.approx(0.00118492)
    assert plan["timeout_seconds"] == 843 - 302
    assert plan["execution_seconds"] < plan["timeout_seconds"]
    assert plan["scheduled_compute_usd"] <= 1.0
    assert WORKER.plan(100.0)["timeout_seconds"] == 7200  # never more than two hours
    with pytest.raises(ValueError, match="too small"):
        WORKER.plan(0.3)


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


needs_data = pytest.mark.skipif(bool(shared.verify()), reason="build shared data first (see shared/README.md)")


class CharTokenizer:
    """A stand-in tokenizer: one id per character, the chat template as plain text."""
    eos_token_id = 0

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert not tokenize and add_generation_prompt and enable_thinking is False
        return f"<user>{messages[0]['content']}<assistant>"

    def encode(self, text, add_special_tokens):
        return [ord(ch) for ch in text]


@needs_data
def test_training_rows_are_the_shared_train_split_in_eval_format():
    config = RunConfig.load(Path(__file__).resolve().parents[1] / "configs" / "gsm8k.json")
    rows, manifest = prepare_completions(config.data, "train", CharTokenizer(), seed=0, max_length=10**6)
    assert len(rows) == len(shared.split("gsm8k", "train")) == 6969
    assert not set(manifest["kept_ids"]) & {item["id"] for item in shared.split("gsm8k", "dev")}
    text = "".join(map(chr, rows[0].input_ids))
    assert "put your final answer within \\boxed{}." in text and text.endswith("\\boxed{72}\x00")
    dev, _ = prepare_completions(config.data, "dev", CharTokenizer(), seed=0, max_length=10**6)
    assert len(dev) == 500


def test_config_accepts_only_shared_tasks_and_the_protocol_model():
    config = json.loads((Path(__file__).resolve().parents[1] / "configs" / "gsm8k.json").read_text())
    RunConfig.from_dict(config)
    with pytest.raises(ValueError, match="data.task"):
        RunConfig.from_dict({**config, "data": {"task": "openai/gsm8k"}})
    with pytest.raises(ValueError, match="shared protocol"):
        RunConfig.from_dict({**config, "model": {**config["model"], "repo": "Qwen/Qwen3-1.7B"}})


def test_epoch_minibatches_cover_every_row_including_remainder():
    rows = [Completion([index, 9], 1) for index in range(5)]
    config = SimpleNamespace(epochs=2, batch_size=2, learning_rate=0.001, epsilon=0.001)
    trainer = Trainer(torch.nn.Linear(1, 1), SimpleNamespace(pad_token_id=0), rows, config, 42)
    batches = list(trainer.batches)
    assert [len(batch) for batch in batches] == [2, 2, 1, 2, 2, 1]
    for epoch in (batches[:3], batches[3:]):
        assert sorted(row.input_ids[0] for batch in epoch for row in batch) == list(range(5))


def test_holdout_scores_completion_tokens_and_splits_out_repeated_prompts():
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


SPAWNED = []


def _tiny_run(monkeypatch, tmp_path, **overrides):
    transformers = pytest.importorskip("transformers")
    from mezo import runner

    SPAWNED.clear()  # never spawn real evaluations from tests
    monkeypatch.setattr(runner, "spawn_dev_evaluation",
                        lambda *args: SPAWNED.append(args) or {"call": "fc-test", "dev_set": "rte_dev", "outs": []})
    source = Path(__file__).resolve().parents[1] / "configs" / "rte.json"
    config = json.loads(source.read_text())
    config["training"]["matmul_precision"] = "highest"
    for key, value in overrides.items():
        if key in config["training"]:
            config["training"][key] = value
        else:
            config[key] = value
    model = transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
        pad_token_id=0, eos_token_id=31, tie_word_embeddings=True,
    )).eval().requires_grad_(False)
    original = model.get_input_embeddings().weight.detach().clone()
    train = Completion([1, 2, 9, 17, 31], 3)
    holdout = Completion([1, 4, 20, 31], 2)
    monkeypatch.setattr(runner, "load_model", lambda *_: (model, SimpleNamespace(pad_token_id=0)))
    monkeypatch.setattr(runner, "prepare_completions", lambda data, split, *_, **__: (
        [train if split == "train" else holdout], {"kept_ids": ["row"]},
    ))
    out = tmp_path / "run"
    old_precision = torch.get_float32_matmul_precision()
    try:
        status = runner.execute(config, WORKER.plan(config["budget_usd"]), str(out), lambda: None,
                                started=time.monotonic(), run_info={}, device="cpu")
    finally:
        torch.set_float32_matmul_precision(old_precision)

    return status, out, model, original, runner, transformers


def test_full_parameter_run_saves_reloadable_weights(monkeypatch, tmp_path):
    status, out, model, original, _, transformers = _tiny_run(monkeypatch, tmp_path, max_steps=1)
    assert status["steps"] == 1
    assert status["last_evaluated_step"] == 1
    metadata = json.loads((out / "model.json").read_text())
    assert metadata["trainable_parameters"] == metadata["total_parameters"]
    assert not torch.equal(model.get_input_embeddings().weight, original)
    points = json.loads((out / "points.json").read_text())
    assert points[1]["checkpoint"] == "model"
    restored = transformers.AutoModelForCausalLM.from_pretrained(out / points[1]["directory"] / "model")
    torch.testing.assert_close(restored.get_input_embeddings().weight, model.get_input_embeddings().weight)



def test_checkpoints_at_scheduled_steps_and_the_last_then_one_dev_evaluation(monkeypatch, tmp_path):
    status, out, *_ = _tiny_run(monkeypatch, tmp_path, max_steps=7, eval_steps=2, checkpoint_steps=[3, 5])
    points = json.loads((out / "points.json").read_text())
    assert [p["step"] for p in points] == [0, 2, 3, 4, 5, 6, 7]
    assert [p["step"] for p in points if p.get("checkpoint")] == [3, 5, 7]
    dev = json.loads((out / "dev_evaluation.json").read_text())
    assert SPAWNED == [("rte", "full", "weightspace-mezo-runs",
                        ["run/step-0000003/model", "run/step-0000005/model", "run/step-0000007/model"])]
    assert [c["step"] for c in dev["checkpoints"]] == [3, 5, 7]
    assert status["status"] == "step_limit" and status["steps"] == 7
