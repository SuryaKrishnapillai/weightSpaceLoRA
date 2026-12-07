import shutil

import pytest
import torch
from safetensors.torch import save_file

from weightspace_bench import checkpoints, data

needs_data = pytest.mark.skipif(bool(data.verify()), reason="run `python -m weightspace_bench.data build` first")


@needs_data
def test_verify_rejects_a_changed_file(tmp_path):
    shutil.copytree(data.DEFAULT_DIR / "test", tmp_path / "test")
    assert data.verify(tmp_path, ["test/gsm8k.jsonl"]) == []
    path = tmp_path / "test" / "gsm8k.jsonl"
    path.write_text(path.read_text().replace('"answer": "18"', '"answer": "19"', 1))
    assert data.verify(tmp_path, ["test/gsm8k.jsonl"])
    with pytest.raises(ValueError):
        data.load("test/gsm8k.jsonl", tmp_path)


@needs_data
def test_sft_pairs_use_the_eval_prompt():
    gsm = data.sft_pairs("gsm8k", "all")
    assert len(gsm) == 7469 and len(data.sft_pairs("gsm8k")) == 6969
    first = gsm[0]
    assert first["prompt"].endswith("put your final answer within \\boxed{}.")
    assert first["completion"].endswith("\\boxed{72}") and "<<" not in first["completion"]
    assert len(data.sft_pairs("ifeval", "all")) == 31636
    assert len(data.sft_pairs("concise", "all")) == 8000


def test_parse_specs(tmp_path):
    assert checkpoints.parse("base").kind == "base"
    c = checkpoints.parse("peft:weightspace-lora-artifacts/runs/r1/final/")
    assert (c.kind, c.volume, c.path) == ("peft", "weightspace-lora-artifacts", "runs/r1/final")
    assert c.remote_path == "/vol/weightspace-lora-artifacts/runs/r1/final"
    local = checkpoints.parse(f"full:{tmp_path}")
    assert local.volume is None and local.path == str(tmp_path.resolve())
    for bad in ("lora:x", "peft:", "base:x", "full:/does/not/exist"):
        with pytest.raises((ValueError, FileNotFoundError)):
            checkpoints.parse(bad)


def test_astra_edit_round_trip(tmp_path):
    w = torch.randn(4, 4).to(torch.bfloat16)
    save_file({"model.layers.0.mlp.down_proj.weight": w}, str(tmp_path / "edited.safetensors"))
    ckpt = checkpoints.parse(f"astra:{tmp_path}")
    checkpoints.check_local(ckpt)
    loaded = checkpoints.load_astra_edit(tmp_path)
    assert torch.equal(loaded["model.layers.0.mlp.down_proj.weight"], w)
    save_file({"lm_head.weight": w}, str(tmp_path / "edited.safetensors"))
    with pytest.raises(ValueError):
        checkpoints.load_astra_edit(tmp_path / "edited.safetensors")


def test_check_local_rejects_wrong_kind(tmp_path):
    with pytest.raises(FileNotFoundError):
        checkpoints.check_local(checkpoints.parse(f"peft:{tmp_path}"))
    with pytest.raises(FileNotFoundError):
        checkpoints.check_local(checkpoints.parse(f"full:{tmp_path}"))


@needs_data
@pytest.mark.parametrize("task", data.TASKS)
def test_train_and_dev_are_disjoint_and_cover_practice(task):
    train, dev, everything = data.split(task, "train"), data.split(task, "dev"), data.split(task, "all")
    train_ids, dev_ids = {r["id"] for r in train}, {r["id"] for r in dev}
    assert len(dev) == data.DEV[task][0] and not train_ids & dev_ids
    assert train_ids | dev_ids == {r["id"] for r in everything}
    assert [p["id"] for p in data.sft_pairs(task, "dev")] == [r["id"] for r in dev]


@needs_data
def test_dev_split_rejects_a_changed_definition(monkeypatch):
    monkeypatch.setitem(data.DEV, "gsm8k", (500, 0))
    with pytest.raises(ValueError, match="dev split changed"):
        data.split("gsm8k", "dev")


@needs_data
@pytest.mark.parametrize("task", data.TASKS)
def test_train1k_is_a_capped_subset_of_train_in_file_order(task):
    train, sub = data.split(task, "train"), data.split(task, "train1k")
    position = {r["id"]: i for i, r in enumerate(train)}
    assert len(sub) == min(1000, len(train)) == data.manifest()["train1k"][task]["items"]
    assert [position[r["id"]] for r in sub] == sorted(position[r["id"]] for r in sub)  # a subset, in file order
    assert not {r["id"] for r in sub} & {r["id"] for r in data.split(task, "dev")}
    assert [p["id"] for p in data.sft_pairs(task, "train1k")] == [r["id"] for r in sub]


@needs_data
def test_train1k_rejects_a_changed_definition(monkeypatch):
    monkeypatch.setitem(data.TRAIN1K, "boolq", (1000, 0))
    with pytest.raises(ValueError, match="train1k split changed"):
        data.split("boolq", "train1k")


@needs_data
def test_record_train1k_never_overwrites(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(data.MANIFEST.read_text())
    monkeypatch.setattr(data, "MANIFEST", manifest)
    before = manifest.read_text()
    monkeypatch.setitem(data.TRAIN1K, "boolq", (1000, 0))  # a changed definition must not be re-recorded
    data.record_train1k(data.DEFAULT_DIR)
    assert manifest.read_text() == before


def test_dev_eval_sets_use_the_task_cards():
    from weightspace_bench.protocol import EVAL_SETS

    for task in data.TASKS:
        card, dev = EVAL_SETS[task], EVAL_SETS[f"{task}_dev"]
        samples = 4 if task == "ifeval" else card.samples  # IFEval dev: 4 responses per prompt instead of 8
        assert dev.dev and (dev.task, dev.samples, dev.max_tokens) == (card.task, samples, card.max_tokens)


def test_record_cache_round_trips_unicode_line_separators():
    from weightspace_bench.evaluate import _gz, _ungz

    records = [{"key": "a", "text": "line sep para\x85nel\x1cfs"}, {"key": "b", "text": "ok"}]
    assert _ungz(_gz(records)) == records
