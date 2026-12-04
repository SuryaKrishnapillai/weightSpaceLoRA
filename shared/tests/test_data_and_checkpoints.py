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
    gsm = data.sft_pairs("gsm8k")
    assert len(gsm) == 7469
    first = gsm[0]
    assert first["prompt"].endswith("put your final answer within \\boxed{}.")
    assert first["completion"].endswith("\\boxed{72}") and "<<" not in first["completion"]
    assert len(data.sft_pairs("ifeval")) == 31636
    assert len(data.sft_pairs("concise")) == 8000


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
