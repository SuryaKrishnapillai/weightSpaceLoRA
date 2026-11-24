import json

import numpy as np
import pytest
from safetensors.numpy import load_file

from lora_lab import lora_io
from lora_lab.profiles import QWEN3_0P6B as P

M = "model.layers.3.mlp.down_proj"


def test_validate():
    A, B = np.zeros((4, 3072)), np.zeros((1024, 4))
    lora_io.validate(M, A, B, P, 16)
    lora_io.validate(M + ".weight", A, B, P, 16)
    for args, msg in [((M, np.zeros((17, 3072)), np.zeros((1024, 17))), "rank"),
                      ((M, np.zeros((4, 1024)), np.zeros((3072, 4))), "need A"),
                      (("model.embed_tokens", A, B), "not LoRA-eligible"),
                      (("model.layers.28.mlp.down_proj", A, B), "not LoRA-eligible"),
                      ((M, np.full((4, 3072), np.nan), B), "finite")]:
        with pytest.raises(lora_io.LoraError, match=msg):
            lora_io.validate(*args, P, 16)


def test_save_read_export(tmp_path):
    rng = np.random.default_rng(0)
    d = str(tmp_path / "lora")
    a1, b1 = rng.standard_normal((3, 1024)), rng.standard_normal((2048, 3))
    lora_io.save(d, "model.layers.0.self_attn.q_proj", a1, b1, P, 16)
    lora_io.save(d, "model.layers.27.mlp.down_proj.weight", rng.standard_normal((16, 3072)),
                 rng.standard_normal((1024, 16)), P, 16)
    loras = lora_io.read_dir(d, P, 16)
    assert sorted(loras) == ["model.layers.0.self_attn.q_proj", "model.layers.27.mlp.down_proj"]
    assert lora_io.content_hash(loras) == lora_io.content_hash(lora_io.read_dir(d, P, 16))
    out = lora_io.export_peft(loras, str(tmp_path / "peft"), P, 16)
    cfg = json.load(open(f"{out}/adapter_config.json"))
    assert cfg["r"] == cfg["lora_alpha"] == 16 and cfg["target_modules"] == ["down_proj", "q_proj"]
    t = load_file(f"{out}/adapter_model.safetensors")
    assert len(t) == 2 * 2 * P.n_layers
    A = t["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]
    B = t["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]
    np.testing.assert_allclose(B @ A, b1 @ a1, rtol=1e-4, atol=1e-4)  # zero padding is exact
    assert not t["base_model.model.model.layers.5.mlp.down_proj.lora_B.weight"].any()
    assert lora_io.drop(d, "model.layers.0.self_attn.q_proj")
    assert list(lora_io.read_dir(d, P, 16)) == ["model.layers.27.mlp.down_proj"]


def test_read_dir_rejects_bad_files(tmp_path):
    np.savez(tmp_path / "model.layers.0.mlp.up_proj.npz", A=np.zeros((2, 1024)), B=np.zeros((3072, 2)), C=0)
    with pytest.raises(lora_io.LoraError, match="exactly"):
        lora_io.read_dir(str(tmp_path), P, 16)
    (tmp_path / "model.layers.0.mlp.up_proj.npz").unlink()
    np.savez(tmp_path / "lm_head.npz", A=np.zeros((2, 1024)), B=np.zeros((3072, 2)))
    with pytest.raises(lora_io.LoraError):
        lora_io.read_dir(str(tmp_path), P, 16)
