"""The adapter means the same everywhere: HF hooks == merged fp32 weights == PEFT loading our export."""

import numpy as np
import pytest
import torch

from conftest import tiny_model_dir
from lora_lab import engines, lora_io
from lora_lab.profiles import QWEN3_TINY_TEST as P

pytestmark = pytest.mark.slow


def test_hooks_merged_and_peft_agree(tmp_path):
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    path = tiny_model_dir()
    hf = engines.load_hf(path, "float32")
    rng = np.random.default_rng(0)
    weights = dict(hf.model.named_parameters())
    loras = {}
    for m, r in [("model.layers.0.self_attn.q_proj", 1), ("model.layers.1.mlp.down_proj", 3),
                 ("model.layers.1.self_attn.v_proj", 4), ("model.layers.0.mlp.gate_proj", 2)]:
        out_f, in_f = weights[m + ".weight"].shape
        loras[m] = ((rng.standard_normal((r, in_f)) * 0.3).astype(np.float32),
                    (rng.standard_normal((out_f, r)) * 0.3).astype(np.float32))
    ids = torch.tensor([[1, 50, 300, 7000, 12, 99, 4]])
    with torch.inference_mode():
        base = hf.model(ids).logits
        with engines.lora_hooks(hf, loras):
            hooked = hf.model(ids).logits
        assert (hooked - base).abs().max() > 1e-3

        merged = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        for m, (A, B) in loras.items():
            dict(merged.named_parameters())[m + ".weight"].data += torch.from_numpy(B @ A)
        torch.testing.assert_close(hooked, merged(ids).logits, rtol=1e-4, atol=1e-4)

        out = lora_io.export_peft(loras, str(tmp_path / "peft"), P, 8)
        peft = PeftModel.from_pretrained(AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32), out)
        torch.testing.assert_close(peft(ids).logits, hooked, rtol=1e-4, atol=1e-4)


def test_capture_matches_single_forward():
    hf = engines.load_hf(tiny_model_dir(), "float32")
    seqs = [[1, 2, 3, 4, 5], [10, 11, 12], [7, 8, 9, 10, 11, 12, 13, 14]]
    got = dict(engines.capture(hf, seqs, [0, 1, 2], [0, 1], logprobs=True, topk=3, token_budget=10))
    for i, s in enumerate(seqs):
        assert got[i]["hidden"].shape == (len(s), 3, 8) and got[i]["mlp"].shape == (len(s), 2, 32)
        assert np.isnan(got[i]["logprob"][0]) and got[i]["topk_ids"].shape == (len(s), 3)
        with torch.inference_mode():
            lp = torch.log_softmax(hf.model(torch.tensor([s])).logits[0].float(), -1)
        ref = lp[torch.arange(len(s) - 1), torch.tensor(s[1:])].numpy()
        np.testing.assert_allclose(got[i]["logprob"][1:], ref, rtol=1e-4, atol=1e-4)
    with torch.inference_mode():
        emb = hf.model.model.embed_tokens(torch.tensor([seqs[0]]))[0].numpy()
    np.testing.assert_allclose(got[0]["hidden"][:, 0], emb, rtol=1e-2, atol=1e-3)
    att = engines.attention(hf, seqs[2], [1])[1]
    assert att.shape[1:] == (8, 8) and np.allclose(att.sum(-1), 1, atol=1e-4)
