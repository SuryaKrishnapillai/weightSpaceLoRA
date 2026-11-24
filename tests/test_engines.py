"""An edit means the same everywhere: swapped-in tensors == a model loaded with the edited weights, and the
original weights come back exactly."""

import numpy as np
import pytest
import torch

from conftest import tiny_model_dir
from lora_lab import engines

pytestmark = pytest.mark.slow


def test_swapped_weights_match_edited_model_and_restore():
    from transformers import AutoModelForCausalLM

    path = tiny_model_dir()
    hf = engines.load_hf(path, "float32")
    rng = np.random.default_rng(0)
    params = dict(hf.model.named_parameters())
    names = ["model.layers.0.self_attn.q_proj.weight", "model.layers.1.mlp.down_proj.weight",
             "model.layers.1.input_layernorm.weight"]
    edit = {n: (params[n].detach().numpy() + 0.3 * rng.standard_normal(params[n].shape)).astype(np.float32)
            for n in names}
    ids = torch.tensor([[1, 50, 300, 7000, 12, 99, 4]])
    with torch.inference_mode():
        base = hf.model(ids).logits
        with engines.hf_weights(hf, edit):
            swapped = hf.model(ids).logits
        assert torch.equal(hf.model(ids).logits, base)  # restored exactly
        assert (swapped - base).abs().max() > 1e-3
        reference = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
        for n, v in edit.items():
            dict(reference.named_parameters())[n].data.copy_(torch.from_numpy(v))
        torch.testing.assert_close(swapped, reference(ids).logits, rtol=1e-5, atol=1e-5)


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
