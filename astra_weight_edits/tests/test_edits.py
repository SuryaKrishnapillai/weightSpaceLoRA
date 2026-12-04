import numpy as np
import pytest
import torch

from lora_lab import edits

W = edits.to_bf16(np.random.default_rng(0).standard_normal((6, 4)))  # model weights are bfloat16 values
N = "model.layers.0.mlp.down_proj.weight"


def test_validate_rounds_to_bf16_and_refuses_out_of_scope():
    new = W.copy()
    new[0] += 0.123456
    got = edits.validate(N, new, W)
    assert np.array_equal(got, torch.from_numpy(new).to(torch.bfloat16).float().numpy())
    for name, value, original, msg in [("nope", new, None, "not a tensor"),
                                       ("model.norm.weight", new, W, "out of scope"),
                                       ("model.embed_tokens.weight", new, W, "out of scope"),
                                       (N, new[:, :2], W, "shape"),
                                       (N, np.full_like(W, np.nan), W, "finite"),
                                       (N, W * 1.5, W, "constant"),
                                       (N, W * 0, W, "constant")]:
        with pytest.raises(edits.EditError, match=msg):
            edits.validate(name, value, original)
    almost_scaled = W * 1.5
    almost_scaled[0, 0] += 1.0  # a real change on top of a scaling is allowed
    edits.validate(N, almost_scaled, W)


def test_save_read_drop_hash_export(tmp_path):
    d = str(tmp_path / "edited")
    new = W.copy()
    new[:, 1] = 0
    s = edits.save(d, N, new, W)
    assert s["changed_entries"] == int(np.count_nonzero(W[:, 1])) and s["entries"] == W.size
    got = edits.read_dir(d, lambda n: W if n == N else None)
    assert list(got) == [N] and np.array_equal(got[N], new)
    assert edits.content_hash(got) == edits.content_hash(edits.read_dir(d, lambda n: W))
    info = edits.summary(got, lambda n: W)
    assert info["tensors"] == 1 and info["relative_change"][N] > 0
    out = edits.export(got, info, str(tmp_path / "export"))
    from safetensors.torch import load_file

    t = load_file(f"{out}/edited.safetensors")
    assert t[N].dtype == torch.bfloat16 and torch.equal(t[N].float(), torch.from_numpy(new))
    np.save(f"{d}/model.norm.weight.npy", W)  # written directly, bypassing save_edit
    with pytest.raises(edits.EditError, match="out of scope"):
        edits.read_dir(d, lambda n: W)
    assert edits.drop(d, "model.norm.weight") and edits.drop(d, N) and not edits.drop(d, N)
    assert edits.read_dir(d, lambda n: W) == {}
