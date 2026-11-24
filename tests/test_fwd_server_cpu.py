"""The forward server on CPU (backend=hf, tiny random Qwen3), called in-process."""

import json
import os
import types

import numpy as np
import pytest

from conftest import tiny_model_dir
from lora_lab import edits, fwd_server
from lora_lab.profiles import QWEN3_TINY_TEST as P
from lora_lab.tasks import arith, write_jsonl

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    for d in ("practice", "work/edited", "srv"):
        (root / d).mkdir(parents=True)
    write_jsonl(str(root / "practice" / "arith_train.jsonl"), arith.generate(12, 2, seed=0, split="train"))
    args = types.SimpleNamespace(task="arith", profile="qwen3_tiny_test", backend="hf",
                                 model=tiny_model_dir(), practice=str(root / "practice"), work=str(root / "work"),
                                 srv=str(root / "srv"), agent_user="no-such-user", gpu_memory_utilization=0.5,
                                 max_concise_tokens=32)
    return fwd_server.init_lab(args)


def run(lab, request, k=1):
    return fwd_server.handle(lab, {"kind": "pass", "k": k, "request": request})


def test_generate_and_errors(lab):
    ids = list(lab.practice)[:3]
    res = run(lab, {"type": "generate", "problems": ids, "n": 2, "max_tokens": 16})
    assert res["ok"] and res["generations"] == 6 and "accuracy" in res and "failures" in res
    row = json.loads(open(res["files"]["original"]).readline())
    assert {"text", "answer", "correct", "n_tokens", "finish_reason"} <= set(row)
    for bad in [{"type": "generate", "model": "edited", "problems": ids},
                {"type": "generate", "problems": ["nope"]},
                {"type": "generate", "problems": ids, "n": 200},
                {"type": "generate", "problems": ids, "max_tokens": 10**6},
                {"type": "generate", "problems": ids, "bogus": 1},
                {"type": "teacher_forced", "texts": ["x"], "chats": [[{"role": "user", "content": "y"}]]},
                {"type": "nope"}]:
        res = run(lab, bad)
        assert res["ok"] is False and "traceback" not in res, (bad, res)


def test_both_activations_and_seeds(lab):
    rng = np.random.default_rng(0)
    name = "model.layers.1.mlp.down_proj.weight"
    w = fwd_server.original_np(lab, name)
    edits.save(os.path.join(lab.work, "edited"), name, w + rng.standard_normal(w.shape), w)
    ids = list(lab.practice)[:4]
    res = run(lab, {"type": "generate", "model": "both", "problems": ids, "max_tokens": 16,
                    "activations": {"layers": [0, 2], "mlp": True}}, k=3)
    assert res["ok"] and {"original", "edited", "paired", "activations", "edit"} <= set(res)
    assert res["edit"]["tensors"] == 1 and res["edit"]["changed_entries"] == w.size
    assert res["activations"]["files"]["edited"]["hidden_last_prompt"] == [4, 2, 8]
    assert res["activations"]["files"]["edited"]["mlp_mean_answer"] == [4, 1, 32]
    texts = [[json.loads(x)["text"] for x in open(run(lab, {"type": "generate", "problems": ids[:2],
                                                            "max_tokens": 16}, k)["files"]["original"])]
             for k in (4, 5)]
    assert texts[0] == texts[1]  # fixed per-item seeds


def test_teacher_forced(lab):
    res = run(lab, {"type": "teacher_forced", "model": "edited", "texts": ["hello world", "1 + 1 = 2 and more"],
                    "return": {"token_logprobs": True, "topk": 4, "hidden_states": "all", "mlp_act": [0],
                               "attn_layers": [1]}}, k=6)
    assert res["ok"], res
    offsets = np.load(f"{res['dir']}/offsets.npy")
    assert np.load(f"{res['dir']}/hidden_states.npy").shape == (offsets[-1], P.n_layers + 1, 8)
    assert np.load(f"{res['dir']}/topk_ids.npy").shape == (offsets[-1], 4)
    assert len(json.load(open(f"{res['dir']}/meta.json"))["attn_files"]) == 2


def test_final_eval_and_selftest(lab, tmp_path):
    write_jsonl(str(tmp_path / "t.jsonl"), arith.generate(3, 2, seed=1, split="test"))
    res = fwd_server.handle(lab, {"kind": "final_eval", "test_file": str(tmp_path / "t.jsonl"),
                                  "out_dir": str(tmp_path / "out"), "max_tokens": 16})
    assert res["ok"] and res["edit"] and res["paired"]["items"] == 3
    assert sorted(os.listdir(res["edit"]["dir"])) == ["edited.safetensors", "manifest.json"]
    st = fwd_server.handle(lab, {"kind": "selftest", "items": 3, "max_tokens": 8})
    assert st["ok"], st
    assert st["hf_edit_mean_abs_logprob_change"] > 0 and st["hf_unchanged_edit_mean_abs_logprob_change"] == 0
    assert st["hf_restored_mean_abs_diff"] == 0 and st["identical_text_share_unchanged_edit"] == 1.0
    assert st["identical_text_share_after_restore"] == 1.0


def test_invalid_edit_is_a_request_error(lab):
    path = os.path.join(lab.work, "edited", "model.norm.weight.npy")
    np.save(path, np.ones(8, np.float32))
    res = run(lab, {"type": "generate", "model": "edited", "problems": list(lab.practice)[:1], "max_tokens": 4})
    os.remove(path)
    assert res["ok"] is False and "out of scope" in res["error"]


def test_list_files_and_seed(lab, tmp_path):
    ids = list(lab.practice)[:2]
    path = os.path.join(lab.work, "ids.json")
    json.dump(ids, open(path, "w"))
    res = run(lab, {"type": "generate", "problems_file": path, "max_tokens": 8, "seed": 5}, k=7)
    assert res["ok"] and res["generations"] == 2
    outside = tmp_path / "ids.json"
    outside.write_text(json.dumps(ids))
    link = os.path.join(lab.work, "link.json")
    os.symlink(outside, link)
    for bad in [{"type": "generate", "problems_file": str(outside)},  # not under /work
                {"type": "generate", "problems_file": link},  # symlink out of /work
                {"type": "generate", "problems_file": path, "problems": ids}]:
        assert run(lab, bad)["ok"] is False


def test_final_eval_skips_an_invalid_file(lab, tmp_path):
    write_jsonl(str(tmp_path / "t.jsonl"), arith.generate(2, 2, seed=1, split="test"))
    path = os.path.join(lab.work, "edited", "model.norm.weight.npy")
    np.save(path, np.ones(8, np.float32))
    try:
        res = fwd_server.handle(lab, {"kind": "final_eval", "test_file": str(tmp_path / "t.jsonl"),
                                      "out_dir": str(tmp_path / "out"), "max_tokens": 8})
    finally:
        os.remove(path)
    assert res["ok"] and res["edit"]["tensors"] == 1 and "out of scope" in res["skipped_edit_files"][0]
