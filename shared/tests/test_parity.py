"""The shared protocol must grade, prompt and seed exactly like the Astra sandbox it was copied from, so Astra's
weight-space-programming results stay comparable without a re-run. Compares against the live Astra code in
astra_weight_edits/sandbox."""

import ast
import hashlib
import sys
from pathlib import Path

import pytest

from weightspace_bench import data, protocol
from weightspace_bench.tasks import get_task

ASTRA = Path(__file__).resolve().parents[2] / "astra_weight_edits" / "sandbox"
sys.path.insert(0, str(ASTRA))
from lora_lab import profiles  # noqa: E402
from lora_lab.tasks import get_task as astra_get_task  # noqa: E402

# The sets that come from the Astra study; SuperGLUE (tests/test_superglue.py) has no Astra counterpart.
ASTRA_SETS = ["gsm8k", "ifeval", "smoltalk", "concise"]
needs_data = pytest.mark.skipif(bool(data.verify()), reason="run `python -m weightspace_bench.data build` first")


def astra_function(module: str, name: str):
    """A top-level function from an Astra module without importing the module (fwd_server needs a GPU stack)."""
    tree = ast.parse((ASTRA / "lora_lab" / module).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    scope = {"hashlib": hashlib}
    exec(compile(ast.Module([node], []), module, "exec"), scope)
    return scope[name]


def test_sampling_and_engine_match_astra_profile():
    p = profiles.QWEN3_0P6B
    assert protocol.SAMPLING == p.sampling
    assert protocol.ENABLE_THINKING == p.thinking
    assert protocol.ENGINE["dtype"] == p.dtype
    assert protocol.ENGINE["max_model_len"] == p.max_model_len
    assert protocol.MODEL_ID == p.hf_id
    dockerfile = (ASTRA / "Dockerfile").read_text()
    assert f"vllm=={protocol.VLLM_VERSION}" in dockerfile
    assert f"MODEL_REVISION={protocol.MODEL_REVISION}" in dockerfile


def test_stable_seed_matches_fwd_server():
    astra_seed = astra_function("fwd_server.py", "stable_seed")
    for key in ("gsm8k_test_0", "ifeval_test_1000", "smoltalk_test_17", "trivia_test_999"):
        for sample in range(8):
            assert protocol.stable_seed(key, sample) == astra_seed(key, sample)
            assert protocol.stable_seed(key, sample, 3) == astra_seed(key, sample, 3)


@pytest.mark.parametrize("set_name", ASTRA_SETS)
def test_task_cards_match(set_name):
    card = protocol.EVAL_SETS[set_name]
    astra = astra_get_task(card.task, protocol.MAX_CONCISE_TOKENS)
    assert (card.samples, card.max_tokens) == (astra.test_samples, astra.max_tokens)
    assert get_task(card.task).primary == astra.primary


def gsm8k_responses(item):
    a = item["answer"]
    return [f"Work.\n\\boxed{{{a}}}", f"\\boxed{{{a}}} then \\boxed{{{int(float(a)) + 1}}}", f"\\boxed{{\\${a}}}",
            f"\\boxed{{{a} apples.}}", f"x = {a}", f"\\boxed{{\\frac{{{a}}}{{1}}}}", "\\boxed{", ""]


@needs_data
def test_gsm8k_grader_and_prompt_match():
    ours, astra = get_task("gsm8k"), astra_get_task("gsm8k")
    for item in data.load("test/gsm8k.jsonl")[:300]:
        assert ours.user_message(item) == astra.user_message(item)
        for text in gsm8k_responses(item):
            for finish in ("stop", "length"):
                assert ours.grade(item, text, finish, 10) == astra.grade(item, text, finish, 10)


@needs_data
@pytest.mark.parametrize("set_name", ["ifeval", "smoltalk"])
def test_ifeval_grader_and_prompt_match(set_name):
    ours, astra = get_task("ifeval"), astra_get_task("ifeval")
    responses = [r["response"] for r in data.load("practice/ifeval.jsonl")[:40]]
    for item in data.load(f"test/{set_name}.jsonl")[:60]:
        assert ours.user_message(item) == astra.user_message(item)
        for text in [item.get("response", ""), (item.get("response") or "x")[:50], "", *responses[:3]]:
            got = ours.grade(item, text, "stop", 10)
            assert got == astra.grade(item, text, "stop", 10)
            assert ours.metrics(got | {"n_tokens": 10}) == astra.metrics(got | {"n_tokens": 10})


@needs_data
def test_concise_grader_and_prompt_match():
    ours, astra = get_task("concise", 32), astra_get_task("concise", 32)
    for item in data.load("test/concise.jsonl")[:300]:
        assert ours.user_message(item) == astra.user_message(item)
        for text in [item["answer"], item["aliases"][-1], item["question"], "I don't know", ""]:
            for n_tokens in (5, 32, 33, 500):
                rec = ours.grade(item, text, "stop", n_tokens)
                assert rec == astra.grade(item, text, "stop", n_tokens)
                assert ours.metrics(rec | {"n_tokens": n_tokens}) == astra.metrics(rec | {"n_tokens": n_tokens})


@needs_data
def test_heldout_ids_match_astra():
    ids_dir = ASTRA.parent / "analysis" / "data" / "heldout_ids"
    for set_name in ASTRA_SETS:
        expected = (ids_dir / f"{set_name}.txt").read_text().split()
        assert [r["id"] for r in data.load(f"test/{set_name}.jsonl")] == expected


@needs_data
@pytest.mark.parametrize("task", ["gsm8k", "ifeval", "concise"])
def test_training_prompt_is_the_eval_prompt(task):
    astra = astra_get_task(task)
    for item in data.load(f"practice/{task}.jsonl")[:200]:
        assert data.user_message(task, item) == astra.user_message(item)
