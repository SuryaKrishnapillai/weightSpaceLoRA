import asyncio
import json

import pytest

from lora_astra import tools
from lora_astra.prompts import LabConfig, render, render_main
from lora_lab.profiles import QWEN3_0P6B


@pytest.mark.parametrize("task", ["gsm8k", "ifeval", "concise", "boolq", "rte", "arith"])
def test_render_main(task):
    info = {task: {"practice": 8000, "test": 1000, "heldout": 1766}}
    p = render_main(LabConfig(task, 50, 300, 900, 48, 32, "qwen3_0p6b", QWEN3_0P6B, info, 50.0))
    assert "$5.30 per hour" in p and "$50 for the whole session" in p
    p = p.replace("$50", "").replace("$5.30", "")
    assert "$" not in p and "lora" not in p.lower() and "adapter" not in p.lower()
    for s in ["TASK.", "HOW IT WILL BE MEASURED.", "WHAT COUNTS.", "WHAT YOU HAVE.", "HOW TO WORK.",
              "EXPLAIN EVERY STEP.", "RULES.", "HOW THE SESSION RUNS.", "budget of 50 forward passes",
              "EDITING ITS WEIGHTS DIRECTLY", "save_edit(name, tensor)", "/work/edited", "model.norm.weight",
              "Qwen3-0.6B", "iterative fitting of weights to a loss", "8,000", "1,000"]:
        assert s in p, s
    if task == "ifeval":
        assert "1,766 prompts of the SmolTalk smol-constraints test split" in p and "Both accuracies" in p
    if task in ("boolq", "rte"):
        assert "Answer with one word: yes or no." in p and "at most 256 new tokens" in p and "4 samples per" in p
    assert render("continue", used=3, budget=25, left=22, runs=5, kernel_runs=300, notes="n").startswith(
        "The session continues")


class FakeStore(dict):
    def set(self, k, v):
        self[k] = v


def test_forward_pass_budget(monkeypatch):
    st, calls = FakeStore(), []

    async def fake_call_fwd(body, name):
        calls.append(body)
        if body["request"].get("bad"):
            return {"ok": False, "error": "unknown practice ids: ['x']"}
        return {"ok": True, "type": "generate", "accuracy": 0.5}

    monkeypatch.setattr(tools, "store", lambda: st)
    monkeypatch.setattr(tools, "call_fwd", fake_call_fwd)
    fwd = tools.forward_pass_tool(budget=2)

    async def go():
        return [await fwd(request=r) for r in ["{not json", json.dumps({"bad": True})] + [json.dumps({})] * 3]

    outs = asyncio.run(go())
    assert "invalid JSON" in outs[0] and "not counted" in outs[1]
    assert '"1 of 2"' in outs[2] and '"2 of 2"' in outs[3] and "No forward passes left" in outs[4]
    assert st["lab:passes_used"] == 2 and [c["k"] for c in calls] == [1, 1, 2]  # numbered by pass: the failed first request reuses 1


def test_scorer_exports_the_edit(monkeypatch, tmp_path):
    from lora_astra import scorer

    files = {"/work/notes.md": b"notes", "/srv/lab/final/final_original.jsonl": b"{}\n",
             "/srv/lab/final/final_edited.jsonl": b"{}\n", "/srv/lab/edits/h/edited.safetensors": b"st",
             "/srv/lab/edits/h/manifest.json": b"{}"}

    class FakeSandbox:
        async def read_file(self, path, text=True):
            return files[path]

    monkeypatch.setattr(scorer, "sandbox", lambda: FakeSandbox())
    res = {"out_dir": "/srv/lab/final", "edit": {"hash": "h", "dir": "/srv/lab/edits/h"}}
    asyncio.run(scorer.export(res, tmp_path, {}))
    assert (tmp_path / "edit" / "edited.safetensors").read_bytes() == b"st"
    assert (tmp_path / "edit" / "manifest.json").exists() and (tmp_path / "final_eval.json").exists()


def test_react_next_step():
    from lora_astra.solvers import AFTER_BUDGET_TURNS as T
    from lora_astra.solvers import next_step

    assert next_step(True, 3, 50, 0, 0, 60) == "go"
    assert next_step(False, 3, 50, 0, 0, 60) == "resume"  # stopped early: continue message with the notes
    assert next_step(False, 3, 50, 60, 0, 60) == "stop"  # resume cap
    assert next_step(False, 50, 50, 0, 0, 60) == "stop"  # the reply after the last pass is the final answer
    assert next_step(True, 50, 50, 0, 1, 60) == "go"  # e.g. restoring the best edit after the last pass
    assert next_step(True, 50, 50, 0, T, 60) == "final"
    assert next_step(True, 50, 50, 0, 2 * T, 60) == "stop"
