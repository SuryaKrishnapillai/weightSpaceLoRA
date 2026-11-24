import asyncio
import json

import pytest

from lora_astra import tools
from lora_astra.prompts import LabConfig, render, render_main
from lora_lab.profiles import QWEN3_0P6B


@pytest.mark.parametrize("task", ["arith", "ifeval", "concise"])
def test_render_main(task):
    info = {task: {"practice": 8000, "test": 1000}}
    p = render_main(LabConfig(task, 25, 16, 300, 900, 48, 32, "qwen3_0p6b", QWEN3_0P6B, info))
    assert "$" not in p
    for s in ["TASK.", "HOW IT WILL BE MEASURED.", "WHAT COUNTS.", "WHAT YOU HAVE.", "HOW TO WORK.",
              "EXPLAIN EVERY STEP.", "RULES.", "HOW THE SESSION RUNS.", "budget of 25 forward passes",
              "rank r at most 16", "Qwen3-0.6B", "iterative fitting of weights to a loss", "8,000", "1,000"]:
        assert s in p, s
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
