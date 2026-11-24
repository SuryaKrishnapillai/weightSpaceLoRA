"""The combined model + GPU cap stops a run (which is still scored); tool results show what is left."""

import json
import time

from inspect_ai import Task, eval
from inspect_ai.dataset import Sample
from inspect_ai.model import ChatMessageUser, ModelCost, ModelInfo, ModelOutput, ModelUsage, get_model, set_model_info
from inspect_ai.scorer import Score, mean, scorer
from inspect_ai.solver import solver
from inspect_ai.util import store

from lora_astra import costs


def test_combined_cap_stops_run_and_status_warns(tmp_path):
    set_model_info("mockllm/model", ModelInfo(cost=ModelCost(input=0, output=200_000, input_cache_read=0,
                                                              input_cache_write=0)))  # 1 output token = $0.20
    output = ModelOutput.from_content("mockllm/model", "hi")
    output.usage = ModelUsage(input_tokens=1, output_tokens=1, total_tokens=2)
    statuses = []

    @solver
    def spender():
        async def solve(state, generate):
            store().set("lab:budget", {"cap": 1.0, "rate": 0.5, "start": time.time() - 3600})  # $0.50 of GPU so far
            apply = costs.budget_filter(state)
            model = get_model("mockllm/model", custom_outputs=[output] * 10)
            for _ in range(10):
                statuses.append(costs.budget_status())
                await apply(model, [], [], None, None)
                await model.generate([ChatMessageUser(content="x")])
            return state

        return solve

    @scorer(metrics=[mean()])
    def scored():
        async def score(state, target):
            return Score(value=1)

        return score

    log = eval(Task(dataset=[Sample(input="x")], solver=spender(), scorer=scored(), cost_limit=1.0),
               model="mockllm/model", log_dir=str(tmp_path), display="none")[0]
    sample = log.samples[0]
    assert sample.limit is not None and sample.limit.type == "cost"
    assert sample.scores["scored"].value == 1  # still scored after hitting the cap
    assert statuses[0] == "[$0.50 of $1 budget left; spent $0.00 on model calls, $0.50 on GPU.]"
    assert statuses[1].startswith("[$0.30 of $1") and "running low" not in statuses[1]
    assert statuses[2].startswith("[$0.10 of $1") and statuses[2].endswith("The budget is running low.]")
    assert len(statuses) == 3  # the third call took model + GPU spend to $1.10 and ended the run


def test_ensure_pricing_from_openrouter(monkeypatch):
    payload = {"data": [{"id": "openai/test-model", "pricing": {"prompt": "0.00001", "completion": "0.00005",
                                                                 "input_cache_read": "0.000001"}}]}

    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(payload).encode()

    monkeypatch.setattr(costs.urllib.request, "urlopen", lambda *a, **k: Response())
    cost = costs.ensure_pricing("openrouter/openai/test-model")
    assert (cost.input, cost.output, cost.input_cache_read) == (10.0, 50.0, 1.0)
