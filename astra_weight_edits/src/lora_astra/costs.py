"""One dollar cap per run covering the agent's model spend and the GPU sandbox. Inspect enforces cost_limit on model
spend at every model call; before each call we lower it by the GPU cost so far (elapsed hours x $/hour), so model +
GPU spend stops the run at the cap. Tool results tell the agent what is left."""

import json
import time
import urllib.request

from inspect_ai.model import Model, ModelCost, ModelInfo, get_model_info, set_model_info
from inspect_ai.solver import TaskState
from inspect_ai.util import sample_limits, store

OPENROUTER_MODELS = "https://openrouter.ai/api/v1/models"
LOW_BUDGET = 0.15  # share of the cap below which tool results say the budget is running low


def ensure_pricing(model: str) -> ModelCost:
    """Inspect needs per-token prices to count spend; register OpenRouter's published prices if missing."""
    info = get_model_info(model)
    if info and info.cost:
        return info.cost
    if not model.startswith("openrouter/"):
        raise RuntimeError(f"no pricing for {model}: refusing to run without a working cost cap")
    with urllib.request.urlopen(OPENROUTER_MODELS, timeout=30) as r:
        models = {m["id"]: m["pricing"] for m in json.load(r)["data"]}
    p = models[model.removeprefix("openrouter/")]
    per_million = lambda key: float(p.get(key) or 0) * 1e6  # noqa: E731
    cost = ModelCost(input=per_million("prompt"), output=per_million("completion"),
                     input_cache_read=per_million("input_cache_read"),
                     input_cache_write=per_million("input_cache_write"))
    set_model_info(model, ModelInfo(cost=cost))
    return cost


def start_budget(cap_usd: float, gpu_usd_per_hour: float) -> None:
    store().set("lab:budget", {"cap": cap_usd, "rate": gpu_usd_per_hour, "start": time.time()})


def spend() -> tuple[float, float, float] | None:
    """(cap, model spend, GPU spend) in dollars, or None without a budget."""
    b = store().get("lab:budget")
    if not b:
        return None
    return b["cap"], sample_limits().cost.usage, (time.time() - b["start"]) / 3600 * b["rate"]


def budget_filter(state: TaskState):
    """GenerateFilter for codex_cli. Setting the limit raises LimitExceededError once the GPU spend alone exceeds
    what is left; Inspect raises it after the call when model + GPU spend passes the cap."""

    async def apply(model: Model, messages, tools, tool_choice, config):
        cap, _, gpu = spend()
        state.cost_limit = max(cap - gpu, 0.0)
        return None

    return apply


def budget_status() -> str:
    try:
        s = spend()
    except RuntimeError:  # not inside a sample
        return ""
    if s is None:
        return ""
    cap, model, gpu = s
    left = cap - model - gpu
    low = " The budget is running low." if left < LOW_BUDGET * cap else ""
    return f"[${max(left, 0):.2f} of ${cap:.0f} budget left; spent ${model:.2f} on model calls, ${gpu:.2f} on GPU.{low}]"
