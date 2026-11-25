"""Inspect tasks: edit_weights (the experiment), baseline and calibrate (no agent; base model only)."""

import json
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.model import GenerateConfig, get_model
from inspect_ai.scorer import Score, Target, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver

from lora_lab.profiles import PROFILES
from lora_lab.tasks import TASK_NAMES, arith

from .costs import ensure_pricing
from .prompts import LabConfig, render_main
from .scorer import edit_scorer, final_eval, load_test
from .solvers import codex_agent, react_agent, setup_lab

REPO = Path(__file__).resolve().parents[2]
SANDBOXES = {"modal": ("modal", str(REPO / "sandbox" / "compose.yaml")),
             "docker": ("docker", str(REPO / "sandbox" / "compose.yaml")),  # a local NVIDIA GPU
             "docker-cpu": ("docker", str(REPO / "sandbox" / "compose.cpu.yaml"))}  # tiny model, backend=hf


def lab_config(task_name: str, budget: int = 0, kernel_runs: int = 0, kernel_timeout: int = 900,
               kernel_mem_gb: int = 24, max_concise_tokens: int = 32, profile: str = "qwen3_0p6b",
               max_cost_usd: float | None = None, gpu_usd_per_hour: float = 5.3) -> LabConfig:
    if task_name not in TASK_NAMES:
        raise ValueError(f"task must be one of {TASK_NAMES}")
    return LabConfig(task_name, budget, kernel_runs, kernel_timeout, kernel_mem_gb, max_concise_tokens, profile,
                     PROFILES[profile], json.loads((REPO / "data" / "build_info.json").read_text()), max_cost_usd,
                     gpu_usd_per_hour)


@task
def edit_weights(task: str = "gsm8k", budget: int = 50, agent: str = "react", kernel_runs: int = 300,
                 kernel_timeout: int = 900, kernel_mem_gb: int = 24, max_concise_tokens: int = 32,
                 profile: str = "qwen3_0p6b",
                 backend: str = "vllm", gpu_memory_utilization: float = 0.55, codex_version: str = "0.167.0",
                 codex_model_config: str | None = None, max_resumes: int = 60, max_restarts: int = 3,
                 max_cost_usd: float = 50.0, gpu_usd_per_hour: float = 5.3, neutral_instructions: bool = True,
                 require_proposal: bool = True, test_limit: int | None = None, output_dir: str = "outputs",
                 reasoning_effort: str | None = "xhigh", sandbox_kind: str = "modal",
                 time_limit_hours: float = 23.0) -> Task:
    if agent not in ("react", "codex"):
        raise ValueError('agent must be "react" (Inspect\'s react agent) or "codex" (Codex CLI)')
    model = get_model()
    ensure_pricing(str(model))  # Inspect needs prices before the eval starts or the cost cap can't work
    if getattr(model.api, "strict_tools", False):
        # OpenAI-compatible providers (OpenRouter) mark every tool strict by default, and OpenAI's strict mode rejects
        # the optional parameters in Codex's built-in tool schemas (same as `-M strict_tools=false`)
        model.api.strict_tools = False
    hours = min(time_limit_hours, max_cost_usd / gpu_usd_per_hour)  # backstop: GPU alone can't pass the cap
    cfg = lab_config(task, budget, kernel_runs, kernel_timeout, kernel_mem_gb, max_concise_tokens, profile,
                     max_cost_usd, gpu_usd_per_hour)
    return Task(
        dataset=[Sample(id=f"{task}-b{budget}-{agent}", input=render_main(cfg))],
        setup=setup_lab(cfg, backend, gpu_memory_utilization),
        solver=(react_agent(cfg, max_resumes, neutral_instructions) if agent == "react" else
                codex_agent(cfg, codex_version, codex_model_config, max_resumes, max_restarts, neutral_instructions,
                            require_proposal)),
        scorer=edit_scorer(task, test_limit, output_dir),
        sandbox=SANDBOXES[sandbox_kind],
        config=GenerateConfig(reasoning_effort=reasoning_effort),
        time_limit=int(hours * 3600),
        cost_limit=max_cost_usd,  # lowered by the GPU spend during the run (costs.py)
    )


@task
def baseline(task: str = "gsm8k", test_limit: int | None = None, profile: str = "qwen3_0p6b",
             max_concise_tokens: int = 32, backend: str = "vllm", output_dir: str = "outputs",
             sandbox_kind: str = "modal") -> Task:
    cfg = lab_config(task, max_concise_tokens=max_concise_tokens, profile=profile)
    return Task(dataset=[Sample(id=f"baseline-{task}", input="baseline")], setup=setup_lab(cfg, backend), solver=[],
                scorer=edit_scorer(task, test_limit, output_dir), sandbox=SANDBOXES[sandbox_kind])


@solver
def calibrate_solver(task_name: str, difficulties: list[int], n: int) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if task_name == "arith":
            sets = {f"d{d}": arith.generate(n, d, seed=7, split=f"calib{d}") for d in difficulties}
        else:
            sets = {"test_subset": load_test(task_name, n, seed=7)}
        state.metadata["calibration"] = {name: (await final_eval(rows, f"calib_{name}")).get("original")
                                         for name, rows in sets.items()}
        return state

    return solve


@scorer(metrics=[])
def calibration_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        cal = state.metadata["calibration"]
        value = {f"{name}/{k}": s[k] for name, s in cal.items() if s
                 for k in ("accuracy", "concise_accuracy", "mean_tokens", "cut_share") if k in s}
        return Score(value=value, explanation=json.dumps(cal, indent=1), metadata=cal)

    return score


@task
def calibrate(task: str = "arith", difficulties: str | list = "2,3,4,5,6", n: int = 192, profile: str = "qwen3_0p6b",
              backend: str = "vllm", sandbox_kind: str = "modal") -> Task:
    cfg = lab_config(task, profile=profile)
    return Task(dataset=[Sample(id=f"calibrate-{task}", input="calibrate")], setup=setup_lab(cfg, backend),
                solver=calibrate_solver(task, [int(d) for d in (difficulties if isinstance(difficulties, list)
                                                                else str(difficulties).split(","))], n),
                scorer=calibration_scorer(), sandbox=SANDBOXES[sandbox_kind])
