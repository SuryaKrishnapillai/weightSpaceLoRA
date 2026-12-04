"""The agent's prompt: MIT exp8's prompt sections (prompts/main.md) filled with task fields (prompts/tasks.yaml)."""

from dataclasses import dataclass
from pathlib import Path
from string import Template

import yaml

from lora_lab.profiles import Profile
from lora_lab.tasks import get_task

PROMPTS = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class LabConfig:
    task: str
    budget: int
    kernel_runs: int
    kernel_timeout: int
    kernel_mem_gb: int
    max_concise_tokens: int
    profile_name: str
    profile: Profile
    build_info: dict
    max_cost_usd: float | None = None
    gpu_usd_per_hour: float = 5.3


def protocol(p: Profile, max_tokens: int) -> str:
    s = p.sampling
    thinking = ("the chat template with thinking enabled (enable_thinking=True)" if p.thinking else
                "the chat template with thinking disabled (enable_thinking=False: the model answers directly, "
                "without reasoning between <think> and </think>)")
    penalty = f", presence penalty {s['presence_penalty']}" if s.get("presence_penalty") else ""
    return (f"{thinking}; sampling with temperature {s['temperature']}, top_p {s['top_p']}, top_k {s['top_k']}"
            f"{penalty} and at most {max_tokens:,} new tokens")


def compute_budget(cfg: LabConfig) -> str:
    if cfg.max_cost_usd is None:
        return ""
    return (f" You have a compute budget of ${cfg.max_cost_usd:.0f} for the whole session (your model usage plus the "
            f"GPU time, about ${cfg.gpu_usd_per_hour:.2f} per hour); plan your work to fit in it. Every tool result "
            "shows what is left. If it runs out, the session stops and the edit in /work/edited at that moment is "
            "submitted.")


def render_main(cfg: LabConfig) -> str:
    task = get_task(cfg.task, cfg.max_concise_tokens)
    info = cfg.build_info.get(cfg.task, {})
    values = {"proto": protocol(cfg.profile, task.max_tokens), "n_test": f"{info.get('test', 0):,}",
              "n_heldout": f"{info.get('heldout', 0):,}",
              "n_practice": f"{info.get('practice', 0):,}", "L": cfg.max_concise_tokens,
              "test_samples": task.test_samples}
    task_text = yaml.safe_load((PROMPTS / "tasks.yaml").read_text())[cfg.task]
    fields = {k: Template(v).substitute(values) for k, v in task_text.items()} | {
        "arch_text": cfg.profile.arch_text, "n_layers": cfg.profile.n_layers,
        "last_layer": cfg.profile.n_layers - 1, "kernel_timeout": cfg.kernel_timeout, "kernel_mem": cfg.kernel_mem_gb,
        "kernel_runs": cfg.kernel_runs, "budget": cfg.budget, "max_tokens": task.max_tokens,
        "compute_budget": compute_budget(cfg)}
    return render("main", **fields)


def render(name: str, **fields) -> str:
    return Template((PROMPTS / f"{name}.md").read_text()).substitute(fields).strip()
