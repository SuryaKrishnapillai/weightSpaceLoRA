"""Prepare the sandbox, then run the agent until the forward-pass budget is used. Two harnesses:
- react_agent: Inspect's react agent with only the two lab tools; the same scaffold for every model.
- codex_agent: Codex CLI as in MIT's runs (MIT re-prompted after every `codex exec` until the budget was spent and
  started a fresh conversation, with the notes, after failures)."""

import json
import logging
from pathlib import Path

from inspect_ai.agent import AgentPrompt, AgentState, BridgedToolsSpec, react
from inspect_ai.log import transcript
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, CompactionSummary, get_model
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import LimitExceededError, sandbox
from inspect_swe import codex_cli

from .costs import budget_filter, spend, start_budget
from .prompts import LabConfig, render
from .tools import LAB, forward_pass_tool, kernel_runs_used, passes_used, python_tool, wait_fwd_ready

logger = logging.getLogger(__name__)

NEUTRAL = "Answer the user's request."  # MIT's instructions.md
NEUTRAL_INSTRUCTIONS = "/home/agent/.lab/instructions.md"
AFTER_BUDGET_TURNS = 20  # react: tool-calling turns allowed after the last pass (e.g. restoring the best edit)
COMPACTION_TOKENS = 200_000  # react: summarize the conversation beyond this (Codex auto-compacted at 240k)
# Codex 0.167.0's own entries for gpt-6-astra / gpt-6-luna with its extra tooling removed so the agent sees only the
# `lab` tools, called directly (as in MIT's harness): no code mode (`tool_mode`), no tool_search deferral of MCP tools
# (`supports_search_tool`), no apply_patch, no experimental clock / async-message tools, no multi-agent.
CODEX_CATALOG = Path(__file__).parent / "codex_models.json"
SANDBOX_CATALOG = "/home/agent/.lab/codex_models.json"

# MIT harness/codex_config.toml: every built-in tool is off; the agent only gets the bridged `lab` tools
CODEX_FEATURES_OFF = (
    "code_mode", "collaboration_modes", "shell_tool", "unified_exec", "unified_exec_tty", "shell_snapshot",
    "view_image", "image_generation", "multi_agent", "apps", "plugins", "remote_plugin", "browser_use",
    "browser_use_external", "browser_use_full_cdp_access", "in_app_browser", "computer_use", "code_mode_host",
    "skill_search", "skill_mcp_dependency_install", "sleep_tool", "tool_suggest", "hooks", "worktrees",
    "workspace_dependencies",
)


def codex_overrides(neutral_instructions: bool) -> dict[str, str]:
    overrides = {f"features.{f}": "false" for f in CODEX_FEATURES_OFF}
    overrides |= {"agents.enabled": "false", "model_catalog_json": f'"{SANDBOX_CATALOG}"',
                  "mcp_servers.lab.tool_timeout_sec": "14400",  # Codex default is 60 s
                  "model_auto_compact_token_limit": "240000"}  # stay under Astra's 272k-token price tier
    # Codex 0.167 adds its own context: sandbox permissions ("Network access is enabled", wrong here: the sandbox
    # has no network), an environment block naming a bash shell the agent doesn't have, collaboration-mode and
    # skills instructions, and request_user_input / update_plan tools. MIT's agent saw none of these.
    overrides |= {key: "false" for key in (
        "include_permissions_instructions", "include_environment_context", "include_collaboration_mode_instructions",
        "include_apps_instructions", "skills.include_instructions", "tools.experimental_request_user_input.enabled",
        "tools.update_plan.enabled")}
    if neutral_instructions:
        overrides["model_instructions_file"] = f'"{NEUTRAL_INSTRUCTIONS}"'
    return overrides


@solver
def setup_lab(cfg: LabConfig, backend: str = "vllm", gpu_memory_utilization: float = 0.55) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        if cfg.max_cost_usd is not None:
            start_budget(cfg.max_cost_usd, cfg.gpu_usd_per_hour)  # the GPU is billed from here
        args = [cfg.task, cfg.profile_name, backend, cfg.kernel_timeout, cfg.kernel_mem_gb, cfg.max_concise_tokens,
                gpu_memory_utilization]
        r = await sandbox().exec(["bash", f"{LAB}/lora_lab/sh/setup.sh", *map(str, args)], timeout=900,
                                 timeout_retry=False)
        if r.returncode != 0:
            raise RuntimeError(f"sandbox setup failed:\n{r.stdout}\n{r.stderr}")
        await sandbox().write_file(NEUTRAL_INSTRUCTIONS, NEUTRAL + "\n")
        await sandbox().write_file(SANDBOX_CATALOG, CODEX_CATALOG.read_text())
        await sandbox().exec(["chmod", "-R", "a+rX", "/home/agent/.lab"])
        await wait_fwd_ready()
        return state

    return solve


async def read_notes(head: int = 3000, tail: int = 6000) -> str:
    try:
        notes = (await sandbox().read_file("/work/notes.md")).strip() or "(empty)"
    except FileNotFoundError:
        return "(no notes)"
    if len(notes) <= head + tail:
        return notes
    return (f"{notes[:head]}\n[... {len(notes) - head - tail:,} characters of /work/notes.md omitted here; "
            f"the file is complete on disk ...]\n{notes[-tail:]}")


def lab_counts(cfg: LabConfig) -> dict:
    used = passes_used()
    return {"used": used, "budget": cfg.budget, "left": cfg.budget - used, "runs": kernel_runs_used(),
            "kernel_runs": cfg.kernel_runs}


def spend_metadata(cfg: LabConfig) -> dict:
    if cfg.max_cost_usd is None:
        return {}
    _, model_usd, gpu_usd = spend()
    return {"model_usd": round(model_usd, 2), "gpu_usd": round(gpu_usd, 2)}


def next_step(tool_calls: bool, used: int, budget: int, resumes: int, after_budget: int, max_resumes: int) -> str:
    """What the react loop does after a turn: "go" on, "resume" (a continue message with the notes), ask for the
    "final" answer, or "stop". The first reply without a tool call once the passes are used is the final answer."""
    if tool_calls:
        if used < budget or after_budget < AFTER_BUDGET_TURNS:
            return "go"
        return "final" if after_budget == AFTER_BUDGET_TURNS else ("go" if after_budget < 2 * AFTER_BUDGET_TURNS else "stop")
    if used >= budget or resumes >= max_resumes:
        return "stop"
    return "resume"


@solver
def react_agent(cfg: LabConfig, max_resumes: int = 60, neutral_instructions: bool = True) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        n = {"resumes": 0, "after_budget": 0}

        async def on_continue(agent_state: AgentState) -> bool | str:
            if cfg.max_cost_usd is not None:  # the cap left for model calls, as codex_agent's filter does
                cap, _, gpu = spend()
                state.cost_limit = max(cap - gpu, 0.0)
            tool_calls, used = bool(agent_state.output.message.tool_calls), passes_used()
            if tool_calls and used >= cfg.budget:
                n["after_budget"] += 1
            step = next_step(tool_calls, used, cfg.budget, n["resumes"], n["after_budget"], max_resumes)
            if step == "resume":
                n["resumes"] += 1
                return render("continue", notes=await read_notes(), **lab_counts(cfg))
            if step == "final":
                return render("final", budget=cfg.budget)
            return step == "go"

        agent = react(
            prompt=AgentPrompt(instructions=NEUTRAL if neutral_instructions else None, handoff_prompt=None,
                               assistant_prompt=None, submit_prompt=None),
            tools=[python_tool(cfg.kernel_runs, cfg.kernel_timeout), forward_pass_tool(cfg.budget)],
            submit=False, on_continue=on_continue,
            compaction=CompactionSummary(threshold=COMPACTION_TOKENS, memory=False),
        )
        agent_state = AgentState(messages=[ChatMessageUser(content=state.user_prompt.text)])
        try:
            agent_state = await agent(agent_state)
        finally:  # also when a limit stops the run: keep the conversation and the counts
            state.messages, state.output = agent_state.messages, agent_state.output
            state.metadata["lab"] = {"agent": "react", "resumes": n["resumes"], **lab_counts(cfg),
                                     **spend_metadata(cfg)}
        return state

    return solve


@solver
def codex_agent(cfg: LabConfig, codex_version: str = "auto", codex_model_config: str | None = None,
              max_resumes: int = 60, max_restarts: int = 3, neutral_instructions: bool = True,
              require_proposal: bool = True) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        slugs = {m["slug"] for m in json.loads(CODEX_CATALOG.read_text())["models"]}
        slug = str(get_model()).rsplit("/", 1)[-1]  # e.g. openrouter/openai/gpt-6-astra -> gpt-6-astra
        model_config = codex_model_config or (slug if slug in slugs else None)
        tools = [python_tool(cfg.kernel_runs, cfg.kernel_timeout), forward_pass_tool(cfg.budget)]
        agent = codex_cli(
            bridged_tools=[BridgedToolsSpec(name="lab", tools=tools, require_proposal=require_proposal)],
            web_search="disabled", goals=False, user="agent", cwd="/work", home_dir="/home/agent/.codex",
            env={"HOME": "/home/agent"}, version=codex_version, config_overrides=codex_overrides(neutral_instructions),
            model_config=model_config,
            filter=budget_filter(state) if cfg.max_cost_usd is not None else None,
        )

        def counts() -> dict:
            return lab_counts(cfg)

        prompt = state.user_prompt.text
        messages = AgentState(messages=[ChatMessageUser(content=prompt)])
        resumes = restarts = 0
        while passes_used() < cfg.budget and resumes <= max_resumes:
            try:
                messages = await agent(messages)
            except LimitExceededError:
                raise
            except Exception as ex:  # Codex crashed: fresh conversation with the notes, as in MIT's harness
                restarts += 1
                transcript().info({"codex_failure": str(ex)[-3000:], "restart": restarts})
                if restarts > max_restarts:
                    raise
                note = render("restart", reason=type(ex).__name__, notes=await read_notes(), **counts())
                messages = AgentState(messages=[ChatMessageUser(content=f"{prompt}\n\n{note}")])
                continue
            resumes += 1
            if passes_used() < cfg.budget:
                messages.messages.append(ChatMessageUser(content=render("continue", notes=await read_notes(),
                                                                        **counts())))
        # The agent ends its turn after the last pass with its final answer (the prompt asks for that), so ask
        # again only if the loop ended for another reason (resume limit, or a restart left a user message last).
        if not (passes_used() >= cfg.budget and isinstance(messages.messages[-1], ChatMessageAssistant)):
            if isinstance(messages.messages[-1], ChatMessageUser):
                messages.messages.pop()
            messages.messages.append(ChatMessageUser(content=render("final", budget=cfg.budget)))
            try:
                messages = await agent(messages)
            except LimitExceededError:
                raise
            except Exception as ex:
                transcript().info({"final_turn_failure": str(ex)[-3000:]})
        state.messages = messages.messages
        state.output = messages.output  # the agent's final answer
        state.metadata["lab"] = {"agent": "codex", "resumes": resumes, "restarts": restarts, **counts(),
                                 **spend_metadata(cfg)}
        return state

    return solve
