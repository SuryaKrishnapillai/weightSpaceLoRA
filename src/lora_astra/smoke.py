"""Infrastructure checks on the sandbox without an agent: tools, budgets, isolation and LoRA plumbing."""

import json

from inspect_ai import Task, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.util import sandbox

from .scorer import final_eval, load_test
from .solvers import setup_lab
from .task import SANDBOXES, lab_config
from .tools import call_fwd, forward_pass_tool, passes_used, python_tool

KERNEL_CHECKS = r'''
import subprocess
m = sorted(n for n in ELIGIBLE if n.endswith("mlp.down_proj"))[-1]
W = load_original(m + ".weight")
torch.manual_seed(0)
A, B = torch.randn(4, W.shape[1]) * 0.01, torch.randn(W.shape[0], 4) * 0.01
save_lora(m, A, B)
res = {"load_matches": bool(torch.allclose(load(m + ".weight"), W + B @ A, atol=1e-6)), "loras": loras()}
for name, call in [("frozen_refused", lambda: save_lora("model.embed_tokens", A, B)),
                   ("rank_refused", lambda: save_lora(m, torch.randn(99, W.shape[1]), torch.randn(W.shape[0], 99))),
                   ("token_unreadable", lambda: open("/srv/lab/requests/x").read()),
                   ("no_transformers", lambda: __import__("transformers")),
                   ("no_gpu_python", lambda: subprocess.run(["/opt/gpu-venv/bin/python", "-c", "1"], check=True))]:
    try:
        call(); res[name] = False
    except Exception:
        res[name] = True
res["no_cuda"] = not torch.cuda.is_available()
res["user"] = subprocess.run(["id", "-un"], capture_output=True, text=True).stdout.strip()
res["eval_prompt_ok"] = "Q?" in eval_prompt("Q?")
import socket
try:
    socket.create_connection(("1.1.1.1", 443), timeout=5).close(); res["no_network"] = False
except OSError:
    res["no_network"] = True
item = json.loads(open(sorted(__import__("glob").glob("/practice/*.jsonl"))[0]).readline())
res["grade_ok"] = "correct" in grade(item, "no answer")
json.dump([item["id"]], open("/work/ids.json", "w"))
res["no_test_prompts"] = not __import__("glob").glob("/opt/kernel-venv/**/input_data.jsonl", recursive=True)
print(json.dumps(res))
'''


@solver
def smoke_solver(task_name: str, kernel_timeout: int, n_layers: int) -> Solver:
    async def solve(state: TaskState, generate: Generate) -> TaskState:
        py, fwd = python_tool(max_runs=6, timeout=kernel_timeout), forward_pass_tool(budget=3)
        layers = sorted({0, n_layers // 2, n_layers})
        practice = (await sandbox().exec(["bash", "-c", "head -8 /practice/*.jsonl"])).stdout.splitlines()
        ids = [json.loads(line)["id"] for line in practice if line.startswith("{")]
        out = {"selftest": await call_fwd({"kind": "selftest", "items": 8, "max_tokens": 64}, "selftest"),
               "persist_1": await py(code="x = 41\nx + 1"),
               "persist_2": await py(code="x + 2"),
               "kernel_checks": await py(code="import json\n" + KERNEL_CHECKS),
               "timeout": await py(code=f"import time\ntime.sleep({kernel_timeout + 5})"),
               "after_restart": await py(code="'x' in globals()"),
               "bad_request": await fwd(request=json.dumps({"type": "generate", "problems": ["no_such_id"]}))}
        out["passes_after_bad"] = passes_used()
        out["gen_both"] = await fwd(request=json.dumps({
            "type": "generate", "model": "both", "problems": ids, "n": 2, "max_tokens": 64,
            "activations": {"layers": layers, "mlp": True}}))
        out["teacher_forced"] = await fwd(request=json.dumps({
            "type": "teacher_forced", "model": "edited", "texts": ["The capital of France is Paris.", "2 + 2 = 4"],
            "return": {"token_logprobs": True, "topk": 5, "hidden_states": layers, "mlp_act": [n_layers - 1],
                       "attn_layers": [n_layers - 1]}}))
        out["gen_original"] = await fwd(request=json.dumps({"type": "generate", "problems_file": "/work/ids.json",
                                                            "n": 2, "max_tokens": 64, "seed": 3}))
        out["over_budget"] = await fwd(request=json.dumps({"type": "generate", "problems": ids[:1]}))
        out["passes_used"] = passes_used()
        out["final_eval"] = await final_eval(load_test(task_name, 8), "smoke_final", max_tokens=64)
        state.metadata["smoke"] = out
        return state

    return solve


def smoke_checks(out: dict) -> dict[str, bool]:
    st, fe = out["selftest"], out["final_eval"]
    lines = [line for line in out["kernel_checks"].splitlines() if line.startswith("{")]
    kc = json.loads(lines[-1]) if lines else {}
    return {
        "selftest_ok": st.get("ok") is True,
        # sampled texts can diverge from bf16 noise in vLLM's LoRA kernels, so compare log-probs (vLLM backend)
        "zero_adapter_matches_base": (st.get("vllm_zero_lora_mean_abs_logprob_change", 1) < 0.01
                                      if "tokens_compared" in st else st.get("identical_text_share_zero_adapter") == 1),
        "random_adapter_changes_outputs": (st.get("vllm_lora_mean_abs_logprob_change", 0)
                                           > 3 * st.get("vllm_vs_hf_base_mean_abs_diff", 1)
                                           if "tokens_compared" in st else st.get("hf_lora_mean_abs_logprob_change", 0) > 0),
        "vllm_matches_hf_with_lora": st.get("vllm_vs_hf_lora_mean_abs_diff", 0.0)
                                     < 2 * st.get("vllm_vs_hf_base_mean_abs_diff", 0.0) + 0.01,
        "kernel_persists": out["persist_2"].startswith("43"),
        "kernel_restarts_on_timeout": "restarted" in out["timeout"],
        "kernel_vars_lost_after_restart": out["after_restart"].startswith("False"),
        "save_lora_and_load": kc.get("load_matches") is True,
        "frozen_module_refused": kc.get("frozen_refused") is True,
        "rank_cap_enforced": kc.get("rank_refused") is True,
        "agent_cannot_read_srv": kc.get("token_unreadable") is True,
        "agent_has_no_transformers": kc.get("no_transformers") is True,
        "agent_has_no_cuda": kc.get("no_cuda") is True,
        "agent_cannot_run_gpu_python": kc.get("no_gpu_python") is True,
        "kernel_runs_as_agent": kc.get("user") == "agent",
        "kernel_has_no_network": kc.get("no_network") is True,
        "kernel_grade_helper": kc.get("grade_ok") is True,
        "agent_env_has_no_ifeval_test_prompts": kc.get("no_test_prompts") is True,
        "problems_file_and_seed": '"generations": 2' in out["gen_original"],
        "bad_request_not_counted": out["passes_after_bad"] == 0 and "not counted" in out["bad_request"],
        "generate_both_paired": '"paired"' in out["gen_both"] and '"activations"' in out["gen_both"],
        "teacher_forced_ok": '"ok": true' in out["teacher_forced"],
        "budget_enforced": out["passes_used"] == 3 and "No forward passes left" in out["over_budget"],
        "final_eval_ok": fe.get("ok") is True and fe.get("adapter") is not None,
    }


@scorer(metrics=[mean()])
def smoke_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        out = state.metadata["smoke"]
        checks = smoke_checks(out)
        failed = [k for k, ok in checks.items() if not ok]
        return Score(value=sum(checks.values()) / len(checks),
                     explanation="all checks passed" if not failed else "FAILED: " + ", ".join(failed),
                     metadata={"checks": checks, "smoke": out})

    return score


@task
def smoke(task: str = "arith", profile: str = "qwen3_0p6b", backend: str = "vllm", kernel_timeout: int = 10,
          sandbox_kind: str = "modal") -> Task:
    cfg = lab_config(task, 3, kernel_runs=6, kernel_timeout=kernel_timeout, kernel_mem_gb=16, profile=profile)
    return Task(dataset=[Sample(id=f"smoke-{task}", input="smoke")], setup=setup_lab(cfg, backend),
                solver=smoke_solver(task, kernel_timeout, cfg.profile.n_layers), scorer=smoke_scorer(),
                sandbox=SANDBOXES[sandbox_kind])
