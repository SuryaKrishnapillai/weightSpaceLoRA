"""Host-side tools bridged into the sandbox for the agent. Budgets live in the sample's store, out of the agent's
reach; failed requests are not counted (as in MIT's exp8)."""

import json

import anyio
from inspect_ai.tool import Tool, tool
from inspect_ai.util import sandbox, store

from .costs import budget_status

LAB = "/opt/lab"
GPU_PYTHON = "/opt/gpu-venv/bin/python"
KERNEL_PYTHON = "/opt/kernel-venv/bin/python"
KERNEL_SOCKET = "/tmp/lab-kernel/kernel.sock"
ENV = {"PYTHONPATH": LAB}
PASS_TIMEOUT = 3 * 3600


def passes_used() -> int:
    return store().get("lab:passes_used", 0)


def kernel_runs_used() -> int:
    return store().get("lab:kernel_runs", 0)


async def wait_fwd_ready(seconds: int = 1800) -> None:
    r = await sandbox().exec([GPU_PYTHON, "-P", "-m", "lora_lab.fwd_client", "--wait", str(seconds)], env=ENV,
                             timeout=seconds + 120, timeout_retry=False)
    if r.returncode != 0:
        log = await sandbox().exec(["tail", "-c", "6000", "/srv/lab/logs/fwd.log"])
        raise RuntimeError(f"forward server not ready: {r.stdout}\n--- fwd.log ---\n{log.stdout}")


async def restart_fwd_server() -> None:
    await sandbox().exec(["bash", f"{LAB}/lora_lab/sh/start_fwd.sh"], timeout=120, timeout_retry=False)
    await wait_fwd_ready()


async def call_fwd(body: dict, name: str) -> dict:
    path = f"/srv/lab/requests/{name}.json"
    await sandbox().write_file(path, json.dumps(body))
    r = await sandbox().exec([GPU_PYTHON, "-P", "-m", "lora_lab.fwd_client", "--body-file", path], env=ENV,
                             timeout=PASS_TIMEOUT, timeout_retry=False)
    try:
        return json.loads(r.stdout)
    except json.JSONDecodeError:
        return {"ok": False, "error": f"bad reply from the forward server: {r.stdout[-2000:]} {r.stderr[-2000:]}"}


@tool(name="forward_pass")
def forward_pass_tool(budget: int) -> Tool:
    lock = anyio.Lock()

    async def execute(request: str) -> str:
        """Run one forward pass of the language model on the GPU (generation or teacher-forced read). Each successful pass uses one unit of your forward-pass budget; failed requests are free.

        Args:
            request: One JSON object, e.g. {"type": "generate", "model": "both", "problems": ["<practice id>", ...], "n": 1} or {"type": "teacher_forced", "model": "original", "texts": ["..."], "return": {"token_logprobs": true}}.
        """
        async with lock:
            used = passes_used()
            if used >= budget:
                return f"No forward passes left: all {budget} are used. Make your final choice and reply without a tool call."
            try:
                req = json.loads(request) if isinstance(request, str) else request
            except json.JSONDecodeError as ex:
                return f"Request not run (not counted): invalid JSON: {ex}"
            attempt = store().get("lab:pass_attempts", 0) + 1
            store().set("lab:pass_attempts", attempt)
            # outputs are numbered by pass (gen_<k>, fwd_<k>), not by attempt, so failed requests leave no gaps
            res = await call_fwd({"kind": "pass", "k": used + 1, "request": req}, f"attempt_{attempt}")
            if res.get("unreachable"):
                await restart_fwd_server()
                res["error"] += " (the server was restarted; send the request again)"
            if not res.get("ok"):
                return f"Request not run (not counted; {used} of {budget} passes used): {res.get('error')}"
            store().set("lab:passes_used", used + 1)
            return json.dumps(res | {"forward_passes_used": f"{used + 1} of {budget}"}, indent=1) + "\n" + budget_status()

    return execute


@tool(name="python")
def python_tool(max_runs: int, timeout: int) -> Tool:
    lock = anyio.Lock()

    async def run(code: str):
        return await sandbox().exec(
            [KERNEL_PYTHON, "-m", "lora_lab.kernel_client", "--socket", KERNEL_SOCKET, "--timeout", str(timeout)],
            input=code, user="agent", env=ENV, cwd="/work", timeout=timeout + 300, timeout_retry=False)

    async def execute(code: str) -> str:
        """Run Python code in your persistent kernel (no GPU, no internet; variables survive between calls, like a notebook). If the last line is an expression, its value is shown; output is cut at 10,000 characters.

        Args:
            code: The Python code to run.
        """
        async with lock:
            runs = kernel_runs_used()
            if runs >= max_runs:
                return f"No Python runs left: all {max_runs} are used."
            r = await run(code)
            note = ""
            if r.returncode == 3:  # kernel server down: restart it once
                await sandbox().exec(["bash", f"{LAB}/lora_lab/sh/start_kernel.sh"], timeout=300, timeout_retry=False)
                r = await run(code)
                note = "[the kernel was restarted; its variables are lost]\n"
                if r.returncode == 3:
                    return f"The Python kernel is unavailable (not counted): {r.stdout}"
            store().set("lab:kernel_runs", runs + 1)
            return f"{note}{r.stdout}\n[python runs used: {runs + 1} of {max_runs}] {budget_status()}"

    return execute
