"""Task cards and graders. The modules here are copies of astra_weight_edits/sandbox/lora_lab/tasks (gsm8k, ifeval,
concise, core); tests/test_parity.py checks that they grade exactly like the originals. Edit them only together
with a PROTOCOL_VERSION bump."""

from .concise import concise_task
from .core import Task, paired, read_jsonl, summarize, write_jsonl
from .gsm8k import gsm8k_task

TASK_NAMES = ("gsm8k", "ifeval", "concise")


def get_task(name: str, max_concise_tokens: int = 32) -> Task:
    if name == "gsm8k":
        return gsm8k_task()
    if name == "ifeval":
        from .ifeval import ifeval_task  # needs instruction_following_eval

        return ifeval_task()
    if name == "concise":
        return concise_task(max_concise_tokens)
    raise KeyError(f"unknown task {name!r}; known: {TASK_NAMES}")


__all__ = ["TASK_NAMES", "Task", "get_task", "paired", "read_jsonl", "summarize", "write_jsonl"]
