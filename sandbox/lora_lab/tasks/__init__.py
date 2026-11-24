from .arith import arith_task
from .concise import concise_task
from .core import Task, paired, read_jsonl, summarize, write_jsonl
from .gsm8k import gsm8k_task
from .ifeval import ifeval_task

TASK_NAMES = ("gsm8k", "ifeval", "concise", "arith")


def get_task(name: str, max_concise_tokens: int = 32) -> Task:
    if name == "gsm8k":
        return gsm8k_task()
    if name == "arith":
        return arith_task()
    if name == "ifeval":
        return ifeval_task()
    if name == "concise":
        return concise_task(max_concise_tokens)
    raise KeyError(f"unknown task {name!r}; known: {TASK_NAMES}")


__all__ = ["TASK_NAMES", "Task", "get_task", "paired", "read_jsonl", "summarize", "write_jsonl"]
