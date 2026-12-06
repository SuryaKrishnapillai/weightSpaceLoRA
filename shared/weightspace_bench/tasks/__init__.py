"""Task cards and graders. gsm8k, ifeval, concise and core are copies of astra_weight_edits/sandbox/lora_lab/tasks;
tests/test_parity.py checks that they grade exactly like the originals. Edit them only together with a
PROTOCOL_VERSION bump. superglue.py adds six SuperGLUE classification tasks and mmlu.py an evaluation-only
knowledge guard, under the same protocol."""

from .concise import concise_task
from .core import Task, paired, read_jsonl, summarize, write_jsonl
from .gsm8k import gsm8k_task
from .mmlu import mmlu_task
from .superglue import SUPERGLUE, superglue_task

ASTRA_TASKS = ("gsm8k", "ifeval", "concise")
TASK_NAMES = ASTRA_TASKS + SUPERGLUE + ("mmlu",)


def get_task(name: str, max_concise_tokens: int = 32) -> Task:
    if name == "gsm8k":
        return gsm8k_task()
    if name == "ifeval":
        from .ifeval import ifeval_task  # needs instruction_following_eval

        return ifeval_task()
    if name == "concise":
        return concise_task(max_concise_tokens)
    if name in SUPERGLUE:
        return superglue_task(name)
    if name == "mmlu":
        return mmlu_task()
    raise KeyError(f"unknown task {name!r}; known: {TASK_NAMES}")


__all__ = ["ASTRA_TASKS", "SUPERGLUE", "TASK_NAMES", "Task", "get_task", "paired", "read_jsonl", "summarize",
           "write_jsonl"]
