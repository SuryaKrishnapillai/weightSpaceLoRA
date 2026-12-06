"""The GSM8K prompt suffix and boxed-answer extraction, copied from astra_weight_edits/sandbox/lora_lab/tasks/arith.py
(the only two names gsm8k.py uses from it)."""

PROMPT_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def last_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth = 0
    for k in range(start + len("\\boxed"), len(text)):
        depth += {"{": 1, "}": -1}.get(text[k], 0)
        if depth == 0:
            return text[start + len("\\boxed{") : k]
    return None
