"""Training data comes only from shared/ (weightspace_bench.data): the hash-checked practice pools every technique
uses, split into "train" (what to train on) and "dev" (validation; never trained on). Nothing here downloads or
filters datasets. Build the data once with `cd ../shared && uv run python -m weightspace_bench.data build`."""

def task_list(task):
    """A config's `task:` as a list: one name (gsm8k) or several for a multi-task mixture ([boolq, cb, ...])."""
    from weightspace_bench.data import TASKS

    tasks = [task] if isinstance(task, str) else list(task)
    unknown = [t for t in tasks if t not in TASKS]
    if not tasks or unknown or len(set(tasks)) != len(tasks):
        raise ValueError(f"task must be one or more distinct names from {TASKS}; got {task!r}")
    return tasks


def load_split(task, which):
    """A datasets.Dataset of {"messages": [user, assistant]} for one split of one task's practice pool, or the
    concatenation over several tasks (their natural sizes; the trainer shuffles)."""
    from datasets import Dataset
    from weightspace_bench.data import chat_pairs

    rows = [{"messages": pair["messages"]} for t in task_list(task) for pair in chat_pairs(t, which)]
    return Dataset.from_list(rows)


def to_prompt_completion(example, tokenizer):
    """Serialize a conversation into prompt/completion strings for TRL completion masking."""
    messages = example["messages"]
    if not messages or messages[-1].get("role") != "assistant":
        raise ValueError("Expected each normalized conversation to end with an assistant message")
    prompt = tokenizer.apply_chat_template(
        messages[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    completion = messages[-1]["content"]
    eos = tokenizer.eos_token or ""
    if eos and not completion.endswith(eos):
        completion += eos
    return {"prompt": prompt, "completion": completion}
