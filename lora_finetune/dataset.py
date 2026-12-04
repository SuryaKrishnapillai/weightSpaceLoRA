"""Training data comes only from shared/ (weightspace_bench.data): the hash-checked practice pools every technique
uses, split into "train" (what to train on) and "dev" (validation; never trained on). Nothing here downloads or
filters datasets. Build the data once with `cd ../shared && uv run python -m weightspace_bench.data build`."""

TASKS = ("gsm8k", "ifeval", "concise")


def load_split(task, which):
    """A datasets.Dataset of {"messages": [user, assistant]} for one split of a task's practice pool."""
    from datasets import Dataset
    from weightspace_bench.data import chat_pairs

    if task not in TASKS:
        raise ValueError(f"task must be one of {TASKS}; got {task!r}")
    return Dataset.from_list([{"messages": pair["messages"]} for pair in chat_pairs(task, which)])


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
