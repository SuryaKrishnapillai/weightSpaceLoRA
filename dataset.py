"""Normalize common instruction datasets into conversational SFT records."""

def normalize_record(example):
    if "messages" in example and example["messages"]:
        return {"messages": example["messages"]}
    prompt = example.get("prompt", example.get("instruction", example.get("question")))
    completion = example.get("completion", example.get("response", example.get("output")))
    if prompt is None or completion is None:
        raise ValueError(f"Unsupported dataset row keys: {list(example)}")
    return {"messages": [{"role": "user", "content": str(prompt)}, {"role": "assistant", "content": str(completion)}]}
