"""SuperGLUE yes/no tasks (BoolQ, RTE) as generation tasks. Copied from the shared evaluator
(shared/weightspace_bench/tasks/superglue.py on main, 07c5cf6) so that prompts and grading match LoRA and MeZO's
exactly: each prompt ends with "Answer with one word: yes or no.", and the grader takes the LAST "yes" or "no" in the
response (whole word, any case). Held-out = the official validation split (test labels are hidden); practice = train,
minus any row whose prompt equals a held-out prompt."""

import re

from .core import Task, accuracy_metrics

# task: (Hugging Face config in aps/super_glue, label words indexed by the dataset's integer label)
CONFIGS = {
    "boolq": ("boolq", ("no", "yes")),  # False, True
    "rte": ("rte", ("yes", "no")),  # entailment, not_entailment
}
SUPERGLUE = tuple(CONFIGS)
MAX_TOKENS, SAMPLES = 256, 4


def user_message(task: str, item: dict) -> str:
    if task == "boolq":
        return f"{item['passage']}\n\nQuestion: {item['question']}?\nAnswer with one word: yes or no."
    if task == "rte":
        return (f"Premise: {item['premise']}\nHypothesis: {item['hypothesis']}\n"
                "Does the premise entail the hypothesis? Answer with one word: yes or no.")
    raise KeyError(task)


def extract(task: str, text: str) -> str | None:
    """The last label word in the response, normalized to the task's spelling; None if there is none."""
    labels = CONFIGS[task][1]
    pattern = re.compile(r"(?<![A-Za-z_])(" + "|".join(map(re.escape, labels)) + r")(?![A-Za-z_])", re.IGNORECASE)
    found = pattern.findall(text)
    if not found:
        return None
    return next(label for label in labels if label.lower() == found[-1].lower())


def superglue_task(task: str) -> Task:
    def grade(item: dict, text: str, finish_reason: str, n_tokens: int) -> dict:
        answer = extract(task, text)
        correct = answer == item["answer"]
        if correct:
            failure = None
        elif finish_reason == "length":
            failure = "cut_at_max_tokens"
        elif answer is None:
            failure = "no_answer_finished"
        else:
            failure = "wrong_answer"
        return {"correct": correct, "extracted": answer, "failure": failure}

    return Task(name=task, practice_file=f"{task}_train.jsonl", max_tokens=MAX_TOKENS, test_samples=SAMPLES,
                primary="accuracy", user_message=lambda item: user_message(task, item), grade=grade,
                metrics=accuracy_metrics)
