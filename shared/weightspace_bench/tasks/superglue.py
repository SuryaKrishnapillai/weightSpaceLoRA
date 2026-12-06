"""SuperGLUE classification tasks (BoolQ, CB, COPA, RTE, WiC, WSC) as generation tasks under the shared protocol.

Each prompt ends with an explicit instruction naming the allowed answers ("Answer with one word: yes or no."). The
grader reads the response's label words (case-insensitive, whole words) and takes the LAST one as the answer, so a
model that reasons before answering is graded on its conclusion. Training completions are the bare label word.
Held-out = the official validation split (test labels are hidden); practice = train."""

import re

from .core import Task, accuracy_metrics

SUPERGLUE = ("boolq", "cb", "copa", "rte", "wic", "wsc")

# task: (Hugging Face config in aps/super_glue, label words indexed by the dataset's integer label)
CONFIGS = {
    "boolq": ("boolq", ("no", "yes")),  # False, True
    "cb": ("cb", ("entailment", "contradiction", "neutral")),
    "copa": ("copa", ("A", "B")),  # choice1, choice2
    "rte": ("rte", ("yes", "no")),  # entailment, not_entailment
    "wic": ("wic", ("no", "yes")),  # False, True
    "wsc": ("wsc.fixed", ("no", "yes")),  # False, True
}
MAX_TOKENS, SAMPLES = 256, 4


def user_message(task: str, item: dict) -> str:
    if task == "boolq":
        return f"{item['passage']}\n\nQuestion: {item['question']}?\nAnswer with one word: yes or no."
    if task == "cb":
        return (f"Premise: {item['premise']}\nHypothesis: {item['hypothesis']}\n"
                "Does the premise entail the hypothesis, contradict it, or neither? "
                "Answer with one word: entailment, contradiction, or neutral.")
    if task == "rte":
        return (f"Premise: {item['premise']}\nHypothesis: {item['hypothesis']}\n"
                "Does the premise entail the hypothesis? Answer with one word: yes or no.")
    if task == "copa":
        return (f"Premise: {item['premise']}\nWhat was the {item['question']}?\n"
                f"A: {item['choice1']}\nB: {item['choice2']}\nAnswer with one letter: A or B.")
    if task == "wic":
        return (f"Sentence 1: {item['sentence1']}\nSentence 2: {item['sentence2']}\n"
                f"Is the word \"{item['word']}\" used with the same meaning in both sentences? "
                "Answer with one word: yes or no.")
    if task == "wsc":
        return (f"{item['text']}\nIn the passage above, does the pronoun \"{item['span2_text']}\" refer to "
                f"\"{item['span1_text']}\"? Answer with one word: yes or no.")
    raise KeyError(task)


def extract(task: str, text: str) -> str | None:
    """The last label word in the response, normalized to the task's spelling; None if there is none."""
    labels = CONFIGS[task][1]
    flags = 0 if task == "copa" else re.IGNORECASE  # COPA: only the capital letters A/B, not the article "a"
    pattern = re.compile(r"(?<![A-Za-z_])(" + "|".join(map(re.escape, labels)) + r")(?![A-Za-z_])", flags)
    found = pattern.findall(text)
    if not found:
        return None
    last = found[-1].lower() if task != "copa" else found[-1]
    return next(label for label in labels if label.lower() == last.lower())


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

    return Task(name=task, practice_file=f"{task}.jsonl", max_tokens=MAX_TOKENS, test_samples=SAMPLES,
                primary="accuracy", user_message=lambda item: user_message(task, item), grade=grade,
                metrics=accuracy_metrics)
