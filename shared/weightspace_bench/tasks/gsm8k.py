"""GSM8K (openai/gsm8k, main): grade-school math word problems with numeric answers. As in MIT's exp8, the user
message is the problem plus "Please reason step by step, and put your final answer within \\boxed{}." and the last
\\boxed{} answer is graded against the reference number."""

import re
from fractions import Fraction

from .boxed import PROMPT_SUFFIX, last_boxed
from .core import Task, accuracy_metrics

NUMBER = re.compile(r"[-+]?(\d+(\.\d*)?|\.\d+)(/[-+]?(\d+(\.\d*)?|\.\d+))?")


def parse_number(s: str | None) -> Fraction | None:
    """A boxed answer as an exact number: units, currency, percent signs, thousands separators, \\text{}, labels
    ("x =", "Profit:") are dropped; \\frac{a}{b} and a/b are fractions. None if what is left is not a single number."""
    if s is None:
        return None
    t = re.sub(r"\\(?:text|textbf|mathrm|mbox|operatorname)\s*\{([^{}]*)\}", r" \1 ", s)
    t = re.sub(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", t)
    t = re.sub(r"\\left|\\right|\\[,;:! ]|\\q?quad|\\\$|\$|\\%|%|\^\s*\{?\\circ\}?|\\circ|\{,\}", "", t)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"^\s*[A-Za-z]\w*\s*=\s*", "", t.strip())
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"^[A-Za-z ]+:?\s*(?=[-+.\d])", "", t)  # leading words or a label ("USD 5", "Profit: 125")
    t = re.sub(r"(?<=[\d.])\s*[A-Za-z][A-Za-z ./]*$", "", t).rstrip(".").strip()  # trailing units ("5 apples.", "55 m/s")
    if not NUMBER.fullmatch(t):
        return None
    num, _, den = t.partition("/")
    try:
        value = Fraction(num) / (Fraction(den) if den else 1)
    except (ValueError, ZeroDivisionError):
        return None
    return value


def grade(item: dict, text: str, finish_reason: str, n_tokens: int) -> dict:
    boxed = last_boxed(text)
    value = parse_number(boxed)
    correct = value is not None and value == Fraction(item["answer"])
    if correct:
        failure = None
    elif finish_reason == "length":
        failure = "cut_at_max_tokens"
    elif boxed is None:
        failure = "no_answer_finished"
    else:
        failure = "wrong_answer"
    return {"correct": correct, "extracted": boxed, "failure": failure}


def gsm8k_task() -> Task:
    return Task(name="gsm8k", practice_file="gsm8k_train.jsonl", max_tokens=4096, test_samples=4,
                primary="accuracy", user_message=lambda item: f"{item['problem']}\n{PROMPT_SUFFIX}",
                grade=grade, metrics=accuracy_metrics)
