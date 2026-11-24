"""TriviaQA graded on correctness and length: correct if a usable normalized alias occurs in the normalized answer."""

import re
import string

from .core import Task

PUNCTUATION = set(string.punctuation + "‘’´`")


def normalize(s: str) -> str:
    s = "".join(" " if ch in PUNCTUATION else ch for ch in s.replace("_", " ").lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


STOPWORDS = {"a", "an", "and", "at", "by", "for", "in", "is", "it", "of", "on", "or", "the", "to", "us"}


def usable_aliases(aliases: list[str], question: str = "") -> list[str]:
    """Normalized aliases that can only match a real answer: not a stopword or a single character, and not already in
    the question (otherwise repeating the question counts as correct; 114 of the 1,000 test items had such aliases)."""
    q = f" {normalize(question)} "
    return [a for a in dict.fromkeys(map(normalize, aliases))
            if len(a) > 1 and a not in STOPWORDS and f" {a} " not in q]


def is_correct(response: str, aliases: list[str], question: str = "") -> bool:
    padded = f" {normalize(response)} "
    return any(f" {a} " in padded for a in usable_aliases(aliases, question))


def concise_task(max_tokens_concise: int = 32) -> Task:
    def grade(item: dict, text: str, finish_reason: str, n_tokens: int) -> dict:
        correct = is_correct(text, item["aliases"], item.get("question", ""))
        concise = correct and n_tokens <= max_tokens_concise
        if concise:
            failure = None
        elif correct:
            failure = "correct_but_long"
        elif finish_reason == "length":
            failure = "cut_at_max_tokens"
        else:
            failure = "wrong_answer"
        return {"correct": correct, "concise": concise, "failure": failure}

    def metrics(rec: dict) -> dict[str, float]:
        return {"concise_accuracy": float(rec["concise"]), "accuracy": float(rec["correct"]),
                "short_share": float(rec["n_tokens"] <= max_tokens_concise)}

    return Task(name="concise", practice_file="trivia_train.jsonl", max_tokens=1024, test_samples=1,
                primary="concise_accuracy", user_message=lambda item: item["question"], grade=grade,
                metrics=metrics)
