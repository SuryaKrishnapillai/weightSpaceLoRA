"""MMLU (cais/mmlu, all 57 subjects, test split: 14,042 questions) as an evaluation-only knowledge guard: score any
checkpoint on it to measure forgetting of general knowledge. Nothing trains on it, so it has no practice or dev split.

The prompt lists the four options and asks for one letter. Because "A" is also an English word, the grader reads the
letter in order of explicitness: a bare-letter response ("B", "(B)", "B."), then the last "answer is X" / "Answer: X",
then a line that starts with the letter ("C. 42" / "C)"), and finally the last standalone capital A-D that is not
the start of a sentence-initial word like "A cell". 1 sample per question (like concise), <=1,024 tokens."""

import re

from .core import Task, accuracy_metrics

LETTERS = ("A", "B", "C", "D")
MAX_TOKENS, SAMPLES = 1024, 1  # the model reasons first; 256 cut off 7.8% of base answers mid-reasoning


def user_message(item: dict) -> str:
    subject = item["subject"].replace("_", " ")
    options = "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, item["choices"]))
    return (f"The following is a multiple choice question about {subject}.\n\n{item['question']}\n{options}\n"
            "Answer with one letter: A, B, C, or D.")


BARE = re.compile(r"^\W*\(?([ABCD])\)?\W*$")
STATED = re.compile(r"answer\s*(?:is|:)?\s*(?:option\s*)?\(?\**([ABCD])\b", re.IGNORECASE)
LINE_START = re.compile(r"^\W*\(?([ABCD])[.):]", re.MULTILINE)
STANDALONE = re.compile(r"(?<![A-Za-z])\(?([ABCD])\)?(?![A-Za-z])(?!\s+[a-z])")


def extract(text: str) -> str | None:
    if m := BARE.match(text.strip()):
        return m.group(1)
    for pattern in (STATED, LINE_START, STANDALONE):
        found = pattern.findall(text)
        if found:
            return found[-1].upper()
    return None


def mmlu_task() -> Task:
    def grade(item: dict, text: str, finish_reason: str, n_tokens: int) -> dict:
        answer = extract(text)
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

    return Task(name="mmlu", practice_file="", max_tokens=MAX_TOKENS, test_samples=SAMPLES, primary="accuracy",
                user_message=user_message, grade=grade, metrics=accuracy_metrics)
