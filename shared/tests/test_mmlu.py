import pytest

from weightspace_bench import data, protocol
from weightspace_bench.tasks import get_task, summarize
from weightspace_bench.tasks.mmlu import extract

needs_data = pytest.mark.skipif(bool(data.verify(files=["test/mmlu.jsonl"])),
                                reason="run `python -m weightspace_bench.data build --tasks mmlu` first")


@pytest.mark.parametrize("text, expected", [
    ("B", "B"), ("(C)", "C"), ("D.", "D"), (" A ", "A"),
    ("The answer is C.", "C"), ("Answer: (B)", "B"), ("answer is **D**", "D"),
    ("A cell divides by mitosis, so the answer is B.", "B"),  # sentence-initial "A" is not an answer
    ("C. 42\n\nBecause 6 * 7 = 42.", "C"),
    ("I think it's B, not A", "A"),  # standalone letters: the last one wins
    ("A cell divides by mitosis.", None),
    ("It depends.", None),
])
def test_extract(text, expected):
    assert extract(text) == expected


def test_grader_failure_kinds():
    task = get_task("mmlu")
    item = {"answer": "B"}
    assert task.grade(item, "B", "stop", 1)["correct"]
    assert task.grade(item, "A", "stop", 1)["failure"] == "wrong_answer"
    assert task.grade(item, "Hmm", "stop", 1)["failure"] == "no_answer_finished"
    assert task.grade(item, "Hmm", "length", 256)["failure"] == "cut_at_max_tokens"


def test_eval_card():
    card = protocol.EVAL_SETS["mmlu"]
    assert (card.task, card.samples, card.max_tokens, card.dev) == ("mmlu", 1, 1024, False)
    assert "mmlu" not in data.TASKS  # evaluation only: no practice pool, nothing trains on it


@needs_data
def test_file_prompts_and_reference_answers():
    rows = data.load("test/mmlu.jsonl")
    assert len(rows) == 14042 and len({r["subject"] for r in rows}) == 57
    grader = get_task("mmlu")
    for row in rows[::500]:
        prompt = data.user_message("mmlu", row)
        assert prompt == grader.user_message(row) and prompt.endswith("Answer with one letter: A, B, C, or D.")
        assert all(f"\n{letter}. {choice}\n" in prompt + "\n" for letter, choice in zip("ABCD", row["choices"]))
        assert grader.grade(row, row["answer"], "stop", 1)["correct"]


@needs_data
def test_summary_breaks_down_by_subject():
    rows = data.load("test/mmlu.jsonl")[:200]
    task = get_task("mmlu")
    records = [{"key": r["id"], "sample": 0, "source": r["source"], "n_tokens": 1, "finish_reason": "stop",
                "graded": True, **task.grade(r, r["answer"], "stop", 1)} for r in rows]
    out = summarize(task, records)
    assert out["accuracy"] == 1.0 and len(out["accuracy_by_source"]) > 1
