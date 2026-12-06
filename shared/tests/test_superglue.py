import json

import pytest

from weightspace_bench import data, protocol
from weightspace_bench.tasks import get_task
from weightspace_bench.tasks.superglue import CONFIGS, SUPERGLUE, extract

needs_data = pytest.mark.skipif(bool(data.verify(files=[f for f in data.FILES["superglue"]])),
                                reason="run `python -m weightspace_bench.data build --tasks superglue` first")

INSTRUCTIONS = {"boolq": "Answer with one word: yes or no.", "rte": "Answer with one word: yes or no.",
                "wic": "Answer with one word: yes or no.", "wsc": "Answer with one word: yes or no.",
                "cb": "Answer with one word: entailment, contradiction, or neutral.",
                "copa": "Answer with one letter: A or B."}


def test_last_label_wins_case_insensitive_whole_words():
    assert extract("boolq", "No wait, actually YES.") == "yes"
    assert extract("boolq", "It is known.") is None  # "known" is not "no"
    assert extract("boolq", "yes\n\nHowever... no") == "no"
    assert extract("cb", "Not entailment; this is a Contradiction.") == "contradiction"
    assert extract("rte", "nope") is None


def test_copa_reads_capital_letters_only():
    assert extract("copa", "a strong reason, so B") == "B"
    assert extract("copa", "The answer is A.") == "A"
    assert extract("copa", "a cat sat on a mat") is None


def test_grader_failure_kinds():
    task = get_task("boolq")
    item = {"answer": "yes"}
    assert task.grade(item, "Yes.", "stop", 2) == {"correct": True, "extracted": "yes", "failure": None}
    assert task.grade(item, "no", "stop", 1)["failure"] == "wrong_answer"
    assert task.grade(item, "Let me think", "stop", 3)["failure"] == "no_answer_finished"
    assert task.grade(item, "Let me think", "length", 256)["failure"] == "cut_at_max_tokens"


def test_eval_sets_and_groups():
    assert protocol.expand_sets("superglue") == list(SUPERGLUE)
    assert protocol.expand_sets("gsm8k,superglue_dev") == ["gsm8k"] + [f"{t}_dev" for t in SUPERGLUE]
    for t in SUPERGLUE:
        card, task = protocol.EVAL_SETS[t], get_task(t)
        assert (card.samples, card.max_tokens) == (task.test_samples, task.max_tokens) == (4, 256)
        assert protocol.EVAL_SETS[f"{t}_dev"].dev
    with pytest.raises(ValueError):
        protocol.expand_sets("superglu")
    scores = {t: 0.5 for t in SUPERGLUE}
    assert protocol.superglue_average(scores) == 0.5 and protocol.superglue_average({"boolq": 1.0}) is None


@needs_data
@pytest.mark.parametrize("task", SUPERGLUE)
def test_files_prompts_and_splits(task):
    held_out = data.load(f"test/{task}.jsonl")
    practice = data.load(f"practice/{task}.jsonl")
    labels = CONFIGS[task][1]
    for row in held_out[:50] + practice[:50]:
        prompt = data.user_message(task, row)
        assert prompt == get_task(task).user_message(row) and prompt.endswith(INSTRUCTIONS[task])
        assert row["answer"] in labels
    norm = lambda rows: {" ".join(data.words(data.user_message(task, r))) for r in rows}  # noqa: E731
    assert not norm(practice) & norm(held_out)
    dev, train = data.split(task, "dev"), data.split(task, "train")
    assert len(dev) == data.DEV[task][0] and len(dev) + len(train) == len(practice)
    pairs = data.sft_pairs(task, "dev")
    assert {p["completion"] for p in pairs} <= set(labels)


@needs_data
def test_reference_answers_grade_correct():
    for task in SUPERGLUE:
        grader = get_task(task)
        for row in data.load(f"test/{task}.jsonl")[:30]:
            assert grader.grade(row, row["answer"], "stop", 1)["correct"]


def test_record_never_overwrites_an_entry(tmp_path, monkeypatch):
    manifest = tmp_path / "manifest.json"
    original = {"files": {"test/gsm8k.jsonl": {"items": 1, "sha256": "astra"}}, "dev": {}, "sources": {}}
    manifest.write_text(json.dumps(original))
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "gsm8k.jsonl").write_text('{"id": "x"}\n')
    (tmp_path / "test" / "cb.jsonl").write_text('{"id": "y"}\n')
    monkeypatch.setattr(data, "MANIFEST", manifest)
    data.record(tmp_path, ["test/gsm8k.jsonl", "test/cb.jsonl"], {})
    written = json.loads(manifest.read_text())
    assert written["files"]["test/gsm8k.jsonl"] == original["files"]["test/gsm8k.jsonl"]
    assert written["files"]["test/cb.jsonl"]["items"] == 1
