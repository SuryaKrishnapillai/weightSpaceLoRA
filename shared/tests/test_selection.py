import json
from types import SimpleNamespace

import pytest

from weightspace_bench import selection


def test_candidates_from_lora_and_mezo_runs(monkeypatch):
    files = {
        ("weightspace-lora-artifacts", "runs/rte-lora-lr0.0001/checkpoints.json"): [
            {"step": 125, "checkpoint": "trainer/checkpoint-125", "adaptation_usd": 0.01},
            {"step": 250, "checkpoint": "trainer/checkpoint-250", "adaptation_usd": 0.02},
            {"step": 250, "checkpoint": "trainer/checkpoint-250", "adaptation_usd": 0.02}],  # saved twice
        ("kavish-mezo-results", "rte-mezo/points.json"): [
            {"step": 0, "directory": "step-0000000", "adaptation_usd": 0.0},
            {"step": 125, "directory": "step-0000125", "checkpoint": "model", "adaptation_usd": 0.03}],
    }
    monkeypatch.setattr(selection, "_read_json", lambda volume, path: files.get((volume, path)))
    lora = selection.candidates("peft:weightspace-lora-artifacts/runs/rte-lora-lr0.0001")
    assert [(c["step"], c["spec"]) for c in lora] == [
        (125, "peft:weightspace-lora-artifacts/runs/rte-lora-lr0.0001/trainer/checkpoint-125"),
        (250, "peft:weightspace-lora-artifacts/runs/rte-lora-lr0.0001/trainer/checkpoint-250")]
    mezo = selection.candidates("full:kavish-mezo-results/rte-mezo")
    assert [(c["step"], c["spec"]) for c in mezo] == [(125, "full:kavish-mezo-results/rte-mezo/step-0000125/model")]


def test_pick_takes_the_best_dev_score_and_never_touches_test(monkeypatch, tmp_path):
    monkeypatch.setattr(selection, "STUDIES", tmp_path)
    cands = [{"run": "a", "spec": f"peft:v/a/{s}", "out": f"a{s}", "step": s, "adaptation_usd": s / 1000}
             for s in (125, 250, 500)]
    selection._save({"study": "s", "task": "rte", "dev_set": "rte_dev", "runs": ["a"], "candidates": cands,
                     "dev_calls": []})
    dev = {"a125": 0.70, "a250": 0.80, "a500": 0.80}  # tie: the earlier checkpoint wins
    monkeypatch.setattr(selection, "_read_json", lambda volume, path: {
        "summary": {"accuracy": dev[path.split("/")[1]], "mean_tokens": 1.0}} if path.endswith("rte_dev.json") else None)
    spawned = []
    monkeypatch.setattr(selection, "_spawn", lambda specs, sets: spawned.append((specs, sets)) or "fc-1")
    selection.cmd_pick(SimpleNamespace(study="s", no_test=False))
    study = json.loads((tmp_path / "s.json").read_text())
    assert study["selection"]["step"] == 250
    assert spawned == [(["peft:v/a/250"], ["rte"])]  # only the pick is scored on test


def test_pick_waits_for_every_dev_result(monkeypatch, tmp_path):
    monkeypatch.setattr(selection, "STUDIES", tmp_path)
    selection._save({"study": "s", "task": "rte", "dev_set": "rte_dev", "runs": ["a"], "dev_calls": [],
                     "candidates": [{"run": "a", "spec": "peft:v/a/1", "out": "a1", "step": 1, "adaptation_usd": 0}]})
    monkeypatch.setattr(selection, "_read_json", lambda volume, path: None)
    with pytest.raises(SystemExit, match="not finished"):
        selection.cmd_pick(SimpleNamespace(study="s", no_test=False))


def test_primary_metric_matches_the_task_cards():
    from weightspace_bench.protocol import primary_metric
    from weightspace_bench.tasks import get_task

    for task in ("gsm8k", "concise", "boolq", "rte", "mmlu"):
        assert primary_metric(task) == get_task(task).primary


def test_summary_standard_error_is_over_items_not_samples():
    import math

    from weightspace_bench.tasks import get_task
    from weightspace_bench.tasks.core import summarize

    task = get_task("rte")
    # two items, 4 samples each: item a always right, item b always wrong. Per item means 1 and 0.
    recs = [{"key": k, "sample": s, "graded": True, "correct": k == "a", "n_tokens": 1, "finish_reason": "stop",
             "failure": None} for k in "ab" for s in range(4)]
    out = summarize(task, recs)
    assert out["accuracy"] == 0.5 and out["items"] == 2
    assert out["accuracy_se"] == round(statistics_sd([1.0, 0.0]) / math.sqrt(2), 4)  # not / sqrt(8)


def statistics_sd(values):
    import statistics

    return statistics.stdev(values)


def test_spawn_dev_evaluation_scores_all_checkpoints_in_one_call(monkeypatch):
    import modal

    from weightspace_bench import rundev

    calls = []

    class Fn:
        def spawn(self, *args):
            calls.append(args)
            return SimpleNamespace(object_id="fc-1")

    monkeypatch.setattr(modal.Function, "from_name", staticmethod(lambda app, name: Fn()))
    dev = rundev.spawn_dev_evaluation("rte", "full", "kavish-mezo-results", ["r/step-0000125/model", "r/step-0000250/model"])
    (specs, sets, limit, outs), = calls
    assert [s["path"] for s in specs] == ["r/step-0000125/model", "r/step-0000250/model"]
    assert sets == ["rte_dev"] and limit is None and dev["outs"] == outs and len(outs) == 2
