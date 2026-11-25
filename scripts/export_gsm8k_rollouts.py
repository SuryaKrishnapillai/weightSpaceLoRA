"""Build an offline GSM8K viewer for the base, a cost checkpoint, and the final model."""

import argparse
import gzip
import json
import math
from pathlib import Path


FILTERS = ("flexible-extract", "strict-match")
DATA_SLOT = "<!-- ROLLOUT_DATA -->"


def load_rollouts(directory: Path) -> tuple[dict, dict]:
    score = json.loads((directory / "score.json").read_text())
    examples = {}
    with gzip.open(directory / "rollouts.jsonl.gz", "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            doc_id, name = record["doc_id"], record["filter"]
            if name not in FILTERS:
                raise ValueError(f"Unexpected grader filter {name!r} in {directory}")
            identity = (record["doc_hash"], record["prompt_hash"], record["target_hash"])
            document = {
                "id": doc_id, "question": record["doc"]["question"],
                "reference": record["target"], "prompt": record["arguments"][0],
            }
            [(response,)] = record["resps"]
            [extracted] = record["filtered_resps"]
            result = examples.setdefault(doc_id, {
                "document": document, "identity": identity, "response": response, "grades": {},
            })
            if (result["identity"] != identity or result["document"] != document
                    or result["response"] != response or name in result["grades"]):
                raise ValueError(f"Inconsistent grader records for example {doc_id} in {directory}")
            if record["exact_match"] not in (0, 1):
                raise ValueError(f"Invalid exact-match value for example {doc_id} in {directory}")
            result["grades"][name] = {"extracted": extracted, "correct": bool(record["exact_match"])}

    if sorted(examples) != list(range(score["test_size"])):
        raise ValueError(f"Missing or unexpected test examples in {directory}")
    for name in FILTERS:
        correct = sum(item["grades"][name]["correct"] for item in examples.values())
        if not math.isclose(correct / len(examples), score[name]):
            raise ValueError(f"Per-example {name} scores disagree with the summary in {directory}")
    return score, examples


def comparison(run: Path, checkpoint_usd: float) -> dict:
    points = json.loads((run / "points.json").read_text())
    baseline, final = points[0], points[-1]
    matches = [point for point in points[1:-1] if point["trigger_usd"] == checkpoint_usd]
    if baseline["step"] != 0 or len(matches) != 1:
        raise ValueError(f"Expected a base model and one intermediate ${checkpoint_usd:g} checkpoint")
    selected = (baseline, matches[0], final)
    generation = run / "gsm8k-generation"
    runs, rollouts = zip(*(load_rollouts(generation / point["directory"]) for point in selected))
    if len({score["sample_sha256"] for score in runs}) != 1:
        raise ValueError("The evaluation sample fingerprints differ")

    checkpoints = []
    for name, point, score in zip(
        ("Base model", f"${checkpoint_usd:g} checkpoint", "Final checkpoint"), selected, runs, strict=True,
    ):
        if score["step"] != point["step"] or score["adaptation_usd"] != point["adaptation_usd"]:
            raise ValueError(f"Generation score does not match training checkpoint {name}")
        checkpoints.append({
            "name": name, "step": score["step"], "usd": score["adaptation_usd"],
            "accuracy": {grade: score[grade] for grade in FILTERS},
        })

    rows = []
    for doc_id, base in sorted(rollouts[0].items()):
        versions = [dataset[doc_id] for dataset in rollouts]
        if any(row["identity"] != base["identity"] or row["document"] != base["document"] for row in versions):
            raise ValueError(f"Question, prompt or gold answer differs across checkpoints for example {doc_id}")
        row = base["document"].copy()
        row["solution"], row["answer"] = (part.strip() for part in row.pop("reference").rsplit("####", 1))
        row["outputs"] = [{"text": item["response"], "grades": item["grades"]} for item in versions]
        rows.append(row)
    return {"checkpoints": checkpoints, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Local run directory containing points.json")
    parser.add_argument("--checkpoint-usd", type=float, default=3.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    data = comparison(args.run, args.checkpoint_usd)
    output = args.output or args.run / "gsm8k-generation" / "rollout-explorer.html"
    template = Path(__file__).with_name("gsm8k_rollout_explorer.html").read_text(encoding="utf-8")
    if template.count(DATA_SLOT) != 1:
        raise ValueError("The viewer template must contain exactly one data slot")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    output.write_text(template.replace(DATA_SLOT, payload, 1), encoding="utf-8")
    print(f"Wrote {len(data['rows']):,} test examples to {output}")


if __name__ == "__main__":
    main()
