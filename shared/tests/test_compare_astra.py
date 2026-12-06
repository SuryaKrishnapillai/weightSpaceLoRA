import csv
import gzip
import json

from weightspace_bench import compare_astra


def write_run(run_dir, set_name, rows, flip=0):
    run_dir.mkdir(exist_ok=True)
    with gzip.open(run_dir / f"{set_name}.jsonl.gz", "wt") as f:
        for i, r in enumerate(rows):
            correct = int(r["correct"]) ^ (i < flip)
            f.write(json.dumps({"id": r["id"], "sample": int(r["sample"]), "correct": bool(correct),
                                "n_tokens": int(r["n_tokens"])}) + "\n")


def astra_rows(set_name, model="original"):
    with open(compare_astra.PER_ITEM / "gsm8k_astra.csv") as f:
        return [r for r in csv.DictReader(f) if r["set"] == set_name and r["model"] == model]


def test_identical_run_matches_exactly(tmp_path):
    rows = astra_rows("gsm8k")
    write_run(tmp_path, "gsm8k", rows)
    result = compare_astra.compare(tmp_path, "gsm8k", "original")
    assert result["samples_compared"] == 5276
    assert result["same_grade"] == 1.0 and result["same_n_tokens"] == 1.0 and result["z"] == 0
    assert result["astra_pct"] == 62.81  # analysis/data/results.json baseline


def test_large_shift_is_flagged(tmp_path):
    write_run(tmp_path, "gsm8k", astra_rows("gsm8k"), flip=2000)
    assert compare_astra.compare(tmp_path, "gsm8k", "original")["z"] > 2
