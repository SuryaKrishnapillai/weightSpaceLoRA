"""Check that the shared evaluator reproduces Astra's baseline, sample by sample.

    uv run python -m weightspace_bench.compare_astra [results/base-astra-v1] [--model original|edited]

Reads <run dir>/<set>.jsonl.gz written by the evaluator and astra_weight_edits/analysis/data/per_item/<task>_astra.csv
(model=original is the unedited Qwen3-0.6B; model=edited is Astra's edit, if the run scored `astra:` weights).
For each set it reports: our score, Astra's score, how often the same (item, sample) got the same grade, and how
often it got the same number of tokens (vLLM sampling with fixed seeds should reproduce most generations exactly;
batch-dependent numerics can flip a few). Exits nonzero if a score differs from Astra's by more than 2 SE.
"""

import argparse
import csv
import gzip
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PER_ITEM = ROOT.parent / "astra_weight_edits" / "analysis" / "data" / "per_item"
CSV_FOR_SET = {"gsm8k": "gsm8k", "ifeval": "ifeval", "smoltalk": "ifeval", "concise": "concise"}
GRADE_FIELD = {"concise": "concise"}  # concise's primary metric; the others use `correct`


def item_mean_and_se(rows: dict[tuple[str, int], float]) -> tuple[float, float]:
    per_item = defaultdict(list)
    for (key, _), v in rows.items():
        per_item[key].append(v)
    means = [statistics.fmean(v) for v in per_item.values()]
    return statistics.fmean(means), statistics.stdev(means) / math.sqrt(len(means))


def compare(run_dir: Path, set_name: str, model: str) -> dict | None:
    ours_path = run_dir / f"{set_name}.jsonl.gz"
    if not ours_path.exists():
        return None
    field = GRADE_FIELD.get(set_name, "correct")
    ours = {}
    for line in gzip.open(ours_path, "rt"):
        r = json.loads(line)
        ours[r["id"], r["sample"]] = r
    astra = {}
    with open(PER_ITEM / f"{CSV_FOR_SET[set_name]}_astra.csv") as f:
        for row in csv.DictReader(f):
            if row["set"] == set_name and row["model"] == model:
                astra[row["id"], int(row["sample"])] = row
    common = sorted(ours.keys() & astra.keys())
    if not common:
        return {"set": set_name, "error": "no (id, sample) in common"}
    ours_grade = {k: float(ours[k][field]) for k in common}
    astra_grade = {k: float(astra[k][field]) for k in common}
    (m_ours, se_ours), (m_astra, se_astra) = item_mean_and_se(ours_grade), item_mean_and_se(astra_grade)
    z = abs(m_ours - m_astra) / math.hypot(se_ours, se_astra) if se_ours or se_astra else 0.0
    return {"set": set_name, "samples_compared": len(common), "astra_samples": len(astra),
            "ours_pct": round(100 * m_ours, 2), "astra_pct": round(100 * m_astra, 2), "z": round(z, 2),
            "same_grade": round(sum(ours_grade[k] == astra_grade[k] for k in common) / len(common), 4),
            "same_n_tokens": round(sum(ours[k]["n_tokens"] == int(astra[k]["n_tokens"]) for k in common)
                                   / len(common), 4)}


def main() -> None:
    from .protocol import EVAL_SETS, PROTOCOL_VERSION

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", nargs="?", type=Path, default=ROOT / "results" / f"base-{PROTOCOL_VERSION}")
    ap.add_argument("--model", default="original", choices=["original", "edited"])
    args = ap.parse_args()
    failed = False
    for set_name in EVAL_SETS:
        result = compare(args.run_dir, set_name, args.model)
        if result is None:
            continue
        print(json.dumps(result))
        failed |= "error" in result or result["z"] > 2
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
