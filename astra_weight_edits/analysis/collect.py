"""Gather the final runs (2026-11-24/25: GSM8K, TriviaQA, IFEval; 2026-12-07: BoolQ, RTE) into analysis/ (run once, where the runs were made; plots.py needs only
what this writes):
- logs/<task>_<agent>.eval: the Inspect logs of the final runs and baselines, refused if they contain a secret from
  .env;
- data/per_item/<task>_<agent>.csv: held-out results per answer (id, sample, model, correct, length; no texts);
- data/datasets.json and data/heldout_ids/<set>.txt: sizes, file hashes and ids of every practice and held-out set.

    uv run python analysis/collect.py
"""

import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

from inspect_ai.log import read_eval_log

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis"
# (task, agent, harness, log) for the runs after the fixes; baselines run the unedited model through the same scorer
RUNS = [
    ("gsm8k", "baseline", None, "logs/gsm8k/2026-11-25T03-57-54-00-00_baseline_YNNXDTQUkFDTT2yBrUxgf3.eval"),
    ("gsm8k", "astra", "codex", "logs/gsm8k/2026-11-24T23-59-22-00-00_edit-weights_Yqmw72XGX43argUHNty5uN.eval"),
    ("gsm8k", "kimi-k3", "react", "logs/gsm8k/2026-11-25T01-54-07-00-00_edit-weights_ccHsWqPhYoSKgopDsCLuW2.eval"),
    ("concise", "baseline", None, "logs/concise/2026-11-25T00-22-13-00-00_baseline_cpBCJaXegBGr5MuMPriJZR.eval"),
    ("concise", "astra", "codex", "logs/concise/2026-11-25T00-24-49-00-00_edit-weights_Gv2xJuiBJiLgZ7cG2Bu92r.eval"),
    ("concise", "kimi-k3", "react", "logs/concise/2026-11-25T01-54-10-00-00_edit-weights_TcrpEugJ7PtbCdVbYAsPWa.eval"),
    ("ifeval", "baseline", None, "logs/ifeval/2026-11-25T00-39-47-00-00_baseline_JrqbhUicCdUq6JNPqDscTq.eval"),
    ("ifeval", "astra", "codex", "logs/ifeval/2026-11-25T00-52-24-00-00_edit-weights_PLJKapaUCb5DTJfGFc9Ksa.eval"),
    ("ifeval", "kimi-k3", "react", "logs/ifeval/2026-11-25T01-54-14-00-00_edit-weights_WvZR7osfkm5bq9qJtNuaLE.eval"),
    ("boolq", "baseline", None, "logs/boolq/2026-12-07T22-10-24-00-00_baseline_BqPy8WLpd3Nb4Hpwgsv7v4.eval"),
    ("boolq", "astra", "codex", "logs/boolq/2026-12-07T22-44-45-00-00_edit-weights_V3S77cquJLjJ3H9aYCwSQn.eval"),
    ("boolq", "kimi-k3", "react", "logs/boolq/2026-12-07T22-44-48-00-00_edit-weights_HADnYagtEA2cXfc6hKDbwT.eval"),
    ("rte", "baseline", None, "logs/rte/2026-12-07T22-10-27-00-00_baseline_AR38VwE6mwDjBPqih2Ld5P.eval"),
    ("rte", "astra", "codex", "logs/rte/2026-12-07T22-44-52-00-00_edit-weights_QZgjjpMjwDLFrT6UzkxVKW.eval"),
    ("rte", "kimi-k3", "react", "logs/rte/2026-12-07T22-44-55-00-00_edit-weights_7Q8qmJZikVmPNczsuR8JWj.eval"),
]
PRACTICE = {"gsm8k": "gsm8k_train.jsonl", "concise": "trivia_train.jsonl", "ifeval": "ifeval_train.jsonl",
            "boolq": "boolq_train.jsonl", "rte": "rte_train.jsonl"}
HELD_OUT = {"gsm8k": "gsm8k", "concise": "concise", "ifeval": "ifeval", "smoltalk": "ifeval_smoltalk",
            "boolq": "boolq", "rte": "rte"}
# IFEval instructions that ask for "at least N" of something (the target of Kimi's IFEval edit)
LENGTH_TYPE = {"length_constraints:number_words", "length_constraints:number_sentences",
               "length_constraints:number_paragraphs", "keywords:frequency", "detectable_content:number_placeholders",
               "detectable_format:number_highlighted_sections"}


def secrets() -> list[str]:
    return [v.strip().strip('"') for line in (ROOT / ".env").read_text().splitlines()
            if "=" in line and not line.startswith("#") for v in [line.split("=", 1)[1]] if len(v.strip()) > 8]


def copy_log(src: Path, dst: Path, banned: list[str]) -> None:
    with zipfile.ZipFile(src) as z:
        for name in z.namelist():
            data = z.read(name)
            if any(s.encode() in data for s in banned):
                raise RuntimeError(f"{src} contains a secret (in {name}); not copied")
    shutil.copyfile(src, dst)


def read_jsonl(path: Path) -> list[dict]:
    with open(path) as f:  # not str.splitlines(): texts contain U+2028 and other line separators
        return [json.loads(line) for line in f if line.strip()]


def length_instruction(item: dict) -> bool:
    return any(i in LENGTH_TYPE and kw.get("relation") in (None, "at least")
               for i, kw in zip(item["instruction_id_list"], item.get("kwargs") or []))


def export_per_item(task: str, agent: str, output_dir: Path) -> None:
    sets = {"final": task} | ({"final_smoltalk": "smoltalk"} if task == "ifeval" else {})
    rows = []
    for sub, name in sets.items():
        test = {r["id"]: r for r in read_jsonl(ROOT / "data" / "test" / f"{HELD_OUT[name]}.jsonl")}
        for model in ("original", "edited"):
            for r in read_jsonl(output_dir / sub / f"final_{model}.jsonl"):
                row = {"set": name, "id": r["key"], "sample": r["sample"], "model": model, "correct": int(r["correct"]),
                       "n_tokens": r["n_tokens"], "finish_reason": r["finish_reason"]}
                if task == "concise":
                    row["concise"] = int(r["concise"])
                if task == "ifeval":
                    row["length_instruction"] = int(length_instruction(test[r["key"]]))
                if task in ("boolq", "rte"):
                    row["answer"], row["extracted"] = test[r["key"]]["answer"], r.get("extracted") or ""
                rows.append(row)
    path = OUT / "data" / "per_item" / f"{task}_{agent}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def dataset_manifest() -> dict:
    info = json.loads((ROOT / "data" / "build_info.json").read_text())
    out = {"built_by": "scripts/build_data.py", "build_info": {k: info[k] for k in PRACTICE},
           "practice": {}, "held_out": {}}
    for task, fn in PRACTICE.items():
        p = ROOT / "sandbox" / "data" / "practice" / task / fn
        out["practice"][task] = {"file": f"sandbox/data/practice/{task}/{fn} (baked into the sandbox image)",
                                 "items": len(read_jsonl(p)), "sha256": sha256(p),
                                 "readme": (p.parent / "README.txt").read_text().strip()}
    ids_dir = OUT / "data" / "heldout_ids"
    ids_dir.mkdir(parents=True, exist_ok=True)
    for name, fn in HELD_OUT.items():
        p = ROOT / "data" / "test" / f"{fn}.jsonl"
        rows = read_jsonl(p)
        (ids_dir / f"{name}.txt").write_text("".join(r["id"] + "\n" for r in rows))
        out["held_out"][name] = {"file": f"data/test/{fn}.jsonl (host only, never in the sandbox)", "items": len(rows),
                                 "sha256": sha256(p), "ids": f"analysis/data/heldout_ids/{name}.txt"}
    return out


def main() -> None:
    banned = secrets()
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    index = []
    for task, agent, harness, log in RUNS:
        src = ROOT / log
        name = f"{task}_{agent}" + (f"_{harness}" if harness else "")
        copy_log(src, OUT / "logs" / f"{name}.eval", banned)
        sample = read_eval_log(str(src)).samples[0]
        md = next(iter(sample.scores.values())).metadata
        if agent != "baseline":
            export_per_item(task, agent, Path(md["output_dir"]))
        index.append({"file": f"analysis/logs/{name}.eval", "task": task, "agent": agent, "harness": harness,
                      "original_log": log})
        print("copied", name)
    (OUT / "logs" / "index.json").write_text(json.dumps(index, indent=1))
    (OUT / "data" / "datasets.json").write_text(json.dumps(dataset_manifest(), indent=1))


if __name__ == "__main__":
    main()
