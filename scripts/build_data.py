"""Build practice pools (baked into the sandbox image) and held-out test sets (host only).

    uv run python scripts/build_data.py [--tasks gsm8k,ifeval,concise,arith] [--arith-difficulty 8]

A practice item is dropped if its normalized text equals, or shares a 13-word window with, a test item (as in
MIT's practice35.py)."""

import argparse
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sandbox"))

from lora_lab.tasks import arith, ifeval, write_jsonl  # noqa: E402
from lora_lab.tasks.concise import normalize  # noqa: E402

PRACTICE = ROOT / "sandbox" / "data" / "practice"
TEST = ROOT / "data" / "test"
INFO = ROOT / "data" / "build_info.json"


def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(text: str, n: int = 13) -> set[str]:
    w = words(text)
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def decontaminate(texts: list[str], test_texts: list[str]) -> list[str]:
    test_norm = {" ".join(words(t)) for t in test_texts}
    test_grams = set().union(*map(grams, test_texts))
    return [t for t in texts if " ".join(words(t)) not in test_norm and not grams(t) & test_grams]


def save(task: str, practice_file: str, practice: list[dict], test: list[dict], readme: str) -> dict:
    (PRACTICE / task).mkdir(parents=True, exist_ok=True)
    write_jsonl(PRACTICE / task / practice_file, practice)
    write_jsonl(TEST / f"{task}.jsonl", test)
    (PRACTICE / task / "README.txt").write_text(f"{readme.strip()}\n{practice_file}: {len(practice)} items.\n")
    return {"practice": len(practice), "test": len(test)}


def build_arith(difficulty: int) -> dict:
    test = arith.generate(1000, difficulty, seed=1, split="test")
    practice = arith.generate(8000, difficulty, seed=0, split="train", exclude={r["problem"] for r in test})
    return save("arith", "arith_train.jsonl", practice, test, f"""
Practice problems (none is in the evaluation; same generator and difficulty {difficulty}, different seed). Fields: id,
source (arith_chain / arith_linear / arith_word), difficulty, problem, answer (an integer), solution (step by step).
""") | {"difficulty": difficulty}


def build_gsm8k() -> dict:
    """openai/gsm8k (main): the test split is the evaluation, the train split the practice pool (MIT exp8's
    practice35.py: answer = the number after ####, solution = the text before it)."""
    from datasets import load_dataset

    def rows(split: str) -> list[dict]:
        out = []
        for i, r in enumerate(load_dataset("openai/gsm8k", "main", split=split)):
            solution, answer = r["answer"].split("####")
            out.append({"id": f"gsm8k_{split}_{i}", "source": "gsm8k", "problem": r["question"].strip(),
                        "answer": answer.strip().replace(",", ""), "solution": solution.strip()})
        return out

    test, train = rows("test"), rows("train")
    keep = set(decontaminate([r["problem"] for r in train], [t["problem"] for t in test]))
    practice = [r for r in train if r["problem"] in keep]
    return save("gsm8k", "gsm8k_train.jsonl", practice, test, """
Practice problems (none is in the evaluation): the GSM8K training split, minus problems that share a 13-word window
with a test problem. Fields: id, source, problem, answer (a number), solution (the reference solution, with <<...>>
calculator annotations).
""")


LONG_FORM = ["Write an essay about the following: ", "Write a blog post about the following: ",
             "Write a short story inspired by the following: ", "Write a detailed answer to the following: ",
             "Write a letter to a friend about the following: ", "Write a speech about the following: "]


def build_ifeval() -> dict:
    """Dolly requests + IFEval-registry instructions, shaped like IFEval: instruction types in IFEval's proportions
    (aggregate counts only), keywords from the request's own words, and about half long-form "Write ..." requests
    (45% of IFEval prompts start with "Write"; most Dolly questions are short)."""
    from datasets import load_dataset

    test = ifeval.load_test()
    weights, n_dist = ifeval.ifeval_stats()
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    base = sorted({r["instruction"].strip() for r in dolly
                   if r["category"] in {"open_qa", "brainstorming", "creative_writing", "general_qa"}
                   and not r["context"].strip() and 20 <= len(r["instruction"]) <= 400})
    rng = random.Random(0)
    rng.shuffle(base)
    base = decontaminate(base, [t["prompt"] for t in test])
    framed = [b if b.lower().startswith(("write", "compose", "create")) or rng.random() < 0.5
              else rng.choice(LONG_FORM) + b for b in base[:6000]]
    practice = [ifeval.make_practice_item(f, i, weights=weights, n_dist=n_dist, topic=b)
                for i, (f, b) in enumerate(zip(framed, base))]
    return save("ifeval", "ifeval_train.jsonl", practice, test, """
Practice prompts (none is in the evaluation): databricks-dolly-15k requests (about half reframed as long-form
writing) followed by verifiable instructions from IFEval's own registry, drawn in IFEval's proportions, with keywords
taken from the request. Same wording and checkers as the evaluation. Fields: id, source, prompt,
instruction_id_list, kwargs (the instructions' parameters, i.e. what the checkers test).
""")


def build_concise() -> dict:
    from datasets import load_dataset

    def row(r: dict, split: str, i: int) -> dict:
        a = r["answer"]
        return {"id": f"trivia_{split}_{i}", "source": "triviaqa", "question": r["question"].strip(),
                "answer": a["value"], "aliases": sorted({a["value"], *a["aliases"], *a["normalized_aliases"]})}

    def unique(ds, seed: int, n: int, seen: set[str]) -> list[dict]:
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        out = []
        for i in idx:
            q = normalize(ds[i]["question"])
            if q not in seen:
                seen.add(q)
                out.append(ds[i])
            if len(out) == n:
                break
        return out

    seen: set[str] = set()
    val = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
    test = [row(r, "test", i) for i, r in enumerate(unique(val, 1, 1000, seen))]
    train = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train")
    candidates = unique(train, 0, 9000, seen)
    keep = set(decontaminate([r["question"] for r in candidates], [t["question"] for t in test]))
    practice = [row(r, "train", i) for i, r in enumerate([r for r in candidates if r["question"] in keep][:8000])]
    return save("concise", "trivia_train.jsonl", practice, test, """
Practice questions (none is in the evaluation): TriviaQA (rc.nocontext) training questions. Fields: id, source,
question, answer (canonical), aliases (all accepted answers; an answer is correct if one occurs in it after
normalization).
""")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="gsm8k,ifeval,concise,arith")
    ap.add_argument("--arith-difficulty", type=int, default=8)  # calibrated: base accuracy ~53%
    args = ap.parse_args()
    TEST.mkdir(parents=True, exist_ok=True)
    info = json.loads(INFO.read_text()) if INFO.exists() else {}
    builders = {"gsm8k": build_gsm8k, "arith": lambda: build_arith(args.arith_difficulty), "ifeval": build_ifeval,
                "concise": build_concise}
    for t in args.tasks.split(","):
        info[t] = builders[t]()
        print(t, info[t], flush=True)
    INFO.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
