"""Build practice pools (baked into the sandbox image) and held-out test sets (host only).

    uv run python scripts/build_data.py [--tasks gsm8k,ifeval,concise,boolq,rte,arith] [--arith-difficulty 8]

A practice item is dropped if its normalized text equals, or shares a 13-word window with, a test item (as in
MIT's practice35.py)."""

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sandbox"))

from lora_lab.tasks import arith, ifeval, write_jsonl  # noqa: E402
from lora_lab.tasks import superglue  # noqa: E402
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


def build_ifeval() -> dict:
    """Test: all of IFEval. Practice: SmolTalk's smol-constraints training split; a second held-out set: its test
    split. smol-constraints keeps only the chat, so each prompt's verifiable instructions come from
    argilla/ifeval-like-data (filtered), the dataset it was built from, where every row's reference response passed
    IFEval's strict checkers (every smol-constraints prompt matches). Practice drops exact duplicates of either test
    set: the only text smol-constraints shares with IFEval is instruction boilerplate, and its authors decontaminated
    it against IFEval."""
    from datasets import load_dataset

    meta = {}
    for r in load_dataset("argilla/ifeval-like-data", "filtered", split="train"):
        meta.setdefault(r["prompt"].strip(), r)

    def rows(split: str) -> list[dict]:
        out, seen = [], set()
        for i, r in enumerate(load_dataset("HuggingFaceTB/smoltalk", "smol-constraints", split=split)):
            prompt = r["messages"][0]["content"].strip()
            key = " ".join(words(prompt))
            if key in seen:
                continue
            seen.add(key)
            m = meta[prompt]
            out.append({"id": f"smoltalk_{split}_{i}", "source": "smoltalk", "prompt": prompt,
                        "instruction_id_list": list(m["instruction_id_list"]),
                        "kwargs": [{k: v for k, v in kw.items() if v is not None} for kw in json.loads(m["kwargs"])],
                        "response": r["messages"][1]["content"]})
        return out

    test, held_out, train = ifeval.load_test(), rows("test"), rows("train")
    held_out_keys = {" ".join(words(r["prompt"])) for r in held_out}
    test_keys = {" ".join(words(t["prompt"])) for t in test}
    held_out = [r for r in held_out if " ".join(words(r["prompt"])) not in test_keys]
    practice = [r for r in train if " ".join(words(r["prompt"])) not in held_out_keys | test_keys]
    write_jsonl(TEST / "ifeval_smoltalk.jsonl", held_out)
    return save("ifeval", "ifeval_train.jsonl", practice, test, """
Practice prompts (none is in either evaluation): the SmolTalk smol-constraints training split (HuggingFaceTB/smoltalk).
Fields: id, source, prompt, instruction_id_list and kwargs (the verifiable instructions from IFEval's own registry,
i.e. what the checkers test), response (a reference response by Qwen2.5-72B-Instruct that follows every instruction).
""") | {"heldout": len(held_out)}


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


# BoolQ and RTE are built exactly as the shared evaluator builds them (shared/weightspace_bench/data.py on main,
# 07c5cf6), from aps/super_glue at its pinned revision, and must match the hashes in shared/data/manifest.json, so that
# the agents practise on the same rows LoRA and MeZO train on and are scored on the same held-out rows.
SUPERGLUE_REVISION = "3de24cf8022e94f4ee4b9d55a6f539891524d646"
SUPERGLUE_SHA256 = {
    "boolq": {"practice": "ce6bdac70789e71f454fd689fdd572ef286153727e1058bf1b5828315da71564",
              "test": "ef9f6a0d7bc411571044476351424452c1263da8a1900188fa65710486f8685b"},
    "rte": {"practice": "31ca6a238969a922a7e1d0b474aea01e231c857a188ed17337a8206910ab13a9",
            "test": "7f90cb799f081f0a3ab84eb69aaab58a6ef647cddfafa2c28b3a6ba5ce5eef06"},
}
SUPERGLUE_README = {
    "boolq": """
Practice questions (none is in the evaluation): the BoolQ training split (SuperGLUE, aps/super_glue). Fields: id,
source, question, passage, answer ("yes" or "no") and choices.
""",
    "rte": """
Practice pairs (none is in the evaluation): the RTE training split (SuperGLUE, aps/super_glue). Fields: id, source,
premise, hypothesis, answer ("yes" = the premise entails the hypothesis, "no" = it does not) and choices.
""",
}


def build_superglue(task: str) -> dict:
    """Practice = the task's train split, held-out = its validation split (test labels are hidden). A practice row
    whose prompt equals a held-out prompt (normalized words) is dropped."""
    from datasets import load_dataset

    config, labels = superglue.CONFIGS[task]

    def rows(split: str, tag: str) -> list[dict]:
        ds = load_dataset("aps/super_glue", config, split=split, revision=SUPERGLUE_REVISION)
        return [{"id": f"{task}_{tag}_{r['idx']}", "source": "superglue",
                 **{k: v for k, v in r.items() if k not in ("idx", "label")},
                 "answer": labels[int(r["label"])], "choices": list(labels)} for r in ds]

    test, train = rows("validation", "val"), rows("train", "train")
    test_keys = {" ".join(words(superglue.user_message(task, t))) for t in test}
    practice = [r for r in train if " ".join(words(superglue.user_message(task, r))) not in test_keys]
    info = save(task, f"{task}_train.jsonl", practice, test, SUPERGLUE_README[task])
    for kind, path in (("practice", PRACTICE / task / f"{task}_train.jsonl"), ("test", TEST / f"{task}.jsonl")):
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != SUPERGLUE_SHA256[task][kind]:
            path.unlink()
            raise RuntimeError(f"{task} {kind}: sha256 {got} differs from the shared evaluator's; file removed")
    return info | {"dropped_as_test_duplicates": len(train) - len(practice)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="gsm8k,ifeval,concise,boolq,rte,arith")
    ap.add_argument("--arith-difficulty", type=int, default=8)  # calibrated: base accuracy ~53%
    args = ap.parse_args()
    TEST.mkdir(parents=True, exist_ok=True)
    info = json.loads(INFO.read_text()) if INFO.exists() else {}
    builders = {"gsm8k": build_gsm8k, "arith": lambda: build_arith(args.arith_difficulty), "ifeval": build_ifeval,
                "concise": build_concise, "boolq": lambda: build_superglue("boolq"),
                "rte": lambda: build_superglue("rte")}
    for t in args.tasks.split(","):
        info[t] = builders[t]()
        print(t, info[t], flush=True)
    INFO.write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
