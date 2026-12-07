"""Frozen datasets shared by every technique.

    uv run python -m weightspace_bench.data build [--tasks gsm8k,ifeval,concise,superglue,mmlu] [--out DIR]
    uv run python -m weightspace_bench.data verify [--dir DIR]
    uv run python -m weightspace_bench.data record [--dir DIR]   # pin new subset definitions (e.g. train1k)

`build` is a port of astra_weight_edits/scripts/build_data.py (same rows, same decontamination, same bytes) and fails
unless every file's sha256 equals the one in data/manifest.json, which holds the hashes Astra recorded in
astra_weight_edits/analysis/data/datasets.json. SuperGLUE (boolq, cb, copa, rte, wic, wsc) has no Astra reference: its
hashes were recorded once with `build --tasks superglue --record`, which only ever adds manifest entries and never
overwrites one. Files go to shared/data/local/ (gitignored):

    practice/<task>.jsonl   training / practice pool: what agents saw and what optimizers should train on
    test/<set>.jsonl        held-out sets: gsm8k, ifeval, smoltalk, concise, the six SuperGLUE validation
                            splits, and mmlu (evaluation only) (never train or tune on these)

Practice files keep Astra's ids, so a dev slice (e.g. for hyperparameter tuning) can be carved by id. `sft_pairs`
turns a practice file into prompt/completion pairs in the exact prompt format the evaluator uses.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.json"
DEFAULT_DIR = ROOT / "data" / "local"

# The Hugging Face datasets Astra's build read. Astra did not pin revisions; `build` records the revision it used,
# and the hash check is what guarantees the files are the ones Astra evaluated on.
SOURCES = {
    "gsm8k": ("openai/gsm8k", "main"),
    "smoltalk": ("HuggingFaceTB/smoltalk", "smol-constraints"),
    "ifeval_like": ("argilla/ifeval-like-data", "filtered"),
    "triviaqa": ("mandarjoshi/trivia_qa", "rc.nocontext"),
    "superglue": ("aps/super_glue", None),  # one config per task: tasks.superglue.CONFIGS
    "mmlu": ("cais/mmlu", "all"),
}


# --- helpers from build_data.py / tasks.core / tasks.concise -------------------------------------------------------

def words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def grams(text: str, n: int = 13) -> set[str]:
    w = words(text)
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


def decontaminate(texts: list[str], test_texts: list[str]) -> list[str]:
    test_norm = {" ".join(words(t)) for t in test_texts}
    test_grams = set().union(*map(grams, test_texts))
    return [t for t in texts if " ".join(words(t)) not in test_norm and not grams(t) & test_grams]


def write_jsonl(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _load(source: str, split: str, revisions: dict):
    from datasets import load_dataset

    repo, config = SOURCES[source]
    return load_dataset(repo, config, split=split, revision=revisions.get(source))


# --- builders (build_data.build_gsm8k / build_ifeval / build_concise) ----------------------------------------------

def build_gsm8k(out: Path, revisions: dict) -> None:
    def rows(split: str) -> list[dict]:
        result = []
        for i, r in enumerate(_load("gsm8k", split, revisions)):
            solution, answer = r["answer"].split("####")
            result.append({"id": f"gsm8k_{split}_{i}", "source": "gsm8k", "problem": r["question"].strip(),
                           "answer": answer.strip().replace(",", ""), "solution": solution.strip()})
        return result

    test, train = rows("test"), rows("train")
    keep = set(decontaminate([r["problem"] for r in train], [t["problem"] for t in test]))
    write_jsonl(out / "practice" / "gsm8k.jsonl", [r for r in train if r["problem"] in keep])
    write_jsonl(out / "test" / "gsm8k.jsonl", test)


def build_ifeval(out: Path, revisions: dict) -> None:
    from .tasks.ifeval import load_test

    meta = {}
    for r in _load("ifeval_like", "train", revisions):
        meta.setdefault(r["prompt"].strip(), r)

    def rows(split: str) -> list[dict]:
        result, seen = [], set()
        for i, r in enumerate(_load("smoltalk", split, revisions)):
            prompt = r["messages"][0]["content"].strip()
            key = " ".join(words(prompt))
            if key in seen:
                continue
            seen.add(key)
            m = meta[prompt]
            result.append({"id": f"smoltalk_{split}_{i}", "source": "smoltalk", "prompt": prompt,
                           "instruction_id_list": list(m["instruction_id_list"]),
                           "kwargs": [{k: v for k, v in kw.items() if v is not None}
                                      for kw in json.loads(m["kwargs"])],
                           "response": r["messages"][1]["content"]})
        return result

    test, held_out, train = load_test(), rows("test"), rows("train")
    held_out_keys = {" ".join(words(r["prompt"])) for r in held_out}
    test_keys = {" ".join(words(t["prompt"])) for t in test}
    held_out = [r for r in held_out if " ".join(words(r["prompt"])) not in test_keys]
    practice = [r for r in train if " ".join(words(r["prompt"])) not in held_out_keys | test_keys]
    write_jsonl(out / "practice" / "ifeval.jsonl", practice)
    write_jsonl(out / "test" / "ifeval.jsonl", test)
    write_jsonl(out / "test" / "smoltalk.jsonl", held_out)


def build_concise(out: Path, revisions: dict) -> None:
    from .tasks.concise import normalize

    def row(r: dict, split: str, i: int) -> dict:
        a = r["answer"]
        return {"id": f"trivia_{split}_{i}", "source": "triviaqa", "question": r["question"].strip(),
                "answer": a["value"], "aliases": sorted({a["value"], *a["aliases"], *a["normalized_aliases"]})}

    def unique(ds, seed: int, n: int, seen: set[str]) -> list[dict]:
        idx = list(range(len(ds)))
        random.Random(seed).shuffle(idx)
        result = []
        for i in idx:
            q = normalize(ds[i]["question"])
            if q not in seen:
                seen.add(q)
                result.append(ds[i])
            if len(result) == n:
                break
        return result

    seen: set[str] = set()
    test = [row(r, "test", i) for i, r in enumerate(unique(_load("triviaqa", "validation", revisions), 1, 1000, seen))]
    candidates = unique(_load("triviaqa", "train", revisions), 0, 9000, seen)
    keep = set(decontaminate([r["question"] for r in candidates], [t["question"] for t in test]))
    practice = [row(r, "train", i) for i, r in enumerate([r for r in candidates if r["question"] in keep][:8000])]
    write_jsonl(out / "practice" / "concise.jsonl", practice)
    write_jsonl(out / "test" / "concise.jsonl", test)


def build_superglue(out: Path, revisions: dict) -> None:
    """Practice = each task's train split, held-out = its validation split (test labels are hidden). A practice row
    whose prompt equals a held-out prompt (normalized words) is dropped."""
    from datasets import load_dataset

    from .tasks.superglue import CONFIGS, SUPERGLUE, user_message as render

    for task in SUPERGLUE:
        config, labels = CONFIGS[task]

        def rows(split: str, tag: str) -> list[dict]:
            ds = load_dataset(SOURCES["superglue"][0], config, split=split, revision=revisions.get("superglue"))
            result = []
            for r in ds:
                fields = {k: v for k, v in r.items() if k not in ("idx", "label")}
                result.append({"id": f"{task}_{tag}_{r['idx']}", "source": "superglue", **fields,
                               "answer": labels[int(r["label"])], "choices": list(labels)})
            return result

        test, train = rows("validation", "val"), rows("train", "train")
        test_keys = {" ".join(words(render(task, t))) for t in test}
        practice = [r for r in train if " ".join(words(render(task, r))) not in test_keys]
        if len(practice) != len(train):
            print(f"{task}: dropped {len(train) - len(practice)} practice rows identical to a held-out prompt")
        write_jsonl(out / "practice" / f"{task}.jsonl", practice)
        write_jsonl(out / "test" / f"{task}.jsonl", test)


def build_mmlu(out: Path, revisions: dict) -> None:
    """Evaluation only: the 14,042-question test split, in dataset order. source = subject, so summaries break
    accuracy down by subject. No practice file: nothing trains on MMLU."""
    from .tasks.mmlu import LETTERS

    test = [{"id": f"mmlu_test_{i}", "source": r["subject"], "subject": r["subject"], "question": r["question"],
             "choices": list(r["choices"]), "answer": LETTERS[int(r["answer"])]}
            for i, r in enumerate(_load("mmlu", "test", revisions))]
    write_jsonl(out / "test" / "mmlu.jsonl", test)


SUPERGLUE = ("boolq", "cb", "copa", "rte", "wic", "wsc")
BUILDERS = {"gsm8k": build_gsm8k, "ifeval": build_ifeval, "concise": build_concise, "superglue": build_superglue,
            "mmlu": build_mmlu}
FILES = {"gsm8k": ["practice/gsm8k.jsonl", "test/gsm8k.jsonl"],
         "ifeval": ["practice/ifeval.jsonl", "test/ifeval.jsonl", "test/smoltalk.jsonl"],
         "concise": ["practice/concise.jsonl", "test/concise.jsonl"],
         "superglue": [f"{kind}/{t}.jsonl" for t in SUPERGLUE for kind in ("practice", "test")],
         "mmlu": ["test/mmlu.jsonl"]}


# --- manifest, loading ---------------------------------------------------------------------------------------------

def manifest() -> dict:
    return json.loads(MANIFEST.read_text())


def verify(data_dir: Path = DEFAULT_DIR, files: list[str] | None = None) -> list[str]:
    """Problems with the files in data_dir (missing, wrong item count, wrong sha256); empty if all match."""
    expected = manifest()["files"]
    problems = []
    for rel in files or list(expected):
        path, want = Path(data_dir) / rel, expected.get(rel)
        if want is None:
            problems.append(f"{rel}: not in data/manifest.json")
            continue
        if not path.exists():
            problems.append(f"{rel}: missing (run `python -m weightspace_bench.data build`)")
            continue
        got = sha256(path)
        if got != want["sha256"]:
            with open(path, encoding="utf-8") as f:
                n = sum(1 for _ in f)
            problems.append(f"{rel}: sha256 {got[:12]}… ({n} items) != manifest's {want['sha256'][:12]}… "
                            f"({want['items']} items)")
    return problems


def load(rel: str, data_dir: Path = DEFAULT_DIR) -> list[dict]:
    """A verified data file, e.g. load('test/gsm8k.jsonl') or load('practice/ifeval.jsonl')."""
    problems = verify(data_dir, [rel])
    if problems:
        raise ValueError("; ".join(problems))
    return read_jsonl(Path(data_dir) / rel)


def user_message(task: str, item: dict) -> str:
    """The user turn the evaluator sends for an item: Task.user_message of the Astra task cards, written out here so
    training code needn't import the graders (tests/test_parity.py checks they agree)."""
    if task == "gsm8k":
        from .tasks.boxed import PROMPT_SUFFIX

        return f"{item['problem']}\n{PROMPT_SUFFIX}"
    if task == "ifeval":
        return item["prompt"]
    if task == "concise":
        return item["question"]
    if task in SUPERGLUE:
        from .tasks.superglue import user_message as superglue_message

        return superglue_message(task, item)
    if task == "mmlu":
        from .tasks.mmlu import user_message as mmlu_message

        return mmlu_message(item)
    raise KeyError(task)


# --- train / dev split of each practice pool ------------------------------------------------------------------------
# One fixed validation ("dev") slice per task, for hyperparameter tuning and checkpoint selection. Training uses
# split="train" (practice minus dev), so dev is never trained on, and nobody needs the held-out test sets for tuning.
# The slice is the first n positions of random.Random(seed).shuffle over the practice file's order. For GSM8K this
# reproduces lora_finetune's earlier 500-item hparam slice (dataset.gsm8k_hparam_split_indices, seed 182) exactly.
# The Astra agents saw the whole practice pool, dev included; that never touched the test sets.

TASKS = ("gsm8k", "ifeval", "concise") + SUPERGLUE
DEV = {"gsm8k": (500, 182), "ifeval": (500, 182), "concise": (500, 182),  # task: (items, seed)
       "boolq": (500, 182), "cb": (25, 182), "copa": (40, 182), "rte": (250, 182), "wic": (500, 182),
       "wsc": (55, 182)}


def dev_positions(n_items: int, task: str) -> list[int]:
    size, seed = DEV[task]
    order = list(range(n_items))
    random.Random(seed).shuffle(order)
    return order[:size]


# A fixed, capped training subset per task ("train1k"): min(1000, len(train)) items of the train split, sampled once
# with random.Random(seed) over its positions and returned in file order. Every technique that trains on a capped
# budget uses this same subset (the MeZO paper's protocol: 1,000 training examples per task), so runs differ only in
# the optimizer. Its ids are pinned in the manifest like the dev split.
TRAIN1K = {task: (1000, 182) for task in TASKS}  # task: (cap, seed)
SPLITS = ("train", "train1k", "dev", "all")


def train1k_positions(n_train: int, task: str) -> list[int]:
    cap, seed = TRAIN1K[task]
    return sorted(random.Random(seed).sample(range(n_train), min(cap, n_train)))


def ids_sha256(ids: list[str]) -> str:
    return hashlib.sha256("\n".join(ids).encode()).hexdigest()


def split(task: str, which: str, data_dir: Path = DEFAULT_DIR) -> list[dict]:
    """Practice items of one split: "train" (practice minus dev, in file order), "train1k" (the pinned subset of
    train capped at 1,000 items, in file order), "dev" (in slice order) or "all"."""
    if which not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}; got {which!r}")
    items = load(f"practice/{task}.jsonl", data_dir)
    if which == "all":
        return items
    dev = dev_positions(len(items), task)
    dev_items = [items[i] for i in dev]
    want = manifest()["dev"][task]
    got = ids_sha256([r["id"] for r in dev_items])
    if (len(dev_items), got) != (want["items"], want["ids_sha256"]):
        raise ValueError(f"{task} dev split changed: {len(dev_items)} items, ids {got[:12]}… != manifest")
    if which == "dev":
        return dev_items
    dev_set = set(dev)
    train = [r for i, r in enumerate(items) if i not in dev_set]
    if which == "train":
        return train
    subset = [train[i] for i in train1k_positions(len(train), task)]
    want = manifest().get("train1k", {}).get(task)
    got = ids_sha256([r["id"] for r in subset])
    if want is None:
        raise ValueError(f"{task} train1k is not pinned in the manifest; run `python -m weightspace_bench.data record`")
    if (len(subset), got) != (want["items"], want["ids_sha256"]):
        raise ValueError(f"{task} train1k split changed: {len(subset)} items, ids {got[:12]}… != manifest")
    return subset


def sft_pairs(task: str, which: str = "train", data_dir: Path = DEFAULT_DIR) -> list[dict]:
    """Practice items as {"id", "prompt", "completion"} chat-turn strings, in the evaluator's prompt format: the
    prompt is the user message (apply the chat template with enable_thinking=False), the completion the reference
    answer (GSM8K: the reference solution without <<...>> annotations, ending in \\boxed{answer}).
    which: "train" (default; what to train on), "train1k" (pinned subset of train, at most 1,000 items),
    "dev" (validation loss / tuning) or "all"."""
    pairs = []
    for item in split(task, which, data_dir):
        if task == "gsm8k":
            solution = re.sub(r"<<[^>]*>>", "", item["solution"]).strip()
            completion = f"{solution}\n\\boxed{{{item['answer']}}}"
        elif task == "ifeval":
            completion = item["response"]
        elif task == "concise" or task in SUPERGLUE:
            completion = item["answer"]  # SuperGLUE: the bare label word
        else:
            raise KeyError(task)
        pairs.append({"id": item["id"], "prompt": user_message(task, item), "completion": completion})
    return pairs


def chat_pairs(task: str, which: str = "train", data_dir: Path = DEFAULT_DIR) -> list[dict]:
    """sft_pairs as {"id", "messages": [user, assistant]} conversations."""
    return [{"id": p["id"], "messages": [{"role": "user", "content": p["prompt"]},
                                         {"role": "assistant", "content": p["completion"]}]}
            for p in sft_pairs(task, which, data_dir)]


def _resolved_revision(source: str, revisions: dict) -> str | None:
    try:
        from huggingface_hub import HfApi

        return HfApi().dataset_info(SOURCES[source][0], revision=revisions.get(source)).sha
    except Exception:
        return revisions.get(source)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--tasks", default="gsm8k,ifeval,concise,superglue,mmlu")
    b.add_argument("--out", type=Path, default=DEFAULT_DIR)
    b.add_argument("--revision", action="append", default=[], metavar="SOURCE=SHA",
                   help=f"override a dataset revision; sources: {', '.join(SOURCES)}")
    b.add_argument("--record", action="store_true",
                   help="add hashes for built files that are not in the manifest yet (never overwrites an entry)")
    v = sub.add_parser("verify")
    v.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    r = sub.add_parser("record", help="pin subset definitions (train1k) missing from the manifest, from verified data")
    r.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    args = ap.parse_args()

    if args.cmd == "record":
        problems = verify(args.dir)
        if problems:
            raise SystemExit("Local data does not match the manifest; rebuild before recording:\n  " +
                             "\n  ".join(problems))
        record_train1k(args.dir)
        return

    if args.cmd == "verify":
        problems = verify(args.dir)
        print("\n".join(problems) or f"all {len(manifest()['files'])} files match the manifest")
        raise SystemExit(1 if problems else 0)

    revisions = dict(manifest()["sources"]) | dict(r.split("=", 1) for r in args.revision)
    revisions = {k: v for k, v in revisions.items() if v}
    tasks = args.tasks.split(",")
    for t in tasks:
        BUILDERS[t](args.out, revisions)
        print(f"built {t}", flush=True)
    files = [f for t in tasks for f in FILES[t]]
    if args.record:
        record(args.out, files, revisions)
    problems = verify(args.out, files)
    used = {s: _resolved_revision(s, revisions) for s in SOURCES}
    print(json.dumps({"dataset_revisions": used}, indent=1))
    if problems:
        raise SystemExit("Built data does NOT match the manifest:\n  " + "\n  ".join(problems) +
                         "\nTry another --revision; never evaluate on mismatched data.")
    print(f"OK: {len(files)} files match the manifest")


def record(data_dir: Path, files: list[str], revisions: dict) -> None:
    """Add manifest entries (sha256, item count; dev ids for practice files) for files the manifest lacks. Existing
    entries are never touched: a mismatch with one is an error for `verify` to report, not something to re-record."""
    m = manifest()
    added = []
    for rel in files:
        if rel in m["files"]:
            continue
        path = Path(data_dir) / rel
        with open(path, encoding="utf-8") as f:
            n = sum(1 for _ in f)
        m["files"][rel] = {"items": n, "sha256": sha256(path)}
        added.append(rel)
        kind, task = rel.split("/")[0], Path(rel).stem
        if kind == "practice" and task not in m["dev"]:
            items = read_jsonl(path)
            ids = [items[i]["id"] for i in dev_positions(len(items), task)]
            m["dev"][task] = {"items": len(ids), "seed": DEV[task][1], "ids_sha256": ids_sha256(ids)}
    for source, stems in (("superglue", SUPERGLUE), ("mmlu", ("mmlu",))):
        if any(Path(f).stem in stems for f in added) and not m["sources"].get(source):
            m["sources"][source] = _resolved_revision(source, revisions)
    MANIFEST.write_text(json.dumps(m, indent=1) + "\n")
    print(f"recorded {len(added)} new manifest entries: {added}")
    record_train1k(data_dir)


def record_train1k(data_dir: Path) -> None:
    """Pin the train1k ids of every task whose practice file is present and whose subset isn't pinned yet. Existing
    entries are never touched."""
    m = manifest()
    pinned = m.setdefault("train1k", {})
    m.setdefault("_train1k_comment", "Per task: the training subset split(task, 'train1k') returns: min(cap, "
                 "len(train)) positions sampled with random.Random(seed) from the train split, in file order.")
    added = []
    for task in TASKS:
        if task in pinned or task not in m["dev"] or not (Path(data_dir) / f"practice/{task}.jsonl").exists():
            continue
        items = read_jsonl(Path(data_dir) / f"practice/{task}.jsonl")
        dev = set(dev_positions(len(items), task))
        train = [r for i, r in enumerate(items) if i not in dev]
        ids = [train[i]["id"] for i in train1k_positions(len(train), task)]
        pinned[task] = {"items": len(ids), "cap": TRAIN1K[task][0], "seed": TRAIN1K[task][1],
                        "ids_sha256": ids_sha256(ids)}
        added.append(f"{task} ({len(ids)})")
    MANIFEST.write_text(json.dumps(m, indent=1) + "\n")
    print(f"pinned train1k for {len(added)} tasks: {', '.join(added) or 'none new'}")


if __name__ == "__main__":
    main()
