"""Forward-pass server (root, GPU), implementing MIT exp8's forward-pass tool: "edited" runs the model with the
agent's edited tensors from /work/edited. Serves one request at a time on a root-only unix socket; the agent reaches it
only through the budgeted tool."""

import argparse
import hashlib
import json
import os
import pwd
import shutil
import socket
import time
import traceback
from dataclasses import dataclass, field

import numpy as np
import torch
from safetensors import safe_open

from . import edits, engines
from .ipc import recv_msg, send_msg
from .profiles import PROFILES, Profile
from .tasks import Task, get_task, paired, read_jsonl, summarize, write_jsonl

GEN_MAX, GEN_MAX_BOTH = 512, 512  # per model; MIT had 256 per model with "both", which bound our first run
LIST_FIELDS = ("problems", "prompts", "texts", "chats")
MAX_LIST_FILE_BYTES = 64 * 2**20
TF_MAX_TEXTS, TF_TOTAL_TOKENS = 1024, 524_288
ACT_MAX_ANSWER_TOKENS = 8192
ATTN_MAX_TEXTS, ATTN_MAX_TOKENS = 2, 2048
MAX_PASS_BYTES = 6 * 10**9
PLACEHOLDER = "<<<USER_MESSAGE>>>"
SOCKET = "/srv/lab/fwd.sock"


class RequestError(ValueError):
    """A request the agent should fix; not counted against the budget."""


@dataclass
class Edit:
    hash: str
    tensors: dict[str, np.ndarray]  # name -> new value (float32 holding bfloat16 values)
    info: dict


@dataclass
class Lab:
    task: Task
    profile: Profile
    model_dir: str
    work: str
    srv: str
    practice: dict[str, dict]
    tok: object
    hf: engines.HF
    llm: object | None  # None with backend="hf"
    agent: tuple[int, int] | None  # uid, gid that owns files written to /work
    tensor_files: dict[str, str] = field(default_factory=dict)
    vllm_edit: Edit | None = None  # what the vLLM engine is running now (None = the original weights)


def init_lab(args) -> Lab:
    from transformers import AutoTokenizer

    profile = PROFILES[args.profile]
    task = get_task(args.task, args.max_concise_tokens)
    llm = (engines.load_vllm(args.model, profile.dtype, args.gpu_memory_utilization, profile.max_model_len)
           if args.backend == "vllm" else None)
    try:
        pw = pwd.getpwnam(args.agent_user)
        agent = (pw.pw_uid, pw.pw_gid)
    except KeyError:
        agent = None
    lab = Lab(task=task, profile=profile, model_dir=args.model, work=args.work, srv=args.srv,
              practice={r["id"]: r for r in read_jsonl(os.path.join(args.practice, task.practice_file))},
              tok=AutoTokenizer.from_pretrained(args.model), hf=engines.load_hf(args.model, profile.dtype), llm=llm,
              agent=agent, tensor_files=tensor_files(args.model))
    write_for_agent(lab, os.path.join(lab.work, "eval_prompt_format.txt"),
                    render(lab, [{"role": "user", "content": PLACEHOLDER}]))
    return lab


def render(lab: Lab, messages: list[dict], generation_prompt: bool = True, thinking: bool | None = None) -> str:
    return lab.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generation_prompt,
                                       enable_thinking=lab.profile.thinking if thinking is None else thinking)


def encode(lab: Lab, text: str) -> list[int]:
    return lab.tok(text, add_special_tokens=False)["input_ids"]


def give_to_agent(lab: Lab, path: str) -> None:
    if lab.agent is None:
        return
    paths = [path] + [os.path.join(root, f) for root, dirs, files in os.walk(path) for f in dirs + files]
    for p in paths:
        os.chown(p, *lab.agent)


def write_for_agent(lab: Lab, path: str, text: str) -> None:
    with open(path, "w") as f:
        f.write(text)
    give_to_agent(lab, path)


def stable_seed(key: str, sample: int, offset: int = 0) -> int:
    text = f"{key}/{sample}" if not offset else f"{key}/{sample}/{offset}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def tensor_files(model_dir: str) -> dict[str, str]:
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.exists(index):
        with open(index) as f:
            return {k: os.path.join(model_dir, v) for k, v in json.load(f)["weight_map"].items()}
    path = os.path.join(model_dir, "model.safetensors")
    with safe_open(path, framework="pt") as f:
        return dict.fromkeys(f.keys(), path)


def original(lab: Lab, name: str) -> torch.Tensor | None:
    if name not in lab.tensor_files:
        return None
    with safe_open(lab.tensor_files[name], framework="pt") as f:
        return f.get_tensor(name)


def original_np(lab: Lab, name: str) -> np.ndarray | None:
    t = original(lab, name)
    return None if t is None else t.float().numpy()


def make_edit(lab: Lab, tensors: dict[str, np.ndarray], name: str | None = None) -> Edit:
    return Edit(name or edits.content_hash(tensors), tensors, edits.summary(tensors, lambda n: original_np(lab, n)))


def snapshot_edit(lab: Lab) -> Edit | None:
    try:
        tensors = edits.read_dir(os.path.join(lab.work, "edited"), lambda n: original_np(lab, n))
    except edits.EditError as ex:
        raise RequestError(f"your edit in /work/edited is invalid: {ex}") from ex
    return make_edit(lab, tensors) if tensors else None


def edit_info(e: Edit, full: bool = False) -> dict:
    if full or e.info["tensors"] <= 12:
        return {"hash": e.hash} | e.info
    return {"hash": e.hash, "tensors": e.info["tensors"], "changed_entries": e.info["changed_entries"]}


def use_vllm_weights(lab: Lab, edit: Edit | None) -> None:
    """Put `edit` (None = the original weights) into the vLLM engine, restoring what the previous edit changed."""
    have = lab.vllm_edit
    if (have.hash if have else None) == (edit.hash if edit else None):
        return
    want = edit.tensors if edit else {}
    touched = set(have.tensors if have else ()) | set(want)
    dtype = engines.DTYPES[lab.profile.dtype]
    updates = {n: original(lab, n) for n in sorted(touched - set(want))}
    updates |= {n: torch.from_numpy(v).to(dtype) for n, v in want.items()}
    try:
        engines.vllm_set_weights(lab.llm, updates)
    except Exception:
        engines.vllm_set_weights(lab.llm, {n: original(lab, n) for n in sorted(touched)})
        lab.vllm_edit = None
        raise
    lab.vllm_edit = edit


def variants(model: str, edit: Edit | None) -> list[tuple[str, Edit | None]]:
    if model not in ("original", "edited", "both"):
        raise RequestError('"model" must be "original", "edited" or "both"')
    if model != "original" and edit is None:
        raise RequestError('no edit is saved yet (use save_edit in the kernel); "model": "original" runs the '
                           "unedited weights")
    return {"original": [("original", None)], "edited": [("edited", edit)],
            "both": [("original", None), ("edited", edit)]}[model]


def layer_list(spec, n: int, what: str) -> list[int]:
    if not spec:
        return []
    if spec == "all":
        return list(range(n))
    if not isinstance(spec, list) or not all(isinstance(x, int) and 0 <= x < n for x in spec):
        raise RequestError(f'{what} must be "all" or a list of integers in 0..{n - 1}')
    return sorted(set(spec))


def inline_list_files(lab: Lab, req: dict) -> dict:
    """Replace "<field>_file": "/work/....json" (a JSON list written by the agent) with "<field>": [...]."""
    req = dict(req)
    for name in LIST_FIELDS:
        key = f"{name}_file"
        if key not in req:
            continue
        if name in req:
            raise RequestError(f'give "{name}" or "{key}", not both')
        path = os.path.realpath(str(req.pop(key)))
        if not path.startswith(os.path.realpath(lab.work) + os.sep) or not os.path.isfile(path):
            raise RequestError(f'"{key}" must name an existing file under /work')
        st = os.stat(path)
        if lab.agent and st.st_uid != lab.agent[0]:
            raise RequestError(f'"{key}" must be a file you wrote under /work')
        if st.st_size > MAX_LIST_FILE_BYTES:
            raise RequestError(f'"{key}" is larger than {MAX_LIST_FILE_BYTES >> 20} MB')
        try:
            with open(path) as f:
                req[name] = json.load(f)
        except ValueError as ex:
            raise RequestError(f'"{key}" is not valid JSON: {ex}') from ex
        if not isinstance(req[name], list):
            raise RequestError(f'"{key}" must contain a JSON list')
    return req


def check_fields(req: dict, allowed: set[str]) -> None:
    extra = set(req) - allowed
    if extra:
        raise RequestError(f"unknown fields {sorted(extra)}; allowed: {sorted(allowed)}")


def request_items(lab: Lab, req: dict) -> list[dict]:
    problems, prompts = req.get("problems") or [], req.get("prompts") or []
    if not isinstance(problems, list) or not isinstance(prompts, list):
        raise RequestError('"problems" and "prompts" must be lists')
    unknown = [p for p in problems if p not in lab.practice]
    if unknown:
        raise RequestError(f"unknown practice ids: {unknown[:10]}")
    if len(set(problems)) != len(problems):
        raise RequestError("duplicate practice ids (use n for several samples per item)")
    if not all(isinstance(p, str) and p for p in prompts):
        raise RequestError('"prompts" must be non-empty strings')
    items = [lab.practice[p] | {"key": p, "graded": True, "message": lab.task.user_message(lab.practice[p])}
             for p in problems]
    items += [{"id": None, "source": "custom_prompt", "key": "prompt:" + hashlib.sha1(p.encode()).hexdigest()[:12],
               "graded": False, "message": p} for p in prompts]
    if not items:
        raise RequestError('give "problems" (practice ids) and/or "prompts"')
    return items


def generate(lab: Lab, prompts: list[list[int]], seeds: list[int], max_tokens: int, edit: Edit | None) -> list[dict]:
    if lab.llm is not None:
        use_vllm_weights(lab, edit)
        return engines.vllm_generate(lab.llm, prompts, seeds, max_tokens, lab.profile.sampling)
    with engines.hf_weights(lab.hf, edit.tensors if edit else None):
        return engines.hf_generate(lab.hf, lab.tok, prompts, seeds, max_tokens, lab.profile.sampling)


def sample(lab: Lab, items: list[dict], n: int, max_tokens: int, runs: list[tuple[str, Edit | None]],
           seed: int = 0):
    """Generate n answers per item for each (name, edit), with the same per-item seeds; returns {name: records}."""
    prompt_ids = {it["key"]: encode(lab, render(lab, [{"role": "user", "content": it["message"]}])) for it in items}
    jobs = [(it, s) for it in items for s in range(n)]
    prompts = [prompt_ids[it["key"]] for it, _ in jobs]
    seeds = [stable_seed(it["key"], s, seed) for it, s in jobs]
    records = {}
    for name, edit in runs:
        records[name] = []
        for (it, s), out in zip(jobs, generate(lab, prompts, seeds, max_tokens, edit)):
            n_tokens = len(out["token_ids"])
            rec = {"key": it["key"], "id": it["id"], "source": it.get("source"), "sample": s, "model": name,
                   "prompt": it["message"], "text": out["text"], "n_tokens": n_tokens,
                   "finish_reason": out["finish_reason"], "graded": it["graded"]}
            if it["graded"]:
                rec |= lab.task.grade(it, out["text"], out["finish_reason"], n_tokens)
                rec |= {k: it[k] for k in ("answer", "aliases") if k in it}
            rec["_ids"] = (prompt_ids[it["key"]], out["token_ids"])
            records[name].append(rec)
    return records


def public(records: list[dict]) -> list[dict]:
    return [{k: v for k, v in r.items() if not k.startswith("_")} for r in records]


def generate_pass(lab: Lab, req: dict, k: int) -> dict:
    req = inline_list_files(lab, req)
    check_fields(req, {"type", "model", "problems", "prompts", "n", "max_tokens", "activations", "seed"})
    model = req.get("model", "original")
    runs = variants(model, snapshot_edit(lab) if model in ("edited", "both") else None)
    items = request_items(lab, req)
    n, max_tokens = req.get("n", 1), req.get("max_tokens", lab.task.max_tokens)
    if not isinstance(n, int) or n < 1:
        raise RequestError('"n" must be a positive integer')
    seed = req.get("seed", 0)
    if not isinstance(seed, int) or seed < 0:
        raise RequestError('"seed" must be a non-negative integer')
    cap = GEN_MAX_BOTH if len(runs) == 2 else GEN_MAX
    if len(items) * n > cap:
        raise RequestError(f"items x n = {len(items) * n} exceeds {cap} generations per model")
    if not isinstance(max_tokens, int) or not 1 <= max_tokens <= lab.task.max_tokens:
        raise RequestError(f'"max_tokens" must be an integer in 1..{lab.task.max_tokens}')
    acts = req.get("activations")
    if acts is not None and (not isinstance(acts, dict) or set(acts) - {"layers", "mlp"}):
        raise RequestError('"activations" must look like {"layers": [...], "mlp": true}')
    hidden = layer_list((acts or {}).get("layers", "all" if acts else None), lab.hf.n_layers + 1,
                        "activations.layers")

    records = sample(lab, items, n, max_tokens, runs, seed)
    out = {"ok": True, "type": "generate", "model": model, "generations": sum(map(len, records.values())),
           "files": {}}
    for name, recs in records.items():
        path = os.path.join(lab.work, f"gen_{k}.jsonl" if len(runs) == 1 else f"gen_{k}_{name}.jsonl")
        write_jsonl(path, public(recs))
        give_to_agent(lab, path)
        out["files"][name] = path
    if len(runs) == 1:
        out |= summarize(lab.task, records[model])
    else:
        out |= {"original": summarize(lab.task, records["original"]),
                "edited": summarize(lab.task, records["edited"]),
                "paired": paired(lab.task, records["original"], records["edited"])}
    if runs[-1][1]:
        out["edit"] = edit_info(runs[-1][1])
    if hidden:
        mlp = [h - 1 for h in hidden if h >= 1] if acts.get("mlp") else []
        out["activations"] = generation_activations(lab, records, runs, hidden, mlp, k)
    return out


def generation_activations(lab: Lab, records: dict, runs: list, hidden: list[int], mlp: list[int], k: int) -> dict:
    """Residual stream (and down_proj inputs) at the last prompt token and averaged over the first 8,192 answer
    tokens of every generated answer (MIT exp8 semantics)."""
    base = os.path.join(lab.work, f"gen_{k}_acts")
    info = {"dir": base + "/", "layers": hidden, "mlp_layers": mlp, "files": {}}
    for name, edit in runs:
        d = base if len(runs) == 1 else os.path.join(base, name)
        os.makedirs(d, exist_ok=True)
        recs = records[name]
        arrays = {"hidden_last_prompt": np.zeros((len(recs), len(hidden), lab.hf.hidden), np.float32),
                  "hidden_mean_answer": np.zeros((len(recs), len(hidden), lab.hf.hidden), np.float32)}
        if mlp:
            arrays |= {"mlp_last_prompt": np.zeros((len(recs), len(mlp), lab.hf.intermediate), np.float32),
                       "mlp_mean_answer": np.zeros((len(recs), len(mlp), lab.hf.intermediate), np.float32)}
        seqs = [p + g[:ACT_MAX_ANSWER_TOKENS] for p, g in (r["_ids"] for r in recs)]
        with engines.hf_weights(lab.hf, edit.tensors if edit else None):
            for i, res in engines.capture(lab.hf, seqs, hidden, mlp):
                p = len(recs[i]["_ids"][0])
                for key, src in (("hidden", "hidden"), ("mlp", "mlp")):
                    if src in res:
                        arrays[f"{key}_last_prompt"][i] = res[src][p - 1]
                        if len(seqs[i]) > p:
                            arrays[f"{key}_mean_answer"][i] = res[src][p:].astype(np.float32).mean(0)
        for key, a in arrays.items():
            np.save(os.path.join(d, f"{key}.npy"), a)
        rows = [{"row": i, "id": r["id"], "key": r["key"], "sample": r["sample"], "correct": r.get("correct"),
                 "n_tokens": r["n_tokens"]} for i, r in enumerate(recs)]
        with open(os.path.join(d, "index.json"), "w") as f:
            json.dump({"layers": hidden, "mlp_layers": mlp, "rows": rows}, f)
        info["files"][name] = {key: list(a.shape) for key, a in arrays.items()}
    give_to_agent(lab, base)
    return info


def teacher_forced_pass(lab: Lab, req: dict, k: int) -> dict:
    req = inline_list_files(lab, req)
    check_fields(req, {"type", "model", "texts", "chats", "enable_thinking", "return"})
    model = req.get("model", "original")
    if model not in ("original", "edited"):
        raise RequestError('"model" must be "original" or "edited" for teacher_forced passes')
    edit = snapshot_edit(lab) if model == "edited" else None
    variants(model, edit)
    if ("texts" in req) == ("chats" in req):
        raise RequestError('give exactly one of "texts" or "chats"')
    if "texts" in req:
        texts = req["texts"]
        if not isinstance(texts, list) or not all(isinstance(t, str) and t for t in texts):
            raise RequestError('"texts" must be a list of non-empty strings')
    else:
        if not isinstance(req["chats"], list) or not all(isinstance(c, list) and c for c in req["chats"]):
            raise RequestError('"chats" must be a list of non-empty message lists')
        try:
            texts = [render(lab, c, False, bool(req.get("enable_thinking"))) for c in req["chats"]]
        except Exception as ex:
            raise RequestError(f"could not render chats: {ex}") from ex
    if len(texts) > TF_MAX_TEXTS:
        raise RequestError(f"at most {TF_MAX_TEXTS} texts per pass")
    seqs = [encode(lab, t) for t in texts]
    lengths = [len(s) for s in seqs]
    total = sum(lengths)
    if max(lengths) > lab.profile.max_model_len or total > TF_TOTAL_TOKENS:
        raise RequestError(f"texts must have at most {lab.profile.max_model_len} tokens each and "
                           f"{TF_TOTAL_TOKENS} in total (got max {max(lengths)}, total {total})")
    ret = req.get("return") or {}
    if not isinstance(ret, dict) or set(ret) - {"token_logprobs", "topk", "hidden_states", "mlp_act", "attn_layers"}:
        raise RequestError('"return" may contain token_logprobs, topk, hidden_states, mlp_act, attn_layers')
    topk = ret.get("topk") or 0
    if not isinstance(topk, int) or not 0 <= topk <= 50:
        raise RequestError('"topk" must be an integer in 0..50')
    hidden = layer_list(ret.get("hidden_states"), lab.hf.n_layers + 1, "hidden_states")
    mlp = layer_list(ret.get("mlp_act"), lab.hf.n_layers, "mlp_act")
    attn = layer_list(ret.get("attn_layers"), lab.hf.n_layers, "attn_layers")
    if attn and (len(seqs) > ATTN_MAX_TEXTS or max(lengths) > ATTN_MAX_TOKENS):
        raise RequestError(f"attn_layers needs at most {ATTN_MAX_TEXTS} texts of at most {ATTN_MAX_TOKENS} tokens")
    logprobs = bool(ret.get("token_logprobs"))
    size = total * (2 * len(hidden) * lab.hf.hidden + 2 * len(mlp) * lab.hf.intermediate + 8 * topk + 4)
    size += sum(len(attn) * 16 * n * n * 4 for n in lengths) if attn else 0
    if size > MAX_PASS_BYTES:
        raise RequestError(f"this pass would write {size / 1e9:.1f} GB (limit {MAX_PASS_BYTES / 1e9:.0f} GB)")

    d = os.path.join(lab.work, f"fwd_{k}")
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    offsets = np.concatenate([[0], np.cumsum(lengths)])
    np.save(os.path.join(d, "offsets.npy"), offsets)
    np.save(os.path.join(d, "tokens.npy"), np.concatenate([np.array(s, np.int32) for s in seqs]))
    specs = {"hidden": ("hidden_states", np.float16, (len(hidden), lab.hf.hidden), bool(hidden)),
             "mlp": ("mlp_act", np.float16, (len(mlp), lab.hf.intermediate), bool(mlp)),
             "logprob": ("token_logprobs", np.float32, (), logprobs),
             "topk_ids": ("topk_ids", np.int32, (topk,), topk > 0),
             "topk_logprobs": ("topk_logprobs", np.float32, (topk,), topk > 0)}
    arrays = {key: np.lib.format.open_memmap(os.path.join(d, f"{fn}.npy"), "w+", dt, (total, *shape))
              for key, (fn, dt, shape, wanted) in specs.items() if wanted}
    attn_files = []
    with engines.hf_weights(lab.hf, edit.tensors if edit else None):
        if arrays:
            for i, res in engines.capture(lab.hf, seqs, hidden, mlp, logprobs, topk):
                for key, a in res.items():
                    arrays[key][offsets[i] : offsets[i + 1]] = a
        for j, s in enumerate(seqs if attn else []):
            for layer, a in engines.attention(lab.hf, s, attn).items():
                attn_files.append(f"attn_text{j}_layer{layer}.npy")
                np.save(os.path.join(d, attn_files[-1]), a)
    for a in arrays.values():
        a.flush()
    meta = {"model": model, "texts": len(seqs), "total_tokens": total,
            "layout": "flat over the tokens of all texts; text j is rows offsets[j]:offsets[j+1]",
            "hidden_states_layers": hidden, "mlp_act_layers": mlp, "attn_files": attn_files,
            "edit": edit.hash if edit else None}
    with open(os.path.join(d, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    give_to_agent(lab, d)
    out = {"ok": True, "type": "teacher_forced", "model": model, "dir": d + "/", "texts": len(seqs),
           "total_tokens": total, "files": sorted(os.listdir(d))}
    if logprobs:
        out["mean_token_logprob"] = round(float(np.nanmean(arrays["logprob"])), 4)
    if edit:
        out["edit"] = edit_info(edit)
    return out


def final_eval(lab: Lab, body: dict) -> dict:
    """Paired original-vs-edited evaluation on a held-out file (scorer only); exports the submitted edit."""
    items = [r | {"key": r["id"], "graded": True, "message": lab.task.user_message(r)}
             for r in read_jsonl(body["test_file"])]
    errors: list[str] = []  # an invalid file left at the end is skipped, not allowed to sink the evaluation
    tensors = edits.read_dir(os.path.join(lab.work, "edited"), lambda n: original_np(lab, n), errors)
    edit = make_edit(lab, tensors) if tensors else None
    runs = [("original", None)] + ([("edited", edit)] if edit else [])
    records = sample(lab, items, body.get("n") or lab.task.test_samples, body.get("max_tokens") or lab.task.max_tokens,
                     runs)
    records.setdefault("edited", [r | {"model": "edited"} for r in records["original"]])
    out_dir = body["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    for name, recs in records.items():
        write_jsonl(os.path.join(out_dir, f"final_{name}.jsonl"), public(recs))
    exported = None
    if edit:
        exported = edits.export(edit.tensors, edit_info(edit, full=True), os.path.join(lab.srv, "edits", edit.hash))
    return {"ok": True, "task": lab.task.name, "primary": lab.task.primary, "items": len(items),
            "original": summarize(lab.task, records["original"]), "edited": summarize(lab.task, records["edited"]),
            "paired": paired(lab.task, records["original"], records["edited"]), "out_dir": out_dir,
            "edit": edit_info(edit, full=True) | {"dir": exported} if edit else None, "skipped_edit_files": errors}


SELFTEST_TENSORS = ("model.layers.0.self_attn.q_proj.weight", "model.layers.1.self_attn.k_proj.weight",
                    "model.layers.{last}.self_attn.v_proj.weight", "model.layers.{mid}.self_attn.o_proj.weight",
                    "model.layers.{mid}.mlp.gate_proj.weight", "model.layers.0.mlp.up_proj.weight",
                    "model.layers.{last}.mlp.down_proj.weight", "model.layers.{mid}.input_layernorm.weight",
                    "model.layers.1.self_attn.q_norm.weight")


def selftest(lab: Lab, body: dict) -> dict:
    """Validation only: an edit means the same in vLLM and transformers (including vLLM's fused q/k/v and gate/up
    layers), an unchanged tensor changes nothing, and the original weights come back exactly after an edit."""
    rng = np.random.default_rng(0)
    L = lab.profile.n_layers
    names = [t.format(mid=L // 2, last=L - 1) for t in SELFTEST_TENSORS]
    rand, same = {}, {}
    for name in names:
        w = original_np(lab, name)
        noise = rng.standard_normal(w.shape).astype(np.float32)
        rand[name] = edits.to_bf16(w + body.get("scale", 0.3) * np.linalg.norm(w) / np.linalg.norm(noise) * noise)
        same[name] = w
    e_rand, e_same = make_edit(lab, rand, "selftest_rand"), make_edit(lab, same, "selftest_same")
    items = [r | {"key": r["id"], "graded": True, "message": lab.task.user_message(r)}
             for r in list(lab.practice.values())[: body.get("items", 16)]]
    seqs = [encode(lab, render(lab, [{"role": "user", "content": it["message"]}]) + str(it.get("solution") or
                                                                                         it.get("answer") or "OK"))
            for it in items[:4]]

    def hf_logprobs(edit):
        with engines.hf_weights(lab.hf, edit.tensors if edit else None):
            got = dict(engines.capture(lab.hf, seqs, [], [], logprobs=True))
        return np.concatenate([got[i]["logprob"][1:] for i in range(len(seqs))])

    def mad(a, b):
        return float(np.nanmean(np.abs(a - b)))

    out = {"ok": True, "tensors": names}
    hf_base, hf_rand, hf_same = hf_logprobs(None), hf_logprobs(e_rand), hf_logprobs(e_same)
    out |= {"hf_edit_mean_abs_logprob_change": mad(hf_rand, hf_base),
            "hf_unchanged_edit_mean_abs_logprob_change": mad(hf_same, hf_base),
            "hf_restored_mean_abs_diff": mad(hf_logprobs(None), hf_base)}
    if lab.llm is not None:
        def vllm_logprobs(edit):
            use_vllm_weights(lab, edit)
            return np.concatenate([np.array(r[1:], np.float64) for r in engines.vllm_prompt_logprobs(lab.llm, seqs)])

        v_base, v_rand, v_same = vllm_logprobs(None), vllm_logprobs(e_rand), vllm_logprobs(e_same)
        out |= {"vllm_vs_hf_base_mean_abs_diff": mad(v_base, hf_base),
                "vllm_vs_hf_edit_mean_abs_diff": mad(v_rand, hf_rand),
                "vllm_edit_mean_abs_logprob_change": mad(v_rand, v_base),
                "vllm_unchanged_edit_mean_abs_logprob_change": mad(v_same, v_base),
                "vllm_restored_mean_abs_diff": mad(vllm_logprobs(None), v_base),
                "tokens_compared": int(v_base.size)}
    recs = sample(lab, items, 1, body.get("max_tokens", 256),
                  [("original", None), ("same", e_same), ("rand", e_rand), ("original_again", None)])
    share = lambda a, b: float(np.mean([x["text"] == y["text"] for x, y in zip(recs[a], recs[b])]))  # noqa: E731
    return out | {"identical_text_share_unchanged_edit": share("original", "same"),
                  "identical_text_share_random_edit": share("original", "rand"),
                  "identical_text_share_after_restore": share("original", "original_again")}


def handle(lab: Lab, body: dict) -> dict:
    t0 = time.time()
    try:
        kind = body.get("kind")
        if kind == "ping":
            return {"ok": True}
        if kind == "final_eval":
            out = final_eval(lab, body)
        elif kind == "selftest":
            out = selftest(lab, body)
        elif kind == "pass":
            req = body.get("request")
            if not isinstance(req, dict) or req.get("type") not in ("generate", "teacher_forced"):
                raise RequestError('the request must be a JSON object with "type": "generate" or "teacher_forced"')
            out = (generate_pass if req["type"] == "generate" else teacher_forced_pass)(lab, req, body["k"])
        else:
            raise RequestError(f"unknown kind {kind!r}")
    except RequestError as ex:
        out = {"ok": False, "error": str(ex)}
    except Exception as ex:  # noqa: BLE001 - reported to the caller, which does not count the pass
        out = {"ok": False, "error": f"{type(ex).__name__}: {ex}", "traceback": traceback.format_exc()[-4000:]}
    return out | {"s": round(time.time() - t0, 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--profile", default="qwen3_0p6b")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--model", default="/model")
    ap.add_argument("--practice", default="/practice")
    ap.add_argument("--work", default="/work")
    ap.add_argument("--srv", default="/srv/lab")
    ap.add_argument("--socket", default=SOCKET)
    ap.add_argument("--agent-user", default="agent")
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    ap.add_argument("--max-concise-tokens", type=int, default=32)
    args = ap.parse_args()
    lab = init_lab(args)
    if os.path.exists(args.socket):
        os.remove(args.socket)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(args.socket)
    os.chmod(args.socket, 0o600)
    srv.listen()
    print("forward server ready", flush=True)
    while True:
        conn, _ = srv.accept()
        with conn:
            body = recv_msg(conn)
            out = handle(lab, body)
            send_msg(conn, out)
        if body.get("kind") != "ping":
            with open(os.path.join(lab.srv, "passes.jsonl"), "a") as f:
                f.write(json.dumps({"t": time.time(), "body": body, "result": out}, default=str)[:200_000] + "\n")


if __name__ == "__main__":
    main()
