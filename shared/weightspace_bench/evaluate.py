"""Score any checkpoint on the shared held-out sets with the Astra protocol, on a Modal H100.

    cd shared
    uv run modal run -m weightspace_bench.evaluate --checkpoint base
    uv run modal run -m weightspace_bench.evaluate --checkpoint peft:weightspace-lora-runs/runs/<run>/trainer/checkpoint-2000
    uv run modal run -m weightspace_bench.evaluate --checkpoint full:weightspace-mezo-runs/<run>/step-0002000/model
    uv run modal run -m weightspace_bench.evaluate --checkpoint astra:/path/to/edits/<hash>/edited.safetensors
    options: --sets gsm8k,ifeval,smoltalk,concise (held-out; the default) or gsm8k_dev,ifeval_dev,concise_dev
             (validation, for tuning); groups: superglue (boolq,cb,copa,rte,wic,wsc), superglue_dev   --out <name>   --limit N (first N items; smoke tests only)

Generation follows astra_weight_edits/sandbox/lora_lab/fwd_server.py (sample, final_eval) and engines.py: the same
image pins (CUDA 13.0.3, vLLM 0.33.0, transformers <5.21, the IFEval grader commit), the model snapshot at the
protocol revision, the chat template with thinking off, one vLLM generate call per set with a per-(item, sample)
seed, and Astra's graders. Each set's records are paired with the base model's (same seeds) so every technique
reports the same "change vs base" number Astra reports.

Outputs: on the results volume, runs/<out>/<set>.jsonl.gz and runs/<out>/<set>.json; locally,
shared/results/<out>/<set>.json (summary, paired change vs base, protocol, data hash) and <set>.jsonl.gz.
The base model's full-set records are cached at base/<PROTOCOL_VERSION>/<set>.jsonl.gz and reused.
"""

import gzip
import hashlib
import json
import os
import re
import time
from pathlib import Path

import modal

from .checkpoints import RESULTS_VOLUME, VOLUMES, Checkpoint, check_local, parse
from .protocol import (ENGINE, EVAL_SETS, MAX_CONCISE_TOKENS, MODEL_ID, MODEL_REVISION, PROTOCOL_VERSION, SAMPLING,
                       VLLM_VERSION)

ROOT = Path(__file__).resolve().parents[1]
IFEVAL_GRADER = ("instruction_following_eval @ git+https://github.com/josejg/instruction_following_eval"
                 "@0c495b2f95155e8b10acb919ae283bfb4d5be6e2")

def _deploy_code_version() -> dict:
    """At deploy time: the git commit being deployed and whether the tree had uncommitted changes."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=ROOT).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


_VERSION = _deploy_code_version() if modal.is_local() else {}
app = modal.App("weightspace-bench-eval")
# Cost of an evaluation (validation counts toward a method's cost): the H100 worker below at Modal list prices
# (GPU + 4 CPU cores + 32 GiB), the same rates as the training workers.
USD_PER_SECOND = 0.001097 + 4 * 0.0000131 + 32 * 0.00000222
_CONTAINER_STARTED = time.time()  # module import in the container: the first call is charged its startup
_container_calls = 0
results_volume = modal.Volume.from_name(RESULTS_VOLUME, create_if_missing=True)
volumes = {f"/vol/{name}": modal.Volume.from_name(name, create_if_missing=True) for name in VOLUMES}
volumes[f"/vol/{RESULTS_VOLUME}"] = results_volume

# astra_weight_edits/sandbox/Dockerfile, GPU venv
image = (
    modal.Image.from_registry("nvidia/cuda:13.0.3-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git")
    .pip_install(f"vllm=={VLLM_VERSION}", "transformers>=5.16.1,<5.21", "safetensors", "numpy", "huggingface_hub",
                 "peft>=0.15", "nltk==3.10.4", "langdetect==1.0.9", "immutabledict", IFEVAL_GRADER)
    .run_commands(
        f"python -c \"from huggingface_hub import snapshot_download; snapshot_download('{MODEL_ID}', "
        f"revision='{MODEL_REVISION}', local_dir='/model')\" && rm -rf /model/.cache",
        "python -m nltk.downloader -d /opt/nltk_data punkt punkt_tab",
    )
    # in-process engine core (engines.load_vllm), offline like the sandbox
    .env({"NLTK_DATA": "/opt/nltk_data", "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "HF_HUB_OFFLINE": "1",
          "TRANSFORMERS_OFFLINE": "1", "WSB_CODE_COMMIT": _VERSION.get("commit", ""),
          "WSB_CODE_DIRTY": str(_VERSION.get("dirty", ""))})
    .add_local_file(str(ROOT / "data" / "manifest.json"), "/root/data/manifest.json")
    .add_local_dir(str(ROOT / "data" / "local" / "test"), "/root/data/local/test")
    .add_local_dir(str(ROOT / "data" / "local" / "practice"), "/root/data/local/practice")  # for the *_dev sets
    .add_local_python_source("weightspace_bench")
)


# --- runs in the container -----------------------------------------------------------------------------------------

def _peft_rank(path: str) -> int:
    config = json.loads((Path(path) / "adapter_config.json").read_text())
    base = config.get("base_model_name_or_path")
    if base and base != MODEL_ID:
        raise ValueError(f"adapter {path} was trained on {base!r}, not {MODEL_ID!r}")
    return int(config["r"])


def _load_full(llm, path: str) -> dict:
    """Swap a full checkpoint's weights (every tensor, any float dtype) into a running engine, so several full
    checkpoints share one engine startup. vLLM's loader casts to the engine dtype and fuses q/k/v and gate/up.
    Every engine parameter must be overwritten (so nothing carries over from the previous checkpoint); returns a
    fingerprint of the source weights for the result file."""
    import torch
    from safetensors.torch import load_file

    items = [(name, tensor) for f in sorted(Path(path).glob("*.safetensors")) for name, tensor in load_file(str(f)).items()]
    if not items:
        raise FileNotFoundError(f"no *.safetensors in {path}")

    def load(model):
        loaded = set(model.load_weights(iter(items)) or ())
        return sorted({name for name, _ in model.named_parameters()} - loaded)

    missing = llm.apply_model(load)[0]
    if [m for m in missing if "lm_head" not in m]:  # a tied lm_head is the embedding, which is loaded
        raise RuntimeError(f"{path}: these engine parameters were not overwritten: {missing[:10]}")
    llm.reset_prefix_cache()
    return {"source_tensors": len(items), "source_dtype": str(items[0][1].dtype),
            "source_l2": round(float(torch.sqrt(sum(t.double().pow(2).sum() for _, t in items))), 6),
            "engine_parameters_not_overwritten": missing}


def _engine(ckpt: Checkpoint, max_rank: int = 0):
    from vllm import LLM

    kwargs = dict(dtype=ENGINE["dtype"], gpu_memory_utilization=ENGINE["gpu_memory_utilization"],
                  max_model_len=ENGINE["max_model_len"], seed=ENGINE["seed"],
                  enable_prefix_caching=ENGINE["enable_prefix_caching"])
    if ckpt.kind == "full":  # the base engine; each full checkpoint's weights are swapped in by _load_full
        return LLM(model="/model", **kwargs)
    if ckpt.kind == "peft":
        rank = next(r for r in (8, 16, 32, 64, 128, 256, 320, 512) if r >= max_rank)
        return LLM(model="/model", enable_lora=True, max_lora_rank=rank, max_loras=1, max_cpu_loras=1, **kwargs)
    llm = LLM(model="/model", **kwargs)
    if ckpt.kind == "astra":
        from .checkpoints import load_astra_edit

        # engines.vllm_set_weights: copy the edited tensors into the engine; vLLM's loader fuses q/k/v, gate/up
        items = list(load_astra_edit(ckpt.remote_path).items())
        loaded = llm.apply_model(lambda model: model.load_weights(iter(items)))
        if items and not any(loaded):
            raise RuntimeError(f"vLLM loaded none of {[n for n, _ in items][:5]}")
        llm.reset_prefix_cache()
    return llm


def _items(set_name: str, limit: int | None) -> tuple[list[dict], str]:
    from . import data
    from .tasks import get_task

    card = EVAL_SETS[set_name]
    if card.dev:  # verified against the manifest's dev ids
        rows, data_sha = data.split(card.task, "dev"), data.manifest()["dev"][card.task]["ids_sha256"]
    else:  # fails unless the file's sha256 is Astra's
        rows, data_sha = data.load(f"test/{set_name}.jsonl"), data.manifest()["files"][f"test/{set_name}.jsonl"]["sha256"]
    rows = rows[:limit] if limit else rows
    task = get_task(card.task, MAX_CONCISE_TOKENS)
    # fwd_server.final_eval
    return [r | {"key": r["id"], "graded": True, "message": task.user_message(r)} for r in rows], data_sha


def _sample(llm, tok, set_name: str, items: list[dict], lora_request=None) -> list[dict]:
    """fwd_server.sample for one model: every item x sample in one generate call, seeded per (item, sample)."""
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt

    from .protocol import ENABLE_THINKING, stable_seed
    from .tasks import get_task

    card = EVAL_SETS[set_name]
    task = get_task(card.task, MAX_CONCISE_TOKENS)
    prompt_ids = {it["key"]: tok(tok.apply_chat_template([{"role": "user", "content": it["message"]}],
                                                         tokenize=False, add_generation_prompt=True,
                                                         enable_thinking=ENABLE_THINKING),
                                 add_special_tokens=False)["input_ids"] for it in items}
    jobs = [(it, s) for it in items for s in range(card.samples)]
    outs = llm.generate([TokensPrompt(prompt_token_ids=prompt_ids[it["key"]]) for it, _ in jobs],
                        [SamplingParams(**SAMPLING, max_tokens=card.max_tokens, seed=stable_seed(it["key"], s))
                         for it, s in jobs],
                        use_tqdm=True, lora_request=lora_request)
    records = []
    for (it, s), o in zip(jobs, outs, strict=True):
        out = o.outputs[0]
        finish, n_tokens = out.finish_reason or "stop", len(out.token_ids)
        rec = {"key": it["key"], "id": it["id"], "source": it.get("source"), "sample": s, "prompt": it["message"],
               "text": out.text, "n_tokens": n_tokens, "finish_reason": finish, "graded": True}
        rec |= task.grade(it, out.text, finish, n_tokens)
        rec |= {k: it[k] for k in ("answer", "aliases") if k in it}
        records.append(rec)
    return records


def _gz(records: list[dict]) -> bytes:
    return gzip.compress("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode(), 3)


def _ungz(blob: bytes) -> list[dict]:
    # split on "\n" only: str.splitlines() also splits on U+2028, U+0085, ..., which model text (written raw with
    # ensure_ascii=False) can contain inside a JSON string
    return [json.loads(line) for line in gzip.decompress(blob).decode().split("\n") if line.strip()]


@app.function(image=image, gpu="H100!", cpu=4, memory=32768, volumes=volumes, timeout=2 * 60 * 60,
              max_containers=8,  # GPU budget: at most 10 H100s in all; lower this to 3 while LoRA/MeZO train
              # vLLM's engine-core process outlives the call and keeps the GPU, so a warm container's next call
              # fails with "CUDA device busy". One call per container.
              single_use_containers=True)
def evaluate(specs: list[dict], sets: list[str], limit: int | None, outs: list[str]) -> dict:
    """Score one checkpoint, or several of one kind in one engine (PEFT: one LoRARequest each; full: weights swapped
    in turn), on each set: the engine starts once per call."""
    from transformers import AutoTokenizer

    global _container_calls
    clock = [_CONTAINER_STARTED if _container_calls == 0 else time.time()]  # charged from here to each set's end
    _container_calls += 1
    ckpts = [Checkpoint(**spec) for spec in specs]
    if len(ckpts) > 1 and (len({c.kind for c in ckpts}) > 1 or ckpts[0].kind not in ("peft", "full")):
        raise ValueError("several checkpoints in one call must all be peft adapters or all full checkpoints")
    for name in {c.volume for c in ckpts if c.volume}:  # a warm container must see checkpoints committed since
        volumes[f"/vol/{name}"].reload()
    tok = AutoTokenizer.from_pretrained("/model")
    max_rank = max(_peft_rank(c.remote_path) for c in ckpts) if ckpts[0].kind == "peft" else 0
    llm = _engine(ckpts[0], max_rank)
    results = {}
    for index, (ckpt, out) in enumerate(zip(ckpts, outs, strict=True)):
        lora_request = None
        weights = _load_full(llm, ckpt.remote_path) if ckpt.kind == "full" else None
        if ckpt.kind == "peft":
            from vllm.lora.request import LoRARequest

            lora_request = LoRARequest(f"adapter{index}", index + 1, ckpt.remote_path)
        results[out] = _score(llm, tok, ckpt, lora_request, sets, limit, out, clock, weights)
    return results


def _score(llm, tok, ckpt: Checkpoint, lora_request, sets: list[str], limit: int | None, out: str,
           clock: list[float] | None = None, weights: dict | None = None) -> dict:
    from .protocol import describe
    from .tasks import get_task, paired, summarize

    root = Path(f"/vol/{RESULTS_VOLUME}")
    run_dir = root / "runs" / out
    run_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for set_name in sets:
        items, data_sha = _items(set_name, limit)
        records = _sample(llm, tok, set_name, items, lora_request)
        task = get_task(EVAL_SETS[set_name].task, MAX_CONCISE_TOKENS)
        base_cache = root / "base" / PROTOCOL_VERSION / f"{set_name}.jsonl.gz"
        if ckpt.kind == "base" and not limit:
            base_cache.parent.mkdir(parents=True, exist_ok=True)
            base_cache.write_bytes(_gz(records))
        pair = None
        if ckpt.kind != "base" and base_cache.exists():
            keys = {it["key"] for it in items}
            # only the samples this card draws (a cache written under an older card may hold more)
            base = [r for r in _ungz(base_cache.read_bytes())
                    if r["key"] in keys and r["sample"] < EVAL_SETS[set_name].samples]
            pair = paired(task, base, records) | {"base": summarize(task, base)}
        result = {"set": set_name, "checkpoint": ckpt.label(), "protocol": describe(), "data_sha256": data_sha,
                  "items": len(items), "limit": limit, "summary": summarize(task, records), "paired_vs_base": pair,
                  **({"weights": weights} if weights else {}),
                  "code_version": {"commit": os.environ.get("WSB_CODE_COMMIT"), "dirty": os.environ.get("WSB_CODE_DIRTY")},
                  "gpu": __import__("torch").cuda.get_device_name()}
        if clock is not None:  # time since the previous set ended (the first set also carries container and engine
            now = time.time()  # startup); image pulls before Python starts aren't measured, so this slightly undercounts
            result["cost"] = {"seconds": round(now - clock[0], 1), "usd": round((now - clock[0]) * USD_PER_SECOND, 4),
                              "rate_usd_per_second": USD_PER_SECOND}
            clock[0] = now
        blob = _gz(records)
        (run_dir / f"{set_name}.jsonl.gz").write_bytes(blob)
        (run_dir / f"{set_name}.json").write_text(json.dumps(result, indent=1))
        results_volume.commit()
        print(json.dumps({"checkpoint": ckpt.label(), "set": set_name, "primary": task.primary,
                          "score": result["summary"].get(task.primary),
                          "delta_pp": (pair or {}).get(f"delta_{task.primary}")}), flush=True)
        results[set_name] = result | {"records_gz": blob}
    return results


# --- runs locally --------------------------------------------------------------------------------------------------

def _upload(ckpt: Checkpoint) -> Checkpoint:
    """Put a local checkpoint on the results volume (uploads/<kind>-<hash of path>) and point at it there."""
    from .checkpoints import astra_file

    local = Path(ckpt.path)
    name = f"uploads/{ckpt.kind}-{hashlib.sha1(str(local).encode()).hexdigest()[:10]}"
    with results_volume.batch_upload(force=True) as batch:
        if ckpt.kind == "astra":
            batch.put_file(str(astra_file(local)), f"{name}/edited.safetensors")
        else:
            batch.put_directory(str(local), name)
    print(f"uploaded {local} -> {RESULTS_VOLUME}/{name}")
    return Checkpoint(ckpt.kind, RESULTS_VOLUME, name)


@app.local_entrypoint()
def main(checkpoint: str = "base", sets: str = "gsm8k,ifeval,smoltalk,concise", out: str = "", limit: int = 0):
    from . import data
    from .tasks import get_task

    from .protocol import expand_sets, superglue_average

    try:
        set_names = expand_sets(sets)
    except ValueError as error:
        raise SystemExit(str(error))
    problems = data.verify(files=[f"practice/{EVAL_SETS[s].task}.jsonl" if EVAL_SETS[s].dev else f"test/{s}.jsonl"
                                  for s in set_names])
    if problems:
        raise SystemExit("data does not match Astra's:\n  " + "\n  ".join(problems))

    ckpts = []
    for spec in [c for c in checkpoint.split(",") if c]:  # several: comma-separated peft adapters, one engine
        ckpt = parse(spec)
        if ckpt.kind != "base" and ckpt.volume is None:
            check_local(ckpt)
            ckpt = _upload(ckpt)
        ckpts.append(ckpt)
    if len(ckpts) > 1 and (out or len({c.kind for c in ckpts}) > 1 or ckpts[0].kind not in ("peft", "full")):
        raise SystemExit("several checkpoints must all be peft:... or all full:..., and take no --out "
                         "(names come from paths)")
    outs = [out or (f"base-{PROTOCOL_VERSION}" if c.kind == "base"
                    else re.sub(r"[^A-Za-z0-9_.-]+", "_", c.label()).strip("_")) for c in ckpts]
    outs = [o + f"-limit{limit}" if limit else o for o in outs]

    all_results = evaluate.remote([vars(c) for c in ckpts], set_names, limit or None, outs)
    for out_name, results in all_results.items():
        local_dir = ROOT / "results" / out_name
        local_dir.mkdir(parents=True, exist_ok=True)
        print(out_name)
        for set_name, result in results.items():
            (local_dir / f"{set_name}.jsonl.gz").write_bytes(result.pop("records_gz"))
            (local_dir / f"{set_name}.json").write_text(json.dumps(result, indent=1))
            s, p = result["summary"], result["paired_vs_base"]
            primary = get_task(EVAL_SETS[set_name].task, MAX_CONCISE_TOKENS).primary
            line = f"  {set_name:11s} {primary} {100 * s[primary]:6.2f}%"
            if p:
                line += (f"   change vs base {p[f'delta_{primary}']:+.2f} ± "
                         f"{1.96 * p[f'delta_{primary}_se']:.2f} pp (95%)")
            print(line)
        scores = {n: r["summary"]["accuracy"] for n, r in results.items()}
        for dev in (False, True):
            if (avg := superglue_average(scores, dev)) is not None:
                print(f"  SuperGLUE{' dev' if dev else ''} macro average {100 * avg:6.2f}%")
        print(f"  wrote {local_dir}")
