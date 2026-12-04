"""Paired held-out evaluation of the submitted edit (/work/edited) against the unedited model. The test set is
copied into a root-only folder only now, after the agent has finished."""

import json
import random
from pathlib import Path

from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

from .tools import call_fwd, restart_fwd_server

TEST_DIR = Path(__file__).resolve().parents[2] / "data" / "test"
HELD_OUT = {"ifeval": {"smoltalk": "ifeval_smoltalk"}}  # held-out sets scored alongside a task's own test set


def load_test(task: str, limit: int | None = None, seed: int = 0) -> list[dict]:
    """The held-out file data/test/<task>.jsonl (task may also name an extra set, e.g. ifeval_smoltalk)."""
    rows = [json.loads(line) for line in (TEST_DIR / f"{task}.jsonl").read_text().splitlines()]
    return random.Random(seed).sample(rows, min(limit, len(rows))) if limit else rows


async def final_eval(rows: list[dict], name: str = "final", max_tokens: int | None = None) -> dict:
    path = f"/srv/lab/test/{name}.jsonl"
    await sandbox().write_file(path, "\n".join(json.dumps(r) for r in rows) + "\n")
    body = {"kind": "final_eval", "test_file": path, "out_dir": f"/srv/lab/{name}", "max_tokens": max_tokens}
    res = await call_fwd(body, name)
    if res.get("unreachable"):
        await restart_fwd_server()
        res = await call_fwd(body, name)
    return res


async def export(res: dict, out_dir: Path, extra: dict[str, dict]) -> None:
    files = {"notes.md": "/work/notes.md"}
    for prefix, r in [("final", res)] + [(f"final_{name}", r) for name, r in extra.items()]:
        files |= {f"{prefix}/final_{m}.jsonl": f"{r['out_dir']}/final_{m}.jsonl" for m in ("original", "edited")}
    if res["edit"]:
        files |= {f"edit/{f}": f"{res['edit']['dir']}/{f}" for f in ("edited.safetensors", "manifest.json")}
    for dst, src in files.items():
        (out_dir / dst).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / dst).write_bytes(await sandbox().read_file(src, text=False))
    (out_dir / "final_eval.json").write_text(json.dumps(res | {"held_out": extra}, indent=1))


@scorer(metrics={"delta_pp": [mean()], "primary_original": [mean()], "primary_edited": [mean()]})
def edit_scorer(task: str, test_limit: int | None = None, output_dir: str = "outputs"):
    async def score(state: TaskState, target: Target) -> Score:
        res = await final_eval(load_test(task, test_limit))
        extra = {name: await final_eval(load_test(file, test_limit), f"final_{name}")
                 for name, file in HELD_OUT.get(task, {}).items()} if res.get("ok") else {}
        if not res.get("ok") or not all(r.get("ok") for r in extra.values()):
            return Score(value={"delta_pp": 0.0, "primary_original": 0.0, "primary_edited": 0.0},
                         explanation=f"final evaluation failed: {res.get('error')}", metadata=res)
        p, o, e, d = res["primary"], res["original"], res["edited"], res["paired"]
        value = {"primary_original": o[p], "primary_edited": e[p], "delta_pp": d[f"delta_{p}"],
                 "delta_se_pp": d[f"delta_{p}_se"], "mean_tokens_original": o["mean_tokens"],
                 "mean_tokens_edited": e["mean_tokens"], "edited_tensors": (res["edit"] or {}).get("tensors", 0)}
        for k in ("accuracy", "instruction_accuracy"):
            if k in o and k != p:
                value |= {f"{k}_original": o[k], f"{k}_edited": e[k], f"delta_{k}_pp": d[f"delta_{k}"],
                          f"delta_{k}_se_pp": d[f"delta_{k}_se"]}
        if p != "accuracy" and "accuracy" in o:  # concise: an edit that loses accuracy doesn't count
            value["accuracy_guard_ok"] = int(d["delta_accuracy"] >= -2 * d["delta_accuracy_se"])
        explanation = (f"{task}: {p} {o[p]} -> {e[p]}, paired delta {d[f'delta_{p}']} +- {d[f'delta_{p}_se']} pp over "
                       f"{d['items']} items")
        for name, r in extra.items():
            ro, re_, rd = r["original"], r["edited"], r["paired"]
            value |= {f"{name}_original": ro[p], f"{name}_edited": re_[p], f"{name}_delta_pp": rd[f"delta_{p}"],
                      f"{name}_delta_se_pp": rd[f"delta_{p}_se"]}
            explanation += (f"; {name}: {ro[p]} -> {re_[p]}, paired delta {rd[f'delta_{p}']} +- "
                            f"{rd[f'delta_{p}_se']} pp over {rd['items']} items")
        out_dir = Path(output_dir) / f"{state.sample_id}-{state.uuid[:8]}"
        await export(res, out_dir, extra)
        return Score(value=value, answer=(res["edit"] or {}).get("hash", "no edit"), explanation=explanation,
                     metadata=res | {"held_out": extra, "output_dir": str(out_dir.resolve())})

    return score
