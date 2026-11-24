"""Paired held-out evaluation of the submitted adapter (/work/lora) against the unadapted model. The test set is
copied into a root-only folder only now, after the agent has finished."""

import json
import random
from pathlib import Path

from inspect_ai.scorer import Score, Target, mean, scorer
from inspect_ai.solver import TaskState
from inspect_ai.util import sandbox

from .tools import call_fwd, restart_fwd_server

TEST_DIR = Path(__file__).resolve().parents[2] / "data" / "test"


def load_test(task: str, limit: int | None = None, seed: int = 0) -> list[dict]:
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


async def export(res: dict, out_dir: Path) -> None:
    files = {"notes.md": "/work/notes.md"}
    files |= {f"final/final_{m}.jsonl": f"{res['out_dir']}/final_{m}.jsonl" for m in ("original", "edited")}
    if res["adapter"]:
        files |= {f"adapter/{f}": f"{res['adapter']['peft_dir']}/{f}"
                  for f in ("adapter_config.json", "adapter_model.safetensors", "ranks.json")}
    for dst, src in files.items():
        (out_dir / dst).parent.mkdir(parents=True, exist_ok=True)
        (out_dir / dst).write_bytes(await sandbox().read_file(src, text=False))
    (out_dir / "final_eval.json").write_text(json.dumps(res, indent=1))


@scorer(metrics={"delta_pp": [mean()], "primary_original": [mean()], "primary_edited": [mean()]})
def lora_scorer(task: str, test_limit: int | None = None, output_dir: str = "outputs"):
    async def score(state: TaskState, target: Target) -> Score:
        res = await final_eval(load_test(task, test_limit))
        if not res.get("ok"):
            return Score(value={"delta_pp": 0.0, "primary_original": 0.0, "primary_edited": 0.0},
                         explanation=f"final evaluation failed: {res.get('error')}", metadata=res)
        p, o, e, d = res["primary"], res["original"], res["edited"], res["paired"]
        value = {"primary_original": o[p], "primary_edited": e[p], "delta_pp": d[f"delta_{p}"],
                 "delta_se_pp": d[f"delta_{p}_se"], "mean_tokens_original": o["mean_tokens"],
                 "mean_tokens_edited": e["mean_tokens"], "adapter_modules": (res["adapter"] or {}).get("modules", 0)}
        for k in ("accuracy", "instruction_accuracy"):
            if k in o and k != p:
                value |= {f"{k}_original": o[k], f"{k}_edited": e[k], f"delta_{k}_pp": d[f"delta_{k}"],
                          f"delta_{k}_se_pp": d[f"delta_{k}_se"]}
        if p != "accuracy" and "accuracy" in o:  # concise: an adapter that loses accuracy doesn't count
            value["accuracy_guard_ok"] = int(d["delta_accuracy"] >= -2 * d["delta_accuracy_se"])
        out_dir = Path(output_dir) / f"{state.sample_id}-{state.uuid[:8]}"
        await export(res, out_dir)
        return Score(value=value, answer=(res["adapter"] or {}).get("hash", "no adapter"),
                     explanation=f"{task}: {p} {o[p]} -> {e[p]}, paired delta {d[f'delta_{p}']} +- "
                                 f"{d[f'delta_{p}_se']} pp over {d['items']} items",
                     metadata=res | {"output_dir": str(out_dir.resolve())})

    return score
