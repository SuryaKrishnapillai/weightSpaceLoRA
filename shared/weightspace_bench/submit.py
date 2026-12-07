"""Run the evaluator server-side, without a local client attached: nothing local can cancel it.

    uv run modal deploy -m weightspace_bench.evaluate          # once, and after changing the evaluator
    uv run python -m weightspace_bench.submit --sets ifeval_dev --checkpoint peft:<vol>/<path>,peft:<vol>/<path>
    uv run python -m weightspace_bench.submit --fetch <out name> [<out name> ...]   # when it has finished

`modal run -m weightspace_bench.evaluate` is simpler but ties the job to the local client: if that process is
interrupted or disconnects, Modal cancels the job. A spawned call on the deployed app runs to completion (or the
function's 2-hour timeout) regardless; results land on the weightspace-eval-results volume under runs/<out>/, and
--fetch copies them to shared/results/<out>/.
"""

import argparse
import re
from pathlib import Path

from .checkpoints import RESULTS_VOLUME, check_local, parse
from .protocol import PROTOCOL_VERSION, expand_sets

ROOT = Path(__file__).resolve().parents[1]


def out_name(ckpt) -> str:
    """The same run name the evaluate entrypoint uses."""
    return f"base-{PROTOCOL_VERSION}" if ckpt.kind == "base" else re.sub(r"[^A-Za-z0-9_.-]+", "_",
                                                                         ckpt.label()).strip("_")


def fetch(outs: list[str], sets: list[str]) -> None:
    import json
    import modal

    from .protocol import superglue_average

    results_volume = modal.Volume.from_name(RESULTS_VOLUME)
    for out in outs:
        for set_name in sets:
            for suffix in (".json", ".jsonl.gz"):
                local = ROOT / "results" / out / f"{set_name}{suffix}"
                local.parent.mkdir(parents=True, exist_ok=True)
                remote = f"runs/{out}/{set_name}{suffix}"
                try:
                    local.write_bytes(b"".join(results_volume.read_file(remote)))
                except modal.exception.NotFoundError:
                    print(f"missing {out}/{set_name}{suffix}")
                else:
                    print(f"ok      {out}/{set_name}{suffix}")
        scores = {}
        for set_name in sets:
            path = ROOT / "results" / out / f"{set_name}.json"
            if path.exists():
                scores[set_name] = json.loads(path.read_text())["summary"]["accuracy"]
        for dev in (False, True):
            if (avg := superglue_average(scores, dev)) is not None:
                print(f"  {out}: SuperGLUE{' dev' if dev else ''} macro average {100 * avg:.2f}%")


def main() -> None:
    import modal

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--sets", default="gsm8k,ifeval,smoltalk,concise")
    ap.add_argument("--fetch", nargs="*", metavar="OUT")
    ap.add_argument("--limit", type=int, default=0, help="first N items of each set (smoke tests); never cached as base")
    args = ap.parse_args()
    try:
        sets = expand_sets(args.sets)
    except ValueError as error:
        raise SystemExit(str(error))
    if args.fetch:
        fetch(args.fetch, sets)
        return

    ckpts = [parse(spec) for spec in args.checkpoint.split(",") if spec]
    for ckpt in ckpts:
        if ckpt.kind != "base" and ckpt.volume is None:
            check_local(ckpt)
            raise SystemExit("submit takes checkpoints already on a volume; use `modal run` to upload local ones")
    if len(ckpts) > 1 and (len({c.kind for c in ckpts}) > 1 or ckpts[0].kind not in ("peft", "full")):
        raise SystemExit("several checkpoints must all be peft:... or all full:...")
    outs = [out_name(c) + (f"-limit{args.limit}" if args.limit else "") for c in ckpts]
    call = modal.Function.from_name("weightspace-bench-eval", "evaluate").spawn(
        [vars(c) for c in ckpts], sets, args.limit or None, outs)
    print(f"spawned {call.object_id} (2-hour timeout). When it finishes:")
    print(f"  uv run python -m weightspace_bench.submit --sets {args.sets} --fetch {' '.join(outs)}")


if __name__ == "__main__":
    main()
