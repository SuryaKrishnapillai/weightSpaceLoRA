"""Print the scores (and smoke checks / calibration / final evaluation) of an Inspect log.

    uv run python scripts/show_log.py [logs/<dir>/<file>.eval]     (default: the newest log under logs/)
"""

from __future__ import annotations

import glob
import json
import os
import sys

from inspect_ai.log import read_eval_log


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else max(glob.glob("logs/**/*.eval", recursive=True), key=os.path.getmtime)
    log = read_eval_log(path)
    print(f"{path}\nstatus: {log.status}  task: {log.eval.task}  model: {log.eval.model}")
    if log.error:
        print("ERROR:", log.error.message, "\n", log.error.traceback[-3000:])
    for s in log.samples or []:
        print(f"\n== sample {s.id}")
        if s.error:
            print("sample error:", s.error.message, "\n", s.error.traceback[-4000:])
        for name, sc in (s.scores or {}).items():
            print(f"[{name}] value = {json.dumps(sc.value, indent=1)}")
            print(f"[{name}] explanation = {sc.explanation}")
            md = sc.metadata or {}
            if "checks" in md:
                for k, v in md["checks"].items():
                    print(f"   {'ok  ' if v else 'FAIL'} {k}")
            if "final_eval" in md:
                fe = md["final_eval"]
                print(json.dumps({k: fe.get(k) for k in ("original", "edited", "paired", "adapter")}, indent=1)[:6000])
        if "lab" in (s.metadata or {}):
            print("lab:", s.metadata["lab"])


if __name__ == "__main__":
    main()
