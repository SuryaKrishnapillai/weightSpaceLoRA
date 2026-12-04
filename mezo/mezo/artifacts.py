"""Persist completed points, model checkpoints, and a long-form metrics CSV."""

import csv
import json
import math
from numbers import Real
from pathlib import Path


def write_json(path: Path, data, *, default=None):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False, default=default) + "\n")
    temporary.replace(path)


class Artifacts:
    def __init__(self, directory: Path):
        self.directory = directory
        self.points = []
        directory.mkdir(parents=True, exist_ok=False)

    def record_evaluation(self, point: dict, results: dict, samples: dict, *, model=None,
                          checkpoint: str | None = None):
        from lm_eval.utils import handle_non_serializable

        directory = self.directory / f"step-{point['step']:07d}"
        directory.mkdir()
        write_json(directory / "eval.json", results, default=handle_non_serializable)
        write_json(directory / "samples.json", samples, default=handle_non_serializable)
        if checkpoint is not None:
            model.save_pretrained(directory / checkpoint, safe_serialization=True)
        self.points.append({
            **point, "directory": directory.name,
            **({"checkpoint": checkpoint} if checkpoint else {}),
            "scores": {**results.get("groups", {}), **results["results"]},
        })
        write_json(self.directory / "points.json", self.points, default=handle_non_serializable)
        self._write_curve()

    def _write_curve(self):
        fields = ("step", "trigger_usd", "adaptation_usd", "worker_usd_before_eval",
                  "worker_usd_after_eval", "task", "metric", "score", "delta_from_base")
        temporary = self.directory / "curve.tmp"
        with temporary.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for point in self.points:
                for task, scores in point["scores"].items():
                    baseline = self.points[0]["scores"].get(task, {})
                    for metric, score in scores.items():
                        if "," not in metric or "_stderr," in metric or isinstance(score, bool):
                            continue
                        if isinstance(score, Real) and math.isfinite(score):
                            row = {field: point[field] for field in fields[:5]}
                            writer.writerow({
                                **row, "task": task, "metric": metric, "score": score,
                                "delta_from_base": score - baseline[metric] if metric in baseline else None,
                            })
        temporary.replace(self.directory / "curve.csv")
