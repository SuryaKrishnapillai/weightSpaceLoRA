"""Submit LoRA training jobs to the deployed Modal app (`uv run modal deploy train.py` first).

    uv run python launch_train.py --config configs/train/rte.yaml --sweep            # one run per learning_rates entry
    uv run python launch_train.py --config configs/train/rte.yaml --learning-rate 1e-4

Each job runs server-side (closing this terminal doesn't stop it) and is killed after --timeout-seconds (2 hours).
Run IDs are <experiment_name>-lr<lr>[-<suffix>]; checkpoints land at
weightspace-lora-runs/runs/<run id>/trainer/checkpoint-<step>.
"""
import argparse
from pathlib import Path

import modal
import yaml


def code_version() -> dict:
    """The git commit the launch came from, and whether the working tree had uncommitted changes."""
    import subprocess

    def git(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True, cwd=Path(__file__).parent).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    lr = parser.add_mutually_exclusive_group(required=True)
    lr.add_argument("--learning-rate", type=float, help="train one run at this learning rate")
    lr.add_argument("--sweep", action="store_true", help="train one run per entry of the config's learning_rates")
    parser.add_argument("--suffix", default="", help="appended to run IDs, e.g. r02 for a repeat")
    parser.add_argument("--dataset-artifact", default="",
                        help="accepted RFT JSONL path relative to the weightspace-lora-runs Volume")
    parser.add_argument("--batch-size", type=int, help="override the configured per-device batch size")
    wandb = parser.add_mutually_exclusive_group()
    wandb.add_argument("--wandb", dest="wandb", action="store_true", help="log to W&B (default)")
    wandb.add_argument("--no-wandb", dest="wandb", action="store_false", help="disable W&B logging")
    parser.set_defaults(wandb=True)
    parser.add_argument("--timeout-seconds", type=int, default=2 * 60 * 60,
                        help="hard cap on each training call; Modal kills it after this long (default 2 hours)")
    args = parser.parse_args()
    if args.timeout_seconds > 2 * 60 * 60:
        raise SystemExit("no job may run longer than two hours")

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.batch_size is not None:
        if args.batch_size < 1:
            raise SystemExit("--batch-size must be positive")
        config["per_device_train_batch_size"] = args.batch_size
    if args.dataset_artifact:
        artifact = Path(args.dataset_artifact)
        if artifact.is_absolute() or ".." in artifact.parts:
            raise SystemExit("--dataset-artifact must be a relative path inside the training Volume")
        config["dataset_load_format"] = "artifact_jsonl"
        config["dataset_artifact_path"] = artifact.as_posix()
    if config.get("gpu") != "H100!":
        raise SystemExit("train.py requests H100!; update both the decorator and cost_rates to change GPU.")
    rates = config.pop("learning_rates") if args.sweep else [args.learning_rate]
    config.pop("learning_rates", None)
    version = code_version()
    if version["dirty"]:
        print("warning: uncommitted changes; run_metadata records the commit plus dirty=true")
    function = modal.Function.from_name("weightspace-lora-train", "train").with_options(timeout=args.timeout_seconds)
    for rate in rates:
        run_config = {**config, "learning_rate": float(rate), "wandb_enabled": args.wandb, "code_version": version}
        run_id = f"{config['experiment_name']}-lr{float(rate):g}" + (f"-{args.suffix}" if args.suffix else "")
        call = function.spawn(run_config, run_id, "")
        print(f"{run_id}  call {call.object_id}")
    print("Submitted to the deployed Modal app; jobs continue if this terminal exits.")


if __name__ == "__main__":
    main()
