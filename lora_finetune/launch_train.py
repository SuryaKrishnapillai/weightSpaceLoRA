"""Submit a job to the persistent Modal training deployment from a local shell."""
import argparse
import time
import uuid
from pathlib import Path

import modal
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/train/ifeval.yaml")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--max-steps", type=int, default=-1)
    wandb_group = parser.add_mutually_exclusive_group()
    wandb_group.add_argument("--wandb", dest="wandb", action="store_true",
                             help="Enable W&B logging (the default).")
    wandb_group.add_argument("--no-wandb", dest="wandb", action="store_false",
                             help="Disable W&B logging for this run.")
    parser.set_defaults(wandb=True)
    parser.add_argument("--resume-from-checkpoint", default="")
    parser.add_argument("--timeout-seconds", type=int, default=24 * 60 * 60,
                        help="Hard cap on the training call; Modal kills it after this long")
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.max_steps > 0:
        config["max_steps"] = args.max_steps
    config["wandb_enabled"] = args.wandb
    if config.get("gpu") != "H100!":
        raise SystemExit("train.py requests H100!; update both the decorator and cost_rates to change GPU.")

    run_id = args.run_id or (
        f"{config['experiment_name']}-{config['experiment_version']}-"
        f"{time.strftime('%Y%m%d-%H%M%S')}-{uuid.uuid4().hex[:4]}"
    )
    training_function = modal.Function.from_name("weightspace-lora-train", "train").with_options(
        timeout=args.timeout_seconds)
    call = training_function.spawn(config, run_id, args.resume_from_checkpoint)
    print(f"Run ID: {run_id}")
    print(f"Modal call ID: {call.object_id}")
    print("Submitted to the deployed Modal app; it continues if this terminal exits.")


if __name__ == "__main__":
    main()
