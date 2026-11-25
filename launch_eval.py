"""Submit the evaluation matrix to the persistent Modal evaluation deployment."""
import argparse
from pathlib import Path

import modal
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="configs/smoltalk_ifeval.yaml")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    evaluation_function = modal.Function.from_name("weightspace-lora-eval", "evaluate")
    call = evaluation_function.spawn(config, args.run_id)
    print(f"Evaluation call ID: {call.object_id}")
    print(f"Evaluating run: {args.run_id}")
    print("Results will be written to runs/<run-id>/evals/evaluation_matrix.json.")


if __name__ == "__main__":
    main()
