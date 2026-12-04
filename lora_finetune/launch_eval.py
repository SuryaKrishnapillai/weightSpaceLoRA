"""Submit a general or matched-GSM8K evaluation to its Modal deployment."""
import argparse
from pathlib import Path

import modal
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--config", default="configs/eval/smoltalk_ifeval.yaml")
    parser.add_argument("--timeout-seconds", type=int, default=1200,
                        help="Per-call timeout for the matched GSM8K evaluator")
    args = parser.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    evaluator = config.get("evaluator", "general")
    if evaluator == "gsm8k_matched":
        evaluation_function = modal.Function.from_name(
            "weightspace-lora-gsm8k-eval", "evaluate_gsm8k"
        ).with_options(timeout=args.timeout_seconds)
    elif evaluator == "general":
        evaluation_function = modal.Function.from_name("weightspace-lora-eval", "evaluate")
    else:
        raise ValueError(f"Unsupported evaluator in config: {evaluator}")
    call = evaluation_function.spawn(config, args.run_id)
    print(f"Evaluation call ID: {call.object_id}")
    print(f"Evaluating run: {args.run_id}")
    output_path = f"runs/{args.run_id}/evals/{config['eval_output_name']}/evaluation_matrix.json" \
        if config.get("eval_output_name") else f"runs/{args.run_id}/evals/evaluation_matrix.json"
    print(f"Results will be written to {output_path}.")


if __name__ == "__main__":
    main()
