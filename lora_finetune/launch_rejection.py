"""Submit shared-data rejection-sampling generation to Modal."""
import argparse
import json
from pathlib import Path

import modal
import yaml


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/generate/rejection.yaml")
    parser.add_argument("--benchmark", choices=("gsm8k", "ifeval", "triviaqa", "boolq", "cb", "copa", "rte", "wic", "wsc"), default="")
    parser.add_argument("--source-question-count", default="",
                        help="Override sample size for a cost/acceptance pilot, or use 'all' for the full train split")
    parser.add_argument("--generation-run-id", required=True)
    args = parser.parse_args()

    config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.benchmark:
        config["benchmark"] = args.benchmark
    if args.source_question_count:
        config["source_question_count"] = (args.source_question_count if args.source_question_count == "all"
                                             else int(args.source_question_count))
    if config.get("benchmark") not in ("gsm8k", "ifeval", "triviaqa", "boolq", "cb", "copa", "rte", "wic", "wsc"):
        raise SystemExit("Choose a benchmark/task: gsm8k, ifeval, triviaqa, boolq, cb, copa, rte, wic or wsc.")
    function = modal.Function.from_name("weightspace-lora-rejection", "generate_rejection_data")
    call = function.spawn(config, args.generation_run_id)
    with Path("run_submissions.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({"run_id": args.generation_run_id, "modal_call_id": call.object_id,
                              "kind": "rft_generation", "benchmark": config["benchmark"],
                              "config": args.config}) + "\n")
    print(f"Generation run ID: {args.generation_run_id}")
    print(f"Modal call ID: {call.object_id}")
    print(f"Artifacts: runs/{args.generation_run_id}/rejection/")


if __name__ == "__main__":
    main()
