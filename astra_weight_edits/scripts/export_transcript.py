"""Export an agent run's log into readable audit files.

    uv run python scripts/export_transcript.py logs/astra/<run>.eval outputs/<run>/audit

Writes transcript.md (every message, tool call and tool output in order), code.py (every Python block the agent ran,
numbered) and forward_requests.jsonl (every forward_pass request with the reply's headline numbers)."""

import json
import sys
from pathlib import Path

from inspect_ai.log import read_eval_log

MAX_OUTPUT = 4000


def main() -> None:
    log_path, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    sample = read_eval_log(log_path).samples[0]
    outputs = {m.tool_call_id: m.text for m in sample.messages if m.role == "tool"}
    transcript, code, requests = [], [], []
    for i, m in enumerate(sample.messages):
        if m.role == "tool":
            continue
        transcript.append(f"\n## [{i}] {m.role}\n\n{m.text.strip()}\n")
        for call in getattr(m, "tool_calls", None) or []:
            args = call.arguments
            result = outputs.get(call.id, "(no output)")
            shown = result if len(result) <= MAX_OUTPUT else (
                result[:MAX_OUTPUT] + f"\n[... {len(result) - MAX_OUTPUT:,} more characters not shown]")
            if call.function == "python":
                code.append(f"# ===== block {len(code) + 1} (message {i}) =====\n{args.get('code', '')}\n")
                transcript.append(f"\n### python (block {len(code)})\n```python\n{args.get('code', '')}\n```\n"
                                  f"\n#### output\n```\n{shown}\n```\n")
            elif call.function == "forward_pass":
                req = args.get("request")
                requests.append({"message": i, "request": req, "reply": result[:MAX_OUTPUT]})
                transcript.append(f"\n### forward_pass\n```json\n{req}\n```\n\n#### reply\n```\n{shown}\n```\n")
            else:
                transcript.append(f"\n### {call.function}\n```\n{json.dumps(args)[:2000]}\n```\n\n#### output\n"
                                  f"```\n{shown}\n```\n")
    (out / "transcript.md").write_text("".join(transcript))
    (out / "code.py").write_text("\n".join(code))
    with open(out / "forward_requests.jsonl", "w") as f:
        for r in requests:
            f.write(json.dumps(r) + "\n")
    print(f"{len(sample.messages)} messages, {len(code)} python blocks, {len(requests)} forward requests -> {out}")


if __name__ == "__main__":
    main()
