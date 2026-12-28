"""Stands in for `claude -p` in tests: prints what the real CLI prints for --output-format json / stream-json.

FAKE_CLAUDE controls it: "ok" (default), "limit" (usage limit reached), "crash" (exits with no result),
"slow" (streams slowly, for stop tests). FAKE_STRUCT holds the structured output for json runs.
The arguments and prompt it got are written to FAKE_LOG when set.
"""
import json
import os
import sys
import time

args = sys.argv[1:]
prompt = sys.stdin.read()
mode = os.environ.get("FAKE_CLAUDE", "ok")
model = args[args.index("--model") + 1]
if os.environ.get("FAKE_LOG"):
    with open(os.environ["FAKE_LOG"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"args": args, "prompt": prompt}) + "\n")
usage = {"input_tokens": 12, "output_tokens": 7, "cache_read_input_tokens": 900, "cache_creation_input_tokens": 50}


def out(d):
    sys.stdout.write(json.dumps(d) + "\n")
    sys.stdout.flush()


if mode == "crash":
    sys.stderr.write("boom: something broke\n")
    sys.exit(3)
if mode == "limit":
    out({"type": "result", "subtype": "error_during_execution", "is_error": True, "api_error_status": 429,
         "result": "Claude AI usage limit reached"})
    sys.exit(1)

fmt = args[args.index("--output-format") + 1]
if fmt == "json":
    out({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn", "usage": usage,
         "structured_output": json.loads(os.environ.get("FAKE_STRUCT", "null"))})
    sys.exit(0)

out({"type": "system", "subtype": "init", "model": model})
out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "thinking_delta", "thinking": "Thinking it over."}}})
words = ["You", "said:", prompt.strip().splitlines()[-1][:60]]
if mode == "slow":
    words = [f"w{i}" for i in range(200)]
for w in words:
    out({"type": "stream_event", "event": {"type": "content_block_delta", "delta": {"type": "text_delta", "text": w + " "}}})
    if mode == "slow":
        time.sleep(0.05)
out({"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": " ".join(words)}]}})
out({"type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn", "usage": usage, "result": " ".join(words)})
