"""Identical prompts and decoding settings for every weight candidate."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

from tasks import TASKS

ROOT = Path(__file__).resolve().parent
JUDGE_SOURCE = (ROOT / "judge.py").read_text()


def api(endpoint, payload):
    request = urllib.request.Request("http://localhost:11434/api/" + endpoint,
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=240) as response:
        return json.load(response)


def evaluate(model, split, output, think=False, limit=None):
    tasks = [task for task in TASKS if task["split"] == split]
    if limit:
        tasks = tasks[:limit]
    rows = []
    for task in tasks:
        started = time.monotonic()
        result = api("chat", {"model": model, "messages": [{"role": "user", "content": task["prompt"]}],
                              "stream": False, "think": think, "keep_alive": "5m",
                              "options": {"temperature": 0, "seed": 42, "num_ctx": 4096,
                                          "num_predict": 2048 if think else 1024}})
        content = result["message"].get("content", "")
        try:
            completed = subprocess.run([sys.executable, "-I", "-S", "-c", JUDGE_SOURCE],
                                       input=json.dumps({"task": task, "response": content}),
                                       text=True, capture_output=True, timeout=4)
            judgment = json.loads(completed.stdout)
        except (subprocess.TimeoutExpired, json.JSONDecodeError):
            judgment = {"passed": False, "error": "judge timed out or failed"}
        row = {"task": task["id"], "kind": task["kind"], **judgment, "response": content,
               "thinking": result["message"].get("thinking", ""),
               "done_reason": result.get("done_reason"), "tokens": result.get("eval_count"),
               "seconds": round(time.monotonic() - started, 2)}
        rows.append(row)
        report = {"model": model, "split": split, "think": think,
                  "decoding": {"temperature": 0, "seed": 42, "num_ctx": 4096,
                               "num_predict": 2048 if think else 1024},
                  "passed": sum(r["passed"] for r in rows), "total": len(rows), "rows": rows}
        Path(output).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(f"{model} {split} {task['id']}: {judgment['passed']} ({row['tokens']} tokens)", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("split", choices=["calibration", "validation"])
    parser.add_argument("output")
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--final", action="store_true")
    args = parser.parse_args()
    if args.final:
        from final_tasks import FINAL_TASKS
        TASKS[:] = [task for task in TASKS if task["split"] == "calibration"] + FINAL_TASKS
    evaluate(args.model, args.split, args.output, args.think, args.limit)
