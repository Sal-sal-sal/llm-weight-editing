"""Evaluate a fixed, manually chosen list of tensor edits, then one held-out check."""
import argparse
import json
from pathlib import Path
import subprocess

from edit_weights import CANDIDATES, SECOND_CANDIDATES, edit
from evaluate import api, evaluate

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parent.parent / "work"
RESULTS = ROOT / "results"


def create_model(gguf, modelfile):
    modelfile.write_text(f"FROM {gguf}\nPARAMETER num_ctx 32768\n"
                         "PARAMETER stop <|im_end|>\nPARAMETER temperature 0.9\nPARAMETER top_p 0.95\n")
    subprocess.run(["ollama", "create", "fable5:weight-trial", "-f", str(modelfile)],
                   check=True, capture_output=True, text=True)
    original = api("show", {"model": "fable5:1b"})
    trial = api("show", {"model": "fable5:weight-trial"})
    normalize = lambda value: sorted(" ".join(line.split()) for line in value.splitlines())
    if original["template"] != trial["template"] or normalize(original["parameters"]) != normalize(trial["parameters"]):
        raise ValueError("Candidate chat template or defaults changed")


def main():
    RESULTS.mkdir(exist_ok=True)
    baseline_path = WORK / "baseline-calibration.json"
    baseline = json.loads(baseline_path.read_text()) if baseline_path.exists() else None
    if not baseline or baseline["total"] != 10:
        baseline = evaluate("fable5:1b", "calibration", baseline_path)
    (RESULTS / "baseline-calibration.json").write_text(json.dumps(baseline, ensure_ascii=False, indent=2) + "\n")
    summary = {"baseline": baseline["passed"], "total": baseline["total"], "candidates": []}
    best = None
    best_score = baseline["passed"]
    for candidate in CANDIDATES:
        gguf = WORK / "weight-trial.gguf"
        manifest = edit(candidate, gguf)
        create_model(gguf, WORK / "Trial.Modelfile")
        report = evaluate("fable5:weight-trial", "calibration", RESULTS / f"{candidate}-calibration.json")
        entry = {"name": candidate, "passed": report["passed"], "edits": manifest}
        summary["candidates"].append(entry)
        if report["passed"] > best_score:
            best = candidate
            best_score = report["passed"]
        (RESULTS / "search.json").write_text(json.dumps(summary, indent=2) + "\n")
        api("generate", {"model": "fable5:weight-trial", "keep_alive": 0})
        subprocess.run(["ollama", "rm", "fable5:weight-trial"], check=True, capture_output=True)
        gguf.unlink()
    summary["selected"] = best
    if best:
        gguf = WORK / "weight-winner.gguf"
        edit(best, gguf)
        create_model(gguf, WORK / "Trial.Modelfile")
        baseline_validation = evaluate("fable5:1b", "validation", RESULTS / "baseline-validation.json")
        trial_validation = evaluate("fable5:weight-trial", "validation", RESULTS / "selected-validation.json")
        summary["validation_baseline"] = baseline_validation["passed"]
        summary["validation_candidate"] = trial_validation["passed"]
        counts = lambda report, kind: sum(r["passed"] for r in report["rows"] if r["kind"] == kind)
        summary["accepted"] = (trial_validation["passed"] > baseline_validation["passed"]
                               and all(counts(trial_validation, kind) >= counts(baseline_validation, kind)
                                       for kind in ("code", "reasoning")))
        if summary["accepted"]:
            subprocess.run(["ollama", "cp", "fable5:weight-trial", "fable5:manual-1b"], check=True)
            (ROOT / "winning-edits.json").write_text(gguf.with_suffix(".edits.json").read_text())
        api("generate", {"model": "fable5:weight-trial", "keep_alive": 0})
        subprocess.run(["ollama", "rm", "fable5:weight-trial"], check=True, capture_output=True)
        gguf.unlink()
    else:
        summary["accepted"] = False
    (RESULTS / "search.json").write_text(json.dumps(summary, indent=2) + "\n")
    compact = {key: value for key, value in summary.items() if key != "candidates"}
    compact["candidates"] = [{"name": row["name"], "passed": row["passed"]}
                             for row in summary["candidates"]]
    print(json.dumps(compact, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--round-2", action="store_true")
    args = parser.parse_args()
    if args.round_2:
        from final_tasks import FINAL_TASKS
        from tasks import TASKS
        CANDIDATES.clear()
        CANDIDATES.update(SECOND_CANDIDATES)
        TASKS[:] = [task for task in TASKS if task["split"] == "calibration"] + FINAL_TASKS
        RESULTS = ROOT / "results-round-2"
    main()
