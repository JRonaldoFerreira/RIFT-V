"""Run only a two-group adaptive pilot, with a separate log and wall-time limit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--timeout", type=float, default=420.)
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    # Refuse a prior pilot/search/evaluation; an audit-only directory is allowed.
    if any((args.run_dir / name).exists() for name in
           ("protocol.jsonl", "checkpoint.json", "manifest.json", "best_group.json")):
        parser.error("Pilot directory already contains experimental results; use a fresh directory")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    log = args.report.with_suffix(".log")
    if args.report.exists() or log.exists():
        parser.error("Report/log already exists; choose a new report path")
    command = [sys.executable, "-m", "riftv.cli", str(args.config), "--step", "adaptive-pilot",
               "--run-dir", str(args.run_dir), "--adaptive-progress", "plain"]
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as stream:
        try:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=args.timeout)
            status, code = "completed" if result.returncode == 0 else "failed", result.returncode
        except subprocess.TimeoutExpired:
            status, code = "wall_time_limit", None
    report = {"status": status, "exit_code": code, "elapsed_s": time.monotonic() - started,
              "run_dir": str(args.run_dir.resolve()), "log": str(log.resolve()),
              "command": command, "flash_executed": False, "long_campaign_executed": False}
    checkpoint = args.run_dir / "checkpoint.json"
    protocol = args.run_dir / "protocol.jsonl"
    report["dispatched_inferences"] = 0
    if protocol.exists():
        report["dispatched_inferences"] = sum(r.get("direction") == "tx" and r.get("cmd") == "run_dynamic"
            for r in (json.loads(line) for line in protocol.read_text(encoding="utf-8").splitlines()))
    report["hil_executed"] = bool(report["dispatched_inferences"])
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        report["logical_evaluations"] = len(state["methods"].get("pilot", []))
        report["scores"] = list(state["cache"].values())
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(args.report)
    return 0 if status == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
