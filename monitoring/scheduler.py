"""Simple local scheduler for the auto-retrain pipeline.

Why local: a GitHub Actions cron runs in the cloud and cannot reach our
local MLflow and PostgreSQL, so the trigger runs on the same machine as
the Docker services.

Runs monitoring/retrain_pipeline.py every --interval-minutes
(default 1440 = once a day). Every run is appended to
monitoring/reports/scheduler_history.jsonl (start time, duration,
exit code, result), which is the evidence that the automation runs.

Usage:
    python monitoring/scheduler.py                          # every 24 h, crawled data
    python monitoring/scheduler.py --interval-minutes 60    # every hour
    python monitoring/scheduler.py --once --source sample --trials 3   # one demo run

Stop with Ctrl+C.
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = Path(__file__).resolve().parent / "reports"
HISTORY_FILE = REPORTS_DIR / "scheduler_history.jsonl"
PIPELINE = "monitoring/retrain_pipeline.py"
EXIT_MEANINGS = {0: "ok / nothing to do", 1: "invalid data", 2: "a step failed"}


def build_command(source: str, trials: int, force: bool) -> list[str]:
    """The command that runs the retrain pipeline with the current Python."""
    command = [sys.executable, PIPELINE, "--source", source, "--trials", str(trials)]
    if force:
        command.append("--force")
    return command


def save_record(record: dict) -> None:
    """Append one run to the history file (one JSON object per line)."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with HISTORY_FILE.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def run_once(command: list[str]) -> dict:
    """Run the pipeline once, save and return what happened."""
    started = datetime.now()
    start_clock = time.monotonic()
    exit_code = subprocess.run(command, cwd=PROJECT_ROOT).returncode
    record = {
        "started_at": started.isoformat(timespec="seconds"),
        "duration_seconds": round(time.monotonic() - start_clock, 1),
        "exit_code": exit_code,
        "result": EXIT_MEANINGS.get(exit_code, "unknown error"),
        "command": " ".join(command[1:]),
    }
    save_record(record)
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval-minutes", type=int, default=1440)
    parser.add_argument("--source", choices=["db", "sample"], default="db")
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()

    command = build_command(args.source, args.trials, args.force)
    print(f"[scheduler] command: python {' '.join(command[1:])}")
    try:
        while True:
            record = run_once(command)
            print(
                f"[scheduler] {record['started_at']} exit={record['exit_code']} "
                f"({record['result']}), {record['duration_seconds']} s"
            )
            if args.once:
                break
            print(f"[scheduler] next run in {args.interval_minutes} minutes (Ctrl+C to stop)")
            time.sleep(args.interval_minutes * 60)
    except KeyboardInterrupt:
        print("\n[scheduler] stopped.")


if __name__ == "__main__":
    main()
