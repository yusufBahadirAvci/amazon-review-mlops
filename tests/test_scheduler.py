"""Tests for Ceylin's retrain scheduler: monitoring/scheduler.py.

subprocess.run is replaced by a fake, so the real pipeline never runs.
"""

import json
import sys
from types import SimpleNamespace

from monitoring import scheduler


def test_build_command_without_force():
    command = scheduler.build_command("db", 20, force=False)
    assert command == [
        sys.executable,
        "monitoring/retrain_pipeline.py",
        "--source",
        "db",
        "--trials",
        "20",
    ]


def test_build_command_with_force():
    command = scheduler.build_command("sample", 3, force=True)
    assert command[-1] == "--force"
    assert "sample" in command


def test_run_once_saves_the_result(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(scheduler, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(
        scheduler.subprocess, "run", lambda command, cwd: SimpleNamespace(returncode=1)
    )

    record = scheduler.run_once(["python", "monitoring/retrain_pipeline.py"])

    assert record["exit_code"] == 1
    assert record["result"] == "invalid data"
    saved = json.loads((tmp_path / "history.jsonl").read_text().strip())
    assert saved == record


def test_run_once_appends_one_line_per_run(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(scheduler, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(
        scheduler.subprocess, "run", lambda command, cwd: SimpleNamespace(returncode=0)
    )

    scheduler.run_once(["python", "x"])
    scheduler.run_once(["python", "x"])

    lines = (tmp_path / "history.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["result"] == "ok / nothing to do"


def test_unknown_exit_code_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(scheduler, "REPORTS_DIR", tmp_path)
    monkeypatch.setattr(scheduler, "HISTORY_FILE", tmp_path / "history.jsonl")
    monkeypatch.setattr(
        scheduler.subprocess, "run", lambda command, cwd: SimpleNamespace(returncode=9)
    )

    assert scheduler.run_once(["python", "x"])["result"] == "unknown error"
