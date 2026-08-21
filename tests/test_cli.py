from __future__ import annotations

import json
from pathlib import Path

from recoup import __version__
from recoup.cli import main
from helpers import EXAMPLES, FIXTURES


def test_simulate_prints_plan(capsys) -> None:
    code = main(["--no-agent", "simulate", str(FIXTURES / "events.json")])
    assert code == 0
    out = capsys.readouterr().out
    assert "pay_a" in out
    assert "pay_b" in out
    assert "next_action:" in out
    assert "draft (template" in out
    assert "Casey" in out


def test_plan_single_event(capsys) -> None:
    code = main(["--no-agent", "plan", str(FIXTURES / "event.json")])
    assert code == 0
    out = capsys.readouterr().out
    assert "pay_single" in out
    assert "processing_error" in out or "soft" in out


def test_simulate_json(capsys) -> None:
    code = main(["--json", "--no-agent", "simulate", str(FIXTURES / "event.json")])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["plan"]["event_id"] == "pay_single"
    assert payload["message"]["source"] == "template"
    assert payload["used_model"] is False


def test_examples_simulate(capsys) -> None:
    code = main(["--no-agent", "simulate", str(EXAMPLES / "events.json")])
    assert code == 0
    out = capsys.readouterr().out
    assert "pay_soft_first" in out
    assert "pay_stolen_card" in out
    assert "Escalate" in out or "escalate" in out
    assert "pay_exhausted" in out


def test_missing_file_returns_1(capsys) -> None:
    code = main(["--no-agent", "plan", "/tmp/recoup-missing-xyz.json"])
    assert code == 1
    err = capsys.readouterr().err
    assert "not found" in err.lower() or "recoup:" in err


def test_invalid_json_returns_1(tmp_path: Path, capsys) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{", encoding="utf-8")
    code = main(["--no-agent", "simulate", str(path)])
    assert code == 1
    assert "invalid JSON" in capsys.readouterr().err


def test_version() -> None:
    assert __version__ == "0.1.0"
    try:
        main(["--version"])
    except SystemExit as exc:
        assert exc.code == 0
    else:
        raise AssertionError("expected SystemExit from --version")
