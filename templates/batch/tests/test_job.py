"""Starter tests for the {{name}} batch job."""

import json

import pytest

from src.job import main


def test_dry_run_emits_json_log(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["--dry-run"])
    assert exit_code == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert len(lines) >= 1
    payload = json.loads(lines[-1])
    assert isinstance(payload, dict)
    assert payload["job"] == "{{name}}"
    assert payload["dry_run"] is True
    assert payload["status"] == "ok"
