from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompttax.cli import app

from .conftest import write

runner = CliRunner()


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("COLUMNS", "240")


def test_scan_json_output_contains_the_audit_report(
    project: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(home))
    write(project / "CLAUDE.md", "project rules")

    result = runner.invoke(app, ["scan", str(project), "--json", "--no-exec", "--no-cache"])

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["project_dir"] == str(project.resolve())
    assert report["encoding"] == "o200k"
    assert report["budget"] == 200000
    assert report["total_eager_tokens"] > 0
    assert any(item["name"] == "CLAUDE.md" for item in report["items"])


def test_scan_default_output_shows_the_startup_summary(
    project: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(home))
    write(project / "CLAUDE.md", "project rules")

    result = runner.invoke(app, ["scan", str(project), "--no-exec", "--no-cache"])

    assert result.exit_code == 0, result.output
    assert "Startup:" in result.stdout
    assert "CLAUDE.md" in result.stdout


def test_scan_honours_budget_and_encoding_flags(
    project: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(home))
    write(project / "CLAUDE.md", "project rules")

    result = runner.invoke(
        app,
        [
            "scan",
            str(project),
            "--json",
            "--no-exec",
            "--no-cache",
            "--budget",
            "1000",
            "--encoding",
            "claude",
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["budget"] == 1000
    assert report["encoding"] == "claude"
    assert any("cl100k_base" in warning for warning in report["warnings"])


def test_scan_rejects_unknown_encoding(
    project: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(home))

    result = runner.invoke(app, ["scan", str(project), "--encoding", "gpt2", "--no-exec"])

    assert result.exit_code != 0
