from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from prompttax.cli import app
from prompttax.mutator import read_exact, toggle_item

from .conftest import JSONC_CONFIG, mcp_target, server_names, write

runner = CliRunner()

BASE_ARGS = ["--no-exec", "--no-cache"]


@pytest.fixture(autouse=True)
def isolated_home(
    home: Path, config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("COLUMNS", "240")


def test_check_exits_zero_when_the_budget_is_respected(project: Path) -> None:
    write(project / "CLAUDE.md", "short rules")

    result = runner.invoke(
        app, ["check", "--max", "100000", str(project), *BASE_ARGS]
    )

    assert result.exit_code == 0, result.output
    assert "Result:" in result.stdout


def test_check_exits_one_when_eager_tokens_exceed_the_maximum(project: Path) -> None:
    write(project / "CLAUDE.md", "rules " * 500)

    result = runner.invoke(app, ["check", "--max", "10", str(project), *BASE_ARGS])

    assert result.exit_code == 1, result.output


def test_check_exits_two_when_an_mcp_server_is_broken(
    project: Path, home: Path
) -> None:
    write(
        home / ".claude.json",
        json.dumps({"mcpServers": {"broken": {"command": "prompttax-missing-binary"}}}),
    )

    result = runner.invoke(app, ["check", "--max", "100000", str(project), *BASE_ARGS])

    assert result.exit_code == 2, result.output
    assert "broken" in result.stdout


def test_check_ignore_broken_downgrades_the_exit_code(
    project: Path, home: Path
) -> None:
    write(
        home / ".claude.json",
        json.dumps({"mcpServers": {"broken": {"command": "prompttax-missing-binary"}}}),
    )

    result = runner.invoke(
        app,
        ["check", "--max", "100000", str(project), "--ignore-broken", *BASE_ARGS],
    )

    assert result.exit_code == 0, result.output


def test_check_json_output_is_the_audit_report(project: Path) -> None:
    write(project / "CLAUDE.md", "project rules")

    result = runner.invoke(
        app, ["check", "--max", "100000", str(project), "--json", *BASE_ARGS]
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert report["project_dir"] == str(project.resolve())
    assert "duplicates" in report


def test_check_requires_the_max_option(project: Path) -> None:
    result = runner.invoke(app, ["check", str(project), *BASE_ARGS])

    assert result.exit_code != 0


def test_scan_reports_cross_scope_duplicates(project: Path, home: Path) -> None:
    write(project / "CLAUDE.md", "project rules")
    write(home / ".claude" / "CLAUDE.md", "global rules")

    result = runner.invoke(
        app, ["scan", str(project), "--json", *BASE_ARGS]
    )

    assert result.exit_code == 0, result.output
    report = json.loads(result.stdout)
    assert [duplicate["name"] for duplicate in report["duplicates"]] == ["CLAUDE.md"]


def test_save_profiles_use_diff_and_undo_round_trip(project: Path) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)

    saved = runner.invoke(app, ["save", "focus", str(project)])
    assert saved.exit_code == 0, saved.output

    toggle_item(mcp_target("middle", config, project), enabled=False)
    assert server_names(config) == {"first", "last"}

    listed = runner.invoke(app, ["profiles"])
    assert listed.exit_code == 0
    assert "focus" in listed.stdout

    used = runner.invoke(app, ["use", "focus", str(project)])
    assert used.exit_code == 0, used.output
    assert read_exact(config) == JSONC_CONFIG

    diff = runner.invoke(app, ["diff"])
    assert diff.exit_code == 0
    assert "--- a/" in diff.stdout

    undone = runner.invoke(app, ["undo"])
    assert undone.exit_code == 0
    assert server_names(config) == {"first", "last"}


def test_use_reports_an_unknown_profile(project: Path) -> None:
    result = runner.invoke(app, ["use", "missing", str(project)])

    assert result.exit_code != 0


def test_diff_and_undo_are_quiet_without_history(project: Path) -> None:
    assert runner.invoke(app, ["diff"]).stdout.strip() == "No mutations recorded."
    assert runner.invoke(app, ["undo"]).stdout.strip() == "Nothing to undo."
