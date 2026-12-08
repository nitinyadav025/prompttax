from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest
from textual.widgets import Static

from prompttax.models import ItemKind
from prompttax.mutator import apply_batch, toggle_item
from prompttax.tui import (
    ConfirmMoveScreen,
    PromptTaxApp,
    GaugeBar,
    ItemList,
    fmt_compact,
    truncate,
)

from .conftest import MOCK_STDIO_SERVER, mcp_target, write

SECRET = "super-secret-token-value"


def row_texts(app: PromptTaxApp) -> list[str]:
    list_view = app.query_one("#items", ItemList)
    return [str(child.query_one(Static).render()) for child in list_view.children]


def inspector_text(app: PromptTaxApp) -> str:
    return str(app.query_one("#inspector-content", Static).render())


async def settle(
    app: PromptTaxApp, pilot, previous: asyncio.Task[None] | None = None, timeout: float = 30.0
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        await pilot.pause()
        task = app._load_task
        if task is not None and task is not previous and task.done():
            await pilot.pause()
            return
    raise AssertionError("MCP probes did not settle")


async def select(app: PromptTaxApp, pilot, name: str) -> None:
    for _ in range(len(app._rows)):
        await pilot.press("k")
    for _ in range(len(app._rows) + 1):
        item = app._current_item()
        if item is not None and item.name == name:
            return
        await pilot.press("j")
    raise AssertionError(f"'{name}' is not selectable")


@pytest.fixture
def local_project(project: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(home))
    write(project / "CLAUDE.md", "short project rule\n")
    write(project / "AGENTS.md", "padding " * 800)
    write(
        project / ".claude" / "skills" / "alpha" / "SKILL.md",
        "---\nname: alpha\ndescription: an alpha skill\n---\nbody\n",
    )
    return project


@pytest.fixture
def mcp_project(project: Path, home: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(home))
    write(project / "CLAUDE.md", "short project rule\n")
    write(
        project / ".mcp.json",
        json.dumps(
            {
                "mcpServers": {
                    "mock": {
                        "command": sys.executable,
                        "args": [str(MOCK_STDIO_SERVER)],
                        "env": {
                            "MOCK_MCP_LOG": str(project / "mock.log"),
                            "PROMPTTAX_TEST_SECRET": SECRET,
                        },
                    }
                }
            },
            indent=2,
        )
        + "\n",
    )
    return project


async def test_initial_render_shows_gauge_percentage_and_ranked_items(
    local_project: Path, config_root: Path
) -> None:
    app = PromptTaxApp(
        project_dir=local_project, budget=200000, no_cache=True, no_exec=True
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        report = app._report
        assert report is not None
        eager = report.total_eager_tokens
        assert eager > 0
        percent = eager / 200000 * 100

        gauge = app.query_one("#gauge", GaugeBar)
        text = str(gauge.render())
        assert f"{eager:,} / 200,000 tokens ({percent:.1f}%)" in text
        assert "Lazy reserve:" in text
        assert gauge.level == "green"

        eagers = [item.eager_tokens for item in report.items]
        assert eagers == sorted(eagers, reverse=True)
        assert len(report.items) >= 3
        for rendered, item in zip(row_texts(app), report.items, strict=True):
            assert item.name in rendered


async def test_gauge_colour_follows_the_budget_thresholds(
    local_project: Path, config_root: Path
) -> None:
    probe_app = PromptTaxApp(
        project_dir=local_project, budget=200000, no_cache=True, no_exec=True
    )
    async with probe_app.run_test(size=(120, 40)) as pilot:
        await settle(probe_app, pilot)
        assert probe_app._report is not None
        eager = probe_app._report.total_eager_tokens
    assert eager > 0

    for budget, expected in ((eager * 20, "green"), (eager * 5, "yellow"), (eager * 2, "red")):
        app = PromptTaxApp(
            project_dir=local_project, budget=budget, no_cache=True, no_exec=True
        )
        async with app.run_test(size=(120, 40)) as pilot:
            await settle(app, pilot)
            assert app.query_one("#gauge", GaugeBar).level == expected


async def test_inspector_shows_mcp_server_tool_list(
    mcp_project: Path, config_root: Path
) -> None:
    app = PromptTaxApp(project_dir=mcp_project, budget=200000, no_cache=True)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        assert app._report is not None
        item = next(entry for entry in app._report.items if entry.name == "mock")
        assert item.status == "ok"
        assert item.tools

        await select(app, pilot, "mock")
        await pilot.pause()

        panel = inspector_text(app)
        for tool in item.tools:
            assert truncate(tool.name, 22) in panel
            assert fmt_compact(tool.total_tokens) in panel

        inspector = app.query_one("#inspector-pane")
        assert not inspector.has_class("hidden")
        await pilot.press("i")
        await pilot.pause()
        assert inspector.has_class("hidden")
        await pilot.press("i")
        await pilot.pause()
        assert not inspector.has_class("hidden")


async def test_space_stages_enter_applies_and_undo_restores_the_gauge(
    mcp_project: Path, config_root: Path
) -> None:
    app = PromptTaxApp(project_dir=mcp_project, budget=200000, no_cache=True)
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        assert app._report is not None
        before = app._report.total_eager_tokens
        assert before > 0

        await select(app, pilot, "mock")
        await pilot.press("space")
        await pilot.pause()

        assert len(app._staged) == 1
        assert app.query_one("#staged-banner").has_class("visible")
        assert "->" in str(app.query_one("#gauge", GaugeBar).render())

        await pilot.press("enter")
        await pilot.pause()

        assert app._staged == {}
        assert app._report is not None
        assert app._report.total_eager_tokens < before
        assert all(item.name != "mock" for item in app._report.items)

        previous = app._load_task
        await pilot.press("u")
        await settle(app, pilot, previous=previous)

        assert app._report is not None
        assert app._report.total_eager_tokens == before
        assert any(item.name == "mock" for item in app._report.items)


async def test_enter_quick_toggles_and_esc_discards_staged(
    local_project: Path, config_root: Path
) -> None:
    app = PromptTaxApp(
        project_dir=local_project, budget=200000, no_cache=True, no_exec=True
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        await select(app, pilot, "alpha")

        await pilot.press("space")
        await pilot.pause()
        assert len(app._staged) == 1

        await pilot.press("escape")
        await pilot.pause()
        assert app._staged == {}
        assert app._current_item() is not None
        assert app._current_item().enabled is True

        await pilot.press("enter")
        await pilot.pause()
        assert app._current_item() is not None
        assert app._current_item().enabled is False

        await pilot.press("enter")
        await pilot.pause()
        assert app._current_item() is not None
        assert app._current_item().enabled is True


async def test_move_requires_confirmation_modal(
    local_project: Path, home: Path, config_root: Path
) -> None:
    write(
        home / ".claude" / "skills" / "global-skill" / "SKILL.md",
        "---\nname: global-skill\ndescription: moved via modal\n---\nbody\n",
    )
    app = PromptTaxApp(
        project_dir=local_project, budget=200000, no_cache=True, no_exec=True
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        await select(app, pilot, "global-skill")

        await pilot.press("m")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmMoveScreen)

        await pilot.press("n")
        await pilot.pause()
        assert (home / ".claude" / "skills" / "global-skill").is_dir()

        previous = app._load_task
        await pilot.press("m")
        await pilot.pause()
        assert isinstance(app.screen, ConfirmMoveScreen)
        await pilot.press("y")
        await settle(app, pilot, previous=previous)

        assert not (home / ".claude" / "skills" / "global-skill").exists()
        assert (local_project / ".claude" / "skills" / "global-skill").is_dir()


async def test_slash_filters_items_and_tab_cycles_views(
    local_project: Path, config_root: Path
) -> None:
    app = PromptTaxApp(
        project_dir=local_project, budget=200000, no_cache=True, no_exec=True
    )
    async with app.run_test(size=(120, 40)) as pilot:
        await settle(app, pilot)
        total = len(row_texts(app))
        assert total >= 3

        await pilot.press("slash")
        await pilot.press("a", "l", "p", "h", "a")
        await pilot.pause()
        filtered = row_texts(app)
        assert len(filtered) == 1
        assert "alpha" in filtered[0]

        await pilot.press("escape")
        await pilot.pause()
        assert len(row_texts(app)) == total

        assert app._report is not None
        items = app._report.items
        expected = {
            "mcps": [item.name for item in items if item.kind is ItemKind.MCP_SERVER],
            "rules": [item.name for item in items if item.kind is ItemKind.RULE],
            "skills": [item.name for item in items if item.kind is ItemKind.SKILL],
            "dups": [],
            "off": [],
        }

        for view in ("mcps", "rules", "skills", "dups", "off"):
            await pilot.press("tab")
            await pilot.pause()
            assert app._view == view
            assert [row.item.name for row in app._rows if row.item is not None] == expected[view]

        await pilot.press("tab")
        await pilot.pause()
        assert app._view == "all"
        assert len(row_texts(app)) == total


async def test_summary_is_privacy_safe_and_reports_token_savings(
    mcp_project: Path, config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured: dict[str, str] = {}
    app = PromptTaxApp(project_dir=mcp_project, budget=200000, no_cache=True)
    async with app.run_test(size=(120, 40)) as pilot:
        monkeypatch.setattr(app, "copy_to_clipboard", lambda text: captured.update(text=text))
        await settle(app, pilot)
        assert app._report is not None
        before = app._report.total_eager_tokens

        await select(app, pilot, "mock")
        await pilot.press("enter")
        await pilot.pause()

        await pilot.press("s")
        await pilot.pause()

        assert app._report is not None
        saved = before - app._report.total_eager_tokens
        assert saved > 0
        summary = captured["text"]
        assert "prompttax summary" in summary
        assert f"saved: {saved:,} tokens" in summary
        assert "disable: mock" in summary
        assert "/" not in summary
        assert SECRET not in summary
        assert str(mcp_project) not in summary
        assert str(config_root) not in summary


def test_apply_batch_returns_results_in_input_order_for_mixed_toggles(
    project: Path, config_root: Path
) -> None:
    config = write(
        project / ".mcp.json",
        json.dumps(
            {"mcpServers": {"alpha": {"command": "a"}, "zulu": {"command": "z"}}},
            indent=2,
        ),
    )
    alpha = mcp_target("alpha", config, project)
    zulu = mcp_target("zulu", config, project)
    toggle_item(zulu, enabled=False)

    results = apply_batch([(alpha, False), (zulu, True)])

    assert len(results) == 2
    assert results[0].action == "disable"
    assert "alpha" in results[0].message
    assert results[1].action == "enable"
    assert "zulu" in results[1].message


def test_bare_invocation_launches_the_tui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from prompttax import cli, tui

    captured: dict[str, object] = {}
    monkeypatch.setattr(tui, "run_tui", lambda **kwargs: captured.update(kwargs))

    result = CliRunner().invoke(cli.app, [str(tmp_path), "--budget", "1000", "--no-exec"])

    assert result.exit_code == 0
    assert captured["project_dir"] == tmp_path.resolve()
    assert captured["budget"] == 1000
    assert captured["no_exec"] is True