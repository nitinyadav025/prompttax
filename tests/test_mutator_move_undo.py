from __future__ import annotations

import json
from pathlib import Path

from prompttax.models import ItemKind, Scope
from prompttax.mutator import (
    MutationError,
    Target,
    get_recent_diff,
    load_history,
    move_to_project,
    read_exact,
    toggle_item,
    undo_last,
)
from prompttax.scanner import discover

from .conftest import JSONC_CONFIG, mcp_target, server_names, write


def global_target(name: str, path: Path, *, app: str = "cursor") -> Target:
    return Target(
        kind=ItemKind.MCP_SERVER,
        name=name,
        scope=Scope.GLOBAL,
        app=app,
        path=path,
    )


def test_global_server_moves_into_the_project_config(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(
        home / ".cursor" / "mcp.json",
        json.dumps({"mcpServers": {"fs": {"command": "npx", "args": ["-y", "fs"]}}}, indent=2),
    )
    global_text = read_exact(config)

    result = move_to_project(global_target("fs", config), project)

    destination = project / ".cursor" / "mcp.json"
    assert result.changed is True
    assert result.path == destination
    assert json.loads(destination.read_text()) == {
        "mcpServers": {"fs": {"command": "npx", "args": ["-y", "fs"]}}
    }
    assert json.loads(read_exact(config)) == {"mcpServers": {}}
    assert read_exact(config) != global_text


def test_moving_preserves_comments_in_both_files(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(home / ".cursor" / "mcp.json", JSONC_CONFIG)
    project_config = write(
        project / ".cursor" / "mcp.json", '{\n  // project servers\n  "mcpServers": {}\n}\n'
    )

    move_to_project(global_target("middle", config), project)

    assert "// project servers" in read_exact(project_config)
    assert "// top-level comment" in read_exact(config)
    assert server_names(config) == {"first", "last"}
    assert server_names(project_config) == {"middle"}


def test_move_creates_the_project_config_when_missing(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(
        home / ".cursor" / "mcp.json",
        json.dumps({"mcpServers": {"fs": {"command": "npx"}}}),
    )

    move_to_project(global_target("fs", config), project)

    destination = project / ".cursor" / "mcp.json"
    assert json.loads(destination.read_text()) == {"mcpServers": {"fs": {"command": "npx"}}}


def test_claude_global_server_moves_into_mcp_json(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(
        home / ".claude.json",
        json.dumps({"mcpServers": {"fs": {"command": "npx"}}, "other": 1}, indent=2),
    )

    move_to_project(global_target("fs", config, app="claude"), project)

    assert json.loads((project / ".mcp.json").read_text()) == {
        "mcpServers": {"fs": {"command": "npx"}}
    }
    data = json.loads(read_exact(config))
    assert data["mcpServers"] == {}
    assert data["other"] == 1


def test_moving_a_project_scoped_item_is_refused(
    project: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)

    try:
        move_to_project(mcp_target("first", config, project), project)
    except MutationError as error:
        assert "GLOBAL" in str(error)
    else:
        raise AssertionError("expected a MutationError for a project-scoped item")


def test_undo_restores_both_files_after_a_move(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(home / ".cursor" / "mcp.json", JSONC_CONFIG)
    global_before = read_exact(config)

    move_to_project(global_target("middle", config), project)
    entry = undo_last()

    assert entry is not None
    assert read_exact(config) == global_before
    assert not (project / ".cursor" / "mcp.json").exists()


def test_multi_step_undo_pops_the_stack(project: Path, config_root: Path) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    original = read_exact(config)

    toggle_item(mcp_target("first", config, project), enabled=False)
    toggle_item(mcp_target("last", config, project), enabled=False)
    assert len(load_history()) == 2

    first_undo = undo_last()

    assert first_undo is not None
    assert "last" in first_undo["action"]
    assert server_names(config) == {"middle", "last"}

    second_undo = undo_last()

    assert second_undo is not None
    assert "first" in second_undo["action"]
    assert read_exact(config) == original
    assert load_history() == []
    assert undo_last() is None


def test_undo_restores_the_stash_state(project: Path, config_root: Path) -> None:
    from prompttax.mutator import load_stash

    config = write(project / ".mcp.json", JSONC_CONFIG)

    toggle_item(mcp_target("middle", config, project), enabled=False)
    assert load_stash() != {}

    undo_last()

    assert load_stash() == {}


def test_get_recent_diff_returns_a_unified_diff(project: Path, config_root: Path) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)

    toggle_item(mcp_target("middle", config, project), enabled=False)

    diff = get_recent_diff()

    assert "--- a/" in diff
    assert "+++ b/" in diff
    assert "disable MCP server 'middle'" in diff
    assert '-    "middle": {' in diff


def test_get_recent_diff_is_empty_without_history(config_root: Path) -> None:
    assert get_recent_diff() == ""


def test_undo_restores_a_moved_skill_directory(
    project: Path, home: Path, config_root: Path
) -> None:
    manifest = write(
        home / ".claude" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---\nbody"
    )
    target = Target(
        kind=ItemKind.SKILL,
        name="alpha",
        scope=Scope.GLOBAL,
        app="claude",
        path=manifest.parent,
    )

    move_to_project(target, project)
    destination = project / ".claude" / "skills" / "alpha"
    assert destination.exists()
    assert not manifest.parent.exists()

    undo_last()

    assert manifest.exists()
    assert not destination.exists()
    assert discover(project, len, home=home).items[0].name == "alpha"
