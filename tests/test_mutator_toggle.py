from __future__ import annotations

import json
import subprocess
from pathlib import Path

from prompttax.models import ItemKind, Scope
from prompttax.mutator import Target, read_exact, toggle_item
from prompttax.scanner import discover

from .conftest import mcp_target, write

STDIO_ENTRY = {
    "command": "npx",
    "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
    "env": {"FS_ROOT": "/tmp", "TOKEN": "abc123"},
}
HTTP_ENTRY = {
    "url": "https://api.example.com/mcp",
    "headers": {"Authorization": "Bearer secret", "X-Trace": "1"},
}


def git_repo(path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=path, check=True, capture_output=True)
    subprocess.run(["git", "add", "-A"], cwd=path, check=True, capture_output=True)


def rule_target(path: Path) -> Target:
    return Target(
        kind=ItemKind.RULE,
        name=path.name,
        scope=Scope.PROJECT,
        app="claude",
        path=path,
    )


def skill_target(path: Path, *, app: str, scope: Scope) -> Target:
    return Target(
        kind=ItemKind.SKILL,
        name=path.name,
        scope=scope,
        app=app,
        path=path,
    )


def test_disable_then_enable_restores_command_args_and_env(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(
        project / ".mcp.json", json.dumps({"mcpServers": {"fs": STDIO_ENTRY}}, indent=2) + "\n"
    )
    original = read_exact(config)
    target = mcp_target("fs", config, project)

    toggle_item(target, enabled=False)

    assert discover(project, len, home=home).mcp_specs == []

    toggle_item(target, enabled=True)

    spec = discover(project, len, home=home).mcp_specs[0]
    assert spec.command == "npx"
    assert spec.args == ["-y", "@modelcontextprotocol/server-filesystem", "."]
    assert spec.env == {"FS_ROOT": "/tmp", "TOKEN": "abc123"}
    assert read_exact(config) == original


def test_disable_then_enable_restores_url_and_headers(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(
        project / ".mcp.json", json.dumps({"mcpServers": {"remote": HTTP_ENTRY}}, indent=2)
    )
    original = read_exact(config)
    target = mcp_target("remote", config, project)

    toggle_item(target, enabled=False)
    toggle_item(target, enabled=True)

    spec = discover(project, len, home=home).mcp_specs[0]
    assert spec.url == "https://api.example.com/mcp"
    assert spec.headers == {"Authorization": "Bearer secret", "X-Trace": "1"}
    assert read_exact(config) == original


def test_global_skill_is_parked_and_restored(home: Path, config_root: Path) -> None:
    manifest = write(
        home / ".claude" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---\nbody"
    )
    parked = config_root / "disabled_skills" / "claude" / "alpha"
    target = skill_target(manifest.parent, app="claude", scope=Scope.GLOBAL)

    disabled = toggle_item(target, enabled=False)

    assert disabled.changed is True
    assert not manifest.parent.exists()
    assert (parked / "SKILL.md").read_text() == "---\nname: alpha\n---\nbody"

    restored = toggle_item(target, enabled=True)

    assert restored.changed is True
    assert manifest.exists()
    assert not parked.exists()


def test_global_skill_toggle_is_refused_when_the_destination_exists(
    home: Path, config_root: Path
) -> None:
    manifest = write(home / ".claude" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---")
    write(config_root / "disabled_skills" / "claude" / "alpha" / "SKILL.md", "other")

    try:
        toggle_item(skill_target(manifest.parent, app="claude", scope=Scope.GLOBAL), enabled=False)
    except Exception as error:  # noqa: BLE001 - asserting the guard type below
        assert "already exists" in str(error)
    else:
        raise AssertionError("expected a MutationError when the parked skill already exists")


def test_commandcode_skill_toggles_the_disabled_skills_setting(
    project: Path, home: Path, config_root: Path
) -> None:
    manifest = write(
        project / ".commandcode" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---\nbody"
    )
    settings = write(
        project / ".commandcode" / "settings.json", json.dumps({"other": True}, indent=2)
    )
    target = skill_target(manifest.parent, app="commandcode", scope=Scope.PROJECT)

    toggle_item(target, enabled=False)

    data = json.loads(settings.read_text())
    assert data["disabledSkills"] == ["alpha"]
    assert data["other"] is True
    assert discover(project, len, home=home).items == []

    toggle_item(target, enabled=True)

    assert json.loads(settings.read_text())["disabledSkills"] == []
    assert [item.name for item in discover(project, len, home=home).items] == ["alpha"]


def test_toggling_an_already_enabled_commandcode_skill_changes_nothing(
    project: Path, config_root: Path
) -> None:
    manifest = write(
        project / ".commandcode" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---"
    )
    settings = write(project / ".commandcode" / "settings.json", "{}\n")
    before = read_exact(settings)

    result = toggle_item(
        skill_target(manifest.parent, app="commandcode", scope=Scope.PROJECT), enabled=False
    )
    after_disable = read_exact(settings)

    again = toggle_item(
        skill_target(manifest.parent, app="commandcode", scope=Scope.PROJECT), enabled=False
    )

    assert result.changed is True
    assert again.changed is False
    assert read_exact(settings) == after_disable
    assert read_exact(settings) != before


def test_git_tracked_project_rule_refuses_the_rename(tmp_path: Path, config_root: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    rule = write(repo / "CLAUDE.md", "project rules")
    git_repo(repo)
    target = rule_target(rule)

    result = toggle_item(target, enabled=False)

    assert result.changed is False
    assert result.git_warning is not None
    assert "git" in result.git_warning.message
    assert rule.exists()
    assert not (repo / "CLAUDE.md.prompttax-disabled").exists()


def test_git_tracked_project_rule_is_renamed_when_forced(
    tmp_path: Path, config_root: Path
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    rule = write(repo / "CLAUDE.md", "project rules")
    git_repo(repo)
    target = rule_target(rule)

    forced = toggle_item(target, enabled=False, force=True)

    assert forced.changed is True
    assert forced.git_warning is None
    assert not rule.exists()
    assert (repo / "CLAUDE.md.prompttax-disabled").read_text() == "project rules"

    restored = toggle_item(target, enabled=True)

    assert restored.changed is True
    assert rule.read_text() == "project rules"


def test_untracked_project_rule_is_disabled_without_force(
    project: Path, config_root: Path
) -> None:
    rule = write(project / "CLAUDE.md", "project rules")

    result = toggle_item(rule_target(rule), enabled=False)

    assert result.changed is True
    assert result.git_warning is None
    assert not rule.exists()
    assert (project / "CLAUDE.md.prompttax-disabled").exists()


def test_git_tracked_project_skill_refuses_the_rename(
    tmp_path: Path, config_root: Path
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    manifest = write(repo / ".claude" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---")
    git_repo(repo)
    target = skill_target(manifest.parent, app="claude", scope=Scope.PROJECT)

    result = toggle_item(target, enabled=False)

    assert result.changed is False
    assert result.git_warning is not None
    assert manifest.exists()
