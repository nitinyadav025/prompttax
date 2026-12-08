from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompttax.models import ItemKind, Scope
from prompttax.mutator import (
    MutationError,
    Target,
    current_state,
    list_profiles,
    load_profile,
    read_exact,
    save_profile,
    toggle_item,
    use_profile,
)
from prompttax.scanner import discover

from .conftest import JSONC_CONFIG, mcp_target, server_names, write


def test_save_profile_captures_enabled_and_disabled_state(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    toggle_item(mcp_target("middle", config, project), enabled=False)

    discovery = discover(project, len, home=home)
    path = save_profile("focus", discovery.items, project_dir=project, home=home)

    profile = json.loads(path.read_text())
    assert profile["name"] == "focus"
    states = {entry["name"]: entry["enabled"] for entry in profile["entries"]}
    assert states == {"first": True, "middle": False, "last": True}
    assert path == config_root / "profiles" / "focus.json"


def test_list_profiles_returns_saved_names(
    project: Path, home: Path, config_root: Path
) -> None:
    write(project / ".mcp.json", JSONC_CONFIG)
    discovery = discover(project, len, home=home)

    save_profile("focus", discovery.items, project_dir=project, home=home)
    save_profile("full", discovery.items, project_dir=project, home=home)

    assert list_profiles() == ["focus", "full"]


def test_list_profiles_is_empty_without_a_profiles_directory(config_root: Path) -> None:
    assert list_profiles() == []


def test_save_toggle_then_use_profile_restores_the_exact_configuration(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    save_profile(
        "focus", discover(project, len, home=home).items, project_dir=project, home=home
    )

    for name in ("first", "middle"):
        toggle_item(mcp_target(name, config, project), enabled=False)
    assert server_names(config) == {"last"}

    results = use_profile(
        "focus", discover(project, len, home=home).items, project_dir=project, home=home
    )

    assert [result.changed for result in results] == [True, True]
    assert read_exact(config) == JSONC_CONFIG


def test_use_profile_disables_servers_that_the_profile_turned_off(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    toggle_item(mcp_target("last", config, project), enabled=False)
    save_profile(
        "lean", discover(project, len, home=home).items, project_dir=project, home=home
    )
    toggle_item(mcp_target("last", config, project), enabled=True)

    results = use_profile(
        "lean", discover(project, len, home=home).items, project_dir=project, home=home
    )

    assert [result.action for result in results] == ["disable"]
    assert server_names(config) == {"first", "middle"}


def test_use_profile_is_a_no_op_when_the_state_already_matches(
    project: Path, home: Path, config_root: Path
) -> None:
    write(project / ".mcp.json", JSONC_CONFIG)
    discovery = discover(project, len, home=home)
    save_profile("focus", discovery.items, project_dir=project, home=home)

    results = use_profile(
        "focus", discover(project, len, home=home).items, project_dir=project, home=home
    )

    assert results == []


def test_use_profile_restores_a_parked_global_skill(
    project: Path, home: Path, config_root: Path
) -> None:
    manifest = write(
        home / ".claude" / "skills" / "alpha" / "SKILL.md", "---\nname: alpha\n---\nbody"
    )
    discovery = discover(project, len, home=home)
    save_profile("focus", discovery.items, project_dir=project, home=home)
    toggle_item(
        Target(
            kind=ItemKind.SKILL,
            name="alpha",
            scope=Scope.GLOBAL,
            app="claude",
            path=manifest.parent,
        ),
        enabled=False,
    )
    assert not manifest.parent.exists()

    results = use_profile(
        "focus", discover(project, len, home=home).items, project_dir=project, home=home
    )

    assert [result.changed for result in results] == [True]
    assert manifest.exists()


def test_current_state_reports_stashed_servers_as_disabled(
    project: Path, home: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    toggle_item(mcp_target("middle", config, project), enabled=False)

    entries = current_state(
        discover(project, len, home=home).items, project_dir=project, home=home
    )

    states = {entry.name: entry.enabled for entry in entries}
    assert states == {"first": True, "middle": False, "last": True}


def test_unknown_profile_raises(config_root: Path) -> None:
    with pytest.raises(MutationError):
        load_profile("missing")


def test_profile_names_reject_path_separators(config_root: Path) -> None:
    with pytest.raises(MutationError):
        save_profile("../escape", [], project_dir=Path("/tmp"))
