from __future__ import annotations

from pathlib import Path
from typing import Callable

import pytest

from prompttax.models import ItemKind, LoadMode, Scope
from prompttax.scanner import discover

from .conftest import write


def rules(discovery) -> list:
    return [item for item in discovery.items if item.kind is ItemKind.RULE]


def find_rule(discovery, path: Path):
    return next(item for item in rules(discovery) if item.source_path == path)


@pytest.mark.parametrize(
    ("frontmatter", "expected_mode"),
    [
        ("---\nalwaysApply: true\n---\n", LoadMode.EAGER),
        ("---\nglobs: [\"src/**/*.py\"]\n---\n", LoadMode.LAZY),
        ("---\ndescription: only when relevant\n---\n", LoadMode.LAZY),
    ],
)
def test_cursor_mdc_load_mode_follows_frontmatter(
    project: Path,
    home: Path,
    counter: Callable[[str], int],
    tokenizer,
    frontmatter: str,
    expected_mode: LoadMode,
) -> None:
    body = "rule body " * 20
    text = frontmatter + body
    path = write(project / ".cursor" / "rules" / "style.mdc", text)

    item = find_rule(discover(project, counter, home=home), path)

    assert item.source_app == "cursor"
    assert item.load_mode is expected_mode
    if expected_mode is LoadMode.EAGER:
        assert item.eager_tokens == tokenizer.count(text)
        assert item.lazy_tokens == 0
    else:
        assert item.eager_tokens == 0
        assert item.lazy_tokens == tokenizer.count(text)


def test_claude_md_is_discovered_in_parent_directories_up_to_git_root(
    project: Path, home: Path, counter: Callable[[str], int], tokenizer
) -> None:
    root_rules = write(project / "CLAUDE.md", "root level rules")
    deep = project / "src" / "deep"
    deep.mkdir(parents=True)

    item = find_rule(discover(deep, counter, home=home), root_rules)

    assert item.scope is Scope.PROJECT
    assert item.source_app == "claude"
    assert item.eager_tokens == tokenizer.count("root level rules")


def test_claude_local_md_and_global_claude_md_are_discovered(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    local_rules = write(project / "CLAUDE.local.md", "local rules")
    global_rules = write(home / ".claude" / "CLAUDE.md", "global rules")

    discovery = discover(project, counter, home=home)

    assert find_rule(discovery, local_rules).scope is Scope.PROJECT
    assert find_rule(discovery, global_rules).scope is Scope.GLOBAL


def test_claude_rules_directory_files_are_discovered(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    path = write(project / ".claude" / "rules" / "testing.md", "testing rules")

    item = find_rule(discover(project, counter, home=home), path)

    assert item.scope is Scope.PROJECT
    assert item.load_mode is LoadMode.EAGER


def test_agents_md_and_other_editor_rule_files_are_discovered(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    agents = write(project / "AGENTS.md", "agents rules")
    cursor_rules = write(project / ".cursorrules", "cursor rules")
    copilot = write(project / ".github" / "copilot-instructions.md", "copilot rules")
    windsurf = write(project / ".windsurfrules", "windsurf rules")
    windsurf_rule = write(project / ".windsurf" / "rules" / "style.md", "windsurf rule")
    codex_global = write(home / ".codex" / "AGENTS.md", "codex global rules")

    discovery = discover(project, counter, home=home)
    by_path = {item.source_path: item for item in rules(discovery)}

    assert by_path[agents].source_app == "codex"
    assert by_path[cursor_rules].source_app == "cursor"
    assert by_path[copilot].source_app == "vscode"
    assert by_path[windsurf].source_app == "windsurf"
    assert by_path[windsurf_rule].source_app == "windsurf"
    assert by_path[codex_global].scope is Scope.GLOBAL


def test_claude_md_imports_become_eager_items_with_a_note(
    project: Path, home: Path, counter: Callable[[str], int], tokenizer
) -> None:
    write(project / "CLAUDE.md", "# Root\n@docs/extra.md\n")
    imported = write(project / "docs" / "extra.md", "extra rules text")

    item = find_rule(discover(project, counter, home=home), imported)

    assert item.load_mode is LoadMode.EAGER
    assert item.eager_tokens == tokenizer.count("extra rules text")
    assert any("import" in warning.lower() for warning in item.warnings)


def test_circular_imports_are_visited_once(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(project / "CLAUDE.md", "@a.md\n")
    a_path = write(project / "a.md", "@b.md\nA body")
    b_path = write(project / "b.md", "@a.md\nB body")

    paths = [item.source_path for item in rules(discover(project, counter, home=home))]

    assert a_path in paths
    assert b_path in paths
    assert len(paths) == len(set(paths))


def test_missing_import_adds_a_warning_to_the_importing_file(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    claude_md = write(project / "CLAUDE.md", "@nope.md\n")

    item = find_rule(discover(project, counter, home=home), claude_md)

    assert any("nope.md" in warning for warning in item.warnings)
