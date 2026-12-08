from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from prompttax.models import ItemKind, LoadMode, Scope
from prompttax.scanner import discover

from .conftest import write


def skills(discovery) -> dict[str, object]:
    return {item.name: item for item in discovery.items if item.kind is ItemKind.SKILL}


def test_skill_frontmatter_is_eager_and_body_plus_bundled_files_are_lazy(
    project: Path, home: Path, counter: Callable[[str], int], tokenizer
) -> None:
    frontmatter = "---\nname: alpha\ndescription: Does alpha things\n---\n"
    body = "# Alpha\n" + "body text " * 40
    reference = "reference content " * 10
    script = "print('hello')\n"
    write(project / ".claude" / "skills" / "alpha" / "SKILL.md", frontmatter + body)
    write(project / ".claude" / "skills" / "alpha" / "reference.md", reference)
    write(project / ".claude" / "skills" / "alpha" / "scripts" / "run.py", script)

    item = skills(discover(project, counter, home=home))["alpha"]

    assert item.scope is Scope.PROJECT
    assert item.source_app == "claude"
    assert item.load_mode is LoadMode.EAGER
    assert item.eager_tokens == tokenizer.count("alpha\nDoes alpha things")
    assert item.lazy_tokens == (
        tokenizer.count(body) + tokenizer.count(reference) + tokenizer.count(script)
    )
    assert item.bundled_files == ["reference.md", "scripts/run.py"]
    assert item.warnings == []


def test_skill_without_frontmatter_warns_and_counts_whole_file_as_eager(
    project: Path, home: Path, counter: Callable[[str], int], tokenizer
) -> None:
    text = "# Alpha\nno frontmatter here\n" + "x " * 30
    write(project / ".claude" / "skills" / "alpha" / "SKILL.md", text)

    item = skills(discover(project, counter, home=home))["alpha"]

    assert item.eager_tokens == tokenizer.count(text)
    assert item.lazy_tokens == 0
    assert any("frontmatter" in warning.lower() for warning in item.warnings)


def test_skill_with_unterminated_frontmatter_warns_and_counts_whole_file_as_eager(
    project: Path, home: Path, counter: Callable[[str], int], tokenizer
) -> None:
    text = "---\nname: broken\ndescription: never closed\n# body\n"
    write(project / ".claude" / "skills" / "broken" / "SKILL.md", text)

    item = skills(discover(project, counter, home=home))["broken"]

    assert item.eager_tokens == tokenizer.count(text)
    assert item.lazy_tokens == 0
    assert any("frontmatter" in warning.lower() for warning in item.warnings)


def test_global_skills_are_discovered_for_every_supported_directory(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(home / ".claude" / "skills" / "g-claude" / "SKILL.md", "---\nname: g-claude\n---\nbody")
    write(home / ".agents" / "skills" / "g-agents" / "SKILL.md", "---\nname: g-agents\n---\nbody")
    write(
        home / ".commandcode" / "skills" / "g-cc" / "SKILL.md",
        "---\nname: g-cc\n---\nbody",
    )

    found = skills(discover(project, counter, home=home))

    assert {"g-claude", "g-agents", "g-cc"} <= set(found)
    assert all(found[name].scope is Scope.GLOBAL for name in ("g-claude", "g-agents", "g-cc"))
    assert found["g-claude"].source_app == "claude"
    assert found["g-agents"].source_app == "codex"
    assert found["g-cc"].source_app == "commandcode"


def test_project_skills_are_discovered_for_every_supported_directory(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(project / ".claude" / "skills" / "p-claude" / "SKILL.md", "---\nname: p-claude\n---\nb")
    write(project / ".agents" / "skills" / "p-agents" / "SKILL.md", "---\nname: p-agents\n---\nb")
    write(project / ".commandcode" / "skills" / "p-cc" / "SKILL.md", "---\nname: p-cc\n---\nb")

    found = skills(discover(project, counter, home=home))

    assert {"p-claude", "p-agents", "p-cc"} <= set(found)
    assert all(found[name].scope is Scope.PROJECT for name in ("p-claude", "p-agents", "p-cc"))


def test_commandcode_disabled_skills_are_filtered_by_project_and_user_settings(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(project / ".commandcode" / "skills" / "keep" / "SKILL.md", "---\nname: keep\n---\nbody")
    write(project / ".commandcode" / "skills" / "drop-project" / "SKILL.md", "---\nname: drop-project\n---\nbody")
    write(home / ".commandcode" / "skills" / "drop-user" / "SKILL.md", "---\nname: drop-user\n---\nbody")
    write(home / ".commandcode" / "skills" / "keep-user" / "SKILL.md", "---\nname: keep-user\n---\nbody")
    write(
        project / ".commandcode" / "settings.json",
        json.dumps({"disabledSkills": ["drop-project"]}),
    )
    write(
        home / ".commandcode" / "settings.json",
        json.dumps({"disabledSkills": ["drop-user"]}),
    )

    found = skills(discover(project, counter, home=home))

    assert {"keep", "keep-user"} <= set(found)
    assert "drop-project" not in found
    assert "drop-user" not in found


def test_disabled_skills_do_not_hide_skills_from_other_apps(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(project / ".claude" / "skills" / "shared" / "SKILL.md", "---\nname: shared\n---\nbody")
    write(project / ".commandcode" / "settings.json", json.dumps({"disabledSkills": ["shared"]}))

    found = skills(discover(project, counter, home=home))

    assert "shared" in found
