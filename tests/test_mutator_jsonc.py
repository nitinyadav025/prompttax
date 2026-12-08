from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompttax import mutator
from prompttax.mutator import (
    MutationError,
    find_object,
    insert_member,
    load_stash,
    locate_entry,
    read_exact,
    remove_member,
    toggle_item,
)
from prompttax.scanner import parse_jsonc

from .conftest import JSONC_CONFIG, mcp_target, write

ENTRY_NAMES = ["first", "middle", "last"]


def test_parse_object_reports_exact_member_spans() -> None:
    container = find_object(JSONC_CONFIG, ("mcpServers",))

    assert [member.key for member in container.members] == ENTRY_NAMES
    for member in container.members:
        assert JSONC_CONFIG[member.key_start] == '"'
        assert JSONC_CONFIG[member.key_start : member.key_end].strip('"') == member.key
        assert JSONC_CONFIG[member.value_start] == "{"
        assert JSONC_CONFIG[member.value_end - 1] == "}"


def test_find_object_walks_nested_keys() -> None:
    text = '{"a": {"b": {"c": 1}}}'

    span = find_object(text, ("a", "b"))

    assert text[span.start : span.end] == '{"c": 1}'


def test_locate_entry_supports_the_vscode_servers_key() -> None:
    text = '{"servers": {"local": {"command": "node"}}}'

    location = locate_entry(text, "local", [("mcpServers",), ("servers",)])

    assert location is not None
    assert location.path == ("servers",)


def test_locate_entry_returns_none_for_a_missing_name() -> None:
    assert locate_entry(JSONC_CONFIG, "absent", [("mcpServers",)]) is None


def test_parse_object_rejects_a_document_that_is_not_an_object() -> None:
    with pytest.raises(mutator.JsoncError):
        find_object("[1, 2]", ())


@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_disable_then_enable_round_trips_byte_for_byte(
    name: str, project: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    target = mcp_target(name, config, project)

    disabled = toggle_item(target, enabled=False)

    assert disabled.changed is True
    assert read_exact(config) != JSONC_CONFIG

    restored = toggle_item(target, enabled=True)

    assert restored.changed is True
    assert read_exact(config) == JSONC_CONFIG


ALL_COMMENTS = [
    "// top-level comment",
    "/* block comment before first */",
    "// inline comment",
    "// comment before middle",
    "// trailing comment after last",
]


@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_disabling_keeps_every_comment_outside_the_removed_entry(
    name: str, project: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    member = next(
        item
        for item in find_object(JSONC_CONFIG, ("mcpServers",)).members
        if item.key == name
    )
    entry_text = JSONC_CONFIG[member.key_start : member.value_end]

    toggle_item(mcp_target(name, config, project), enabled=False)

    text = read_exact(config)
    for comment in ALL_COMMENTS:
        if comment in entry_text:
            assert comment not in text
        else:
            assert comment in text
    assert '"other": {"keep": true}' in text

    data = parse_jsonc(text)
    assert name not in data["mcpServers"]
    assert set(data["mcpServers"]) == set(ENTRY_NAMES) - {name}
    assert data["other"] == {"keep": True}


@pytest.mark.parametrize("name", ENTRY_NAMES)
def test_the_removed_entry_is_stashed_verbatim(
    name: str, project: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    original_entry = next(
        member
        for member in find_object(JSONC_CONFIG, ("mcpServers",)).members
        if member.key == name
    )
    expected = JSONC_CONFIG[original_entry.key_start : original_entry.value_end]

    toggle_item(mcp_target(name, config, project), enabled=False)

    record = next(iter(load_stash().values()))
    assert record["entry"] == expected
    assert record["name"] == name
    assert record["config"] == str(config)
    assert record["container"] == ["mcpServers"]


def test_a_backup_is_written_before_the_config_changes(
    project: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)

    toggle_item(mcp_target("middle", config, project), enabled=False)

    backups = list((config_root / "backups").iterdir())
    assert len(backups) == 1
    assert backups[0].name.endswith(".mcp.json")
    assert backups[0].read_text() == JSONC_CONFIG


def test_no_temporary_files_are_left_behind(project: Path, config_root: Path) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)

    toggle_item(mcp_target("first", config, project), enabled=False)

    assert sorted(path.name for path in project.iterdir()) == [".git", ".mcp.json"]


def test_a_malformed_config_is_left_untouched(project: Path, config_root: Path) -> None:
    config = write(project / ".mcp.json", "{ this is not json")

    result = toggle_item(mcp_target("first", config, project), enabled=False)

    assert result.changed is False
    assert read_exact(config) == "{ this is not json"


def test_patched_output_is_validated_before_writing(
    project: Path, config_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)
    monkeypatch.setattr(
        mutator, "remove_member", lambda text, location: ("{ broken", 0, "")
    )

    with pytest.raises(MutationError):
        toggle_item(mcp_target("first", config, project), enabled=False)

    assert read_exact(config) == JSONC_CONFIG
    assert load_stash() == {}


def test_enabling_a_server_that_was_never_stashed_changes_nothing(
    project: Path, config_root: Path
) -> None:
    config = write(project / ".mcp.json", JSONC_CONFIG)

    result = toggle_item(mcp_target("first", config, project), enabled=True)

    assert result.changed is False
    assert read_exact(config) == JSONC_CONFIG


def test_remove_member_handles_a_single_entry_object() -> None:
    text = '{\n  "mcpServers": {\n    "only": {"command": "x"}\n  }\n}'

    location = locate_entry(text, "only", [("mcpServers",)])
    assert location is not None
    patched, start, removed = remove_member(text, location)

    assert parse_jsonc(patched) == {"mcpServers": {}}
    assert text[:start] + removed + text[start + len(removed) :] == text


def test_insert_member_appends_after_the_last_entry() -> None:
    text = '{\n  // keep me\n  "mcpServers": {\n    "a": {"command": "x"}\n  }\n}'
    container = find_object(text, ("mcpServers",))

    patched = insert_member(text, container, '"b": {"command": "y"}')

    assert "// keep me" in patched
    assert parse_jsonc(patched)["mcpServers"] == {
        "a": {"command": "x"},
        "b": {"command": "y"},
    }


def test_insert_member_into_an_empty_object() -> None:
    text = '{"mcpServers": {}}'
    container = find_object(text, ("mcpServers",))

    patched = insert_member(text, container, '"a": {"command": "x"}')

    assert parse_jsonc(patched) == {"mcpServers": {"a": {"command": "x"}}}


def test_trailing_comma_followed_by_a_comment_parses() -> None:
    text = '{"mcpServers": {"a": {"command": "x"}, // note\n }}'

    assert parse_jsonc(text) == {"mcpServers": {"a": {"command": "x"}}}


def test_jsonc_strings_containing_comment_markers_are_preserved(
    project: Path, config_root: Path
) -> None:
    text = json.dumps(
        {"mcpServers": {"a": {"command": "x", "note": "a /* not a comment */ // neither"}}}
    )
    config = write(project / ".mcp.json", text)

    toggle_item(mcp_target("a", config, project), enabled=False)

    assert parse_jsonc(read_exact(config)) == {"mcpServers": {}}
