from __future__ import annotations

import difflib
import json
import os
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from .models import ContextItem, ItemKind, Scope
from .scanner import PROJECT_MCP_CONFIGS, SKILL_DIRS, parse_jsonc

DISABLED_SUFFIX = ".prompttax-disabled"
PROJECT_MCP_TARGETS = {app: (relative, key) for relative, key, app in PROJECT_MCP_CONFIGS}
SKILL_DIR_BY_APP = {app: relative for relative, app in SKILL_DIRS}


class MutationError(RuntimeError):
    """Raised when a mutation cannot be applied safely."""


class JsoncError(MutationError):
    """Raised when the JSONC span finder cannot read the document."""


class GitTrackedWarning(BaseModel):
    path: Path
    message: str


class MutationResult(BaseModel):
    changed: bool
    action: str
    message: str
    path: Path | None = None
    git_warning: GitTrackedWarning | None = None


@dataclass(frozen=True)
class Target:
    kind: ItemKind
    name: str
    scope: Scope
    app: str
    path: Path
    project_dir: Path | None = None


@dataclass(frozen=True)
class Member:
    key: str
    key_start: int
    key_end: int
    value_start: int
    value_end: int
    comma: int | None


@dataclass(frozen=True)
class ObjectSpan:
    start: int
    end: int
    members: tuple[Member, ...]


@dataclass(frozen=True)
class EntryLocation:
    path: tuple[str, ...]
    container: ObjectSpan
    member: Member


@dataclass(frozen=True)
class StateEntry:
    kind: str
    name: str
    scope: str
    app: str
    path: str
    enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "scope": self.scope,
            "app": self.app,
            "path": self.path,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StateEntry:
        return cls(
            kind=str(data["kind"]),
            name=str(data["name"]),
            scope=str(data["scope"]),
            app=str(data["app"]),
            path=str(data["path"]),
            enabled=bool(data["enabled"]),
        )

    @property
    def key(self) -> tuple[str, str, str, str, str]:
        return (self.kind, self.name, self.scope, self.app, self.path)


def target_of(item: ContextItem, *, project_dir: Path | None = None) -> Target:
    path = item.source_path.parent if item.kind is ItemKind.SKILL else item.source_path
    return Target(
        kind=item.kind,
        name=item.name,
        scope=item.scope,
        app=item.source_app,
        path=path,
        project_dir=project_dir,
    )


def config_root() -> Path:
    override = os.environ.get("PROMPTTAX_CONFIG_DIR")
    return Path(override).expanduser() if override else Path.home() / ".config" / "prompttax"


def read_exact(path: Path) -> str:
    with open(path, encoding="utf-8", newline="") as handle:
        return handle.read()


def write_exact(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.prompttax-tmp")
    with open(temporary, "w", encoding="utf-8", newline="") as handle:
        handle.write(text)
    os.replace(temporary, path)


def safe_name(path: Path) -> str:
    text = str(path)
    for char in ("/", "\\", ":"):
        text = text.replace(char, "_")
    return text.strip("_")


def backup_file(path: Path) -> Path | None:
    if not path.is_file():
        return None
    directory = config_root() / "backups"
    directory.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
    destination = directory / f"{stamp}_{safe_name(path)}"
    shutil.copy2(path, destination)
    return destination


def _skip_trivia(text: str, index: int) -> int:
    length = len(text)
    while index < length:
        char = text[index]
        if char in " \t\r\n":
            index += 1
        elif text.startswith("//", index):
            newline = text.find("\n", index)
            index = length if newline == -1 else newline + 1
        elif text.startswith("/*", index):
            close = text.find("*/", index + 2)
            index = length if close == -1 else close + 2
        else:
            break
    return index


def _string_end(text: str, start: int) -> int:
    index = start + 1
    while index < len(text):
        if text[index] == "\\":
            index += 2
            continue
        if text[index] == '"':
            return index + 1
        index += 1
    return len(text)


def _container_end(text: str, index: int) -> int:
    depth = 0
    position = index
    length = len(text)
    while position < length:
        char = text[position]
        if char == '"':
            position = _string_end(text, position)
            continue
        if text.startswith("//", position) or text.startswith("/*", position):
            position = _skip_trivia(text, position)
            continue
        if char in "{[":
            depth += 1
        elif char in "}]":
            depth -= 1
            if depth == 0:
                return position + 1
        position += 1
    raise JsoncError("unterminated container")


def _value_end(text: str, index: int) -> int:
    if index >= len(text):
        raise JsoncError("unexpected end of document")
    char = text[index]
    if char == '"':
        return _string_end(text, index)
    if char in "{[":
        return _container_end(text, index)
    end = index
    while end < len(text) and text[end] not in ",}] \t\r\n":
        end += 1
    if end == index:
        raise JsoncError(f"unexpected character {char!r} at offset {index}")
    return end


def parse_object(text: str, open_index: int) -> ObjectSpan:
    members: list[Member] = []
    index = _skip_trivia(text, open_index + 1)
    length = len(text)
    while index < length:
        char = text[index]
        if char == "}":
            return ObjectSpan(open_index, index + 1, tuple(members))
        if char == ",":
            index = _skip_trivia(text, index + 1)
            continue
        if char != '"':
            raise JsoncError(f"expected a member key at offset {index}")
        key_start = index
        key_end = _string_end(text, key_start)
        try:
            key = json.loads(text[key_start:key_end])
        except json.JSONDecodeError as error:
            raise JsoncError(f"invalid key at offset {key_start}: {error}") from error
        index = _skip_trivia(text, key_end)
        if index >= length or text[index] != ":":
            raise JsoncError(f"expected ':' after key '{key}'")
        index = _skip_trivia(text, index + 1)
        value_start = index
        value_end = _value_end(text, value_start)
        after = _skip_trivia(text, value_end)
        comma = after if after < length and text[after] == "," else None
        members.append(Member(key, key_start, key_end, value_start, value_end, comma))
        index = _skip_trivia(text, after + 1) if comma is not None else after
    raise JsoncError("unterminated object")


def _root_open(text: str) -> int:
    index = _skip_trivia(text, 0)
    if index >= len(text) or text[index] != "{":
        raise JsoncError("document root is not an object")
    return index


def find_object(text: str, path: tuple[str, ...]) -> ObjectSpan:
    span = parse_object(text, _root_open(text))
    for key in path:
        member = next((item for item in span.members if item.key == key), None)
        if member is None:
            raise JsoncError(f"key '{key}' not found")
        if text[member.value_start] != "{":
            raise JsoncError(f"key '{key}' is not an object")
        span = parse_object(text, member.value_start)
    return span


def container_paths(config: Path, scope: Scope, project_dir: Path | None) -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    if config.name == ".claude.json" and project_dir is not None and scope is Scope.PROJECT:
        paths.append(("projects", str(project_dir), "mcpServers"))
    paths.extend([("mcpServers",), ("servers",)])
    return paths


def locate_entry(
    text: str, name: str, paths: Iterable[tuple[str, ...]]
) -> EntryLocation | None:
    for path in paths:
        try:
            container = find_object(text, path)
        except JsoncError:
            continue
        member = next((item for item in container.members if item.key == name), None)
        if member is not None:
            return EntryLocation(path, container, member)
    return None


def remove_member(text: str, location: EntryLocation) -> tuple[str, int, str]:
    member = location.member
    if member.comma is not None:
        start, end = member.key_start, member.comma + 1
    else:
        members = location.container.members
        position = members.index(member)
        previous = members[position - 1].comma if position else None
        start = previous if previous is not None else member.key_start
        end = member.value_end
    return text[:start] + text[end:], start, text[start:end]


def _line_indent(text: str, index: int) -> str:
    line_start = text.rfind("\n", 0, index) + 1
    candidate = text[line_start:index]
    return candidate if candidate.strip() == "" else "  "


def insert_member(text: str, container: ObjectSpan, raw: str) -> str:
    close = container.end - 1
    if container.members:
        indent = _line_indent(text, container.members[0].key_start)
        last = container.members[-1]
        if last.comma is None:
            text = text[: last.value_end] + "," + text[last.value_end :]
            close += 1
    else:
        indent = "  "
    prefix = "" if text[:close].endswith("\n") else "\n"
    return text[:close] + prefix + indent + raw + "\n" + text[close:]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _write_json(path: Path, payload: Any) -> None:
    write_exact(path, json.dumps(payload, indent=2) + "\n")


def _stash_path() -> Path:
    return config_root() / "stash.json"


def load_stash() -> dict[str, Any]:
    try:
        data = json.loads(_stash_path().read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _stash_key(config: Path, name: str) -> str:
    return f"{config}::{name}"


def _history_path() -> Path:
    return config_root() / "history.json"


def load_history() -> list[dict[str, Any]]:
    try:
        data = json.loads(_history_path().read_text())
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _unified_diff(before: str, after: str, label: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{label}",
            tofile=f"b/{label}",
        )
    )


def _validate_jsonc(text: str, path: Path) -> None:
    try:
        parse_jsonc(text)
    except json.JSONDecodeError as error:
        raise MutationError(f"patched {path} would not parse: {error}") from error


class _Transaction:
    def __init__(self, action: str) -> None:
        self.action = action
        self.operations: list[dict[str, Any]] = []
        self.diffs: list[str] = []

    def write(self, path: Path, text: str) -> None:
        _validate_jsonc(text, path)
        before = read_exact(path) if path.is_file() else None
        backup = backup_file(path)
        write_exact(path, text)
        self.operations.append(
            {
                "kind": "write",
                "path": str(path),
                "backup": str(backup) if backup is not None else None,
            }
        )
        self.diffs.append(_unified_diff(before or "", text, str(path)))

    def move(self, source: Path, destination: Path) -> None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source), str(destination))
        self.operations.append(
            {"kind": "move", "path": str(source), "destination": str(destination)}
        )

    def commit(self) -> dict[str, Any]:
        entries = load_history()
        entry = {
            "action": self.action,
            "created_at": _now(),
            "operations": self.operations,
            "diff": "".join(self.diffs),
        }
        entries.append(entry)
        _write_json(_history_path(), entries)
        return entry


def get_recent_diff(limit: int = 5) -> str:
    chunks: list[str] = []
    for entry in reversed(load_history()[-limit:]):
        diff = str(entry.get("diff") or "")
        if not diff:
            ops = entry.get("operations") or []
            moves = [
                f"  move: {op.get('path')} -> {op.get('destination')}"
                for op in ops
                if op.get("kind") == "move"
            ]
            if not moves:
                continue
            diff = "\n".join(moves) + "\n"
        chunks.append(f"# {entry.get('action')} ({entry.get('created_at')})\n{diff}")
    return "\n".join(chunks)


def undo_last() -> dict[str, Any] | None:
    entries = load_history()
    if not entries:
        return None
    entry = entries.pop()
    for operation in reversed(entry.get("operations", [])):
        kind = operation.get("kind")
        path = Path(operation["path"])
        if kind == "write":
            backup = operation.get("backup")
            if backup is None:
                if path.exists():
                    path.unlink()
            else:
                _restore_file(path, Path(backup))
        elif kind == "move":
            destination = Path(operation["destination"])
            if destination.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(destination), str(path))
    _write_json(_history_path(), entries)
    return entry


def _restore_file(path: Path, backup: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.prompttax-tmp")
    shutil.copy2(backup, temporary)
    os.replace(temporary, path)


def is_git_tracked(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        exact = subprocess.run(
            ["git", "ls-files", "--error-unmatch", "--", path.name],
            cwd=path.parent,
            capture_output=True,
            text=True,
        )
        if exact.returncode == 0:
            return True
        if not path.is_dir():
            return False
        listing = subprocess.run(
            ["git", "ls-files", "--", path.name],
            cwd=path.parent,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(listing.stdout.strip())


def _git_guard(path: Path, force: bool) -> GitTrackedWarning | None:
    if force or not is_git_tracked(path):
        return None
    return GitTrackedWarning(
        path=path,
        message=f"{path} is tracked by git; re-run with --force to modify it",
    )


def toggle_item(
    item: ContextItem | Target,
    *,
    enabled: bool = True,
    force: bool = False,
    _transaction: _Transaction | None = None,
) -> MutationResult:
    target = target_of(item) if isinstance(item, ContextItem) else item
    if target.kind is ItemKind.MCP_SERVER:
        return _toggle_mcp(target, enabled, transaction=_transaction)
    if target.kind is ItemKind.SKILL:
        return _toggle_skill(target, enabled, force, transaction=_transaction)
    return _rename_in_place(target, enabled, force, transaction=_transaction)


def apply_batch(
    changes: Iterable[tuple[Target, bool]], *, force: bool = False
) -> list[MutationResult]:
    """Apply multiple staged toggle changes under a single atomic history entry."""
    items = list(changes)
    if not items:
        return []

    stash = load_stash()

    def sort_key(entry: tuple[int, Target, bool]) -> tuple[int, int]:
        _, target, enabled = entry
        if target.kind is ItemKind.MCP_SERVER and enabled:
            record = stash.get(_stash_key(target.path, target.name))
            span = int(record["span_start"]) if isinstance(record, dict) else 0
            return (0, -span)
        return (1 if enabled else 2, 0)

    ordered = sorted(
        ((index, target, enabled) for index, (target, enabled) in enumerate(items)),
        key=sort_key,
    )
    first_target, first_enabled = ordered[0][1], ordered[0][2]
    label = (
        f"{'enable' if first_enabled else 'disable'} {first_target.kind.value} '{first_target.name}'"
        if len(ordered) == 1
        else f"apply {len(ordered)} staged changes"
    )
    transaction = _Transaction(label)
    applied: list[MutationResult | None] = [None] * len(items)
    for index, target, enabled in ordered:
        applied[index] = toggle_item(
            target, enabled=enabled, force=force, _transaction=transaction
        )
    if transaction.operations:
        transaction.commit()
    return [result for result in applied if result is not None]


def _toggle_mcp(
    target: Target, enabled: bool, *, transaction: _Transaction | None = None
) -> MutationResult:
    if enabled:
        return _restore_mcp(target, transaction=transaction)
    return _disable_mcp(target, transaction=transaction)


def _disable_mcp(
    target: Target, *, transaction: _Transaction | None = None
) -> MutationResult:
    config = target.path
    if not config.is_file():
        return MutationResult(
            changed=False, action="disable", path=config, message=f"{config} does not exist"
        )
    text = read_exact(config)
    location = locate_entry(text, target.name, container_paths(config, target.scope, target.project_dir))
    if location is None:
        return MutationResult(
            changed=False,
            action="disable",
            path=config,
            message=f"'{target.name}' not found in {config}",
        )

    entry = text[location.member.key_start : location.member.value_end]
    new_text, span_start, removed = remove_member(text, location)
    stash = load_stash()
    stash[_stash_key(config, target.name)] = {
        "name": target.name,
        "config": str(config),
        "container": list(location.path),
        "scope": target.scope.value,
        "app": target.app,
        "entry": entry,
        "removed": removed,
        "span_start": span_start,
        "disabled_at": _now(),
    }

    owns_tx = transaction is None
    tx = transaction or _Transaction(f"disable MCP server '{target.name}' in {config.name}")
    tx.write(config, new_text)
    tx.write(_stash_path(), json.dumps(stash, indent=2) + "\n")
    if owns_tx:
        tx.commit()
    return MutationResult(
        changed=True,
        action="disable",
        path=config,
        message=f"disabled MCP server '{target.name}' in {config}",
    )


def _restore_mcp(
    target: Target, *, transaction: _Transaction | None = None
) -> MutationResult:
    config = target.path
    key = _stash_key(config, target.name)
    stash = load_stash()
    record = stash.get(key)
    if not isinstance(record, dict):
        return MutationResult(
            changed=False,
            action="enable",
            path=config,
            message=f"'{target.name}' is not stashed",
        )

    text = read_exact(config)
    span = min(int(record["span_start"]), len(text))
    new_text = text[:span] + str(record["removed"]) + text[span:]
    stash.pop(key)

    owns_tx = transaction is None
    tx = transaction or _Transaction(f"enable MCP server '{target.name}' in {config.name}")
    tx.write(config, new_text)
    tx.write(_stash_path(), json.dumps(stash, indent=2) + "\n")
    if owns_tx:
        tx.commit()
    return MutationResult(
        changed=True,
        action="enable",
        path=config,
        message=f"re-enabled MCP server '{target.name}' in {config}",
    )


def _toggle_skill(
    target: Target,
    enabled: bool,
    force: bool,
    *,
    transaction: _Transaction | None = None,
) -> MutationResult:
    if target.app == "commandcode":
        return _toggle_commandcode_skill(target, enabled, transaction=transaction)
    if target.scope is Scope.GLOBAL:
        return _move_global_skill(target, enabled, transaction=transaction)
    return _rename_in_place(target, enabled, force, transaction=transaction)


def _move_global_skill(
    target: Target, enabled: bool, *, transaction: _Transaction | None = None
) -> MutationResult:
    active = target.path
    parked = config_root() / "disabled_skills" / target.app / active.name
    source, destination = (parked, active) if enabled else (active, parked)
    if not source.exists():
        return MutationResult(
            changed=False,
            action="enable" if enabled else "disable",
            path=active,
            message=f"{source} does not exist",
        )
    if destination.exists():
        raise MutationError(f"{destination} already exists")
    owns_tx = transaction is None
    tx = transaction or _Transaction(
        f"{'enable' if enabled else 'disable'} skill '{active.name}'"
    )
    tx.move(source, destination)
    if owns_tx:
        tx.commit()
    return MutationResult(
        changed=True,
        action="enable" if enabled else "disable",
        path=active,
        message=f"{'restored' if enabled else 'parked'} skill '{active.name}'",
    )


def _toggle_commandcode_skill(
    target: Target, enabled: bool, *, transaction: _Transaction | None = None
) -> MutationResult:
    primary_settings = target.path.parent.parent / "settings.json"
    name = target.path.name
    action = "enable" if enabled else "disable"

    if enabled:
        candidates: list[Path] = [primary_settings]
        if target.project_dir is not None:
            proj_settings = target.project_dir / ".commandcode" / "settings.json"
            if proj_settings.resolve() != primary_settings.resolve():
                candidates.append(proj_settings)

        updates: list[tuple[Path, dict[str, Any]]] = []
        for settings in candidates:
            if not settings.is_file():
                continue
            data = parse_jsonc(read_exact(settings))
            if not isinstance(data, dict):
                raise MutationError(f"{settings} is not a JSON object")
            names = [str(item) for item in (data.get("disabledSkills") or [])]
            if name in names:
                names = [n for n in names if n != name]
                data["disabledSkills"] = names
                updates.append((settings, data))

        if not updates:
            return MutationResult(
                changed=False,
                action=action,
                path=primary_settings,
                message=f"'{name}' is already enabled",
            )

        owns_tx = transaction is None
        tx = transaction or _Transaction(f"enable Command Code skill '{name}'")
        for settings, data in updates:
            tx.write(settings, json.dumps(data, indent=2) + "\n")
        if owns_tx:
            tx.commit()
        return MutationResult(
            changed=True,
            action=action,
            path=updates[0][0],
            message=f"enabled Command Code skill '{name}'",
        )

    text = read_exact(primary_settings) if primary_settings.is_file() else "{}\n"
    data = parse_jsonc(text)
    if not isinstance(data, dict):
        raise MutationError(f"{primary_settings} is not a JSON object")
    names = [str(item) for item in (data.get("disabledSkills") or [])]
    if name in names:
        return MutationResult(
            changed=False,
            action=action,
            path=primary_settings,
            message=f"'{name}' is already disabled",
        )
    names.append(name)
    data["disabledSkills"] = names

    owns_tx = transaction is None
    tx = transaction or _Transaction(f"disable Command Code skill '{name}'")
    tx.write(primary_settings, json.dumps(data, indent=2) + "\n")
    if owns_tx:
        tx.commit()
    return MutationResult(
        changed=True,
        action=action,
        path=primary_settings,
        message=f"disabled Command Code skill '{name}'",
    )


def _rename_in_place(
    target: Target,
    enabled: bool,
    force: bool,
    *,
    transaction: _Transaction | None = None,
) -> MutationResult:
    active = target.path
    parked = active.with_name(active.name + DISABLED_SUFFIX)
    source, destination = (parked, active) if enabled else (active, parked)
    action = "enable" if enabled else "disable"
    if not source.exists():
        return MutationResult(
            changed=False, action=action, path=active, message=f"{source} does not exist"
        )
    if not enabled:
        warning = _git_guard(active, force)
        if warning is not None:
            return MutationResult(
                changed=False,
                action=action,
                path=active,
                message=warning.message,
                git_warning=warning,
            )
    if destination.exists():
        raise MutationError(f"{destination} already exists")

    owns_tx = transaction is None
    tx = transaction or _Transaction(f"{action} {target.kind.value} '{active.name}'")
    tx.move(source, destination)
    if owns_tx:
        tx.commit()
    return MutationResult(
        changed=True,
        action=action,
        path=active,
        message=f"{'restored' if enabled else 'disabled'} {target.kind.value} '{active.name}'",
    )


def move_to_project(target: Target, project_dir: Path) -> MutationResult:
    if target.scope is not Scope.GLOBAL:
        raise MutationError("only GLOBAL items can be moved into a project")
    if target.kind is ItemKind.MCP_SERVER:
        return _move_mcp_to_project(target, project_dir)
    if target.kind is ItemKind.SKILL:
        return _move_skill_to_project(target, project_dir)
    raise MutationError("only MCP servers and skills can be moved")


def _move_mcp_to_project(target: Target, project_dir: Path) -> MutationResult:
    config = target.path
    text = read_exact(config)
    location = locate_entry(text, target.name, container_paths(config, target.scope, target.project_dir))
    if location is None:
        return MutationResult(
            changed=False,
            action="move",
            path=config,
            message=f"'{target.name}' not found in {config}",
        )

    entry = text[location.member.key_start : location.member.value_end]
    new_global, _, _ = remove_member(text, location)
    relative, container_key = PROJECT_MCP_TARGETS.get(target.app, PROJECT_MCP_TARGETS["claude"])
    destination = project_dir / relative

    if destination.is_file():
        destination_text = read_exact(destination)
        try:
            container = find_object(destination_text, (container_key,))
        except JsoncError:
            container = None
        if container is None:
            root = parse_object(destination_text, _root_open(destination_text))
            new_destination = insert_member(
                destination_text,
                root,
                f'{json.dumps(container_key)}: {{\n    {entry}\n  }}',
            )
        else:
            new_destination = insert_member(destination_text, container, entry)
    else:
        value = parse_jsonc(text[location.member.value_start : location.member.value_end])
        new_destination = json.dumps({container_key: {target.name: value}}, indent=2) + "\n"

    transaction = _Transaction(f"move MCP server '{target.name}' into {destination.name}")
    transaction.write(destination, new_destination)
    transaction.write(config, new_global)
    transaction.commit()
    return MutationResult(
        changed=True,
        action="move",
        path=destination,
        message=f"moved MCP server '{target.name}' to {destination}",
    )


def _move_skill_to_project(target: Target, project_dir: Path) -> MutationResult:
    relative = SKILL_DIR_BY_APP.get(target.app, SKILL_DIR_BY_APP["claude"])
    destination = project_dir / relative / target.path.name
    if not target.path.is_dir():
        return MutationResult(
            changed=False,
            action="move",
            path=target.path,
            message=f"{target.path} does not exist",
        )
    if destination.exists():
        raise MutationError(f"{destination} already exists")
    transaction = _Transaction(f"move skill '{target.path.name}' into {relative}")
    transaction.move(target.path, destination)
    transaction.commit()
    return MutationResult(
        changed=True,
        action="move",
        path=destination,
        message=f"moved skill '{target.path.name}' to {destination}",
    )


def _profile_path(name: str) -> Path:
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        raise MutationError(f"invalid profile name '{name}'")
    return config_root() / "profiles" / f"{name}.json"


def current_state(
    items: Iterable[ContextItem], *, project_dir: Path, home: Path | None = None
) -> list[StateEntry]:
    home = (home or Path.home()).resolve()
    entries: list[StateEntry] = []
    for item in items:
        if not item.enabled:
            continue
        if item.kind is ItemKind.MCP_SERVER:
            entries.append(
                StateEntry(
                    kind=item.kind.value,
                    name=item.name,
                    scope=item.scope.value,
                    app=item.source_app,
                    path=str(item.source_path),
                    enabled=True,
                )
            )
        elif item.kind is ItemKind.SKILL:
            skill_dir = item.source_path.parent
            entries.append(
                StateEntry(
                    kind=item.kind.value,
                    name=skill_dir.name,
                    scope=item.scope.value,
                    app=item.source_app,
                    path=str(skill_dir),
                    enabled=True,
                )
            )
    entries.extend(_stashed_state())
    entries.extend(_parked_skill_state(home))
    entries.extend(_disabled_commandcode_state(project_dir, home))
    return entries


def _stashed_state() -> list[StateEntry]:
    return [
        StateEntry(
            kind=ItemKind.MCP_SERVER.value,
            name=str(record.get("name", "")),
            scope=str(record.get("scope", Scope.GLOBAL.value)),
            app=str(record.get("app", "claude")),
            path=str(record.get("config", "")),
            enabled=False,
        )
        for record in load_stash().values()
        if isinstance(record, dict)
    ]


def _parked_skill_state(home: Path) -> list[StateEntry]:
    root = config_root() / "disabled_skills"
    if not root.is_dir():
        return []
    entries: list[StateEntry] = []
    for app_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        relative = SKILL_DIR_BY_APP.get(app_dir.name)
        if relative is None:
            continue
        for skill in sorted(path for path in app_dir.iterdir() if path.is_dir()):
            entries.append(
                StateEntry(
                    kind=ItemKind.SKILL.value,
                    name=skill.name,
                    scope=Scope.GLOBAL.value,
                    app=app_dir.name,
                    path=str(home / relative / skill.name),
                    enabled=False,
                )
            )
    return entries


def _disabled_commandcode_state(project_dir: Path, home: Path) -> list[StateEntry]:
    entries: list[StateEntry] = []
    for base, scope in ((project_dir, Scope.PROJECT), (home, Scope.GLOBAL)):
        settings = base / ".commandcode" / "settings.json"
        if not settings.is_file():
            continue
        try:
            data = json.loads(settings.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        names = data.get("disabledSkills") if isinstance(data, dict) else None
        if not isinstance(names, list):
            continue
        for name in names:
            entries.append(
                StateEntry(
                    kind=ItemKind.SKILL.value,
                    name=str(name),
                    scope=scope.value,
                    app="commandcode",
                    path=str(base / ".commandcode" / "skills" / str(name)),
                    enabled=False,
                )
            )
    return entries


def save_profile(
    name: str, items: Iterable[ContextItem], *, project_dir: Path, home: Path | None = None
) -> Path:
    path = _profile_path(name)
    entries = current_state(items, project_dir=project_dir, home=home)
    _write_json(
        path,
        {"name": name, "created_at": _now(), "entries": [entry.to_dict() for entry in entries]},
    )
    return path


def list_profiles() -> list[str]:
    directory = config_root() / "profiles"
    if not directory.is_dir():
        return []
    return sorted(path.stem for path in directory.glob("*.json"))


def load_profile(name: str) -> dict[str, Any]:
    path = _profile_path(name)
    if not path.is_file():
        raise MutationError(f"unknown profile '{name}'")
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        raise MutationError(f"profile '{name}' is malformed") from error
    if not isinstance(data, dict):
        raise MutationError(f"profile '{name}' is malformed")
    return data


def use_profile(
    name: str,
    items: Iterable[ContextItem],
    *,
    project_dir: Path,
    home: Path | None = None,
    force: bool = False,
) -> list[MutationResult]:
    profile = load_profile(name)
    desired = [
        StateEntry.from_dict(entry)
        for entry in profile.get("entries", [])
        if isinstance(entry, dict)
    ]
    current = current_state(items, project_dir=project_dir, home=home)
    enabled_now = {entry.key for entry in current if entry.enabled}
    desired_enabled = {entry.key for entry in desired if entry.enabled}

    to_enable = [entry for entry in desired if entry.enabled and entry.key not in enabled_now]
    to_disable = [entry for entry in current if entry.enabled and entry.key not in desired_enabled]

    stash = load_stash()

    def restore_order(entry: StateEntry) -> int:
        record = stash.get(_stash_key(Path(entry.path), entry.name))
        span = int(record["span_start"]) if isinstance(record, dict) else 0
        return -span

    to_enable.sort(key=restore_order)
    results = [
        toggle_item(_target_from_state(entry, project_dir), enabled=True, force=force)
        for entry in to_enable
    ]
    results.extend(
        toggle_item(_target_from_state(entry, project_dir), enabled=False, force=force)
        for entry in to_disable
    )
    return results


def _target_from_state(entry: StateEntry, project_dir: Path) -> Target:
    return Target(
        kind=ItemKind(entry.kind),
        name=entry.name,
        scope=Scope(entry.scope),
        app=entry.app,
        path=Path(entry.path),
        project_dir=project_dir,
    )