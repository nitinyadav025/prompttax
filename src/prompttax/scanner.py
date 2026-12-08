from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .models import ContextItem, ItemKind, LoadMode, McpServerSpec, Scope, Transport

Counter = Callable[[str], int]

DISABLED_SUFFIX = ".prompttax-disabled"
IMPORT_PATTERN = re.compile(r"^@([^\s]+)\s*$", re.MULTILINE)
VSCODE_VARIABLE_PATTERN = re.compile(
    r"\$\{(?:workspaceFolder|env:[A-Za-z_][A-Za-z0-9_]*|input:[^}]+)\}"
)

BINARY_EXTENSIONS = frozenset(
    {
        ".png",
        ".jpg",
        ".jpeg",
        ".gif",
        ".webp",
        ".ico",
        ".bmp",
        ".tiff",
        ".tif",
        ".svgz",
        ".ttf",
        ".otf",
        ".woff",
        ".woff2",
        ".eot",
        ".pdf",
        ".zip",
        ".tar",
        ".gz",
        ".bz2",
        ".xz",
        ".7z",
        ".rar",
        ".docx",
        ".xlsx",
        ".pptx",
        ".doc",
        ".xls",
        ".ppt",
        ".odt",
        ".ods",
        ".odp",
        ".mp3",
        ".mp4",
        ".wav",
        ".ogg",
        ".mov",
        ".avi",
        ".webm",
        ".flac",
        ".pyc",
        ".pyo",
        ".so",
        ".dll",
        ".dylib",
        ".exe",
        ".bin",
        ".o",
        ".a",
        ".wasm",
        ".sqlite",
        ".db",
        ".parquet",
        ".pickle",
        ".pkl",
    }
)
SKIP_DIR_NAMES = frozenset({".git", "__pycache__", "node_modules", ".venv", "venv"})
BINARY_SNIFF_BYTES = 8192

PROJECT_RULE_FILES = [
    ("CLAUDE.md", "claude"),
    ("CLAUDE.local.md", "claude"),
    ("AGENTS.md", "codex"),
    (".cursorrules", "cursor"),
    (".windsurfrules", "windsurf"),
    (".github/copilot-instructions.md", "vscode"),
]
PROJECT_RULE_DIRS = [
    (".claude/rules", "claude", "*.md"),
    (".cursor/rules", "cursor", "*.mdc"),
    (".windsurf/rules", "windsurf", "*.md"),
]
GLOBAL_RULE_FILES = [
    (".claude/CLAUDE.md", "claude"),
    (".codex/AGENTS.md", "codex"),
]
SKILL_DIRS = [
    (".claude/skills", "claude"),
    (".agents/skills", "codex"),
    (".commandcode/skills", "commandcode"),
]
SKILL_DIR_BY_APP = {app: relative for relative, app in SKILL_DIRS}
PROJECT_MCP_CONFIGS = [
    (".mcp.json", "mcpServers", "claude"),
    (".cursor/mcp.json", "mcpServers", "cursor"),
    (".vscode/mcp.json", "servers", "vscode"),
]
GLOBAL_MCP_CONFIGS = [
    (".cursor/mcp.json", "mcpServers", "cursor"),
    (".codeium/windsurf/mcp_config.json", "mcpServers", "windsurf"),
]


@dataclass
class Discovery:
    items: list[ContextItem] = field(default_factory=list)
    mcp_specs: list[McpServerSpec] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def discover(
    project_dir: Path,
    counter: Counter,
    *,
    home: Path | None = None,
    include_disabled: bool = False,
) -> Discovery:
    project_dir = project_dir.resolve()
    home = (home or Path.home()).resolve()
    discovery = Discovery()
    _discover_rules(discovery, project_dir, home, counter, include_disabled=include_disabled)
    _discover_skills(discovery, project_dir, home, counter, include_disabled=include_disabled)
    _discover_mcp(discovery, project_dir, home, include_disabled=include_disabled)
    return discovery


def is_binary_file(path: Path) -> bool:
    """Return True if path has a known binary extension or contains NUL bytes."""
    if path.suffix.lower() in BINARY_EXTENSIONS:
        return True
    try:
        with open(path, "rb") as handle:
            chunk = handle.read(BINARY_SNIFF_BYTES)
    except OSError:
        return True
    return b"\x00" in chunk


def find_git_root(start: Path) -> Path | None:
    current = start.resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _config_root(home: Path) -> Path:
    override = os.environ.get("PROMPTTAX_CONFIG_DIR")
    return Path(override).expanduser() if override else home / ".config" / "prompttax"


def _skip_trivia(text: str, index: int) -> int:
    length = len(text)
    while index < length:
        if text[index] in " \t\r\n":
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


def parse_jsonc(text: str) -> Any:
    """Parse JSON with // and /* */ comments and trailing commas."""
    out: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char == '"':
            end = _string_end(text, index)
            out.append(text[index:end])
            index = end
            continue
        if text.startswith("//", index):
            newline = text.find("\n", index)
            index = length if newline == -1 else newline
            continue
        if text.startswith("/*", index):
            close = text.find("*/", index + 2)
            index = length if close == -1 else close + 2
            continue
        if char == ",":
            rest = _skip_trivia(text, index + 1)
            if rest < length and text[rest] in "}]":
                index += 1
                continue
        out.append(char)
        index += 1
    return json.loads("".join(out))


def parse_frontmatter(text: str) -> tuple[dict[str, str], str] | None:
    """Split a leading --- delimited block from the body. None when missing or unterminated."""
    if not text.startswith("---"):
        return None
    lines = text.splitlines(keepends=True)
    if lines[0].strip() != "---":
        return None
    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return _parse_simple_yaml("".join(lines[1:index])), "".join(lines[index + 1 :])
    return None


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


def _parse_simple_yaml(block: str) -> dict[str, str]:
    values: dict[str, str] = {}
    lines = block.splitlines()
    index = 0
    while index < len(lines):
        raw = lines[index]
        stripped = raw.strip()
        index += 1
        if not stripped or stripped.startswith("#"):
            continue
        key, separator, value = stripped.partition(":")
        if not separator:
            continue
        key = key.strip()
        value = value.strip()
        if value in (">", ">-", ">+", "|", "|-", "|+"):
            is_folded = value.startswith(">")
            block_lines: list[str] = []
            while index < len(lines):
                next_line = lines[index]
                if next_line.strip() == "":
                    block_lines.append("")
                    index += 1
                    continue
                if next_line[0] in " \t":
                    block_lines.append(next_line.strip())
                    index += 1
                    continue
                break
            while block_lines and block_lines[-1] == "":
                block_lines.pop()
            if is_folded:
                values[key] = " ".join(line for line in block_lines if line)
            else:
                values[key] = "\n".join(block_lines)
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key] = value
    return values


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _project_chain(project_dir: Path) -> list[Path]:
    root = find_git_root(project_dir) or project_dir
    chain = [project_dir]
    current = project_dir
    while current != root:
        parent = current.parent
        if parent == current:
            break
        chain.append(parent)
        current = parent
    return chain


def _discover_rules(
    discovery: Discovery,
    project_dir: Path,
    home: Path,
    counter: Counter,
    *,
    include_disabled: bool = False,
) -> None:
    visited: set[Path] = set()
    for directory in _project_chain(project_dir):
        for relative, app in PROJECT_RULE_FILES:
            path = directory / relative
            if path.is_file():
                if path.name == "CLAUDE.md":
                    _add_rule_with_imports(discovery, path, Scope.PROJECT, counter, visited)
                else:
                    discovery.items.append(_rule_item(path, app, Scope.PROJECT, counter))
            elif include_disabled:
                disabled_path = path.with_name(path.name + DISABLED_SUFFIX)
                if disabled_path.is_file():
                    discovery.items.append(
                        _rule_item(
                            path,
                            app,
                            Scope.PROJECT,
                            counter,
                            text=_read(disabled_path),
                            enabled=False,
                        )
                    )
        for relative, app, pattern in PROJECT_RULE_DIRS:
            rules_dir = directory / relative
            if not rules_dir.is_dir():
                continue
            for path in sorted(rules_dir.glob(pattern)):
                if not path.is_file():
                    continue
                text = _read(path)
                mode = _mdc_load_mode(text) if path.suffix == ".mdc" else LoadMode.EAGER
                discovery.items.append(
                    _rule_item(path, app, Scope.PROJECT, counter, load_mode=mode, text=text)
                )
            if include_disabled:
                for disabled_path in sorted(rules_dir.glob(pattern + DISABLED_SUFFIX)):
                    if not disabled_path.is_file():
                        continue
                    active_path = disabled_path.with_name(
                        disabled_path.name[: -len(DISABLED_SUFFIX)]
                    )
                    if active_path.exists():
                        continue
                    text = _read(disabled_path)
                    mode = _mdc_load_mode(text) if active_path.suffix == ".mdc" else LoadMode.EAGER
                    discovery.items.append(
                        _rule_item(
                            active_path,
                            app,
                            Scope.PROJECT,
                            counter,
                            load_mode=mode,
                            text=text,
                            enabled=False,
                        )
                    )

    for relative, app in GLOBAL_RULE_FILES:
        path = home / relative
        if path.is_file():
            discovery.items.append(_rule_item(path, app, Scope.GLOBAL, counter))
        elif include_disabled:
            disabled_path = path.with_name(path.name + DISABLED_SUFFIX)
            if disabled_path.is_file():
                discovery.items.append(
                    _rule_item(
                        path,
                        app,
                        Scope.GLOBAL,
                        counter,
                        text=_read(disabled_path),
                        enabled=False,
                    )
                )


def _mdc_load_mode(text: str) -> LoadMode:
    parsed = parse_frontmatter(text)
    if parsed is None:
        return LoadMode.EAGER
    frontmatter, _ = parsed
    if frontmatter.get("alwaysApply", "").lower() == "true":
        return LoadMode.EAGER
    return LoadMode.LAZY


def _add_rule_with_imports(
    discovery: Discovery,
    path: Path,
    scope: Scope,
    counter: Counter,
    visited: set[Path],
    origin: str | None = None,
) -> None:
    resolved = path.resolve()
    if resolved in visited:
        return
    visited.add(resolved)
    text = _read(resolved)
    warnings = [f"imported from {origin}"] if origin else []
    imports = _imports(text)
    for target in imports:
        imported = (resolved.parent / target).resolve()
        if not imported.is_file():
            warnings.append(f"import not found: {target}")
            continue
        if imported in visited:
            warnings.append(f"circular import skipped: {target}")
            continue
        _add_rule_with_imports(
            discovery, imported, scope, counter, visited, origin=f"{resolved.name} via @{target}"
        )
    discovery.items.append(
        _rule_item(
            resolved,
            "claude",
            scope,
            counter,
            warnings=warnings,
            text=text,
            imports=imports,
        )
    )


def _imports(text: str) -> list[str]:
    return [
        match.group(1)
        for match in IMPORT_PATTERN.finditer(text)
        if match.group(1).endswith(".md")
    ]


def _rule_item(
    path: Path,
    source_app: str,
    scope: Scope,
    counter: Counter,
    *,
    load_mode: LoadMode = LoadMode.EAGER,
    warnings: list[str] | None = None,
    text: str | None = None,
    imports: list[str] | None = None,
    enabled: bool = True,
) -> ContextItem:
    text = _read(path) if text is None else text
    tokens = counter(text)
    return ContextItem(
        id=f"rule:{scope.value}:{source_app}:{path}",
        name=path.name,
        kind=ItemKind.RULE,
        scope=scope,
        source_app=source_app,
        source_path=path,
        load_mode=load_mode,
        eager_tokens=tokens if load_mode is LoadMode.EAGER else 0,
        lazy_tokens=0 if load_mode is LoadMode.EAGER else tokens,
        enabled=enabled,
        imports=list(imports or []),
        warnings=list(warnings or []),
    )


def _discover_skills(
    discovery: Discovery,
    project_dir: Path,
    home: Path,
    counter: Counter,
    *,
    include_disabled: bool = False,
) -> None:
    disabled = _disabled_commandcode_skills(project_dir, home)
    seen_ids: set[str] = set()
    for base, scope in ((project_dir, Scope.PROJECT), (home, Scope.GLOBAL)):
        for relative, app in SKILL_DIRS:
            root = base / relative
            if not root.is_dir():
                continue
            for skill_dir in sorted(path for path in root.iterdir() if path.is_dir()):
                if skill_dir.name.endswith(DISABLED_SUFFIX):
                    if not include_disabled:
                        continue
                    manifest = skill_dir / "SKILL.md"
                    if not manifest.is_file():
                        continue
                    active_name = skill_dir.name[: -len(DISABLED_SUFFIX)]
                    active_manifest = root / active_name / "SKILL.md"
                    item = _skill_item(
                        manifest,
                        skill_dir,
                        app,
                        scope,
                        counter,
                        enabled=False,
                        source_path_override=active_manifest,
                    )
                    if item.id not in seen_ids:
                        seen_ids.add(item.id)
                        discovery.items.append(item)
                    continue

                manifest = skill_dir / "SKILL.md"
                if not manifest.is_file():
                    continue
                is_disabled = app == "commandcode" and skill_dir.name in disabled
                if is_disabled and not include_disabled:
                    continue
                item = _skill_item(
                    manifest, skill_dir, app, scope, counter, enabled=not is_disabled
                )
                if item.id not in seen_ids:
                    seen_ids.add(item.id)
                    discovery.items.append(item)

    if include_disabled:
        _discover_parked_global_skills(discovery, home, counter, seen_ids)


def _discover_parked_global_skills(
    discovery: Discovery, home: Path, counter: Counter, seen_ids: set[str]
) -> None:
    parked_root = _config_root(home) / "disabled_skills"
    if not parked_root.is_dir():
        return
    for app_dir in sorted(path for path in parked_root.iterdir() if path.is_dir()):
        relative = SKILL_DIR_BY_APP.get(app_dir.name)
        if relative is None:
            continue
        for skill_dir in sorted(path for path in app_dir.iterdir() if path.is_dir()):
            manifest = skill_dir / "SKILL.md"
            if not manifest.is_file():
                continue
            active_manifest = home / relative / skill_dir.name / "SKILL.md"
            item = _skill_item(
                manifest,
                skill_dir,
                app_dir.name,
                Scope.GLOBAL,
                counter,
                enabled=False,
                source_path_override=active_manifest,
            )
            if item.id not in seen_ids:
                seen_ids.add(item.id)
                discovery.items.append(item)


def _disabled_commandcode_skills(project_dir: Path, home: Path) -> set[str]:
    disabled: set[str] = set()
    candidates = (
        project_dir / ".commandcode" / "settings.json",
        home / ".commandcode" / "settings.json",
    )
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(_read(path))
        except json.JSONDecodeError:
            continue
        names = data.get("disabledSkills") if isinstance(data, dict) else None
        if isinstance(names, list):
            disabled.update(str(name) for name in names)
    return disabled


def _is_skipped_path(path: Path, root: Path) -> bool:
    try:
        parts = path.relative_to(root).parts[:-1]
    except ValueError:
        return False
    return any(part in SKIP_DIR_NAMES for part in parts)


def _skill_item(
    manifest: Path,
    skill_dir: Path,
    source_app: str,
    scope: Scope,
    counter: Counter,
    *,
    enabled: bool = True,
    source_path_override: Path | None = None,
) -> ContextItem:
    text = _read(manifest)
    warnings: list[str] = []
    parsed = parse_frontmatter(text)
    if parsed is None:
        warnings.append("missing or invalid YAML frontmatter; counting the whole file as eager")
        frontmatter: dict[str, str] = {}
        body = ""
        eager_text = text
    else:
        frontmatter, body = parsed
        eager_text = "\n".join(
            frontmatter[key] for key in ("name", "description") if frontmatter.get(key)
        )

    bundled: list[str] = []
    bundled_file_tokens: dict[str, int] = {}
    for path in sorted(skill_dir.rglob("*")):
        if not path.is_file() or path == manifest:
            continue
        if _is_skipped_path(path, skill_dir):
            continue
        if is_binary_file(path):
            continue
        rel = str(path.relative_to(skill_dir))
        bundled.append(rel)
        bundled_file_tokens[rel] = counter(_read(path))

    lazy_tokens = counter(body) + sum(bundled_file_tokens.values())
    effective_manifest = source_path_override or manifest
    fallback_name = (
        effective_manifest.parent.name if source_path_override is not None else skill_dir.name
    )

    return ContextItem(
        id=f"skill:{scope.value}:{source_app}:{effective_manifest}",
        name=frontmatter.get("name") or fallback_name,
        kind=ItemKind.SKILL,
        scope=scope,
        source_app=source_app,
        source_path=effective_manifest,
        load_mode=LoadMode.EAGER,
        eager_tokens=counter(eager_text),
        lazy_tokens=lazy_tokens,
        enabled=enabled,
        description=frontmatter.get("description") or None,
        bundled_files=bundled,
        bundled_file_tokens=bundled_file_tokens,
        warnings=warnings,
    )


def _discover_mcp(
    discovery: Discovery,
    project_dir: Path,
    home: Path,
    *,
    include_disabled: bool = False,
) -> None:
    disabled_mcpjson: set[str] = set()
    claude_json_path = home / ".claude.json"
    claude_json = _read_jsonc(claude_json_path, discovery)
    if isinstance(claude_json, dict):
        for name, entry in _servers(claude_json, "mcpServers"):
            _add_mcp(discovery, name, entry, Scope.GLOBAL, "claude", claude_json_path, project_dir)
        projects = claude_json.get("projects")
        project_entry = projects.get(str(project_dir)) if isinstance(projects, dict) else None
        if isinstance(project_entry, dict):
            for name, entry in _servers(project_entry, "mcpServers"):
                _add_mcp(
                    discovery, name, entry, Scope.PROJECT, "claude", claude_json_path, project_dir
                )
            names = project_entry.get("disabledMcpjsonServers")
            if isinstance(names, list) and names:
                disabled_mcpjson = {str(name) for name in names}
                discovery.warnings.append(
                    "disabled .mcp.json servers (from ~/.claude.json): "
                    + ", ".join(sorted(disabled_mcpjson))
                )

    for relative, key, app in PROJECT_MCP_CONFIGS:
        path = project_dir / relative
        data = _read_jsonc(path, discovery)
        if data is None:
            continue
        for name, entry in _servers(data, key):
            if app == "claude" and name in disabled_mcpjson:
                continue
            _add_mcp(discovery, name, entry, Scope.PROJECT, app, path, project_dir)

    for relative, key, app in GLOBAL_MCP_CONFIGS:
        path = home / relative
        data = _read_jsonc(path, discovery)
        if data is None:
            continue
        for name, entry in _servers(data, key):
            _add_mcp(discovery, name, entry, Scope.GLOBAL, app, path, project_dir)

    if include_disabled:
        _discover_stashed_mcp(discovery, project_dir, home)


def _discover_stashed_mcp(discovery: Discovery, project_dir: Path, home: Path) -> None:
    stash_path = _config_root(home) / "stash.json"
    if not stash_path.is_file():
        return
    try:
        stash = json.loads(_read(stash_path))
    except (OSError, json.JSONDecodeError):
        return
    if not isinstance(stash, dict):
        return

    existing_ids = {item.id for item in discovery.items}
    for record in stash.values():
        if not isinstance(record, dict):
            continue
        name = str(record.get("name") or "")
        config_raw = str(record.get("config") or "")
        if not name or not config_raw:
            continue
        config_path = Path(config_raw)
        scope_raw = str(record.get("scope") or Scope.GLOBAL.value)
        try:
            scope = Scope(scope_raw)
        except ValueError:
            scope = Scope.GLOBAL
        app = str(record.get("app") or "claude")

        if scope is Scope.PROJECT:
            container = record.get("container")
            matches_claude_project = (
                isinstance(container, list)
                and len(container) >= 2
                and container[0] == "projects"
                and str(container[1]) == str(project_dir)
            )
            try:
                in_project = config_path.resolve().is_relative_to(project_dir)
            except (OSError, ValueError):
                in_project = False
            if not (matches_claude_project or in_project):
                continue

        item_id = f"mcp:{scope.value}:{app}:{config_path}:{name}"
        if item_id in existing_ids:
            continue
        existing_ids.add(item_id)

        transport = Transport.NONE
        entry_raw = record.get("entry")
        if isinstance(entry_raw, str):
            if '"url"' in entry_raw:
                transport = Transport.HTTP
            elif '"command"' in entry_raw:
                transport = Transport.STDIO

        discovery.items.append(
            ContextItem(
                id=item_id,
                name=name,
                kind=ItemKind.MCP_SERVER,
                scope=scope,
                source_app=app,
                source_path=config_path,
                load_mode=LoadMode.EAGER,
                eager_tokens=0,
                lazy_tokens=0,
                enabled=False,
                transport=transport,
                status="ok",
            )
        )


def _read_jsonc(path: Path, discovery: Discovery) -> Any | None:
    if not path.is_file():
        return None
    try:
        return parse_jsonc(_read(path))
    except json.JSONDecodeError as error:
        discovery.warnings.append(f"could not parse {path}: {error}")
        return None


def _servers(data: Any, key: str) -> list[tuple[str, dict]]:
    if not isinstance(data, dict):
        return []
    block = data.get(key)
    if not isinstance(block, dict):
        return []
    return [(str(name), entry) for name, entry in block.items() if isinstance(entry, dict)]


def _add_mcp(
    discovery: Discovery,
    name: str,
    entry: dict,
    scope: Scope,
    source_app: str,
    source_path: Path,
    project_dir: Path,
) -> None:
    warnings: list[str] = []
    inputs: list[str] = []
    expand = source_app == "vscode"

    def value(raw: Any) -> str:
        text = str(raw)
        if not expand:
            return text
        return VSCODE_VARIABLE_PATTERN.sub(
            lambda match: _expand_vscode_variable(match.group(0), project_dir, inputs), text
        )

    command = value(entry["command"]) if isinstance(entry.get("command"), str) else None
    url = value(entry["url"]) if isinstance(entry.get("url"), str) else None
    args = [value(arg) for arg in (entry.get("args") or [])]
    env = {str(key): value(item) for key, item in (entry.get("env") or {}).items()}
    headers = {str(key): value(item) for key, item in (entry.get("headers") or {}).items()}

    if url:
        transport = Transport.HTTP
    elif command:
        transport = Transport.STDIO
    else:
        transport = Transport.NONE
        warnings.append("entry defines neither 'command' nor 'url'")

    needs_input = bool(inputs)
    if needs_input:
        warnings.append("entry requires VS Code input variables: " + ", ".join(inputs))

    spec = McpServerSpec(
        id=f"mcp:{scope.value}:{source_app}:{source_path}:{name}",
        name=name,
        scope=scope,
        source_app=source_app,
        source_path=source_path,
        transport=transport,
        command=command,
        args=args,
        env=env,
        url=url,
        headers=headers,
        needs_input=needs_input,
        warnings=warnings,
    )
    discovery.mcp_specs.append(spec)
    discovery.items.append(
        ContextItem(
            id=spec.id,
            name=name,
            kind=ItemKind.MCP_SERVER,
            scope=scope,
            source_app=source_app,
            source_path=source_path,
            load_mode=LoadMode.EAGER,
            eager_tokens=0,
            lazy_tokens=0,
            transport=transport,
            status="error" if needs_input else "ok",
            error_message=(
                "requires VS Code input variables: " + ", ".join(inputs) if needs_input else None
            ),
            warnings=list(warnings),
        )
    )


def _expand_vscode_variable(token: str, project_dir: Path, inputs: list[str]) -> str:
    if token == "${workspaceFolder}":
        return str(project_dir)
    if token.startswith("${env:"):
        return os.environ.get(token[len("${env:") : -1], "")
    inputs.append(token)
    return token