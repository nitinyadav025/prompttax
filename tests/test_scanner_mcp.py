from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from prompttax.models import ItemKind, Scope, Transport
from prompttax.scanner import discover, parse_jsonc

from .conftest import write


def specs(discovery) -> dict[str, object]:
    return {spec.name: spec for spec in discovery.mcp_specs}


def mcp_items(discovery) -> dict[str, object]:
    return {item.name: item for item in discovery.items if item.kind is ItemKind.MCP_SERVER}


def test_parse_jsonc_strips_comments_and_trailing_commas() -> None:
    text = """
    {
      // a line comment
      "mcpServers": {
        /* a block comment */
        "fs": {
          "command": "npx",
          "args": ["-y", "server",],
        },
      },
    }
    """
    data = parse_jsonc(text)

    assert data["mcpServers"]["fs"]["command"] == "npx"
    assert data["mcpServers"]["fs"]["args"] == ["-y", "server"]


def test_parse_jsonc_keeps_slashes_inside_strings() -> None:
    data = parse_jsonc('{"url": "https://example.com/mcp", "note": "a /* not a comment */"}')

    assert data["url"] == "https://example.com/mcp"
    assert data["note"] == "a /* not a comment */"


def test_mcp_json_stdio_entry_with_jsonc_syntax(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(
        project / ".mcp.json",
        """
        {
          // project servers
          "mcpServers": {
            "fs": {
              "command": "npx",
              "args": ["-y", "@modelcontextprotocol/server-filesystem", "."],
              "env": {"FS_ROOT": "/tmp"},
            },
          },
        }
        """,
    )

    discovery = discover(project, counter, home=home)
    spec = specs(discovery)["fs"]

    assert spec.transport is Transport.STDIO
    assert spec.scope is Scope.PROJECT
    assert spec.source_app == "claude"
    assert spec.command == "npx"
    assert spec.args == ["-y", "@modelcontextprotocol/server-filesystem", "."]
    assert spec.env == {"FS_ROOT": "/tmp"}
    assert mcp_items(discovery)["fs"].id == spec.id


def test_remote_http_entry(project: Path, home: Path, counter: Callable[[str], int]) -> None:
    write(
        project / ".mcp.json",
        json.dumps(
            {
                "mcpServers": {
                    "remote": {
                        "url": "https://example.com/mcp",
                        "headers": {"Authorization": "Bearer token"},
                    }
                }
            }
        ),
    )

    spec = specs(discover(project, counter, home=home))["remote"]

    assert spec.transport is Transport.HTTP
    assert spec.url == "https://example.com/mcp"
    assert spec.headers == {"Authorization": "Bearer token"}


def test_claude_json_provides_global_and_project_servers(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(
        home / ".claude.json",
        json.dumps(
            {
                "mcpServers": {"global-one": {"command": "global-cmd"}},
                "projects": {
                    str(project.resolve()): {
                        "mcpServers": {"project-one": {"command": "project-cmd"}}
                    }
                },
            }
        ),
    )

    found = specs(discover(project, counter, home=home))

    assert found["global-one"].scope is Scope.GLOBAL
    assert found["project-one"].scope is Scope.PROJECT
    assert found["project-one"].command == "project-cmd"


def test_disabled_mcpjson_servers_are_skipped_and_noted(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(
        home / ".claude.json",
        json.dumps(
            {
                "projects": {
                    str(project.resolve()): {"disabledMcpjsonServers": ["off"]}
                }
            }
        ),
    )
    write(
        project / ".mcp.json",
        json.dumps({"mcpServers": {"off": {"command": "x"}, "on": {"command": "y"}}}),
    )

    discovery = discover(project, counter, home=home)

    assert set(specs(discovery)) == {"on"}
    assert any("off" in warning for warning in discovery.warnings)


def test_vscode_uses_servers_key_and_expands_workspace_folder(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(
        project / ".vscode" / "mcp.json",
        json.dumps(
            {"servers": {"local": {"command": "node", "args": ["${workspaceFolder}/server.js"]}}}
        ),
    )

    spec = specs(discover(project, counter, home=home))["local"]

    assert spec.source_app == "vscode"
    assert spec.args == [str(project / "server.js")]


def test_vscode_expands_env_variables(
    project: Path, home: Path, counter: Callable[[str], int], monkeypatch
) -> None:
    monkeypatch.setenv("MCP_TOKEN", "abc123")
    write(
        project / ".vscode" / "mcp.json",
        json.dumps(
            {
                "servers": {
                    "remote": {
                        "url": "https://api.example.com/mcp",
                        "headers": {"Authorization": "Bearer ${env:MCP_TOKEN}"},
                    }
                }
            }
        ),
    )

    spec = specs(discover(project, counter, home=home))["remote"]

    assert spec.headers["Authorization"] == "Bearer abc123"


def test_vscode_input_variables_are_marked_instead_of_crashing(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(
        project / ".vscode" / "mcp.json",
        json.dumps({"servers": {"needs": {"command": "node", "args": ["${input:serverPath}"]}}}),
    )

    discovery = discover(project, counter, home=home)
    spec = specs(discovery)["needs"]
    item = mcp_items(discovery)["needs"]

    assert spec.needs_input is True
    assert item.status == "error"
    assert item.error_message is not None
    assert "input" in item.error_message.lower()


def test_cursor_and_windsurf_configs_are_discovered(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(project / ".cursor" / "mcp.json", json.dumps({"mcpServers": {"c": {"command": "c"}}}))
    write(home / ".cursor" / "mcp.json", json.dumps({"mcpServers": {"cg": {"command": "cg"}}}))
    write(
        home / ".codeium" / "windsurf" / "mcp_config.json",
        json.dumps({"mcpServers": {"w": {"command": "w"}}}),
    )

    found = specs(discover(project, counter, home=home))

    assert found["c"].source_app == "cursor"
    assert found["c"].scope is Scope.PROJECT
    assert found["cg"].scope is Scope.GLOBAL
    assert found["w"].source_app == "windsurf"
    assert found["w"].scope is Scope.GLOBAL


def test_malformed_mcp_config_is_reported_without_crashing(
    project: Path, home: Path, counter: Callable[[str], int]
) -> None:
    write(project / ".mcp.json", "{ this is not json")

    discovery = discover(project, counter, home=home)

    assert discovery.mcp_specs == []
    assert any(".mcp.json" in warning for warning in discovery.warnings)
