from __future__ import annotations

import json
import sys
import threading
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

import pytest

from prompttax.inspector import Tokenizer
from prompttax.models import ItemKind, McpServerSpec, Scope, Transport
from prompttax.mutator import Target

TESTS_DIR = Path(__file__).parent
MOCK_STDIO_SERVER = TESTS_DIR / "mock_mcp_server.py"

MOCK_HTTP_TOOLS = [
    {
        "name": "http_tool",
        "description": "A tool served over HTTP. " * 6,
        "inputSchema": {"type": "object", "properties": {"query": {"type": "string"}}},
    }
]


@pytest.fixture(scope="session")
def tokenizer() -> Tokenizer:
    return Tokenizer("o200k")


@pytest.fixture
def counter(tokenizer: Tokenizer) -> Callable[[str], int]:
    return tokenizer.count


@pytest.fixture
def home(tmp_path: Path) -> Path:
    path = tmp_path / "home"
    path.mkdir()
    return path


@pytest.fixture
def project(tmp_path: Path) -> Path:
    path = tmp_path / "project"
    path.mkdir()
    (path / ".git").mkdir()
    return path


@pytest.fixture
def config_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "prompttax-config"
    path.mkdir()
    monkeypatch.setenv("PROMPTTAX_CONFIG_DIR", str(path))
    return path


JSONC_CONFIG = """{
  // top-level comment
  "mcpServers": {
    /* block comment before first */
    "first": {
      "command": "npx", // inline comment
      "args": ["-y", "one"],
      "env": {"A": "1"},
    },
    // comment before middle
    "middle": {
      "command": "node",
      "args": ["mid.js"],
      "nested": {"deep": {"deeper": [1, 2, 3,]}},
    },
    "last": {
      "url": "https://example.com/mcp",
      "headers": {"Authorization": "Bearer x"},
    }, // trailing comment after last
  },
  "other": {"keep": true}
}
"""


def mcp_target(name: str, path: Path, project_dir: Path) -> Target:
    return Target(
        kind=ItemKind.MCP_SERVER,
        name=name,
        scope=Scope.PROJECT,
        app="claude",
        path=path,
        project_dir=project_dir,
    )


def server_names(path: Path) -> set[str]:
    from prompttax.mutator import read_exact
    from prompttax.scanner import parse_jsonc

    return set(parse_jsonc(read_exact(path))["mcpServers"])


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


@dataclass
class MockStdioServer:
    command: str
    args: list[str]
    env: dict[str, str]
    log: Path
    pidfile: Path

    @property
    def starts(self) -> int:
        if not self.log.exists():
            return 0
        return len(self.log.read_text().splitlines())

    @property
    def pid(self) -> int:
        return int(self.pidfile.read_text().strip())


@pytest.fixture
def mock_stdio(tmp_path: Path) -> MockStdioServer:
    log = tmp_path / "stdio-server.log"
    pidfile = tmp_path / "stdio-server.pid"
    return MockStdioServer(
        command=sys.executable,
        args=[str(MOCK_STDIO_SERVER)],
        env={"MOCK_MCP_LOG": str(log), "MOCK_MCP_PIDFILE": str(pidfile)},
        log=log,
        pidfile=pidfile,
    )


@pytest.fixture
def spec_factory(mock_stdio: MockStdioServer) -> Callable[..., McpServerSpec]:
    def make(**overrides: Any) -> McpServerSpec:
        base: dict[str, Any] = {
            "id": "mcp:project:claude:mock",
            "name": "mock",
            "scope": Scope.PROJECT,
            "source_app": "claude",
            "source_path": Path("/tmp/.mcp.json"),
            "transport": Transport.STDIO,
            "command": mock_stdio.command,
            "args": list(mock_stdio.args),
            "env": dict(mock_stdio.env),
        }
        base.update(overrides)
        return McpServerSpec(**base)

    return make


class _MockHttpHandler(BaseHTTPRequestHandler):
    mode = "ok"
    received: list[str] = []

    def log_message(self, *args: Any) -> None:
        return

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            msg = {}

        method = msg.get("method")
        type(self).received.append(str(method))

        if self.mode == "auth":
            self.send_response(401)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if method == "notifications/initialized":
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return

        if method == "initialize":
            result: dict[str, Any] = {
                "protocolVersion": "2024-11-05",
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "mock-http", "version": "1.0.0"},
            }
        elif method == "tools/list":
            result = {"tools": MOCK_HTTP_TOOLS}
        else:
            result = {}

        payload = json.dumps({"jsonrpc": "2.0", "id": msg.get("id"), "result": result}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


@dataclass
class MockHttpServer:
    url: str
    received: list[str]


def _start_http(mode: str) -> tuple[ThreadingHTTPServer, MockHttpServer]:
    handler = type("_Handler", (_MockHttpHandler,), {"mode": mode, "received": []})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    return server, MockHttpServer(url=f"http://{host}:{port}/mcp", received=handler.received)


@pytest.fixture
def mock_http() -> Any:
    server, handle = _start_http("ok")
    yield handle
    server.shutdown()
    server.server_close()


@pytest.fixture
def mock_http_auth() -> Any:
    server, handle = _start_http("auth")
    yield handle
    server.shutdown()
    server.server_close()
