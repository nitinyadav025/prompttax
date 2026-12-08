"""Minimal MCP stdio server used by the prompttax test suite.

Speaks newline-delimited JSON-RPC 2.0 on stdin/stdout. It deliberately:
  * prints a non-JSON banner line before answering anything,
  * rejects tools/list until notifications/initialized has been received,
  * paginates tools/list with nextCursor,
  * advertises prompts and resources capabilities.
"""

from __future__ import annotations

import json
import os
import sys
import time

TOOL_ALPHA = {
    "name": "alpha_tool",
    "description": "A long description that costs tokens. " * 20,
    "inputSchema": {
        "type": "object",
        "properties": {"path": {"type": "string", "description": "file path"}},
        "required": ["path"],
    },
}

TOOL_BETA = {
    "name": "beta_tool",
    "description": "short",
    "inputSchema": {"type": "object", "properties": {}},
}

TOOL_GAMMA = {
    "name": "gamma_tool",
    "description": "medium description. " * 5,
    "inputSchema": {"type": "object", "properties": {"count": {"type": "integer"}}},
}


def send(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main() -> None:
    mode = os.environ.get("MOCK_MCP_MODE", "ok")
    log = os.environ.get("MOCK_MCP_LOG")
    pidfile = os.environ.get("MOCK_MCP_PIDFILE")

    if log:
        with open(log, "a") as handle:
            handle.write("start\n")
    if pidfile:
        with open(pidfile, "w") as handle:
            handle.write(str(os.getpid()))

    print("mock-mcp-server ready")
    sys.stdout.flush()

    if mode == "hang":
        time.sleep(120)
        return

    initialized = False
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue

        method = msg.get("method")
        msg_id = msg.get("id")

        if method == "initialize":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {}, "prompts": {}, "resources": {}},
                        "serverInfo": {"name": "mock", "version": "1.0.0"},
                    },
                }
            )
        elif method == "notifications/initialized":
            initialized = True
        elif method == "tools/list":
            if not initialized:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "error": {
                            "code": -32002,
                            "message": "tools/list received before notifications/initialized",
                        },
                    }
                )
                continue
            cursor = (msg.get("params") or {}).get("cursor")
            if cursor is None:
                send(
                    {
                        "jsonrpc": "2.0",
                        "id": msg_id,
                        "result": {"tools": [TOOL_ALPHA, TOOL_BETA], "nextCursor": "page-2"},
                    }
                )
            elif cursor == "page-2":
                send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": [TOOL_GAMMA]}})
            else:
                send({"jsonrpc": "2.0", "id": msg_id, "result": {"tools": []}})
        elif method == "prompts/list":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"prompts": [{"name": "greet", "description": "a greeting prompt"}]},
                }
            )
        elif method == "resources/list":
            send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {"resources": [{"uri": "file:///tmp/x", "name": "x"}]},
                }
            )
        else:
            send(
                {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "error": {"code": -32601, "message": f"method not found: {method}"},
                }
            )


if __name__ == "__main__":
    main()
