from __future__ import annotations

import asyncio
import hashlib
import json
import os
import signal
import subprocess
import time
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, Literal

import httpx
import tiktoken
from pydantic import BaseModel, Field, ValidationError

from .models import (
    AuditReport,
    ContextItem,
    ItemKind,
    LoadMode,
    McpServerSpec,
    Scope,
    ToolDetail,
    Transport,
)

ENCODINGS = {
    "o200k": "o200k_base",
    "cl100k": "cl100k_base",
    "claude": "cl100k_base",
}
CLAUDE_NOTE = (
    "tiktoken has no 'claude' encoding; Claude token counts are cl100k_base approximations"
)
PROTOCOL_VERSION = "2024-11-05"
CLIENT_INFO = {"name": "prompttax", "version": "0.1.0"}
DEFAULT_TIMEOUT = 6.0
TOOLSEARCH_APPS = {"claude"}


class Tokenizer:
    def __init__(self, name: str = "o200k") -> None:
        if name not in ENCODINGS:
            raise ValueError(
                f"unknown encoding '{name}'; expected one of {', '.join(sorted(ENCODINGS))}"
            )
        self.name = name
        self.encoding_name = ENCODINGS[name]
        self._encoding = tiktoken.get_encoding(self.encoding_name)
        self.notes = [CLAUDE_NOTE] if name == "claude" else []

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._encoding.encode(text))


class ProbeResult(BaseModel):
    status: Literal["ok", "timeout", "error", "auth_required", "skipped_no_exec"]
    latency_ms: float | None = None
    tools: list[ToolDetail] = Field(default_factory=list)
    prompts_tokens: int = 0
    resources_tokens: int = 0
    error_message: str | None = None
    warnings: list[str] = Field(default_factory=list)
    from_cache: bool = False


class McpError(RuntimeError):
    """Raised when an MCP server violates the JSON-RPC handshake."""


class AuthRequired(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class InspectionCache:
    """SHA-256 keyed disk cache of MCP inspection results. Never stores env values."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or Path.home() / ".cache" / "prompttax" / "cache.json"
        self._entries = self._load()

    def _load(self) -> dict[str, Any]:
        try:
            data = json.loads(self.path.read_text())
        except (OSError, json.JSONDecodeError):
            return {}
        return data if isinstance(data, dict) else {}

    def key(self, spec: McpServerSpec, encoding: str) -> str:
        try:
            mtime = spec.source_path.stat().st_mtime
        except OSError:
            mtime = 0.0
        material = json.dumps(
            [
                spec.transport.value,
                spec.command or spec.url,
                spec.args,
                sorted(spec.env),
                mtime,
                encoding,
            ],
            sort_keys=True,
        )
        return hashlib.sha256(material.encode()).hexdigest()

    def get(self, key: str) -> ProbeResult | None:
        entry = self._entries.get(key)
        if not isinstance(entry, dict):
            return None
        try:
            return ProbeResult(**entry)
        except ValidationError:
            return None

    def put(self, key: str, result: ProbeResult) -> None:
        payload = result.model_dump(mode="json")
        payload.pop("from_cache", None)
        self._entries[key] = payload
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp")
        temporary.write_text(json.dumps(self._entries, indent=2))
        temporary.replace(self.path)


async def probe_all(
    specs: Iterable[McpServerSpec],
    *,
    tokenizer: Tokenizer,
    timeout: float = DEFAULT_TIMEOUT,
    no_exec: bool = False,
    cache: InspectionCache | None = None,
) -> dict[str, ProbeResult]:
    async def run(spec: McpServerSpec) -> tuple[str, ProbeResult]:
        if no_exec and spec.transport is Transport.STDIO and spec.scope is Scope.PROJECT:
            return spec.id, ProbeResult(
                status="skipped_no_exec",
                error_message="project-scoped stdio server not executed (--no-exec)",
            )
        return spec.id, await probe(spec, tokenizer=tokenizer, timeout=timeout, cache=cache)

    return dict(await asyncio.gather(*(run(spec) for spec in specs)))


async def probe(
    spec: McpServerSpec,
    *,
    tokenizer: Tokenizer,
    timeout: float = DEFAULT_TIMEOUT,
    cache: InspectionCache | None = None,
) -> ProbeResult:
    if spec.needs_input:
        return ProbeResult(
            status="error",
            error_message="server needs VS Code input variables and cannot be probed",
        )

    key = cache.key(spec, tokenizer.name) if cache is not None else None
    if cache is not None and key is not None:
        cached = cache.get(key)
        if cached is not None:
            return cached.model_copy(update={"from_cache": True})

    if spec.transport is Transport.STDIO:
        result = await _probe_stdio(spec, tokenizer, timeout)
    elif spec.transport is Transport.HTTP:
        result = await _probe_http(spec, tokenizer, timeout)
    else:
        result = ProbeResult(status="error", error_message="unsupported transport")

    if cache is not None and key is not None and result.status == "ok":
        cache.put(key, result)
    return result


async def _probe_stdio(spec: McpServerSpec, tokenizer: Tokenizer, timeout: float) -> ProbeResult:
    started = time.perf_counter()
    spawn_kwargs: dict[str, Any] = {}
    if os.name == "posix":
        spawn_kwargs["start_new_session"] = True
    else:
        spawn_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

    try:
        process = await asyncio.create_subprocess_exec(
            spec.command or "",
            *spec.args,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, **spec.env},
            **spawn_kwargs,
        )
    except (OSError, ValueError) as error:
        return ProbeResult(status="error", error_message=str(error))

    call, notify = _stdio_transport(process)
    try:
        result = await asyncio.wait_for(_collect_session(call, notify, tokenizer), timeout)
    except TimeoutError:
        result = ProbeResult(
            status="timeout",
            error_message=f"no complete MCP handshake within {timeout}s",
            latency_ms=_elapsed_ms(started),
        )
    except McpError as error:
        result = ProbeResult(
            status="error", error_message=str(error), latency_ms=_elapsed_ms(started)
        )
    finally:
        await _terminate(process)
    result.latency_ms = _elapsed_ms(started)
    return result


async def _probe_http(spec: McpServerSpec, tokenizer: Tokenizer, timeout: float) -> ProbeResult:
    started = time.perf_counter()
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        **spec.headers,
    }
    try:
        async with httpx.AsyncClient(timeout=timeout, headers=headers) as client:
            call, notify = _http_transport(client, spec.url or "")
            result = await _collect_session(call, notify, tokenizer)
    except AuthRequired as error:
        return ProbeResult(
            status="auth_required",
            error_message=str(error),
            latency_ms=_elapsed_ms(started),
        )
    except httpx.TimeoutException:
        return ProbeResult(
            status="timeout",
            error_message=f"no complete MCP handshake within {timeout}s",
            latency_ms=_elapsed_ms(started),
        )
    except (httpx.HTTPError, McpError) as error:
        return ProbeResult(
            status="error", error_message=str(error), latency_ms=_elapsed_ms(started)
        )
    result.latency_ms = _elapsed_ms(started)
    return result


def _stdio_transport(
    process: asyncio.subprocess.Process,
) -> tuple[Callable[..., Awaitable[dict]], Callable[[str], Awaitable[None]]]:
    next_id = 0

    async def send(payload: dict) -> None:
        assert process.stdin is not None
        try:
            process.stdin.write(json.dumps(payload).encode() + b"\n")
            await process.stdin.drain()
        except (BrokenPipeError, ConnectionResetError) as error:
            raise McpError(f"could not write to server: {error}") from error

    async def call(method: str, params: dict | None = None) -> dict:
        nonlocal next_id
        next_id += 1
        request_id = next_id
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": request_id, "method": method}
        if params:
            payload["params"] = params
        await send(payload)
        return await _read_response(process, request_id, method)

    async def notify(method: str) -> None:
        await send({"jsonrpc": "2.0", "method": method})

    return call, notify


async def _read_response(
    process: asyncio.subprocess.Process, request_id: int, method: str
) -> dict:
    assert process.stdout is not None
    while True:
        line = await process.stdout.readline()
        if not line:
            raise McpError(f"server closed stdout while waiting for {method}")
        text = line.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except json.JSONDecodeError:
            continue
        if not isinstance(message, dict) or message.get("id") != request_id:
            continue
        if "error" in message:
            raise McpError(f"{method} failed: {message['error']}")
        return message.get("result") or {}


def _http_transport(
    client: httpx.AsyncClient, url: str
) -> tuple[Callable[..., Awaitable[dict]], Callable[[str], Awaitable[None]]]:
    next_id = 0

    async def post(payload: dict) -> httpx.Response:
        response = await client.post(url, json=payload)
        session_id = response.headers.get("mcp-session-id")
        if session_id:
            client.headers["Mcp-Session-Id"] = session_id
        if response.status_code in (401, 403):
            raise AuthRequired(response.status_code)
        return response

    async def call(method: str, params: dict | None = None) -> dict:
        nonlocal next_id
        next_id += 1
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": next_id, "method": method}
        if params:
            payload["params"] = params
        response = await post(payload)
        response.raise_for_status()
        message = _parse_http_message(response)
        if "error" in message:
            raise McpError(f"{method} failed: {message['error']}")
        return message.get("result") or {}

    async def notify(method: str) -> None:
        response = await post({"jsonrpc": "2.0", "method": method})
        response.raise_for_status()

    return call, notify


def _parse_http_message(response: httpx.Response) -> dict:
    if "text/event-stream" in response.headers.get("content-type", ""):
        for line in response.text.splitlines():
            if not line.startswith("data:"):
                continue
            try:
                message = json.loads(line[len("data:") :].strip())
            except json.JSONDecodeError:
                continue
            if isinstance(message, dict):
                return message
        raise McpError("no JSON-RPC message in event-stream response")
    try:
        message = response.json()
    except json.JSONDecodeError as error:
        raise McpError(f"invalid JSON-RPC response: {error}") from error
    return message if isinstance(message, dict) else {}


async def _collect_session(
    call: Callable[..., Awaitable[dict]],
    notify: Callable[[str], Awaitable[None]],
    tokenizer: Tokenizer,
) -> ProbeResult:
    initialize = await call(
        "initialize",
        {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO},
    )
    await notify("notifications/initialized")
    capabilities = initialize.get("capabilities") or {}

    raw_tools: list[dict] = []
    cursor: str | None = None
    while True:
        page = await call("tools/list", {"cursor": cursor} if cursor else None)
        raw_tools.extend(tool for tool in (page.get("tools") or []) if isinstance(tool, dict))
        cursor = page.get("nextCursor")
        if not cursor:
            break

    prompts_tokens = 0
    if "prompts" in capabilities:
        prompts = await call("prompts/list")
        prompts_tokens = tokenizer.count(json.dumps(prompts.get("prompts") or [], sort_keys=True))

    resources_tokens = 0
    if "resources" in capabilities:
        resources = await call("resources/list")
        resources_tokens = tokenizer.count(
            json.dumps(resources.get("resources") or [], sort_keys=True)
        )

    tools = sorted(
        (_tool_detail(tool, tokenizer) for tool in raw_tools),
        key=lambda tool: (-tool.total_tokens, tool.name),
    )
    return ProbeResult(
        status="ok",
        tools=tools,
        prompts_tokens=prompts_tokens,
        resources_tokens=resources_tokens,
    )


def _tool_detail(tool: dict, tokenizer: Tokenizer) -> ToolDetail:
    name = str(tool.get("name", "<unnamed>"))
    description_tokens = tokenizer.count(tool.get("description") or "")
    schema_tokens = tokenizer.count(
        json.dumps(tool.get("inputSchema") or {}, separators=(",", ":"), sort_keys=True)
    )
    return ToolDetail(
        name=name,
        description_tokens=description_tokens,
        schema_tokens=schema_tokens,
        total_tokens=tokenizer.count(name) + description_tokens + schema_tokens,
    )


async def _terminate(process: asyncio.subprocess.Process) -> None:
    if process.returncode is not None:
        return
    if process.stdin is not None:
        try:
            process.stdin.close()
        except (BrokenPipeError, ConnectionResetError):
            pass
    _signal_group(process, signal.SIGTERM)
    try:
        await asyncio.wait_for(process.wait(), 0.5)
        return
    except TimeoutError:
        pass
    _signal_group(process, signal.SIGKILL)
    await process.wait()


def _signal_group(process: asyncio.subprocess.Process, sig: int) -> None:
    try:
        if os.name == "posix":
            os.killpg(os.getpgid(process.pid), sig)
        elif sig == signal.SIGTERM:
            process.terminate()
        else:
            process.kill()
    except (ProcessLookupError, PermissionError):
        pass


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000, 2)


def apply_probe_results(items: list[ContextItem], results: dict[str, ProbeResult]) -> None:
    for item in items:
        if item.kind is not ItemKind.MCP_SERVER:
            continue
        result = results.get(item.id)
        if result is None:
            continue
        item.status = result.status
        item.latency_ms = result.latency_ms
        item.tools = result.tools
        item.error_message = result.error_message
        item.warnings.extend(result.warnings)

        total = (
            sum(tool.total_tokens for tool in result.tools)
            + result.prompts_tokens
            + result.resources_tokens
        )
        if result.status != "ok" or total == 0:
            item.eager_tokens = 0
            item.lazy_tokens = 0
            continue
        if item.source_app in TOOLSEARCH_APPS:
            item.load_mode = LoadMode.DEFERRED_CAPABLE
            item.eager_tokens = 0
            item.lazy_tokens = total
        else:
            item.load_mode = LoadMode.EAGER
            item.eager_tokens = total
            item.lazy_tokens = 0


def build_report(
    project_dir: Path,
    items: list[ContextItem],
    tokenizer: Tokenizer,
    budget: int,
    warnings: list[str] | None = None,
) -> AuditReport:
    return AuditReport(
        project_dir=project_dir,
        encoding=tokenizer.name,
        budget=budget,
        items=items,
        total_eager_tokens=sum(item.eager_tokens for item in items),
        total_lazy_tokens=sum(item.lazy_tokens for item in items),
        warnings=[*(warnings or []), *tokenizer.notes],
    )
