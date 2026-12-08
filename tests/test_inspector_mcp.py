from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path
from typing import Callable

from prompttax.inspector import InspectionCache, apply_probe_results, probe, probe_all
from prompttax.models import ContextItem, ItemKind, LoadMode, Scope, Transport

from .conftest import MockStdioServer


def process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        state = stat.rsplit(")", 1)[1].split()[0]
    except OSError:
        return True
    return state != "Z"


async def wait_until_dead(pid: int, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not process_alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


def mcp_item(spec, source_app: str = "claude") -> ContextItem:
    return ContextItem(
        id=spec.id,
        name=spec.name,
        kind=ItemKind.MCP_SERVER,
        scope=spec.scope,
        source_app=source_app,
        source_path=spec.source_path,
        load_mode=LoadMode.EAGER,
        eager_tokens=0,
        lazy_tokens=0,
        transport=spec.transport,
    )


async def test_stdio_handshake_lists_paginated_tools_and_counts_tokens(
    mock_stdio: MockStdioServer, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory()

    result = await probe(spec, tokenizer=tokenizer, timeout=20.0)

    assert result.status == "ok"
    assert [tool.name for tool in result.tools] == ["alpha_tool", "gamma_tool", "beta_tool"]
    totals = [tool.total_tokens for tool in result.tools]
    assert totals == sorted(totals, reverse=True)
    for tool in result.tools:
        assert tool.total_tokens == (
            tokenizer.count(tool.name) + tool.description_tokens + tool.schema_tokens
        )
        assert tool.total_tokens > 0
    assert result.latency_ms is not None and result.latency_ms > 0
    assert result.prompts_tokens > 0
    assert result.resources_tokens > 0
    assert mock_stdio.starts == 1


async def test_stdio_probe_leaves_no_surviving_process(
    mock_stdio: MockStdioServer, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory()

    result = await probe(spec, tokenizer=tokenizer, timeout=20.0)

    assert result.status == "ok"
    assert await wait_until_dead(mock_stdio.pid)


async def test_stdio_timeout_is_reported_and_process_is_killed(
    mock_stdio: MockStdioServer, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(env={**mock_stdio.env, "MOCK_MCP_MODE": "hang"})

    result = await probe(spec, tokenizer=tokenizer, timeout=1.5)

    assert result.status == "timeout"
    assert result.tools == []
    assert await wait_until_dead(mock_stdio.pid)


async def test_stdio_server_that_exits_immediately_is_an_error(
    spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(command=os.sys.executable, args=["-c", "pass"], env={})

    result = await probe(spec, tokenizer=tokenizer, timeout=10.0)

    assert result.status == "error"
    assert result.error_message


async def test_no_exec_skips_project_stdio_servers(
    mock_stdio: MockStdioServer, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(scope=Scope.PROJECT)

    results = await probe_all([spec], tokenizer=tokenizer, timeout=20.0, no_exec=True)

    assert results[spec.id].status == "skipped_no_exec"
    assert mock_stdio.starts == 0


async def test_no_exec_still_probes_global_stdio_servers(
    mock_stdio: MockStdioServer, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(scope=Scope.GLOBAL)

    results = await probe_all([spec], tokenizer=tokenizer, timeout=20.0, no_exec=True)

    assert results[spec.id].status == "ok"
    assert mock_stdio.starts == 1


async def test_cache_hit_avoids_respawning_the_server(
    mock_stdio: MockStdioServer,
    spec_factory: Callable[..., object],
    tokenizer,
    tmp_path: Path,
) -> None:
    spec = spec_factory()
    cache = InspectionCache(tmp_path / "cache.json")

    first = await probe_all([spec], tokenizer=tokenizer, timeout=20.0, cache=cache)
    second = await probe_all([spec], tokenizer=tokenizer, timeout=20.0, cache=cache)

    assert mock_stdio.starts == 1
    assert first[spec.id].from_cache is False
    assert second[spec.id].from_cache is True
    assert first[spec.id].tools == second[spec.id].tools


async def test_without_cache_the_server_is_probed_again(
    mock_stdio: MockStdioServer, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory()

    await probe_all([spec], tokenizer=tokenizer, timeout=20.0)
    await probe_all([spec], tokenizer=tokenizer, timeout=20.0)

    assert mock_stdio.starts == 2


async def test_cache_file_never_stores_env_values(
    mock_stdio: MockStdioServer,
    spec_factory: Callable[..., object],
    tokenizer,
    tmp_path: Path,
) -> None:
    secret = "s3cr3t-token-value"
    spec = spec_factory(env={**mock_stdio.env, "API_TOKEN": secret})
    cache_path = tmp_path / "cache.json"
    cache = InspectionCache(cache_path)

    await probe_all([spec], tokenizer=tokenizer, timeout=20.0, cache=cache)

    assert cache_path.exists()
    assert secret not in cache_path.read_text()


def test_cache_key_changes_with_command_args_and_encoding(
    spec_factory: Callable[..., object], tmp_path: Path
) -> None:
    cache = InspectionCache(tmp_path / "cache.json")
    base = spec_factory()

    assert cache.key(base, "o200k") != cache.key(base, "cl100k")
    assert cache.key(base, "o200k") != cache.key(spec_factory(args=["--other"]), "o200k")
    assert cache.key(base, "o200k") != cache.key(spec_factory(command="other"), "o200k")
    assert cache.key(base, "o200k") == cache.key(spec_factory(), "o200k")


async def test_http_probe_runs_the_full_handshake(
    mock_http, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(
        transport=Transport.HTTP,
        command=None,
        args=[],
        env={},
        url=mock_http.url,
    )

    result = await probe(spec, tokenizer=tokenizer, timeout=10.0)

    assert result.status == "ok"
    assert [tool.name for tool in result.tools] == ["http_tool"]
    assert mock_http.received == ["initialize", "notifications/initialized", "tools/list"]


async def test_http_unauthorized_is_reported_as_auth_required(
    mock_http_auth, spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(
        transport=Transport.HTTP,
        command=None,
        args=[],
        env={},
        url=mock_http_auth.url,
    )

    result = await probe(spec, tokenizer=tokenizer, timeout=10.0)

    assert result.status == "auth_required"
    assert result.tools == []


async def test_claude_mcp_tools_are_marked_deferred_capable(
    spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory()
    results = await probe_all([spec], tokenizer=tokenizer, timeout=20.0)
    item = mcp_item(spec, source_app="claude")

    apply_probe_results([item], results)

    result = results[spec.id]
    expected = (
        sum(tool.total_tokens for tool in result.tools)
        + result.prompts_tokens
        + result.resources_tokens
    )
    assert item.status == "ok"
    assert item.load_mode is LoadMode.DEFERRED_CAPABLE
    assert item.eager_tokens == 0
    assert item.lazy_tokens == expected
    assert item.tools == results[spec.id].tools


async def test_non_claude_mcp_tools_are_eager(
    spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory()
    results = await probe_all([spec], tokenizer=tokenizer, timeout=20.0)
    item = mcp_item(spec, source_app="cursor")

    apply_probe_results([item], results)

    result = results[spec.id]
    expected = (
        sum(tool.total_tokens for tool in result.tools)
        + result.prompts_tokens
        + result.resources_tokens
    )
    assert item.load_mode is LoadMode.EAGER
    assert item.eager_tokens == expected
    assert item.lazy_tokens == 0


async def test_skipped_servers_report_zero_tokens(
    spec_factory: Callable[..., object], tokenizer
) -> None:
    spec = spec_factory(scope=Scope.PROJECT)
    results = await probe_all([spec], tokenizer=tokenizer, timeout=20.0, no_exec=True)
    item = mcp_item(spec)

    apply_probe_results([item], results)

    assert item.status == "skipped_no_exec"
    assert item.eager_tokens == 0
    assert item.lazy_tokens == 0
