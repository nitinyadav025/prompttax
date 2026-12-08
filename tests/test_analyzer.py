from __future__ import annotations

from pathlib import Path

import pytest

from prompttax.analyzer import (
    analyze,
    apply_toolsearch_deferral,
    evaluate_check,
    find_duplicates,
    flag_bloated_tools,
    rank_key,
)
from prompttax.inspector import Tokenizer
from prompttax.models import (
    ContextItem,
    ItemKind,
    LoadMode,
    Scope,
    ToolDetail,
    Transport,
)


def mcp_item(
    name: str = "srv",
    *,
    app: str = "claude",
    scope: Scope = Scope.PROJECT,
    tokens: int = 0,
    status: str = "ok",
    path: Path = Path("/tmp/.mcp.json"),
    tools: list[ToolDetail] | None = None,
) -> ContextItem:
    return ContextItem(
        id=f"mcp:{scope.value}:{app}:{path}:{name}",
        name=name,
        kind=ItemKind.MCP_SERVER,
        scope=scope,
        source_app=app,
        source_path=path,
        load_mode=LoadMode.EAGER,
        eager_tokens=tokens,
        lazy_tokens=0,
        transport=Transport.STDIO,
        status=status,  # type: ignore[arg-type]
        tools=tools or [],
    )


def rule_item(name: str, path: Path, *, scope: Scope, tokens: int = 10) -> ContextItem:
    return ContextItem(
        id=f"rule:{scope.value}:claude:{path}",
        name=name,
        kind=ItemKind.RULE,
        scope=scope,
        source_app="claude",
        source_path=path,
        load_mode=LoadMode.EAGER,
        eager_tokens=tokens,
        lazy_tokens=0,
    )


def test_claude_servers_below_ten_percent_of_budget_stay_eager() -> None:
    items = [mcp_item(tokens=900)]

    apply_toolsearch_deferral(items, 10000)

    assert items[0].load_mode is LoadMode.EAGER
    assert items[0].eager_tokens == 900
    assert items[0].lazy_tokens == 0


def test_claude_servers_above_ten_percent_of_budget_are_deferred() -> None:
    items = [mcp_item(tokens=1100)]

    apply_toolsearch_deferral(items, 10000)

    assert items[0].load_mode is LoadMode.DEFERRED_CAPABLE
    assert items[0].eager_tokens == 0
    assert items[0].lazy_tokens == 1100


def test_deferral_uses_the_combined_claude_mcp_total() -> None:
    items = [mcp_item("a", tokens=600), mcp_item("b", tokens=600)]

    apply_toolsearch_deferral(items, 10000)

    assert all(item.load_mode is LoadMode.DEFERRED_CAPABLE for item in items)
    assert [item.lazy_tokens for item in items] == [600, 600]


def test_tool_search_can_be_turned_off_by_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ENABLE_TOOL_SEARCH", "false")
    items = [mcp_item(tokens=50000)]

    apply_toolsearch_deferral(items, 10000)

    assert items[0].load_mode is LoadMode.EAGER
    assert items[0].eager_tokens == 50000
    assert items[0].lazy_tokens == 0


def test_non_claude_servers_are_never_deferred() -> None:
    items = [mcp_item(app="cursor", tokens=50000)]

    apply_toolsearch_deferral(items, 10000)

    assert items[0].load_mode is LoadMode.EAGER
    assert items[0].eager_tokens == 50000


def test_rank_key_sorts_by_eager_then_lazy_then_name() -> None:
    assert rank_key(mcp_item("x", tokens=1)) == (-1, 0, "x")


def test_items_are_ranked_by_eager_then_lazy_then_name(tokenizer: Tokenizer) -> None:
    items = [
        mcp_item("small", tokens=1),
        mcp_item("big", tokens=100),
        mcp_item("alpha", tokens=50),
        mcp_item("beta", tokens=50),
    ]
    items[2].lazy_tokens = 5

    report = analyze(Path("/tmp/project"), items, tokenizer, budget=200000)

    assert [item.name for item in report.items] == ["big", "alpha", "beta", "small"]


def test_duplicate_loaded_in_both_scopes_is_reported() -> None:
    items = [
        mcp_item("fs", scope=Scope.GLOBAL, path=Path("/home/u/.claude.json")),
        mcp_item("fs", scope=Scope.PROJECT, path=Path("/repo/.mcp.json")),
    ]

    duplicates = find_duplicates(items)

    assert len(duplicates) == 1
    assert duplicates[0].name == "fs"
    assert duplicates[0].kind is ItemKind.MCP_SERVER
    assert set(duplicates[0].scopes) == {Scope.GLOBAL, Scope.PROJECT}
    assert len(duplicates[0].paths) == 2


def test_duplicate_across_overlapping_project_configs_is_reported() -> None:
    items = [
        mcp_item("fs", path=Path("/repo/.mcp.json")),
        mcp_item("fs", path=Path("/repo/.cursor/mcp.json")),
    ]

    duplicates = find_duplicates(items)

    assert [duplicate.name for duplicate in duplicates] == ["fs"]


def test_duplicate_rule_file_across_scopes_is_reported() -> None:
    items = [
        rule_item("CLAUDE.md", Path("/home/u/.claude/CLAUDE.md"), scope=Scope.GLOBAL),
        rule_item("CLAUDE.md", Path("/repo/CLAUDE.md"), scope=Scope.PROJECT),
    ]

    duplicates = find_duplicates(items)

    assert duplicates[0].kind is ItemKind.RULE
    assert duplicates[0].name == "CLAUDE.md"


def test_a_single_source_is_not_a_duplicate() -> None:
    items = [mcp_item("fs"), mcp_item("other")]

    assert find_duplicates(items) == []


def test_bloated_tools_are_flagged_on_the_item() -> None:
    bloated = ToolDetail(
        name="huge", description_tokens=900, schema_tokens=300, total_tokens=1200
    )
    small = ToolDetail(name="tiny", description_tokens=1, schema_tokens=1, total_tokens=2)
    items = [mcp_item("srv", tools=[bloated, small])]

    flag_bloated_tools(items)

    assert len(items[0].warnings) == 1
    assert "huge" in items[0].warnings[0]
    assert "1,200" in items[0].warnings[0]


def test_tools_at_the_threshold_are_not_flagged() -> None:
    exact = ToolDetail(
        name="exact", description_tokens=500, schema_tokens=500, total_tokens=1000
    )
    items = [mcp_item("srv", tools=[exact])]

    flag_bloated_tools(items)

    assert items[0].warnings == []


def test_check_passes_within_budget_and_without_broken_servers(tokenizer: Tokenizer) -> None:
    report = analyze(Path("/tmp/project"), [mcp_item(tokens=100)], tokenizer, 200000)

    assert evaluate_check(report, 1000) == 0


def test_check_fails_when_eager_tokens_exceed_the_maximum(tokenizer: Tokenizer) -> None:
    report = analyze(Path("/tmp/project"), [mcp_item(tokens=5000)], tokenizer, 200000)

    assert evaluate_check(report, 1000) == 1


def test_check_reports_broken_servers(tokenizer: Tokenizer) -> None:
    report = analyze(Path("/tmp/project"), [mcp_item(status="timeout")], tokenizer, 200000)

    assert evaluate_check(report, 1000) == 2


def test_check_prefers_the_broken_server_exit_code_over_the_budget(
    tokenizer: Tokenizer,
) -> None:
    report = analyze(
        Path("/tmp/project"),
        [mcp_item(status="error"), mcp_item("big", tokens=9000)],
        tokenizer,
        200000,
    )

    assert evaluate_check(report, 10) == 2


def test_ignore_broken_falls_back_to_the_budget_verdict(tokenizer: Tokenizer) -> None:
    report = analyze(Path("/tmp/project"), [mcp_item(status="error")], tokenizer, 200000)

    assert evaluate_check(report, 1000, ignore_broken=True) == 0


def test_ignore_broken_still_fails_on_budget(tokenizer: Tokenizer) -> None:
    report = analyze(
        Path("/tmp/project"),
        [mcp_item(status="error"), mcp_item("big", tokens=9000)],
        tokenizer,
        200000,
    )

    assert evaluate_check(report, 10, ignore_broken=True) == 1


def test_analyze_collects_duplicates_and_warnings_on_the_report(tokenizer: Tokenizer) -> None:
    items = [
        mcp_item("fs", scope=Scope.GLOBAL, path=Path("/home/u/.claude.json")),
        mcp_item("fs", scope=Scope.PROJECT, path=Path("/repo/.mcp.json")),
    ]

    report = analyze(Path("/repo"), items, tokenizer, 200000, ["scan warning"])

    assert report.duplicates[0].name == "fs"
    assert "scan warning" in report.warnings
