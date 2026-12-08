from __future__ import annotations

import os
from collections import defaultdict
from pathlib import Path

from .inspector import TOOLSEARCH_APPS, Tokenizer, build_report
from .models import AuditReport, ContextItem, DuplicateWarning, ItemKind, LoadMode

BLOATED_TOOL_TOKENS = 1000
BROKEN_STATUSES = ("timeout", "error")
TOOLSEARCH_BUDGET_SHARE = 0.10


def analyze(
    project_dir: Path,
    items: list[ContextItem],
    tokenizer: Tokenizer,
    budget: int,
    warnings: list[str] | None = None,
) -> AuditReport:
    apply_toolsearch_deferral(items, budget)
    flag_bloated_tools(items)
    items.sort(key=rank_key)
    report = build_report(project_dir, items, tokenizer, budget, warnings)
    report.duplicates = find_duplicates(items)
    return report


def rank_key(item: ContextItem) -> tuple[int, int, str]:
    return (-item.eager_tokens, -item.lazy_tokens, item.name)


def apply_toolsearch_deferral(items: list[ContextItem], budget: int) -> None:
    """Claude only defers MCP schemas (ToolSearch) once they exceed 10% of the budget."""
    claude_items = [
        item
        for item in items
        if item.kind is ItemKind.MCP_SERVER and item.source_app in TOOLSEARCH_APPS
    ]
    total = sum(item.eager_tokens + item.lazy_tokens for item in claude_items)
    defer = total > int(budget * TOOLSEARCH_BUDGET_SHARE) and os.environ.get(
        "ENABLE_TOOL_SEARCH", ""
    ).lower() != "false"

    for item in claude_items:
        raw = item.eager_tokens + item.lazy_tokens
        item.load_mode = LoadMode.DEFERRED_CAPABLE if defer else LoadMode.EAGER
        item.eager_tokens = 0 if defer else raw
        item.lazy_tokens = raw if defer else 0


def flag_bloated_tools(items: list[ContextItem]) -> None:
    for item in items:
        if item.kind is not ItemKind.MCP_SERVER:
            continue
        for tool in item.tools:
            if tool.total_tokens <= BLOATED_TOOL_TOKENS:
                continue
            warning = f"bloated tool '{tool.name}': {tool.total_tokens:,} tokens"
            if warning not in item.warnings:
                item.warnings.append(warning)


def find_duplicates(items: list[ContextItem]) -> list[DuplicateWarning]:
    groups: dict[tuple[ItemKind, str], list[ContextItem]] = defaultdict(list)
    for item in items:
        groups[(item.kind, item.name)].append(item)

    duplicates: list[DuplicateWarning] = []
    for (kind, name), group in groups.items():
        paths = sorted({item.source_path for item in group})
        if len(paths) < 2:
            continue
        scopes = sorted({item.scope for item in group}, key=lambda scope: scope.value)
        duplicates.append(DuplicateWarning(kind=kind, name=name, scopes=scopes, paths=paths))
    return sorted(duplicates, key=lambda duplicate: (duplicate.kind.value, duplicate.name))


def evaluate_check(report: AuditReport, max_tokens: int, *, ignore_broken: bool = False) -> int:
    broken = [
        item
        for item in report.items
        if item.kind is ItemKind.MCP_SERVER and item.status in BROKEN_STATUSES
    ]
    if broken and not ignore_broken:
        return 2
    return 1 if report.total_eager_tokens > max_tokens else 0


def broken_servers(report: AuditReport) -> list[ContextItem]:
    return [
        item
        for item in report.items
        if item.kind is ItemKind.MCP_SERVER and item.status in BROKEN_STATUSES
    ]
