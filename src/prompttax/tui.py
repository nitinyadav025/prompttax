from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from rich.markup import escape
from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.message import Message
from textual.screen import ModalScreen
from textual.widgets import Footer, Input, ListItem, ListView, Static

from .analyzer import analyze
from .inspector import (
    DEFAULT_TIMEOUT,
    InspectionCache,
    ProbeResult,
    Tokenizer,
    apply_probe_results,
    probe,
)
from .models import AuditReport, ContextItem, DuplicateWarning, ItemKind, Scope, Transport
from .mutator import (
    MutationError,
    MutationResult,
    SKILL_DIR_BY_APP,
    apply_batch,
    get_recent_diff,
    is_git_tracked,
    move_to_project,
    target_of,
    undo_last,
)
from .scanner import PROJECT_MCP_CONFIGS, discover

VIEW_FILTERS = ("all", "mcps", "rules", "skills", "dups", "off")
TAB_LABELS = {
    "all": ("1", "All"),
    "mcps": ("2", "MCPs"),
    "rules": ("3", "Rules"),
    "skills": ("4", "Skills"),
    "dups": ("5", "Dups"),
    "off": ("6", "Off"),
}
SORT_MODES = ("eager", "lazy", "name")
SORT_LABELS = {
    "eager": "Eager ↓",
    "lazy": "Lazy ↓",
    "name": "Name A–Z",
}

HOT_TOOL_TOKENS = 1000
YELLOW_PERCENT = 15.0
RED_PERCENT = 30.0
MAX_SKILL_FILES = 8
MAX_MCP_TOOLS = 12
INSPECTOR_MIN_WIDTH = 100
NAME_WIDTH = 24

HEADER = (
    f"{'SEL':<3} {'SCOPE':<7} {'APP':<11} {'KIND':<6} {'NAME':<{NAME_WIDTH}} "
    f"{'EAGER':>7} {'LAZY':>7}  {'STATUS':<10} FLAGS"
)

KIND_LABELS = {
    ItemKind.MCP_SERVER: ("mcp", "magenta"),
    ItemKind.RULE: ("rule", "cyan"),
    ItemKind.SKILL: ("skill", "green"),
}


def gauge_level(percent: float) -> str:
    if percent > RED_PERCENT:
        return "red"
    return "yellow" if percent >= YELLOW_PERCENT else "green"


def fuzzy_match(needle: str, haystack: str) -> bool:
    iterator = iter(haystack.lower())
    return all(character in iterator for character in needle.lower())


def truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text
    return text[: width - 1] + "…"


def fmt_compact(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 10_000:
        return f"{tokens / 1_000:.1f}k"
    return f"{tokens:,}"


def gauge_bar(percent: float, width: int = 20) -> str:
    clamped = max(0.0, min(percent, 100.0))
    filled = int(round((clamped / 100.0) * width))
    if percent > 0 and filled == 0:
        filled = 1
    return "█" * filled + "░" * (width - filled)


def styled_gauge_bar(percent: float, color: str, width: int = 20) -> str:
    raw = gauge_bar(percent, width)
    filled = raw.count("█")
    empty = width - filled
    return f"[{color}]{'█' * filled}[/{color}][dim]{'░' * empty}[/dim]"


def mini_bar(value: int, maximum: int, width: int = 10) -> str:
    if maximum <= 0:
        return "░" * width
    ratio = max(0.0, min(value / maximum, 1.0))
    filled = max(1, int(round(ratio * width))) if value > 0 else 0
    return "█" * filled + "░" * (width - filled)


def short_path(path: Path) -> str:
    try:
        home = Path.home().resolve()
        resolved = path.resolve()
        if resolved.is_relative_to(home):
            return "~/" + str(resolved.relative_to(home))
    except OSError:
        pass
    return str(path)


def colorize_diff(text: str) -> str:
    lines: list[str] = []
    for raw in text.splitlines():
        safe = escape(raw)
        if raw.startswith("+++") or raw.startswith("---"):
            lines.append(f"[bold]{safe}[/bold]")
        elif raw.startswith("+"):
            lines.append(f"[green]{safe}[/green]")
        elif raw.startswith("-"):
            lines.append(f"[red]{safe}[/red]")
        elif raw.startswith("@@"):
            lines.append(f"[cyan]{safe}[/cyan]")
        elif raw.startswith("# "):
            lines.append(f"[bold cyan]{safe}[/bold cyan]")
        else:
            lines.append(safe)
    return "\n".join(lines)


@dataclass(frozen=True)
class Row:
    item: ContextItem | None
    empty_hint: str | None = None


class GaugeBar(Static):
    level = "green"

    def show(
        self,
        eager: int,
        budget: int,
        lazy: int,
        *,
        projected_eager: int | None = None,
        projected_lazy: int | None = None,
    ) -> None:
        effective_eager = projected_eager if projected_eager is not None else eager
        percent = (effective_eager / budget * 100) if budget else 0.0
        self.level = gauge_level(percent)
        self.set_classes(self.level)
        bar = styled_gauge_bar(percent, self.level)

        if projected_eager is not None and projected_eager != eager:
            delta = projected_eager - eager
            pct_change = (delta / eager * 100) if eager else 0.0
            sign = "+" if delta > 0 else ""
            delta_style = "green" if delta < 0 else "yellow"
            lazy_part = (
                f"{fmt_compact(lazy)} -> {fmt_compact(projected_lazy)}"
                if projected_lazy is not None and projected_lazy != lazy
                else fmt_compact(lazy)
            )
            self.update(
                f"[bold]Startup:[/bold] {bar} "
                f"{eager:,} -> [bold]{projected_eager:,}[/bold] / {budget:,} "
                f"([{delta_style}]{sign}{pct_change:.1f}%[/{delta_style}])"
                f"    [dim]Lazy: {lazy_part}[/dim]"
            )
            return

        self.update(
            f"[bold]Startup:[/bold] {bar} {eager:,} / {budget:,} tokens ({percent:.1f}%)"
            f"    [dim]Lazy reserve: {fmt_compact(lazy)} tokens[/dim]"
        )


class TabChip(Static):
    class Clicked(Message):
        def __init__(self, view: str) -> None:
            super().__init__()
            self.view = view

    def __init__(self, view: str, label: str, **kwargs) -> None:
        super().__init__(label, **kwargs)
        self.view = view

    def on_click(self) -> None:
        self.post_message(self.Clicked(self.view))


class SortChip(Static):
    class Clicked(Message):
        pass

    def on_click(self) -> None:
        self.post_message(self.Clicked())


class ItemList(ListView):
    BINDINGS = [
        Binding("space", "app.toggle", "Stage", show=True),
        Binding("enter", "select_cursor", "Toggle/Apply", show=True),
        Binding("tab", "app.cycle_view", "Tab", show=True),
    ]

    def action_select_cursor(self) -> None:
        app = self.app
        if isinstance(app, PromptTaxApp):
            app.action_apply()


class DiffScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("d", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
    ]

    def __init__(self, body: str) -> None:
        super().__init__()
        self._body = body

    def compose(self) -> ComposeResult:
        with Vertical(id="diff-dialog"):
            yield Static(
                "[bold]Config Diff & Pending Changes[/bold]  [dim](Esc to close)[/dim]",
                id="diff-title",
            )
            with VerticalScroll(id="diff"):
                yield Static(colorize_diff(self._body), id="diff-body")

    def action_close(self) -> None:
        self.dismiss(None)


class ConfirmMoveScreen(ModalScreen[bool]):
    BINDINGS = [
        Binding("y", "confirm", "Move"),
        Binding("enter", "confirm", "Move", show=False),
        Binding("n", "cancel", "Cancel"),
        Binding("escape", "cancel", "Cancel", show=False),
    ]

    def __init__(self, *, item: ContextItem, destination: Path, file_count: int | None) -> None:
        super().__init__()
        self._item = item
        self._destination = destination
        self._file_count = file_count

    def compose(self) -> ComposeResult:
        count_note = (
            f" ({self._file_count:,} file{'s' if self._file_count != 1 else ''})"
            if self._file_count is not None
            else ""
        )
        source_display = short_path(
            self._item.source_path.parent
            if self._item.kind is ItemKind.SKILL
            else self._item.source_path
        )
        dest_display = short_path(self._destination)
        with Vertical(id="confirm-dialog"):
            yield Static("[bold yellow]Confirm Move: Global -> Project[/bold yellow]", id="confirm-title")
            yield Static(
                f"\nMove [bold]{escape(self._item.name)}[/bold]{count_note} into this project?\n\n"
                f"  [dim]From:[/dim] {escape(source_display)}\n"
                f"  [dim]To:  [/dim] {escape(dest_display)}\n\n"
                f"[dim]This can be reverted anytime with [bold]u[/bold] (Undo).[/dim]\n\n"
                f"[bold green]y / Enter[/bold green] Move    [dim]n / Esc[/dim] Cancel",
                id="confirm-body",
            )

    def action_confirm(self) -> None:
        self.dismiss(True)

    def action_cancel(self) -> None:
        self.dismiss(False)


class HelpScreen(ModalScreen[None]):
    BINDINGS = [
        Binding("escape", "close", "Close"),
        Binding("question_mark", "close", "Close", show=False),
        Binding("q", "close", "Close", show=False),
    ]

    def compose(self) -> ComposeResult:
        body = (
            "[bold cyan]Navigation & Views[/bold cyan]\n"
            "  [bold]↑ / ↓[/bold] or [bold]j / k[/bold]   Move selection (updates live Inspector)\n"
            "  [bold]1 – 6[/bold] or [bold]Tab[/bold]     Switch category tab (or click tab)\n"
            "  [bold]o[/bold]                Cycle sort order (Eager ↓ · Lazy ↓ · Name A–Z)\n"
            "  [bold]/[/bold]                Fuzzy filter by name or app (Enter locks, Esc clears)\n"
            "  [bold]i[/bold]                Toggle right Inspector pane\n\n"
            "[bold cyan]Toggle & Batch Staging[/bold cyan]\n"
            "  [bold]Enter[/bold]            Quick-toggle highlighted item (or apply staged batch)\n"
            "  [bold]Space[/bold]            Stage checkbox in memory to preview savings (rows stay still)\n"
            "  [bold]Esc[/bold]              Clear filter, or discard pending staged changes\n"
            "  [bold]m[/bold]                Move GLOBAL item into current project (with confirmation)\n"
            "  [bold]d[/bold]                Inspect pending staged changes + recent config diffs\n"
            "  [bold]u[/bold]                Undo last applied transaction\n"
            "  [bold]s[/bold]                Copy privacy-safe token savings summary\n"
            "  [bold]?[/bold] / [bold]q[/bold]            Toggle this help / Quit\n"
        )
        with Vertical(id="help-dialog"):
            yield Static("[bold]prompttax Keybindings[/bold]  [dim](Esc or ? to close)[/dim]", id="help-title")
            yield Static(body, id="help-body")

    def action_close(self) -> None:
        self.dismiss(None)


class PromptTaxApp(App[None]):
    CSS = """
    Screen {
        layout: vertical;
    }
    #top-panel {
        height: auto;
        border: round $surface-lighten-2;
        padding: 0 1;
        margin: 0 1;
    }
    #gauge {
        height: 1;
    }
    #tabs-row {
        height: 1;
        margin-top: 0;
    }
    .tab-chip {
        width: auto;
        height: 1;
        padding: 0 1;
        color: $text-muted;
    }
    .tab-chip:hover {
        color: $text;
        background: $surface-lighten-1;
    }
    .tab-chip.active {
        color: $background;
        background: $accent;
        text-style: bold;
    }
    #tabs-spacer {
        width: 1fr;
        height: 1;
    }
    #sort-chip {
        width: auto;
        height: 1;
        padding: 0 1;
        color: $accent;
    }
    #sort-chip:hover {
        background: $surface-lighten-1;
    }
    #meta-row {
        height: 1;
    }
    #status {
        width: 1fr;
        height: 1;
        color: $text-muted;
    }
    #summary-strip {
        width: auto;
        height: 1;
        color: $text-muted;
    }
    #staged-banner {
        display: none;
        height: 1;
        margin: 0 1;
        padding: 0 2;
        background: $warning-darken-2;
        color: $text;
        text-style: bold;
    }
    #staged-banner.visible {
        display: block;
    }
    #filter {
        display: none;
        height: 3;
        margin: 0 1;
        border: round $accent;
    }
    #filter.visible {
        display: block;
    }
    #main-split {
        height: 1fr;
        margin: 0 1;
    }
    #list-pane {
        width: 62%;
        height: 1fr;
    }
    #list-pane.full-width {
        width: 100%;
    }
    #header {
        height: 2;
        padding: 0 1;
        color: $text-muted;
        text-style: bold;
        border-bottom: solid $surface-lighten-1;
    }
    #items {
        height: 1fr;
    }
    #items > ListItem {
        padding: 0 1;
        height: 1;
    }
    #inspector-pane {
        width: 38%;
        height: 1fr;
        border-left: solid $surface-lighten-1;
        padding: 0 1 1 2;
    }
    #inspector-pane.hidden {
        display: none;
    }
    #inspector-content {
        width: 100%;
    }
    #diff-dialog {
        width: 90%;
        height: 85%;
        margin: 2 4;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #diff-title {
        height: 1;
        margin-bottom: 1;
    }
    #diff {
        height: 1fr;
    }
    #confirm-dialog {
        width: 72;
        height: auto;
        margin: 4 8;
        border: round $warning;
        background: $surface;
        padding: 1 2;
    }
    #confirm-title {
        height: 1;
    }
    #help-dialog {
        width: 76;
        height: auto;
        margin: 3 8;
        border: round $accent;
        background: $surface;
        padding: 1 2;
    }
    #help-title {
        height: 1;
        margin-bottom: 1;
    }
    Toast {
        padding: 0 1;
        width: auto;
        max-width: 44;
    }
    .green { color: $success; }
    .yellow { color: $warning; }
    .red { color: $error; }
    """

    BINDINGS = [
        Binding("q", "quit", "Quit"),
        Binding("j", "cursor_down", "Down", show=False),
        Binding("k", "cursor_up", "Up", show=False),
        Binding("1", "select_tab('all')", "All", show=False),
        Binding("2", "select_tab('mcps')", "MCPs", show=False),
        Binding("3", "select_tab('rules')", "Rules", show=False),
        Binding("4", "select_tab('skills')", "Skills", show=False),
        Binding("5", "select_tab('dups')", "Dups", show=False),
        Binding("6", "select_tab('off')", "Off", show=False),
        Binding("o", "cycle_sort", "Sort"),
        Binding("i", "toggle_inspector", "Inspector"),
        Binding("m", "move", "Move"),
        Binding("d", "diff", "Diff"),
        Binding("u", "undo", "Undo"),
        Binding("s", "summary", "Copy"),
        Binding("slash", "filter", "Filter"),
        Binding("question_mark", "help", "Help"),
        Binding("escape", "escape", "Clear/Discard", show=False),
    ]

    def __init__(
        self,
        *,
        project_dir: Path,
        encoding: str = "o200k",
        budget: int = 200000,
        timeout: float = DEFAULT_TIMEOUT,
        no_cache: bool = False,
        no_exec: bool = False,
    ) -> None:
        super().__init__()
        self.project_dir = project_dir
        self.encoding = encoding
        self.budget = budget
        self.timeout = timeout
        self.no_cache = no_cache
        self.no_exec = no_exec
        self._items: list[ContextItem] = []
        self._warnings: list[str] = []
        self._report: AuditReport | None = None
        self._rows: list[Row] = []
        self._pending: set[str] = set()
        self._staged: dict[str, bool] = {}
        self._view = VIEW_FILTERS[0]
        self._sort_mode = SORT_MODES[0]
        self._filter_text = ""
        self._changes: list[str] = []
        self._baseline: int | None = None
        self._inspector_user_pref: bool | None = None
        self._git_tracked_cache: dict[Path, bool] = {}
        self._load_task: asyncio.Task[None] | None = None

    def compose(self) -> ComposeResult:
        with Vertical(id="top-panel"):
            yield GaugeBar(id="gauge")
            with Horizontal(id="tabs-row"):
                for view in VIEW_FILTERS:
                    key, label = TAB_LABELS[view]
                    classes = "tab-chip active" if view == self._view else "tab-chip"
                    yield TabChip(view, f"{key}:{label}", id=f"tab-{view}", classes=classes)
                yield Static("", id="tabs-spacer")
                yield SortChip(f"Sort: {SORT_LABELS[self._sort_mode]}", id="sort-chip")
            with Horizontal(id="meta-row"):
                yield Static("", id="status")
                yield Static("", id="summary-strip")
        yield Static("", id="staged-banner")
        yield Input(placeholder="Filter by name or app (Enter to keep, Esc to clear)…", id="filter")
        with Horizontal(id="main-split"):
            with Vertical(id="list-pane"):
                yield Static(HEADER, id="header")
                yield ItemList(id="items")
            with VerticalScroll(id="inspector-pane"):
                yield Static("", id="inspector-content")
        yield Footer()

    def on_mount(self) -> None:
        self._sync_inspector_visibility(self.size.width)
        self.query_one("#items", ItemList).focus()
        self._start_reload()

    def on_resize(self, event: events.Resize) -> None:
        self._sync_inspector_visibility(event.size.width)

    def _sync_inspector_visibility(self, width: int) -> None:
        show = (
            self._inspector_user_pref
            if self._inspector_user_pref is not None
            else width >= INSPECTOR_MIN_WIDTH
        )
        inspector = self.query_one("#inspector-pane", VerticalScroll)
        list_pane = self.query_one("#list-pane", Vertical)
        if show:
            inspector.remove_class("hidden")
            list_pane.remove_class("full-width")
        else:
            inspector.add_class("hidden")
            list_pane.add_class("full-width")

    def _start_reload(self) -> None:
        if self._load_task is not None:
            self._load_task.cancel()
        self._load_task = asyncio.create_task(self._reload())

    async def _reload(self) -> None:
        try:
            tokenizer = Tokenizer(self.encoding)
        except ValueError as error:
            self._set_status(str(error))
            return

        discovery = discover(self.project_dir, tokenizer.count, include_disabled=True)
        self._items = discovery.items
        self._warnings = discovery.warnings
        self._pending = {spec.id for spec in discovery.mcp_specs}
        self._staged.clear()
        self._git_tracked_cache.clear()
        self._reanalyze(tokenizer)
        if self._pending:
            self._set_status(f"probing {len(self._pending)} MCP server(s)...")
        else:
            self._set_status("ready · Enter toggles · Space stages batch · ? help")
        await self._rebuild()
        await self._stream(discovery.mcp_specs, tokenizer)
        if self._baseline is None and self._report is not None:
            self._baseline = self._report.total_eager_tokens

    def _reanalyze(self, tokenizer: Tokenizer) -> None:
        active = [item for item in self._items if item.enabled]
        self._report = analyze(
            self.project_dir, active, tokenizer, self.budget, self._warnings
        )

    async def _stream(self, specs: list, tokenizer: Tokenizer) -> None:
        cache = None if self.no_cache else InspectionCache()

        async def run(spec):
            if (
                self.no_exec
                and spec.transport is Transport.STDIO
                and spec.scope is Scope.PROJECT
            ):
                return spec.id, ProbeResult(
                    status="skipped_no_exec",
                    error_message="project-scoped stdio server not executed (--no-exec)",
                )
            return spec.id, await probe(
                spec, tokenizer=tokenizer, timeout=self.timeout, cache=cache
            )

        tasks = [asyncio.create_task(run(spec)) for spec in specs]
        try:
            for task in asyncio.as_completed(tasks):
                spec_id, result = await task
                self._pending.discard(spec_id)
                apply_probe_results(self._items, {spec_id: result})
                self._reanalyze(tokenizer)
                await self._rebuild()
        finally:
            for task in tasks:
                task.cancel()
        self._set_status("ready · Enter toggles · Space stages batch · ? help")

    def _all_items(self) -> list[ContextItem]:
        active = list(self._report.items) if self._report is not None else [
            item for item in self._items if item.enabled
        ]
        disabled = [item for item in self._items if not item.enabled]
        return active + disabled

    def _effective_enabled(self, item: ContextItem) -> bool:
        return self._staged.get(item.id, item.enabled)

    def _projected_totals(self) -> tuple[int, int]:
        eager = 0
        lazy = 0
        for item in self._all_items():
            if self._effective_enabled(item):
                eager += item.eager_tokens
                lazy += item.lazy_tokens
        return eager, lazy

    async def _rebuild(self) -> None:
        list_view = self.query_one("#items", ItemList)
        selected = self._selected_id()
        visible = self._visible_items()
        rows = (
            [Row(item=item) for item in visible]
            if visible
            else [Row(item=None, empty_hint=self._empty_hint())]
        )
        await list_view.clear()
        for row in rows:
            await list_view.append(ListItem(Static(self._markup(row))))
        self._rows = rows
        if rows:
            list_view.index = next(
                (
                    index
                    for index, row in enumerate(rows)
                    if row.item is not None and row.item.id == selected
                ),
                0,
            )
        self._refresh_chrome()

    def _refresh_chrome(self) -> None:
        self._update_tabs()
        self._update_gauge()
        self._update_staged_banner()
        self._update_summary_strip()
        self._update_inspector()

    def _refresh_row_in_place(self, index: int) -> None:
        """Update one ListItem's text in place without clearing or jumping scroll."""
        if index < 0 or index >= len(self._rows):
            return
        list_view = self.query_one("#items", ItemList)
        children = list(list_view.children)
        if index < len(children):
            children[index].query_one(Static).update(self._markup(self._rows[index]))
        self._refresh_chrome()

    def _empty_hint(self) -> str:
        if self._filter_text:
            return f"No items match '{self._filter_text}'. Press Esc to clear filter."
        if self._view == "mcps":
            checked = ", ".join(rel for rel, _, _ in PROJECT_MCP_CONFIGS)
            return f"No MCP servers found. Checked ~/.claude.json, {checked}."
        if self._view == "rules":
            return "No rule files found (CLAUDE.md, AGENTS.md, .cursorrules, .windsurfrules)."
        if self._view == "skills":
            return "No skills found in .claude/skills, .agents/skills, or .commandcode/skills."
        if self._view == "dups":
            return "No duplicate items detected across scopes or apps."
        if self._view == "off":
            return "No disabled items. Highlight an item and press Enter (or Space) to disable."
        return "No context items discovered in this directory."

    def _visible_items(self) -> list[ContextItem]:
        items = [item for item in self._all_items() if self._matches_view(item)]
        if self._filter_text:
            items = [
                item
                for item in items
                if fuzzy_match(self._filter_text, item.name)
                or fuzzy_match(self._filter_text, item.source_app)
            ]
        return self._sorted_items(items)

    def _sorted_items(self, items: list[ContextItem]) -> list[ContextItem]:
        # Sort by persisted item.enabled (never staged state) so rows never jump on Space.
        if self._sort_mode == "lazy":
            return sorted(
                items,
                key=lambda item: (
                    not item.enabled,
                    -item.lazy_tokens,
                    -item.eager_tokens,
                    item.name.lower(),
                ),
            )
        if self._sort_mode == "name":
            return sorted(items, key=lambda item: (item.name.lower(), item.source_app))
        return sorted(
            items,
            key=lambda item: (
                not item.enabled,
                -item.eager_tokens,
                -item.lazy_tokens,
                item.name.lower(),
            ),
        )

    def _matches_view(self, item: ContextItem) -> bool:
        if self._view == "mcps":
            return item.kind is ItemKind.MCP_SERVER
        if self._view == "rules":
            return item.kind is ItemKind.RULE
        if self._view == "skills":
            return item.kind is ItemKind.SKILL
        if self._view == "dups":
            return (item.kind, item.name) in self._duplicate_keys()
        if self._view == "off":
            return not item.enabled or not self._effective_enabled(item)
        return True

    def _tab_counts(self) -> dict[str, int]:
        items = self._all_items()
        dup_keys = self._duplicate_keys()
        return {
            "all": len(items),
            "mcps": sum(1 for i in items if i.kind is ItemKind.MCP_SERVER),
            "rules": sum(1 for i in items if i.kind is ItemKind.RULE),
            "skills": sum(1 for i in items if i.kind is ItemKind.SKILL),
            "dups": sum(1 for i in items if (i.kind, i.name) in dup_keys),
            "off": sum(1 for i in items if not i.enabled or not self._effective_enabled(i)),
        }

    def _update_tabs(self) -> None:
        counts = self._tab_counts()
        for view in VIEW_FILTERS:
            key, label = TAB_LABELS[view]
            chip = self.query_one(f"#tab-{view}", TabChip)
            chip.update(f"{key}:{label}({counts[view]})")
            if view == self._view:
                chip.add_class("active")
            else:
                chip.remove_class("active")
        self.query_one("#sort-chip", SortChip).update(f"Sort: {SORT_LABELS[self._sort_mode]}")

    def _markup(self, row: Row) -> str:
        if row.item is None:
            return f"  [dim italic]{escape(row.empty_hint or '')}[/dim italic]"

        item = row.item
        effective = self._effective_enabled(item)
        staged = item.id in self._staged

        if staged:
            checkbox = "[bold cyan][+][/bold cyan]" if effective else "[bold yellow][-][/bold yellow]"
        elif effective:
            checkbox = "[green][✓][/green]"
        else:
            checkbox = "[dim][ ][/dim]"

        scope_raw = f"{item.scope.value:<7}"
        scope_str = (
            f"[cyan]{scope_raw}[/cyan]"
            if item.scope is Scope.PROJECT and effective
            else f"[dim]{scope_raw}[/dim]"
        )

        app_raw = f"{truncate(item.source_app, 11):<11}"
        app_str = f"[dim]{escape(app_raw)}[/dim]" if not effective else escape(app_raw)

        kind_text, kind_style = KIND_LABELS.get(item.kind, (item.kind.value, "white"))
        kind_raw = f"{kind_text:<6}"
        kind_str = (
            f"[dim]{kind_raw}[/dim]" if not effective else f"[{kind_style}]{kind_raw}[/{kind_style}]"
        )

        trimmed_name = truncate(item.name, NAME_WIDTH)
        pad = " " * max(0, NAME_WIDTH - len(trimmed_name))
        if not effective:
            name_str = f"[dim strike]{escape(trimmed_name)}[/dim strike]{pad}"
        else:
            name_str = f"{escape(trimmed_name)}{pad}"

        eager_raw = f"{fmt_compact(item.eager_tokens):>7}"
        eager_str = f"[dim]{eager_raw}[/dim]" if not effective else eager_raw
        lazy_str = f"[dim]{fmt_compact(item.lazy_tokens):>7}[/dim]"

        if not effective:
            status_str = "[bold yellow]stage:off [/bold yellow]" if staged else "[dim]off       [/dim]"
        elif staged:
            status_str = "[bold cyan]stage:on  [/bold cyan]"
        else:
            raw_status = "probing..." if item.id in self._pending else item.status
            if raw_status == "ok":
                status_str = f"[green]{'on':<10}[/green]"
            elif raw_status == "probing...":
                status_str = f"[yellow]{raw_status:<10}[/yellow]"
            else:
                status_str = f"[red]{truncate(raw_status, 10):<10}[/red]"

        badges: list[str] = []
        if (item.kind, item.name) in self._duplicate_keys():
            badges.append("[yellow]dup[/yellow]")
        if any(tool.total_tokens > HOT_TOOL_TOKENS for tool in item.tools):
            badges.append("[red]hot[/red]")
        if item.warnings:
            badges.append(f"[yellow]!{len(item.warnings)}[/yellow]")

        return (
            f"{checkbox} {scope_str} {app_str} {kind_str} "
            f"{name_str} {eager_str} {lazy_str}  {status_str} {' '.join(badges)}"
        )

    def _duplicate_keys(self) -> set[tuple[ItemKind, str]]:
        if self._report is None:
            return set()
        return {(duplicate.kind, duplicate.name) for duplicate in self._report.duplicates}

    def _duplicate_entry(self, item: ContextItem) -> DuplicateWarning | None:
        if self._report is None:
            return None
        return next(
            (d for d in self._report.duplicates if d.kind == item.kind and d.name == item.name),
            None,
        )

    def _selected_id(self) -> str | None:
        index = self.query_one("#items", ItemList).index
        if index is None or index >= len(self._rows):
            return None
        item = self._rows[index].item
        return item.id if item is not None else None

    def _current_item(self) -> ContextItem | None:
        index = self.query_one("#items", ItemList).index
        if index is None or index >= len(self._rows):
            return None
        return self._rows[index].item

    def _update_gauge(self) -> None:
        if self._report is None:
            return
        gauge = self.query_one("#gauge", GaugeBar)
        if self._staged:
            proj_eager, proj_lazy = self._projected_totals()
            gauge.show(
                self._report.total_eager_tokens,
                self.budget,
                self._report.total_lazy_tokens,
                projected_eager=proj_eager,
                projected_lazy=proj_lazy,
            )
        else:
            gauge.show(
                self._report.total_eager_tokens,
                self.budget,
                self._report.total_lazy_tokens,
            )

    def _update_staged_banner(self) -> None:
        banner = self.query_one("#staged-banner", Static)
        if not self._staged or self._report is None:
            banner.remove_class("visible")
            banner.update("")
            return
        proj_eager, _ = self._projected_totals()
        delta = proj_eager - self._report.total_eager_tokens
        sign = "+" if delta > 0 else ""
        count = len(self._staged)
        banner.add_class("visible")
        banner.update(
            f"● {count} pending change{'s' if count != 1 else ''} "
            f"({sign}{delta:,} eager tokens)  ·  "
            f"Enter: Apply   d: Preview   Esc: Discard"
        )

    def _update_summary_strip(self) -> None:
        if self._report is None:
            return
        items = self._all_items()
        enabled_count = sum(1 for i in items if i.enabled)
        off_count = len(items) - enabled_count
        off_part = f" · [dim]Off: {off_count}[/dim]" if off_count else ""
        self.query_one("#summary-strip", Static).update(
            f"Active: {enabled_count}{off_part} · ? Help"
        )

    def _is_tracked(self, path: Path) -> bool:
        if path not in self._git_tracked_cache:
            self._git_tracked_cache[path] = is_git_tracked(path)
        return self._git_tracked_cache[path]

    def _update_inspector(self) -> None:
        content = self.query_one("#inspector-content", Static)
        item = self._current_item()
        if item is None:
            content.update("[dim]Select an item to inspect details.[/dim]")
            return

        effective = self._effective_enabled(item)
        staged = item.id in self._staged
        if staged:
            state_badge = (
                "[bold cyan]STAGED: ENABLE[/bold cyan]"
                if effective
                else "[bold yellow]STAGED: DISABLE[/bold yellow]"
            )
        elif effective:
            state_badge = "[bold green]ACTIVE[/bold green]"
        else:
            state_badge = "[dim]DISABLED[/dim]"

        kind_text, kind_style = KIND_LABELS.get(item.kind, (item.kind.value, "white"))
        eager_pct = (item.eager_tokens / self.budget * 100) if self.budget else 0.0

        lines: list[str] = [
            f"[bold]{escape(item.name)}[/bold]",
            f"[{kind_style}]{kind_text}[/{kind_style}] · {escape(item.scope.value)} · {escape(item.source_app)} · {state_badge}",
            "",
            "[bold dim]TOKENS & LOAD[/bold dim]",
            f"  Eager:  [bold]{item.eager_tokens:,}[/bold] ({eager_pct:.2f}% of budget)",
            f"  Lazy:   {item.lazy_tokens:,}",
            f"  Mode:   {item.load_mode.value}",
        ]
        if item.kind is ItemKind.MCP_SERVER:
            latency = "-" if item.latency_ms is None else f"{item.latency_ms:.0f} ms"
            lines.append(f"  Proto:  {item.transport.value} · Latency: {latency}")

        target_path = item.source_path.parent if item.kind is ItemKind.SKILL else item.source_path
        lines.extend(
            [
                "",
                "[bold dim]LOCATION[/bold dim]",
                f"  {escape(short_path(item.source_path))}",
            ]
        )
        if item.scope is Scope.PROJECT and self._is_tracked(target_path):
            lines.append("  [yellow]git-tracked (protected against accidental rename)[/yellow]")

        if item.description:
            lines.extend(["", "[bold dim]DESCRIPTION[/bold dim]", f"  {escape(item.description)}"])

        if item.kind is ItemKind.MCP_SERVER:
            if item.error_message:
                lines.extend(["", "[bold red]ERROR[/bold red]", f"  {escape(item.error_message)}"])
            if item.tools:
                tools = sorted(item.tools, key=lambda t: (-t.total_tokens, t.name))
                max_t = tools[0].total_tokens if tools else 1
                lines.extend(["", f"[bold dim]TOOLS ({len(tools)})[/bold dim]"])
                for tool in tools[:MAX_MCP_TOOLS]:
                    bar = mini_bar(tool.total_tokens, max_t, width=8)
                    hot = " [red]hot[/red]" if tool.total_tokens > HOT_TOOL_TOKENS else ""
                    lines.append(
                        f"  [cyan]{bar}[/cyan] {fmt_compact(tool.total_tokens):>6}  "
                        f"{escape(truncate(tool.name, 22))}{hot}"
                    )
                if len(tools) > MAX_MCP_TOOLS:
                    lines.append(f"  [dim]… +{len(tools) - MAX_MCP_TOOLS} more tool(s)[/dim]")
            elif item.id in self._pending:
                lines.extend(["", "[yellow]Probing MCP server tools…[/yellow]"])
            elif not item.enabled:
                lines.extend(
                    ["", "[dim]Stashed MCP server. Press Enter to re-enable.[/dim]"]
                )

        elif item.kind is ItemKind.SKILL:
            if item.bundled_file_tokens:
                ranked = sorted(
                    item.bundled_file_tokens.items(), key=lambda pair: (-pair[1], pair[0])
                )
                max_f = ranked[0][1] if ranked else 1
                lines.extend(["", f"[bold dim]HEAVIEST FILES ({len(ranked)} text)[/bold dim]"])
                for name, tok in ranked[:MAX_SKILL_FILES]:
                    bar = mini_bar(tok, max_f, width=8)
                    lines.append(
                        f"  [green]{bar}[/green] {fmt_compact(tok):>6}  {escape(truncate(name, 24))}"
                    )
                if len(ranked) > MAX_SKILL_FILES:
                    lines.append(f"  [dim]… +{len(ranked) - MAX_SKILL_FILES} more file(s)[/dim]")
            elif item.bundled_files:
                lines.extend(["", f"[bold dim]BUNDLED FILES ({len(item.bundled_files)})[/bold dim]"])
                for name in item.bundled_files[:MAX_SKILL_FILES]:
                    lines.append(f"  · {escape(name)}")

        elif item.kind is ItemKind.RULE and item.imports:
            lines.extend(["", f"[bold dim]@IMPORTS ({len(item.imports)})[/bold dim]"])
            for imp in item.imports:
                lines.append(f"  → @{escape(imp)}")

        dup = self._duplicate_entry(item)
        if dup is not None:
            lines.extend(["", "[bold yellow]DUPLICATE LOCATIONS[/bold yellow]"])
            for path in dup.paths:
                lines.append(f"  · {escape(short_path(path))}")

        if item.warnings:
            lines.extend(["", "[bold yellow]WARNINGS[/bold yellow]"])
            for warning in item.warnings:
                lines.append(f"  ! {escape(warning)}")

        hints = ["Enter: apply" if self._staged else "Enter: toggle", "Space: stage"]
        if (
            item.scope is Scope.GLOBAL
            and item.kind in (ItemKind.MCP_SERVER, ItemKind.SKILL)
            and item.enabled
        ):
            hints.append("m: move to project")
        lines.extend(["", f"[dim]{' · '.join(hints)}[/dim]"])

        content.update("\n".join(lines))

    def _set_status(self, message: str) -> None:
        self.query_one("#status", Static).update(message)

    def _flash_status(self, message: str, *, style: str = "green") -> None:
        self._set_status(f"[{style}]{escape(message)}[/{style}]")

    def _record(self, result: MutationResult, item_name: str) -> None:
        if result.git_warning is not None:
            self._set_status(f"[yellow]refused:[/yellow] {escape(result.message)}")
            return
        self._set_status(escape(result.message))
        if result.changed:
            self._changes.append(f"{result.action}: {item_name}")

    def action_cursor_down(self) -> None:
        self.query_one("#items", ItemList).action_cursor_down()

    def action_cursor_up(self) -> None:
        self.query_one("#items", ItemList).action_cursor_up()

    def on_list_view_highlighted(self, event: ListView.Highlighted) -> None:
        self._update_inspector()

    async def on_tab_chip_clicked(self, event: TabChip.Clicked) -> None:
        await self.action_select_tab(event.view)

    async def on_sort_chip_clicked(self, event: SortChip.Clicked) -> None:
        await self.action_cycle_sort()

    def action_toggle(self) -> None:
        list_view = self.query_one("#items", ItemList)
        index = list_view.index
        item = self._current_item()
        if item is None or index is None:
            return
        new_state = not self._effective_enabled(item)
        if new_state == item.enabled:
            self._staged.pop(item.id, None)
        else:
            self._staged[item.id] = new_state
        self._refresh_row_in_place(index)

    def action_apply(self) -> None:
        by_id = {item.id: item for item in self._all_items()}
        batch: list[tuple[ContextItem, bool]] = []
        if self._staged:
            for item_id, desired in self._staged.items():
                item = by_id.get(item_id)
                if item is not None and desired != item.enabled:
                    batch.append((item, desired))
        else:
            item = self._current_item()
            if item is None:
                return
            batch.append((item, not item.enabled))

        if not batch:
            self._staged.clear()
            return
        try:
            results = apply_batch(
                [(target_of(item, project_dir=self.project_dir), desired) for item, desired in batch]
            )
        except MutationError as error:
            self._flash_status(str(error), style="red")
            return

        applied = 0
        blocked = 0
        for (item, desired), result in zip(batch, results, strict=False):
            self._record(result, item.name)
            if result.changed:
                applied += 1
                item.enabled = desired
            elif result.git_warning is not None:
                blocked += 1

        self._staged.clear()
        if applied:
            if len(batch) == 1:
                verb = "Enabled" if batch[0][1] else "Disabled"
                msg = f"{verb} '{batch[0][0].name}'"
            else:
                msg = f"Applied {applied} changes"
            if blocked:
                msg += f" ({blocked} skipped: git-tracked)"
            self._flash_status(f"✓ {msg}", style="green")

            # Update in-place without jumping scroll when no MCP needs re-probing.
            needs_probe = any(
                item.kind is ItemKind.MCP_SERVER and desired
                for (item, desired), result in zip(batch, results, strict=False)
                if result.changed
            )
            if needs_probe:
                self._start_reload()
            else:
                tokenizer = Tokenizer(self.encoding)
                self._reanalyze(tokenizer)
                list_view = self.query_one("#items", ItemList)
                children = list(list_view.children)
                for idx, row in enumerate(self._rows):
                    if idx < len(children) and row.item is not None:
                        children[idx].query_one(Static).update(self._markup(row))
                self._refresh_chrome()
        else:
            if not blocked:
                unchanged = next((r.message for r in results if not r.changed), "No changes applied")
                self._flash_status(f"! {unchanged}", style="yellow")
            self._refresh_chrome()

    def action_move(self) -> None:
        item = self._current_item()
        if item is None:
            return
        if not item.enabled:
            self._flash_status("Enable the item before moving it to the project", style="yellow")
            return
        if item.scope is not Scope.GLOBAL:
            self._flash_status("Only GLOBAL items can be moved into a project", style="yellow")
            return
        if item.kind not in (ItemKind.MCP_SERVER, ItemKind.SKILL):
            self._flash_status("Only MCP servers and skills can be moved", style="yellow")
            return

        if item.kind is ItemKind.SKILL:
            skill_dir = item.source_path.parent
            relative = SKILL_DIR_BY_APP.get(item.source_app, SKILL_DIR_BY_APP["claude"])
            destination = self.project_dir / relative / skill_dir.name
            file_count: int | None = sum(1 for p in skill_dir.rglob("*") if p.is_file())
        else:
            mcp_targets = {app: rel for rel, _, app in PROJECT_MCP_CONFIGS}
            destination = self.project_dir / mcp_targets.get(item.source_app, ".mcp.json")
            file_count = None

        def on_confirm(confirmed: bool | None) -> None:
            if not confirmed:
                self._flash_status("Move cancelled", style="dim")
                return
            try:
                result = move_to_project(
                    target_of(item, project_dir=self.project_dir), self.project_dir
                )
            except MutationError as error:
                self._flash_status(str(error), style="red")
                return
            self._record(result, item.name)
            if result.changed:
                self._flash_status(f"✓ Moved '{item.name}' into project", style="green")
                self._start_reload()

        self.push_screen(
            ConfirmMoveScreen(item=item, destination=destination, file_count=file_count),
            callback=on_confirm,
        )

    def action_undo(self) -> None:
        entry = undo_last()
        if entry is None:
            self._flash_status("Nothing to undo", style="yellow")
            return
        self._changes.append("undo")
        action_label = str(entry.get("action") or "last edit")
        self._flash_status(f"↺ Reverted: {action_label}", style="cyan")
        self._start_reload()

    def _pending_diff_text(self) -> str:
        if not self._staged:
            return ""
        by_id = {item.id: item for item in self._all_items()}
        lines = ["# Pending staged changes (press Enter in main view to apply)"]
        for item_id, desired in self._staged.items():
            item = by_id.get(item_id)
            if item is None:
                continue
            prefix = "+" if desired else "-"
            verb = "enable" if desired else "disable"
            lines.append(
                f"{prefix} [{verb}] {item.kind.value} {item.name} "
                f"({item.scope.value}/{item.source_app}, {item.eager_tokens:,} eager) "
                f"-> {short_path(item.source_path)}"
            )
        return "\n".join(lines)

    def action_diff(self) -> None:
        parts: list[str] = []
        pending = self._pending_diff_text()
        if pending:
            parts.append(pending)
        recent = get_recent_diff()
        if recent:
            parts.append(recent)
        body = "\n\n".join(parts) if parts else "No pending changes or recorded mutations."
        self.push_screen(DiffScreen(body))

    def action_help(self) -> None:
        self.push_screen(HelpScreen())

    def action_toggle_inspector(self) -> None:
        inspector = self.query_one("#inspector-pane", VerticalScroll)
        currently_visible = not inspector.has_class("hidden")
        self._inspector_user_pref = not currently_visible
        self._sync_inspector_visibility(self.size.width)
        self._flash_status(
            "Inspector shown" if self._inspector_user_pref else "Inspector hidden",
            style="dim",
        )

    def action_summary(self) -> None:
        self.copy_to_clipboard(self._summary_text())
        self._flash_status("✓ Privacy-safe summary copied to clipboard", style="green")

    def _summary_text(self) -> str:
        current = self._report.total_eager_tokens if self._report is not None else 0
        before = self._baseline if self._baseline is not None else current
        saved = before - current
        percent = (saved / before * 100) if before else 0.0
        lines = [
            "prompttax summary",
            f"startup before: {before:,} tokens",
            f"startup after: {current:,} tokens",
            f"saved: {saved:,} tokens ({percent:.1f}%)",
        ]
        if self._changes:
            lines.append("changes:")
            lines.extend(f"- {change}" for change in self._changes)
        return "\n".join(lines)

    def action_filter(self) -> None:
        widget = self.query_one("#filter", Input)
        widget.add_class("visible")
        widget.focus()

    async def on_input_changed(self, event: Input.Changed) -> None:
        if event.value == self._filter_text:
            return
        self._filter_text = event.value
        await self._rebuild()

    def on_input_submitted(self, event: Input.Submitted) -> None:
        self.query_one("#items", ItemList).focus()

    async def action_clear_filter(self) -> None:
        widget = self.query_one("#filter", Input)
        widget.remove_class("visible")
        self._filter_text = ""
        widget.value = ""
        self.query_one("#items", ItemList).focus()
        await self._rebuild()

    async def action_escape(self) -> None:
        filter_widget = self.query_one("#filter", Input)
        if filter_widget.has_class("visible") or self._filter_text:
            await self.action_clear_filter()
            return
        if self._staged:
            count = len(self._staged)
            self._staged.clear()
            list_view = self.query_one("#items", ItemList)
            children = list(list_view.children)
            for idx, row in enumerate(self._rows):
                if idx < len(children) and row.item is not None:
                    children[idx].query_one(Static).update(self._markup(row))
            self._refresh_chrome()
            self._flash_status(f"Discarded {count} staged change{'s' if count != 1 else ''}", style="dim")

    async def action_select_tab(self, view: str) -> None:
        if view not in VIEW_FILTERS or view == self._view:
            return
        self._view = view
        await self._rebuild()

    async def action_cycle_view(self) -> None:
        index = VIEW_FILTERS.index(self._view)
        self._view = VIEW_FILTERS[(index + 1) % len(VIEW_FILTERS)]
        await self._rebuild()

    async def action_cycle_sort(self) -> None:
        index = SORT_MODES.index(self._sort_mode)
        self._sort_mode = SORT_MODES[(index + 1) % len(SORT_MODES)]
        self._flash_status(f"Sort: {SORT_LABELS[self._sort_mode]}", style="dim")
        await self._rebuild()


def run_tui(
    *,
    project_dir: Path,
    encoding: str = "o200k",
    budget: int = 200000,
    timeout: float = DEFAULT_TIMEOUT,
    no_cache: bool = False,
    no_exec: bool = False,
) -> None:
    PromptTaxApp(
        project_dir=project_dir,
        encoding=encoding,
        budget=budget,
        timeout=timeout,
        no_cache=no_cache,
        no_exec=no_exec,
    ).run()