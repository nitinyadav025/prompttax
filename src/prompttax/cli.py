from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table
from typer.core import TyperGroup

from .analyzer import analyze, broken_servers, evaluate_check
from .inspector import (
    DEFAULT_TIMEOUT,
    InspectionCache,
    Tokenizer,
    apply_probe_results,
    probe_all,
)
from .models import AuditReport
from .mutator import get_recent_diff, list_profiles, save_profile, undo_last, use_profile
from .scanner import discover


class _RootGroup(TyperGroup):
    """Send anything that is not a known command to the TUI, so `prompttax [PATH]` works."""

    def resolve_command(self, ctx, args):
        if args and self.get_command(ctx, args[0]) is not None:
            return super().resolve_command(ctx, args)
        return "tui", self.get_command(ctx, "tui"), args


app = typer.Typer(cls=_RootGroup, help="Audit and trim the startup context tokens your AI coding agent pays before turn one.")


@app.callback(invoke_without_command=True)
def _root(ctx: typer.Context) -> None:
    """Audit and trim the startup context tokens your AI coding agent pays before turn one."""
    if ctx.invoked_subcommand is None:
        from .tui import run_tui

        run_tui(project_dir=Path(".").resolve())


@app.command(hidden=True)
def tui(
    path: Annotated[Path, typer.Argument(help="Project directory to audit")] = Path("."),
    encoding: Annotated[str, typer.Option(help="o200k | cl100k | claude")] = "o200k",
    budget: Annotated[int, typer.Option(help="Context window budget in tokens")] = 200000,
    timeout: Annotated[
        float, typer.Option(help="Per-server MCP probe timeout in seconds")
    ] = DEFAULT_TIMEOUT,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the MCP inspection cache")
    ] = False,
    no_exec: Annotated[
        bool,
        typer.Option("--no-exec", help="Do not spawn project-scoped stdio MCP servers"),
    ] = False,
) -> None:
    """Launch the interactive Textual dashboard."""
    from .tui import run_tui

    run_tui(
        project_dir=path.resolve(),
        encoding=encoding,
        budget=budget,
        timeout=timeout,
        no_cache=no_cache,
        no_exec=no_exec,
    )


def _audit(
    project_dir: Path,
    encoding: str,
    budget: int,
    timeout: float,
    no_cache: bool,
    no_exec: bool,
) -> AuditReport:
    try:
        tokenizer = Tokenizer(encoding)
    except ValueError as error:
        raise typer.BadParameter(str(error)) from error

    discovery = discover(project_dir, tokenizer.count)
    cache = None if no_cache else InspectionCache()
    results = asyncio.run(
        probe_all(
            discovery.mcp_specs,
            tokenizer=tokenizer,
            timeout=timeout,
            no_exec=no_exec,
            cache=cache,
        )
    )
    apply_probe_results(discovery.items, results)
    return analyze(project_dir, discovery.items, tokenizer, budget, discovery.warnings)


@app.command()
def scan(
    path: Annotated[Path, typer.Argument(help="Project directory to audit")] = Path("."),
    encoding: Annotated[str, typer.Option(help="o200k | cl100k | claude")] = "o200k",
    budget: Annotated[int, typer.Option(help="Context window budget in tokens")] = 200000,
    timeout: Annotated[
        float, typer.Option(help="Per-server MCP probe timeout in seconds")
    ] = DEFAULT_TIMEOUT,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the MCP inspection cache")
    ] = False,
    no_exec: Annotated[
        bool,
        typer.Option("--no-exec", help="Do not spawn project-scoped stdio MCP servers"),
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the audit report as JSON")
    ] = False,
) -> None:
    """Audit every rule file, skill, and MCP server an agent loads for this project."""
    project_dir = path.resolve()
    report = _audit(project_dir, encoding, budget, timeout, no_cache, no_exec)

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
        return
    _render(report)


@app.command()
def check(
    max_tokens: Annotated[int, typer.Option("--max", help="Maximum allowed eager tokens")],
    path: Annotated[Path, typer.Argument(help="Project directory to audit")] = Path("."),
    encoding: Annotated[str, typer.Option(help="o200k | cl100k | claude")] = "o200k",
    budget: Annotated[int, typer.Option(help="Context window budget in tokens")] = 200000,
    timeout: Annotated[
        float, typer.Option(help="Per-server MCP probe timeout in seconds")
    ] = DEFAULT_TIMEOUT,
    no_cache: Annotated[
        bool, typer.Option("--no-cache", help="Bypass the MCP inspection cache")
    ] = False,
    no_exec: Annotated[
        bool,
        typer.Option("--no-exec", help="Do not spawn project-scoped stdio MCP servers"),
    ] = False,
    json_output: Annotated[
        bool, typer.Option("--json", help="Print the audit report as JSON")
    ] = False,
    ignore_broken: Annotated[
        bool, typer.Option("--ignore-broken", help="Do not fail on unreachable MCP servers")
    ] = False,
) -> None:
    """Fail the build when eager startup context exceeds the budget or an MCP server is broken."""
    project_dir = path.resolve()
    report = _audit(project_dir, encoding, budget, timeout, no_cache, no_exec)
    code = evaluate_check(report, max_tokens, ignore_broken=ignore_broken)

    if json_output:
        typer.echo(report.model_dump_json(indent=2))
    else:
        _render(report)
        console = Console()
        console.print(
            f"[bold]Budget:[/bold] {report.total_eager_tokens:,} / {max_tokens:,} eager tokens"
        )
        for item in broken_servers(report):
            console.print(f"[red]broken:[/red] {item.name} ({item.status}) {item.error_message or ''}")
        console.print(f"[bold]Result:[/bold] {'pass' if code == 0 else 'fail'} (exit {code})")
    raise typer.Exit(code)


@app.command()
def save(
    profile: Annotated[str, typer.Argument(help="Profile name")],
    path: Annotated[Path, typer.Argument(help="Project directory")] = Path("."),
) -> None:
    """Snapshot which MCP servers and skills are currently enabled."""
    project_dir = path.resolve()
    discovery = discover(project_dir, lambda text: 0)
    destination = save_profile(profile, discovery.items, project_dir=project_dir)
    Console().print(f"Saved profile '{profile}' to {destination}")


@app.command()
def use(
    profile: Annotated[str, typer.Argument(help="Profile name")],
    path: Annotated[Path, typer.Argument(help="Project directory")] = Path("."),
    force: Annotated[
        bool, typer.Option("--force", help="Allow mutating git-tracked project files")
    ] = False,
) -> None:
    """Apply a saved profile by toggling only what differs from the current state."""
    project_dir = path.resolve()
    discovery = discover(project_dir, lambda text: 0)
    console = Console()
    try:
        results = use_profile(
            profile, discovery.items, project_dir=project_dir, force=force
        )
    except RuntimeError as error:
        raise typer.BadParameter(str(error)) from error
    if not results:
        console.print(f"Profile '{profile}' already matches the current state")
        return
    for result in results:
        console.print(f"[green]{result.action}:[/green] {result.message}")


@app.command()
def profiles() -> None:
    """List saved context profiles."""
    names = list_profiles()
    if not names:
        typer.echo("No profiles saved.")
        return
    for name in names:
        typer.echo(name)


@app.command()
def diff(
    limit: Annotated[int, typer.Option(help="How many recent mutations to show")] = 5,
) -> None:
    """Show a unified diff of recent mutations."""
    text = get_recent_diff(limit)
    if not text:
        typer.echo("No mutations recorded.")
        return
    typer.echo(text)


@app.command()
def undo() -> None:
    """Restore the pre-edit state of the most recent mutation."""
    entry = undo_last()
    if entry is None:
        typer.echo("Nothing to undo.")
        return
    Console().print(f"Reverted: {entry.get('action')}")


def _render(report: AuditReport) -> None:
    console = Console()
    percent = (report.total_eager_tokens / report.budget * 100) if report.budget else 0.0
    console.print(
        f"[bold]Startup:[/bold] {report.total_eager_tokens:,} / {report.budget:,} tokens "
        f"({percent:.1f}%)"
    )
    console.print(f"[dim]Lazy (on demand): {report.total_lazy_tokens:,} tokens[/dim]")

    table = Table()
    for column in (
        "Scope",
        "App",
        "Kind",
        "Name",
        "LoadMode",
        "Eager Tokens",
        "Lazy Tokens",
        "Latency",
        "Status",
    ):
        table.add_column(column)
    for item in report.items:
        table.add_row(
            item.scope.value,
            item.source_app,
            item.kind.value,
            item.name,
            item.load_mode.value,
            f"{item.eager_tokens:,}",
            f"{item.lazy_tokens:,}",
            "-" if item.latency_ms is None else f"{item.latency_ms:.0f}ms",
            item.status,
        )
    console.print(table)
    for duplicate in report.duplicates:
        scopes = ", ".join(scope.value for scope in duplicate.scopes)
        console.print(
            f"[yellow]duplicate:[/yellow] {duplicate.kind.value} '{duplicate.name}' "
            f"loaded from {len(duplicate.paths)} paths ({scopes})"
        )
    for warning in report.warnings:
        console.print(f"[yellow]warning:[/yellow] {warning}")


def main() -> None:
    app()
