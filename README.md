# prompttax

**See the silent token tax your AI coding agent pays before you type "hello"—and trim it safely from your terminal.**

Every AI coding agent quietly loads a pile of context before your first message: rule files,
skill frontmatter, and every MCP server's tool schemas. On a 200k window it is common to burn
30–45% of the budget before turn one, and you never see the bill. `prompttax` measures that
startup load with `tiktoken`, shows you exactly what is expensive, and lets you turn things off
without corrupting your config files.

<!-- [docs/demo.gif] -->

## What it does

- **Live fuel gauge** — startup tokens vs. your budget with green (<15%), yellow (15–30%) and red
  (>30%) thresholds, plus the lazy reserve that only loads when a file is actually read.
- **Live MCP probing** — spawns stdio servers and calls HTTP endpoints, then lists each server's
  tools with per-tool token bars and `hot` flags for the schemas worth trimming.
- **Master–detail Inspector** — arrow through the list and read the full breakdown (tools,
  bundled skill files, `@imports`, duplicates, warnings) in the right pane.
- **`Enter` to toggle, `Space` to stage** — quick-toggle one item, or stage several and watch the
  projected savings update before you commit the batch in a single undoable transaction.
- **Profiles and a CI gate** — save named on/off states, switch with `use`, and fail a build with
  `check --max` when eager context creeps past a ceiling.
- **100% offline, zero LLM calls** — token counts come from `tiktoken` locally. Nothing leaves
  your machine.

## Installation

Install as a standalone tool with `uv`:

```bash
uv tool install prompttax
```

Run it once without installing:

```bash
uvx prompttax
```

Or with pip:

```bash
pip install prompttax
```

Requires Python 3.12+.

## Quick start

```bash
prompttax                       # launch the TUI for the current directory
prompttax ~/code/my-project     # audit a specific project
prompttax --budget 128000       # size the gauge to your model's window
prompttax --encoding claude     # count with cl100k_base (Claude approximation)
prompttax --no-exec             # never spawn project-scoped stdio MCP servers
prompttax --no-cache            # ignore the probe cache and re-measure everything
```

## TUI keybindings

| Key | Action |
| --- | --- |
| `↑` / `↓` / `j` / `k` | Move selection (updates the live Inspector) |
| `Enter` | Quick-toggle the highlighted item, or apply the staged batch |
| `Space` | Stage a change in memory to preview savings (rows stay put) |
| `Esc` | Clear the filter, or discard pending staged changes |
| `1`–`6` / `Tab` | Switch tab: All, MCPs, Rules, Skills, Dups, Off |
| `o` | Cycle sort order (Eager ↓ · Lazy ↓ · Name A–Z) |
| `i` | Toggle the right Inspector pane |
| `m` | Move a GLOBAL item into the current project (with confirmation) |
| `d` | Show pending staged changes and recent config diffs |
| `u` | Undo the last applied transaction |
| `/` | Fuzzy filter by name or app (`Enter` locks, `Esc` clears) |
| `s` | Copy a path-free, secret-free savings summary |
| `?` | Show the in-app keymap |
| `q` | Quit |

## CLI commands

```bash
prompttax scan                  # audit and print a table
prompttax scan --json           # machine-readable report
prompttax check --max 40000     # exit non-zero when eager tokens exceed the ceiling
prompttax save fast             # snapshot which servers/skills are enabled
prompttax profiles              # list saved profiles
prompttax use fast              # apply a profile, toggling only what differs
prompttax diff                  # show a unified diff of recent mutations
prompttax undo                  # restore the pre-edit state of the last mutation
```

Gate a pull request on startup context in GitHub Actions:

```yaml
name: context-budget
on: [pull_request]
jobs:
  budget:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v5
      - run: uvx prompttax check --max 25000 --no-exec
```

## Supported agents & config locations

| Agent | Rules | MCP servers | Skills |
| --- | --- | --- | --- |
| Claude Code | `CLAUDE.md`, `CLAUDE.local.md`, `.claude/rules/*.md`, `~/.claude/CLAUDE.md` | `.mcp.json`, `~/.claude.json` (`mcpServers` + per-project) | `.claude/skills/*/SKILL.md`, `~/.claude/skills` |
| Cursor | `.cursorrules`, `.cursor/rules/*.mdc` | `.cursor/mcp.json`, `~/.cursor/mcp.json` | — |
| VS Code Copilot | `.github/copilot-instructions.md` | `.vscode/mcp.json` (`servers`, `${workspaceFolder}`/`${env:...}` expanded) | — |
| Windsurf | `.windsurfrules`, `.windsurf/rules/*.md` | `~/.codeium/windsurf/mcp_config.json` | — |
| Codex | `AGENTS.md`, `~/.codex/AGENTS.md` | — | `.agents/skills`, `~/.agents/skills` |
| Command Code | — | — | `.commandcode/skills`, `~/.commandcode/skills` (respects `disabledSkills`) |

Rule files are also discovered up the directory chain to the git root, and `@import` lines in
`CLAUDE.md` are followed (with circular/missing imports reported as warnings).

## Safety by design

- **Comment-preserving edits** — config changes patch the exact JSONC member span (and its comma)
  instead of re-serializing, so comments, key order, indentation, and trailing commas survive.
- **Backups and atomic batch undo** — every write is timestamped to a backup first, and a staged
  batch commits as one transaction that `u` reverts in a single step.
- **Reversible stashing** — disabled items are parked, not destroyed, and restoring puts them
  back where they were.
- **Git guard and move confirmation** — modifying a git-tracked file is refused unless you force
  it, and moving a global item into a project opens a confirmation modal.
- **Binary assets skipped** — the lazy reserve for a skill counts text only, not images or
  archives.

## Development

Install editable from a clone, then set up the dev environment and run the suite:

```bash
git clone https://github.com/nitinyadav025/prompttax.git
cd prompttax
uv tool install --editable . --force
uv sync --extra dev
uv run pytest -v
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the few rules that keep the tool safe to run against
real configs.

## License

MIT — see [LICENSE](LICENSE).
