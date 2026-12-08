# Contributing to prompttax

Thanks for taking a look. This is a small tool that edits real people's config files, so the bar
is "don't break anything and keep it easy to read." Bug reports and focused pull requests are
both welcome.

## Setting up

You need Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nitinyadav025/prompttax.git
cd prompttax
uv sync --extra dev
uv run pytest -v
```

To run your working copy as the installed `prompttax` command:

```bash
uv tool install --editable . --force
```

## Ground rules

- **Stay offline.** Token counts come from `tiktoken` locally. Don't add network calls or LLM
  requests; the only sockets we open are to MCP servers the user already configured.
- **Route every config mutation through `_Transaction`.** It validates the patched JSONC, writes
  a timestamped backup, and records the operation so `undo` can reverse it. Anything that edits
  a user file outside that class will be sent back.
- **Preserve JSONC comments.** Changes patch the exact member span instead of re-serializing the
  document. Keep comments, key order, indentation, and trailing commas intact.
- **Add a test.** New behavior gets a focused test in `tests/`. Run the full suite before you
  push; it should be green with no warnings.
- **No feature bloat.** This tool audits and trims startup context. If a feature doesn't serve
  that, it belongs in a different project.

## Sending a change

1. Fork, branch, and make the smallest change that solves the problem.
2. `uv run pytest -v` — all tests pass.
3. Open a pull request describing what changed and why, and mention any config format it touches.

## Reporting a bug

Please include:

- What you ran (command, flags, and whether it was the TUI or CLI).
- Your Python version and OS.
- The agent/config involved (a redacted snippet is ideal — remove tokens, URLs, and paths).
- What you expected vs. what happened, including the full error output.

If the bug involves a mangled config file, do **not** paste secrets. The backup written before
each edit lives under your prompttax config dir (default `~/.config/prompttax/backups`), and
`prompttax undo` reverses the last transaction.
