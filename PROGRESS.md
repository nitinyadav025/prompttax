# prompttax — Progress

## Status
v0.1 complete — M1 + M2 + M3 on `main`. 144 tests, all green.
Verify: `uv run pytest -v`.

## Milestone 1 — discovery, tokenization, MCP probing, `scan`
- Modules: `models.py` (Pydantic v2 item/report models), `scanner.py` (`discover()` — rules to git
  root, `@import` resolution, skill frontmatter split, JSONC-tolerant MCP configs), `inspector.py`
  (`Tokenizer`, async `probe`/`probe_all`, `InspectionCache`, `build_report`).
- `ToolDetail.total_tokens` = name + description + schema. `--no-exec` skips project stdio only.

## Milestone 2 — ranking, diagnostics, mutation, profiles, CI gate
- `analyzer.py` — `analyze()` (deferral → bloated tools → rank → report), `find_duplicates`,
  `flag_bloated_tools`, `evaluate_check`, `broken_servers`.
- `mutator.py` — JSONC span patcher (`parse_object`, `find_object`, `locate_entry`,
  `remove_member`, `insert_member`), `toggle_item`, `move_to_project`, `save_profile` /
  `use_profile` / `list_profiles`, `get_recent_diff`, `undo_last`.
- `cli.py` — `scan`, `check --max`, `save`, `use`, `profiles`, `diff`, `undo`.
- Mutations never `json.dump` a config: the patcher deletes/inserts the exact member span plus its
  comma, so comments, indentation, key order and trailing commas survive; writes are validated
  with `parse_jsonc`, backed up, then `os.replace()`d from a same-directory temp file.
- ToolSearch: Claude MCP → `DEFERRED_CAPABLE` only above `int(budget * 0.10)` and unless
  `ENABLE_TOOL_SEARCH=false`. `evaluate_check`: `2` broken → `1` over `max_tokens` → `0`.
- All mutator state lives under `PROMPTTAX_CONFIG_DIR`.

## Milestone 3 — Textual TUI (`tui.py`)
- `PromptTaxApp` loads in a background task: local rules/skills render first, MCP rows show
  `probing...` and stream tokens/latency/status as each probe lands. `GaugeBar` shows
  `Startup: X / Y (Z%)` plus lazy reserve; green <15%, yellow 15–30%, red >30%.
- Keys: `↑↓`/`jk` move, `Enter` expands MCP tools (desc by tokens, >1,000 flagged) or skill
  `bundled_files`, `Space` disables via `toggle_item` (git-tracked → inline refusal), `m` moves
  GLOBAL → PROJECT, `d` diff overlay, `u` undo, `/` fuzzy filter (`Esc` clears), `Tab` cycles
  all/eager/lazy/global/project, `s` copies a path-free, secret-free before/after summary, `q` quits.
- Bare `prompttax [PATH]` opens the TUI; unknown commands route to a hidden `tui` command through
  `_RootGroup.resolve_command`, because a positional argument on the group callback makes Click
  swallow subcommand names.
- Gotchas: never name an app attribute `_task` (it is Textual's own pump task); awaiting
  `ListView.append` inside `on_mount` deadlocks, so load from a background task; the summary
  baseline is captured after the first load finishes, not before probing.
