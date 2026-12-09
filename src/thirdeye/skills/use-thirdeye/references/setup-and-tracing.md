# Setup and tracing

Install thirdeye and register hooks so events are captured automatically.

## Install

```bash
brew install duncankmckinnon/tap/thirdeye   # macOS / Linux
pipx install thrdi                          # isolated tool install
uv tool install thrdi                       # via uv
```

The PyPI package is `thrdi`; the installed commands are `thirdeye` and `thrdi`
(aliases of each other).

## Enable tracing for a platform

```bash
thirdeye add --claude       # Claude Code
thirdeye add --codex        # Codex
thirdeye add --cursor       # Cursor
thirdeye add --copilot      # GitHub Copilot
thirdeye add --antigravity  # Google Antigravity (App, IDE, agy CLI)
thirdeye add --grok         # Grok Build (grok CLI)
```

`thirdeye add` is idempotent — running it twice for the same platform leaves
the existing hook entries in place rather than duplicating them. For an
interactive walkthrough that installs hooks, Logfire export, and bundled skills
together, run `thirdeye setup`.

Hook entries are written into each platform's own config file: Claude Code
uses `~/.claude/settings.json`, Codex uses `~/.codex/config.toml`,
Cursor uses `~/.cursor/hooks.json`
(covering both the IDE chat and the `cursor-agent` CLI), GitHub Copilot
uses `$COPILOT_HOME/hooks/thirdeye.json` (default `~/.copilot/hooks/thirdeye.json`),
Antigravity installs a local plugin at `~/.gemini/config/plugins/thirdeye/`
(`plugin.json` + `hooks.json`, covering Antigravity App, IDE, and `agy` CLI),
and Grok Build uses `$GROK_HOME/hooks/thirdeye.json` (default `~/.grok/hooks/thirdeye.json`,
correlating hook events with `$GROK_HOME/sessions/<encoded-cwd>/<session-id>/updates.jsonl`,
`summary.json`, and `subagents/<id>/meta.json`).

### Cursor subagent hooks

Alongside its shell, file, and MCP callbacks, `thirdeye add --cursor` registers
the hooks that let local Cursor IDE and CLI sessions trace subagents:

| Hook            | Role                                                            |
| --------------- | ------------------------------------------------------------- |
| `preToolUse`    | Call event for every generic tool, including the dispatching `Task`. |
| `subagentStart` | Subagent lifecycle start; carries the dispatching Task call id. |
| `subagentStop`  | Subagent lifecycle stop.                                        |

`preToolUse` and `subagentStart` are newly added; `subagentStop` was already
present in older installs. Rerunning `thirdeye add --cursor` upgrades an older
`~/.cursor/hooks.json` in place — it adds the missing entries idempotently and
leaves unrelated hooks and existing thirdeye entries untouched.

This command configures user-level hooks for local Cursor IDE and CLI sessions.
Project and team hook deployment are separate scopes that it does not configure,
and this user-level setup does not promise remote capture.

## Detach

```bash
thirdeye remove --claude    # remove only Claude hooks
thirdeye remove --codex
thirdeye remove --cursor
thirdeye remove --copilot
thirdeye remove --antigravity
thirdeye remove --grok
```

## GitHub Copilot capture

GitHub Copilot capture is archive-first and durable: thirdeye keeps the immutable
V1 raw archive from the selected Copilot home and derives V2 projections from it
for reconstructed turns, usage accounting, and export eligibility. The raw
archive is preserved even if the original Copilot files are later removed, and
reconciliation can rebuild the derived state from that retained source.

```bash
thirdeye add --copilot
thirdeye copilot enable                         # start background watcher (CLI + VS Code OTel)
thirdeye copilot vscode install                 # configure VS Code Copilot Chat OTel file exporter
thirdeye copilot vscode status
thirdeye copilot vscode sync
thirdeye copilot cloud init --with-workflow     # scaffold .github/hooks/ for Copilot Coding Agent
thirdeye copilot status --source-home "$COPILOT_HOME"
thirdeye copilot sync --source-home "$COPILOT_HOME"
thirdeye copilot reconcile
thirdeye copilot watch --source-home "$COPILOT_HOME" --interval 1
thirdeye copilot disable                        # stop and remove background watcher
thirdeye remove --copilot
```

`--source-home` is optional. Resolution is `--source-home`, then `COPILOT_HOME`,
then `~/.copilot`. Capture reads only that home's `session-state/**/events.jsonl`,
`workspace.yaml`, and `session-store.db` (`sessions`, `turns`,
`assistant_usage_events`). It does not read credentials, token-bearing config,
or other Copilot files.

`thirdeye add --copilot` writes user-level hooks at
`$COPILOT_HOME/hooks/thirdeye.json` (default `~/.copilot/hooks/thirdeye.json`).
For VS Code Copilot Chat, `thirdeye copilot vscode install` enables
`github.copilot.chat.otel.*` file export and `thirdeye copilot enable` manages a
cross-platform background watcher (`thirdeye copilot watch --service`) that polls
both CLI recordings and VS Code OTel JSONL output. For GitHub Copilot Coding
Agent Cloud, `thirdeye copilot cloud init --with-workflow` installs fail-open
`.github/hooks/thirdeye.json` + `.github/hooks/thirdeye_hook.sh` and optional
`.github/workflows/copilot-setup-steps.yml`; local sessions skip project hooks
when user hooks are already installed, while cloud runs auto-tag sessions `cloud`
and flush synchronously on `agentStop`/`sessionEnd`. Normal `sync` and `reconcile`
refresh local derived state only; export eligibility for historical CLI archives
is opt-in via `thirdeye copilot sync --export` or `thirdeye copilot reconcile --export`.

## Grok Build, Headless VMs, and Cloud Agents

See [grok-and-cloud-setup.md](grok-and-cloud-setup.md) for dedicated setup steps
and explanations of how each mode works:

- **Local Grok Build CLI (`grok`)**: Registers passive hooks in
  `$GROK_HOME/hooks/thirdeye.json` and correlates `$GROK_HOME/sessions/`
  transcripts and exact `costUsdTicks / 1e10` cost (`thirdeye add --grok`).
- **Headless / Persistent Linux VM (Grok Bot)**: Installs `thrdi` for the
  service user with `THIRDEYE_LOGFIRE_TOKEN` and `THIRDEYE_OTEL_SYNC=1` for
  non-interactive Logfire export.
- **Cloud Agents — In-VM Project Hooks**: Scaffolds `.grok/hooks/` and
  `.cursor/hooks.json`, zero-Python `/bin/sh` fail-open shims, and optional
  `uv` bootstrapping in `.cursor/environment.json` via
  `thirdeye grok cloud init --with-environment` (also available as `thirdeye cursor cloud init`).
- **Cloud Agents — Automatic Background Watcher & Host-Side REST/SSE Sync**:
  `thirdeye setup` or `thirdeye grok cloud enable` persists keys in
  `~/.thirdeye/config.yaml` and installs an OS background service (`launchd` on
  macOS, `systemd --user` / detached fallback on Linux, Task Scheduler on
  Windows) running `watch --service`. You can also invoke `thirdeye grok sync`,
  `watch`, `sync-usage`, and `status` directly (or the `thirdeye cursor` aliases).

## Verify tracing is live

After the next agent run, a new session should appear:

```bash
thirdeye list                      # JSON-per-line, newest first
thirdeye list --tree               # human-readable
thirdeye events <sid>              # events for one session
thirdeye copilot status            # Copilot source health, pending spool/leases
thirdeye grok status               # Grok/Cursor hooks, Cloud keys, background watcher, sync state
thirdeye grok cloud status         # Background watcher service & Cloud sync summary
```

`<sid>` accepts any unique prefix — usually 4-8 characters is enough.

## Data layout

All captured data lives under `<thirdeye_home>/traces/<platform>/<sid>/`:

| File           | Purpose                                                          |
| -------------- | ---------------------------------------------------------------- |
| `events.alog`  | Append-only event log (msgpack frames). Never mutated.           |
| `events.idx`   | Index of frame offsets for fast seq lookup.                      |
| `tags.jsonl`   | Sidecar with tag add/remove operations (append-only, replayable).|
| `meta.yaml`    | Session metadata (`platform`, `cwd`, timestamps, status).        |

`<thirdeye_home>` defaults to `~/.thirdeye`. Override with the `THIRDEYE_HOME`
environment variable if needed.
