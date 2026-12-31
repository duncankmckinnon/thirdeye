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
thirdeye add --copilot      # Copilot
thirdeye add --antigravity  # Antigravity (App, IDE, agy CLI)
thirdeye add --grok         # Grok Build (grok CLI)
thirdeye add --opencode     # OpenCode 1 and 2
thirdeye add --pi           # Pi
```

`thirdeye add` is idempotent — running it twice for the same platform leaves
the existing hook entries in place rather than duplicating them. For an
interactive walkthrough that installs hooks, bundled skills, and export to
Logfire or OpenTelemetry endpoints together, run `thirdeye setup`.

Hook entries are written into each platform's own config file: Claude Code
uses `~/.claude/settings.json`, Codex uses `~/.codex/config.toml`,
Cursor uses `~/.cursor/hooks.json`
(covering both the IDE chat and the `cursor-agent` CLI), Copilot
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
thirdeye remove --opencode
thirdeye remove --pi
```

## OpenCode capture

`thirdeye add --opencode` writes one plugin, `~/.config/opencode/plugins/thirdeye.js`
(or under `$OPENCODE_CONFIG_DIR` / `$XDG_CONFIG_HOME/opencode`). It works in both
OpenCode 1 and OpenCode 2. The plugin only reports that a session moved; thirdeye
then reads the session from OpenCode's database, read-only
(`~/.local/share/opencode/opencode.db`, or `$OPENCODE_DB`).

Restart OpenCode after installing. OpenCode 1 downloads its plugin support the
first time it finds any plugin, so that one start can take about 30 seconds.

```bash
thirdeye opencode sync               # import every existing session
thirdeye opencode sync --since 7d    # only recently updated sessions
thirdeye opencode sync ses_abc123    # one session
thirdeye opencode sync --export      # also export newly imported turns
```

`sync` is safe to repeat: it adds only what the store does not have. Without
`--export` nothing from history is exported, and turns imported that way
are not exported later.

- Each subagent is its own thirdeye session, with `parent_session_id` in its
  metadata. In Logfire it appears under the tool call that launched it.
- Within a turn, `assistant_step` is one model response and `assistant_message`
  closes the turn with its status and final text.
- Tokens OpenCode spends on naming a session are not attached to any message in
  its database, so they are missing from thirdeye's usage totals.

## Pi capture

`thirdeye add --pi` writes one extension, `~/.pi/agent/extensions/thirdeye.js`
(or under `$PI_CODING_AGENT_DIR`). The extension only reports that a session
moved; thirdeye then reads Pi's own session file. Restart Pi, or run `/reload`
in it, after installing.

```bash
thirdeye pi sync                          # import every existing session
thirdeye pi sync --since 7d               # only recently updated sessions
thirdeye pi sync <session-id>             # one session
thirdeye pi sync --sessions-dir ./saved   # sessions kept somewhere else
thirdeye pi sync --export                 # also export newly imported turns
```

`sync` is safe to repeat: it adds only what the store does not have. Without
`--export` nothing from history is exported, and turns imported that way
are not exported later.

- Sessions started with `--no-session` leave no file, so they are not captured.
  Subagent extensions often run Pi that way: thirdeye then has the tool call and
  any usage it reported, but not the steps inside.
- A `/fork` or `/clone` is its own thirdeye session, with `forked_from` in its
  metadata. It holds only what was added after the fork, because the copied
  history already belongs to the original.
- Going back with `/tree` stays in the same session and starts a new turn.
- Costs are the ones Pi calculated. `!` commands are stored as `user_bash`
  events; `!!` commands are not stored.
- Usage outside a turn (cache warming, `/compact`, branch summaries) counts in
  `thirdeye usage` but is not exported.

## Copilot capture

Copilot capture is archive-first and durable: thirdeye keeps the immutable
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
thirdeye cloud add --copilot                    # scaffold .github/hooks/ for Copilot Coding Agent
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
both CLI recordings and VS Code OTel JSONL output. For Copilot Coding
Agent Cloud, `thirdeye cloud add --copilot` installs fail-open
`.github/hooks/thirdeye.json` + `.github/hooks/thirdeye_hook.sh` and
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
  `.cursor/hooks.json`, zero-Python `/bin/sh` fail-open shims, and
  `uv` bootstrapping in `.cursor/environment.json` via
  `thirdeye cloud add --grok --cursor`.
- **Cloud Agents — Automatic Background Watcher & Host-Side REST/SSE Sync**:
  `thirdeye setup` or `thirdeye cloud add --grok` persists keys in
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
thirdeye cloud status              # Cloud hooks, credentials, watchers & sync state, every platform
```

`<sid>` accepts any unique prefix — usually 4-8 characters is enough.

## Any agent (OpenTelemetry)

Any agent that emits OpenTelemetry GenAI spans needs no hooks, whatever
provider or framework it uses.
Start the local receiver and set
`OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` and
`OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf` where the agent runs.

```bash
thirdeye receiver start    # background service
thirdeye receiver status   # address, spans received, agent variables
thirdeye receiver stop
```

Sessions appear under a platform named after the agent's `service.name` (with
`-otlp` added if it matches a built-in agent; `otlp` if unset). A turn appears
when it ends, or for an agent running inside a longer span, when that span ends
or the trace has been quiet for an hour. It is exported to the destinations saved
in `config.yaml`. An agent that is also hook-captured is counted twice. The
receiver accepts traces from this machine only.

## Exporting to an OpenTelemetry backend

`thirdeye otel` sends newly completed turns to any OTLP/HTTP (protobuf) endpoint,
with or without Logfire. gRPC is not supported. `thirdeye setup` walks a user
through the same options interactively.

```bash
thirdeye otel enable --endpoint https://otel.example.com
thirdeye otel enable --header x-api-key          # prompts for the value, hidden
thirdeye otel enable --platform claude --platform codex   # only these; `all` resets
thirdeye otel enable --content metadata          # no prompts, replies, or tool data
thirdeye otel enable --name team --endpoint URL  # a second endpoint, own settings
thirdeye otel test                               # one span to each, report the answers
thirdeye otel status                             # settings and last failures
thirdeye otel disable                            # all endpoints, or --name NAME
thirdeye otel remove team
```

Options apply to the endpoint named `default` unless `--name` is given. Enabling
sends session content off the machine, so confirm the endpoint and
content level with the user first. Have the user type API keys at the prompt; do
not put them in a command or print them. `config.yaml` holds them in plain text.
`test` proves the endpoint accepts spans, not that the backend displays them.

Without a saved configuration, set `THIRDEYE_OTEL_ENDPOINT` and, if needed,
`THIRDEYE_OTEL_HEADERS` (`name=value,...`) and `THIRDEYE_OTEL_CONTENT`. The
standard `OTEL_*` variables are ignored on purpose.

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
