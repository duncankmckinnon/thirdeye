# Grok Build & Cloud Agents Setup

Set up tracing across all four Grok Build (`grok` CLI) and Cursor / Grok Build
Cloud Agent modes, with how each mode works and what it captures. For Claude
Code, see [Claude Code cloud sessions](#claude-code-cloud-sessions).

## Choose your mode

| Mode | Where it runs | Primary setup | Requires Logfire for capture? |
| :--- | :--- | :--- | :--- |
| **1. Local Grok Build CLI** | Developer workstation (`grok` CLI) | `thirdeye add --grok` | No (persists to `<thirdeye_home>`) |
| **2. Headless / Persistent Linux VM (Grok Bot)** | Long-lived VM or service account | `thirdeye add --grok` + `THIRDEYE_LOGFIRE_TOKEN` | Recommended (no interactive OAuth) |
| **3. Cloud Agents — In-VM Project Hooks** | Ephemeral Cloud Agent VMs | `thirdeye cloud add --grok --cursor` + Runtime Secrets | Yes (`THIRDEYE_LOGFIRE_TOKEN` + `THIRDEYE_OTEL_SYNC=1`) |
| **4. Cloud Agents — Automatic Background Watcher & Host Sync** | Operator laptop or collector host | `thirdeye setup` or `thirdeye cloud add --grok` (`watch --service`) | Optional (`--no-export` skips Logfire) |

---

## 1. Local Grok Build CLI (`grok`)

Use this for interactive `grok` CLI runs on macOS, Linux, or Windows.

### Setup

```bash
# Install thrdi (if not already installed)
uv tool install thrdi   # or: pipx install thrdi / brew install duncankmckinnon/tap/thirdeye

# Register passive Grok Build CLI hooks (or run interactive `thirdeye setup`)
thirdeye add --grok

# Optional: symlink bundled thirdeye skills for Grok Build into .grok/skills
thirdeye skills add --grok
```

### How it works

- **Hook config**: `thirdeye add --grok` writes `$GROK_HOME/hooks/thirdeye.json`
  (defaulting to `~/.grok/hooks/thirdeye.json`) idempotently without disturbing
  unrelated hook files or entries.
- **Passive observation only**: Registers `thirdeye-grok-hook` on 13 passive
  lifecycle events: `SessionStart`, `UserPromptSubmit`, `PostToolUse`,
  `PostToolUseFailure`, `PermissionDenied`, `Stop`, `StopFailure`,
  `StopCancelled`, `SubagentStart`, `SubagentStop`, `PreCompact`,
  `PostCompact`, and `SessionEnd`. `PreToolUse` is intentionally omitted so
  `thirdeye` never acts as a permission gate, and hook stdout stays empty.
- **Session correlation & pricing**: Combines hook events with Grok Build's
  on-disk artifacts under `$GROK_HOME/sessions/<encoded-cwd>/<session-id>/`
  (`updates.jsonl`, `summary.json`, and `subagents/<id>/meta.json`) to
  reconstruct turns, reasoning, tool calls, subagents, token usage, and exact
  cost (`costUsdTicks / 1e10` recorded as `operation.cost` and `thirdeye.cost_usd`).

### Verify & detach

```bash
thirdeye list --platform grok --tree
thirdeye usage
thirdeye remove --grok
```

---

## 2. Headless / Persistent Linux VM (Grok Bot)

Use this on persistent Linux VMs running `grok` under a dedicated bot or
service account where browser-based `thirdeye logfire enable` OAuth is
unavailable.

### Setup

```bash
# 1. Install thrdi persistently on PATH for the service user
uv tool install thrdi   # or: pipx install thrdi

# 2. Register Grok hooks against the service user's GROK_HOME (default ~/.grok)
thirdeye add --grok

# 3. Provide non-interactive Logfire credentials (in unit env or shell profile)
export THIRDEYE_LOGFIRE_TOKEN="<your-logfire-write-token>"
export THIRDEYE_OTEL_SYNC=1   # recommended when processes exit right after a turn
```

*(Alternatively, configure the write token in `<thirdeye_home>/config.yaml`,
where `<thirdeye_home>` defaults to `~/.thirdeye` or follows `THIRDEYE_HOME`.)*

### How it works

- **Headless export**: When `THIRDEYE_LOGFIRE_TOKEN` (or saved config in
  `<thirdeye_home>/config.yaml`) is present, completed turns export without
  browser auth. Setting `THIRDEYE_OTEL_SYNC=1` flushes OTel spans
  synchronously before each hook exit so short-lived automation processes do
  not terminate before background export finishes.
- **Agent & provider attribution**: Turns export under agent name `grok-build`,
  inferring model providers (`xai`, `anthropic`, `google`, or `openai`) per
  model and carrying `costUsdTicks / 1e10` as `operation.cost` and
  `thirdeye.cost_usd`.

### Verify & troubleshoot

```bash
thirdeye logfire status
thirdeye list --platform grok
```

If spans are missing remotely, inspect `<thirdeye_home>/logs/usage-errors.jsonl`
for recent `logfire`, `otel`, or `export` errors.

---

## 3. Grok Build / Cursor Cloud Agents — In-VM Project Hooks

Use this when agents execute inside ephemeral Cloud VMs backed by your
repository and you want rich in-VM hook capture (shell commands, file reads and
edits, thoughts, tool calls, subagents) exported directly to Logfire before the
VM tears down.

### Setup in the repository

```bash
thirdeye cloud add --grok --cursor --dir /path/to/repo   # --no-watcher writes the hooks only
```

Commit the scaffolded `.grok/hooks/` and `.cursor/` files
(`.grok/hooks/thirdeye.json`, `.grok/hooks/thirdeye_hook.sh`,
`.cursor/hooks.json`, `.cursor/hooks/thirdeye_hook.sh`, and
`.cursor/environment.json`) to your repository's default branch. Name `--grok`, `--cursor`, or both; either writes `.cursor/environment.json`.

### What it installs & why

- **`.grok/hooks/thirdeye.json` & `.grok/hooks/thirdeye_hook.sh`**: Registers
  the 13 passive Grok Build CLI/Cloud lifecycle events invoking
  `sh .grok/hooks/thirdeye_hook.sh`, a pure POSIX `/bin/sh` fail-open shim that
  resolves `thirdeye-grok-hook --project` when installed and exits `0` with zero
  stdout when absent. When `THIRDEYE_GROK_CLOUD=1`, `GROK_CLOUD=1`,
  `THIRDEYE_CURSOR_CLOUD=1`, `CURSOR_CLOUD=1`, or
  `GROK_TRACE_HOSTING=cloud` / `CURSOR_TRACE_HOSTING=cloud` is set, sessions
  are tagged `cloud` and turns record `grok.hosting = "cloud"`.
- **`.cursor/hooks.json` & `.cursor/hooks/thirdeye_hook.sh`**: Registers the 14
  Cloud-supported Agents Window lifecycle events
  (`beforeSubmitPrompt`, `afterAgentResponse`, `afterAgentThought`,
  `beforeShellExecution`, `afterShellExecution`, `beforeReadFile`,
  `afterFileEdit`, `preToolUse`, `postToolUse`, `postToolUseFailure`,
  `subagentStart`, `subagentStop`, `preCompact`, `stop`) invoking
  `sh .cursor/hooks/thirdeye_hook.sh` with `"failClosed": false`. The `/bin/sh`
  shim checks `PATH`, `UV_TOOL_BIN_DIR`, `XDG_BIN_HOME`, `$HOME/.local/bin`, and
  `$HOME/.cargo/bin` for `thirdeye-cursor-hook`, `exec`s it with `--project`
  when found, and otherwise returns valid permissive JSON so contributors without
  `thrdi` are never blocked. Also cleans up any legacy `thirdeye_hook.py` shim on
  reinstall.
- **`.cursor/environment.json` (skipped with `--no-install`)**: Creates or chains onto
  existing `install` commands (while preserving `start` and other keys) a
  subshell step that prepends `$HOME/.local/bin:$HOME/.cargo/bin` to `PATH`,
  bootstraps `uv` from `https://astral.sh/uv/install.sh` (`curl` or `wget`) if
  missing, and runs `uv tool install --quiet thrdi`. Because `uv` provisions a
  standalone Python >= 3.11 automatically, this works even on custom Dockerfiles
  without system `python3` or `pip`.
- **Local double-fire suppression (`--project`)**: When a developer runs
  locally with global hooks already installed in `~/.grok/hooks/thirdeye.json`
  or `~/.cursor/hooks.json` for that event, `--project` defers to the global
  hook so events are not recorded twice — unless Cloud VM mode is active.

### Configure Runtime Secrets in Cloud Agent settings

| Runtime Secret | Required? | Purpose |
| :--- | :--- | :--- |
| `THIRDEYE_LOGFIRE_TOKEN` | Yes (for export) | Authenticates headless OpenTelemetry export to Logfire. |
| `THIRDEYE_OTEL_SYNC=1` | Yes in Cloud VMs | Flushes spans synchronously before the ephemeral VM exits. |
| `THIRDEYE_GROK_CLOUD=1` | Yes (Grok / Cloud) | Disables local double-fire suppression and tags sessions `cloud`. |
| `THIRDEYE_CURSOR_CLOUD=1` | Recommended | Disables Cursor `.cursor/` project suppression and tags sessions `cloud`. |
| `THIRDEYE_CURSOR_ADMIN_API_KEY` | Optional | Enables automatic Team/Enterprise Admin API usage/cost capture during and after runs. |

### Remove project hooks

```bash
thirdeye cloud remove --grok --cursor --dir /path/to/repo
```

Removes `thirdeye`'s entries and shims from both `.grok/hooks/` and `.cursor/`.
Intentionally leaves `.cursor/environment.json` untouched so unrelated
container build steps are preserved.

---

## 4. Grok Build / Cursor Cloud Agents — Automatic Background Watcher & Host-Side REST/SSE Sync

Use this on a developer workstation or collector host to automatically monitor
Cloud Agent runs and Admin usage in the background once set up — without
keeping a terminal open or requiring in-VM hooks.

### Automatic Background Watcher (Recommended)

Run `thirdeye setup` and confirm the Cloud Agents prompt, or enable it directly:

```bash
thirdeye cloud add --grok --no-hooks      # prompts for the Cloud API key and an optional Admin API key
thirdeye cloud status --grok
thirdeye cloud remove --grok --watcher --no-hooks   # --clear-credentials also removes the saved keys
```

*(Every `thirdeye grok ...` subcommand is also available under `thirdeye cursor ...`.)*

How the background watcher runs:
- **macOS (`launchd`)**: Installs `~/Library/LaunchAgents/io.thirdeye.cloud-watch.plist` (`KeepAlive`, `RunAtLoad`, `ThrottleInterval: 10`).
- **Linux (`systemd --user`)**: Installs `~/.config/systemd/user/thirdeye-cloud-watch.service` (`Restart=on-failure`, `WantedBy=default.target`), or falls back to a detached background process when user systemd is unavailable (e.g. containers).
- **Windows (`schtasks`)**: Registers an `ONLOGON` Task Scheduler entry invoking `<thirdeye_home>/state/thirdeye-cloud-watch.cmd`.
- **Single-instance lock & live reload**: Runs `thirdeye grok watch --service`, holding `<thirdeye_home>/state/cloud-watch.lock`, writing logs to `<thirdeye_home>/logs/cloud-watch.log`, retrying transient boot/wake network failures, and reloading credentials/Logfire settings from `<thirdeye_home>/config.yaml` automatically.

### Configure API credentials

Set credentials at the `thirdeye cloud add --grok` prompt (persisted with `0600`
permissions under `cursor:` in `<thirdeye_home>/config.yaml`) or environment
variables:

| Env var (primary / fallback) | `config.yaml` key (`cursor:`) | Purpose |
| :--- | :--- | :--- |
| `THIRDEYE_GROK_CLOUD_API_KEY` / `THIRDEYE_CURSOR_API_KEY` / `CURSOR_API_KEY` | `cursor.api_key` | Cloud Agents REST & SSE API authentication. |
| `THIRDEYE_GROK_ADMIN_API_KEY` / `THIRDEYE_CURSOR_ADMIN_API_KEY` / `CURSOR_ADMIN_API_KEY` | `cursor.admin_api_key` | Team/Enterprise Admin API for usage & billing capture. |
| `THIRDEYE_GROK_CLOUD_API_BASE` / `THIRDEYE_CURSOR_API_BASE` | `cursor.api_base` | Override API endpoint (default `https://api.cursor.com`; HTTPS required except loopback HTTP). |

### Manual / Foreground Commands

```bash
# Inspect local/project hook state, redacted key status, watcher service, and sync high-water mark
thirdeye grok status

# One-shot REST sync of recent/new Cloud Agent runs (auto-reconciles Admin usage by default)
thirdeye grok sync [--agent-id ID] [--since ISO] [--limit 50] [--no-export] [--no-usage]

# Continuously poll Cloud Agent runs and stream active runs over SSE in the foreground
thirdeye grok watch [--interval 5.0] [--agent-id ID] [--no-export] [--no-usage]

# Pull Team/Enterprise Admin usage & billing events directly (defaults to trailing 24h)
thirdeye grok sync-usage [--since ISO] [--until ISO] [--agent-id ID] [--no-export]
```

### How it works

- **REST + SSE reconstruction**: `sync` and `watch` fetch agent/run state over
  REST, stream active runs over SSE, persist turns/events into `<thirdeye_home>`,
  and export completed turns to Logfire (unless `--no-export` is passed).
- **Automatic Admin usage reconciliation**: When an Admin API key is configured
  (and `--no-usage` is not set), `sync`, `watch`, and in-VM hooks automatically
  pull Team/Enterprise Admin usage mid-run and at run completion, recording
  `operation.cost` and `cursor.billing.*` attributes while deduplicating against
  turns that already have inline token counts.

---

## 5. Security & Secrets Hygiene

- **Never** commit `THIRDEYE_LOGFIRE_TOKEN`, `CURSOR_API_KEY`, or
  `CURSOR_ADMIN_API_KEY` into `.cursor/environment.json`, `.cursor/hooks.json`,
  or repository files — store them only in Cloud Agent Runtime Secrets,
  process environment variables, or `<thirdeye_home>/config.yaml`.
- **Never** echo or paste raw API keys or tokens into shell command output or
  diagnostic summaries (`thirdeye cursor status` reports booleans only).

---

## Claude Code Cloud Sessions

Use this for Claude Code sessions that run on Anthropic-hosted VMs (started from
claude.ai/code, the desktop app, or `claude --remote`). Hooks in the repository
send each session through Logfire, and a watcher on your machine adds it to the
local store.

### Setup

**1. Add the hooks to the repository and start the watcher:**

```bash
thirdeye cloud add --claude --dir /path/to/repo   # --dir defaults to the current directory
```

Run it at the top of the repository. Commit `.claude/settings.json`,
`.claude/hooks/thirdeye_hook.sh`, and `.claude/hooks/.gitattributes`, which
keeps the script's line endings the same on every machine. Existing settings
and hooks are kept. The hook script installs `thrdi` in the cloud VM at session
start when it is not already there.

To cover every repository that uses a cloud environment, use the environment's
setup script in place of this step:

```bash
thirdeye cloud setup --claude                    # prints the script to paste
thirdeye cloud setup --claude --package SPEC     # install a pip requirement or URL instead of thrdi
```

Paste the output into the environment's "Setup script". It runs once before
Claude Code starts, installs thirdeye into `/usr/local/bin`, and runs
`thirdeye add --claude` in the VM. Nothing is committed to the repositories.
When a repository also has the hooks from `cloud add`, those record the session and
the VM's own hooks stand down, so each event is stored once.

**2. Configure the Claude Code cloud environment:**

- Network access: allow the Logfire host for your region (for example
  `logfire-us.pydantic.dev`).
- Set these environment variables:

| Variable | Required | Purpose |
| :--- | :--- | :--- |
| `THIRDEYE_LOGFIRE_TOKEN` | Yes | Logfire write token. |
| `THIRDEYE_CLOUD_OWNER` | No | Your name, for a shared Logfire project. |

Anyone who can use the environment can read its variables, so use a write-only
token. Self-hosted Logfire is not supported for cloud capture.

**3. The watcher on your machine** is started by step 1, which prompts for a
read token for the same Logfire project when none is saved:

```bash
thirdeye cloud add --claude --no-hooks           # watcher only, for the environment setup script route
thirdeye cloud add --claude --owner NAME         # only sessions from this THIRDEYE_CLOUD_OWNER
```

The token is saved as `logfire.read_token` in `<thirdeye_home>/config.yaml`, and
the watcher runs as an OS background service. It pulls every 30 seconds.

`--owner` is saved as well, so `sync`, `watch`, and `status` use the same filter.
`thirdeye cloud add --claude --all-owners` clears it.

### What arrives locally

Shortly after each turn ends, the session's raw events and token usage rows are
in `<thirdeye_home>/traces/claude/<session-id>/`, so `list`, `search`, `usage`,
the UI, and evals work on it like any other session. It is tagged `cloud`, and
its metadata holds `remote_session_id` and `remote_url`, a link back to the
session on claude.ai. Turn traces go to Logfire from the VM, as they do for
local sessions.

Only single-repo cloud sessions read a repository's hooks.

The same hooks also run for local sessions in the repository. When user-level
hooks (`thirdeye add --claude`) are installed, the matching repository hooks
stand down, so each event is recorded once.

### Commands

```bash
thirdeye cloud status --claude          # hooks, read token, watcher, sync state (--json)
thirdeye cloud sync --claude              # pull once
thirdeye cloud sync --claude --since 7d   # re-read from 7 days ago (also 12h, 30m)
thirdeye cloud sync --claude --all-owners # pull every session, ignoring the saved owner
thirdeye cloud watch --claude             # pull on an interval in the foreground
thirdeye cloud remove --claude          # remove the hooks from the repository
thirdeye cloud remove --claude --watcher --no-hooks   # stop the watcher (--clear-credentials removes the token)
```

`sync` and `watch` accept `--owner NAME` or `--all-owners`. With neither, they
use the owner saved by `cloud add`, or pull every session if there is none.

### Troubleshooting

A cloud session does not appear locally:

- Run `thirdeye cloud status --claude` in the repository. It reports whether the
  hooks are installed, whether a read token is present, whether the watcher is
  running, and the last sync error.
- Confirm that `.claude/settings.json`, `.claude/hooks/thirdeye_hook.sh`, and
  `.claude/hooks/.gitattributes` are at the top of the repository and committed
  on the branch the cloud session uses. If git ignores `.claude/`, add them with
  `git add -f`.
- Confirm that the session has a single repository, the environment allows the
  Logfire host, and `THIRDEYE_LOGFIRE_TOKEN` is set there.
- Confirm that the write and read tokens belong to the same Logfire project.
- If `status` shows an owner filter, confirm that `THIRDEYE_CLOUD_OWNER` matches
  it.
- Run `thirdeye cloud sync --claude --since 7d` to pull again. The first pass
  reaches back 7 days; use a longer `--since` for older sessions. The saved
  owner applies here too. Add `--all-owners` only to pull everyone's sessions
  from a shared Logfire project into your local store.
- Check `<thirdeye_home>/logs/usage-errors.jsonl`. Failed passes are recorded
  there as `claude_cloud_watch`, at most once an hour while the failure stays the
  same, and sessions that could not be replayed as `claude_cloud_sync`.
- A `claude_cloud_fetch_version` entry there means that the VM runs a newer
  thirdeye. Upgrade yours, then run `sync` with a `--since` that covers the
  missing sessions.

Other cases:

- `status` reports `watcher      : not installed`: run `thirdeye cloud add --claude --no-hooks`.
- `synced up to` covers passes with the owner filter that `status` shows. Each
  filter keeps its own position.
- A `cloud_gap` event marks a range of records that had not arrived after 10
  minutes; the replay continued past it.
