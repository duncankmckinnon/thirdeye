# Grok Build & Cloud Agents Setup

Set up tracing across all four Grok Build (`grok` CLI) and Cursor / Grok Build
Cloud Agent modes, with how each mode works and what it captures.

## Choose your mode

| Mode | Where it runs | Primary setup | Requires Logfire for capture? |
| :--- | :--- | :--- | :--- |
| **1. Local Grok Build CLI** | Developer workstation (`grok` CLI) | `thirdeye add --grok` | No (persists to `<thirdeye_home>`) |
| **2. Headless / Persistent Linux VM (Grok Bot)** | Long-lived VM or service account | `thirdeye add --grok` + `THIRDEYE_LOGFIRE_TOKEN` | Recommended (no interactive OAuth) |
| **3. Cloud Agents — In-VM Project Hooks** | Ephemeral Cloud Agent VMs | `thirdeye cursor cloud init --with-environment` + Runtime Secrets | Yes (`THIRDEYE_LOGFIRE_TOKEN` + `THIRDEYE_OTEL_SYNC=1`) |
| **4. Cloud Agents — Host-Side REST/SSE & Usage** | Operator laptop or collector host | `THIRDEYE_CURSOR_API_KEY` + `thirdeye cursor sync\|watch\|sync-usage` | Optional (`--no-export` skips Logfire) |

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

## 3. Cursor / Grok Build Cloud Agents — In-VM Project Hooks

Use this when agents execute inside ephemeral Cloud VMs backed by your
repository and you want rich in-VM hook capture (shell commands, file reads and
edits, thoughts, tool calls, subagents) exported directly to Logfire before the
VM tears down.

### Setup in the repository

```bash
thirdeye cursor cloud init --dir /path/to/repo --with-environment
```

Commit the scaffolded `.cursor/` files (`.cursor/hooks.json`,
`.cursor/hooks/thirdeye_hook.sh`, and `.cursor/environment.json`) to your
repository's default branch.

### What it installs & why

- **`.cursor/hooks.json`**: Registers the 14 Cloud-supported lifecycle events
  (`beforeSubmitPrompt`, `afterAgentResponse`, `afterAgentThought`,
  `beforeShellExecution`, `afterShellExecution`, `beforeReadFile`,
  `afterFileEdit`, `preToolUse`, `postToolUse`, `postToolUseFailure`,
  `subagentStart`, `subagentStop`, `preCompact`, `stop`) invoking
  `sh .cursor/hooks/thirdeye_hook.sh` with `"failClosed": false`.
  Desktop/session-only events (`sessionStart`, `sessionEnd`,
  `beforeMCPExecution`, `afterMCPExecution`, `beforeTabFileRead`,
  `afterTabFileEdit`) are omitted.
- **`.cursor/hooks/thirdeye_hook.sh`**: A pure POSIX `/bin/sh` fail-open shim
  with zero `python3` or `pip` dependency. It checks `PATH`, `UV_TOOL_BIN_DIR`,
  `XDG_BIN_HOME`, `$HOME/.local/bin`, and `$HOME/.cargo/bin` for
  `thirdeye-cursor-hook`, `exec`s it with `--project` when found, and
  otherwise returns valid permissive JSON (`{"continue": true, "permission": "allow"}`
  for `beforeSubmitPrompt`, `{"permission": "allow"}` for `before*`/`preToolUse`,
  and `{"continue": true}` otherwise) so contributors without `thrdi` are never
  blocked. Also cleans up any legacy `thirdeye_hook.py` shim on reinstall.
- **`.cursor/environment.json` (`--with-environment`)**: Creates or chains onto
  existing `install` commands (while preserving `start` and other keys) a
  subshell step that prepends `$HOME/.local/bin:$HOME/.cargo/bin` to `PATH`,
  bootstraps `uv` from `https://astral.sh/uv/install.sh` (`curl` or `wget`) if
  missing, and runs `uv tool install --quiet thrdi`. Because `uv` provisions a
  standalone Python >= 3.11 automatically, this works even on custom Dockerfiles
  without system `python3` or `pip`.
- **Local double-fire suppression (`--project`)**: When a developer runs
  locally with global hooks already installed in `~/.cursor/hooks.json` for
  that event, `--project` defers to the global hook so events are not recorded
  twice — unless Cloud VM mode is active via `THIRDEYE_CURSOR_CLOUD=1`,
  `CURSOR_CLOUD=1`, or `CURSOR_TRACE_HOSTING=cloud` (truthy `1`/`true`/`yes`,
  or `cloud` for `CURSOR_TRACE_HOSTING`).

### Configure Runtime Secrets in Cloud Agent settings

| Runtime Secret | Required? | Purpose |
| :--- | :--- | :--- |
| `THIRDEYE_LOGFIRE_TOKEN` | Yes (for export) | Authenticates headless OpenTelemetry export to Logfire. |
| `THIRDEYE_OTEL_SYNC=1` | Yes in Cloud VMs | Flushes spans synchronously before the ephemeral VM exits. |
| `THIRDEYE_CURSOR_CLOUD=1` | Yes | Disables local double-fire suppression and tags sessions `cloud`. |
| `THIRDEYE_CURSOR_ADMIN_API_KEY` | Optional | Enables automatic Team/Enterprise Admin API usage/cost capture during and after runs. |

### Remove project hooks

```bash
thirdeye cursor cloud remove --dir /path/to/repo
```

Removes `thirdeye`'s entries from `.cursor/hooks.json` and deletes
`.cursor/hooks/thirdeye_hook.sh` (plus any legacy `thirdeye_hook.py`).
Intentionally leaves `.cursor/environment.json` untouched so unrelated
container build steps are preserved.

---

## 4. Cursor / Grok Build Cloud Agents — Host-Side REST/SSE Sync, Watch & Admin Usage

Use this on a developer laptop or collector host to pull Cloud Agent runs
remotely via the Cloud Agents REST/SSE APIs and reconcile Team/Enterprise
Admin API usage & billing — without needing in-VM hooks (or alongside them).

### Configure API credentials

Set credentials via environment variables or under `cursor:` in
`<thirdeye_home>/config.yaml`:

| Env var (primary / fallback) | `config.yaml` key (`cursor:`) | Purpose |
| :--- | :--- | :--- |
| `THIRDEYE_CURSOR_API_KEY` / `CURSOR_API_KEY` | `cursor.api_key` | Cloud Agents REST & SSE API authentication. |
| `THIRDEYE_CURSOR_ADMIN_API_KEY` / `CURSOR_ADMIN_API_KEY` | `cursor.admin_api_key` | Team/Enterprise Admin API for usage & billing capture. |
| `THIRDEYE_CURSOR_API_BASE` | `cursor.api_base` | Override API endpoint (default `https://api.cursor.com`; HTTPS required except loopback HTTP). |

### Commands

```bash
# Inspect local/project hook state, redacted key status, and sync high-water mark
thirdeye cursor status

# One-shot REST sync of recent/new Cloud Agent runs (auto-reconciles Admin usage by default)
thirdeye cursor sync [--agent-id ID] [--since ISO] [--limit 50] [--no-export] [--no-usage]

# Continuously poll Cloud Agent runs and stream active runs over SSE
thirdeye cursor watch [--interval 5.0] [--agent-id ID] [--no-export] [--no-usage]

# Pull Team/Enterprise Admin usage & billing events directly (defaults to trailing 24h)
thirdeye cursor sync-usage [--since ISO] [--until ISO] [--agent-id ID] [--no-export]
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
