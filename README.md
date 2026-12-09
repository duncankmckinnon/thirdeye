<div align="center">

<a href="https://third3y3.com">
  <img src="docs/img/logo_transparent.png" alt="thirdeye" width="160" />
</a>

# thirdeye

**See everything your coding agents actually do.**

One durable, local-first flight recorder for every AI coding agent on your machine and in the cloud — searchable from the terminal, inspectable in a local UI, gradable by agents, and streamed live to Pydantic Logfire.

[![PyPI](https://img.shields.io/pypi/v/thrdi.svg)](https://pypi.org/project/thrdi/)
[![Homebrew](https://img.shields.io/badge/homebrew-duncankmckinnon%2Ftap-orange)](https://github.com/duncankmckinnon/homebrew-tap)
[![CI](https://github.com/duncankmckinnon/thirdeye/actions/workflows/test.yml/badge.svg)](https://github.com/duncankmckinnon/thirdeye/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/duncankmckinnon/thirdeye/branch/main/graph/badge.svg)](https://codecov.io/gh/duncankmckinnon/thirdeye)
[![Python](https://img.shields.io/pypi/pyversions/thrdi.svg)](https://pypi.org/project/thrdi/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Supported Tools](#supported-tools--harnesses) · [Quickstart](#quickstart) · [Cloud Agents](#always-on-cloud-agents) · [Logfire](#live-observability-with-pydantic-logfire) · [CLI & Web UI](#explore-search-ui--evals) · [Agent Skills](#bundled-agent-skills) · [Docs](https://third3y3.com)

</div>

---

## Why `thirdeye`?

Coding agents move fast across terminals, desktop apps, and ephemeral cloud VMs — and once a process exits, context scatters across tool-specific logs and SQLite stores. **`thirdeye`** unifies all of it into a single source of truth:

- **Local-first & append-only:** Every prompt, response, reasoning step, tool call, subagent, token count, and cost lands in an immutable local store (`~/.thirdeye`) you own and query even offline.
- **Zero-drag capture:** Passive, fail-open hooks and a detached OpenTelemetry worker keep network I/O and export latency completely out of your agent's hot path.
- **Local + Cloud parity:** Trace interactive terminal/desktop runs alongside autonomous remote Cloud Agents under one turn model and timeline.
- **Built for humans _and_ agents:** Inspect sessions in the Web UI or Pydantic Logfire, debug regressions from the CLI, or let agents self-audit and run rubrics with bundled skills and `thirdeye eval`.

---

## Supported Tools & Harnesses

| Tool / Harness | Environment | Setup Command | Capture Mechanism | Captured Signals |
| :--- | :--- | :--- | :--- | :--- |
| **Claude Code** | Local (`macOS` · `Linux` · `Windows`) | `thirdeye add --claude` | Passive lifecycle hooks + session transcripts | Turns, thinking, tool calls/errors, subagents, compaction, cache-aware cost, live Logfire |
| **Codex CLI** | Local (`macOS` · `Linux` · `Windows`) | `thirdeye add --codex` | Hooks (`hooks.json`) + `notify` + rollout logs | Turns, reasoning, tool calls, subagents, token usage & cost, live Logfire |
| **Grok Build (`grok`)** | Local & Headless Linux VMs | `thirdeye add --grok` | Passive hooks (`$GROK_HOME/hooks/thirdeye.json`) + `updates.jsonl` | Turns, reasoning, tool calls, subagents, compaction, exact `costUsdTicks` cost, live Logfire |
| **Grok Build / Cursor Cloud Agents** | Remote Cloud VMs | `thirdeye grok cloud enable`<br/>`thirdeye grok cloud init --with-environment` | Auto background watcher (`launchd` / `systemd` / Task Scheduler) + Admin API billing, or fail-open in-VM hooks | Remote runs, tool spans, subagents, token usage & billing cost, live Logfire |
| **Cursor** _(Desktop / Agents Window)_ | Local (`macOS` · `Linux` · `Windows`) | `thirdeye add --cursor` | Lifecycle hooks (`~/.cursor/hooks.json`) + local history | Turns, thoughts, shell/file/MCP tools, subagents, token usage & cost, live Logfire |
| **Google Antigravity** | Local (`macOS` · `Linux` · `Windows`) | `thirdeye add --antigravity` | Plugin hooks + trajectory correlation | Turns, reasoning effort, tool calls, subagents, model pricing & cost, live Logfire |
| **GitHub Copilot CLI** | Local (`macOS` · `Linux` · `Windows`) | `thirdeye add --copilot`<br/>`thirdeye copilot sync` | Lifecycle hooks + archive/SQLite ingestion (`sync` / `watch` / `reconcile`) | Sessions, turns, tool calls, assistant usage events, opt-in Logfire (`--export`) |

> Running Copilot CLI or Windows? See the [Copilot Capture Guide](docs/copilot-capture.md) and [Windows Notes](docs/windows.md).

---

## How It Works

```mermaid
flowchart LR
    LOCAL["Local Agents<br/>(Claude · Codex · Grok · Cursor · Antigravity · Copilot)"] --> STORE["~/.thirdeye<br/>Append-Only Local Store"]
    CLOUD["Cloud Agents<br/>(In-VM Hooks or Auto Watcher)"] --> STORE
    STORE --> CLI["CLI & Web UI<br/>(list · search · usage · ui)"]
    STORE --> EVAL["Skills & Evals<br/>(thirdeye eval · review)"]
    STORE -. "Detached Worker<br/>(THIRDEYE_OTEL_SYNC=1 in VMs)" .-> LF["Pydantic Logfire<br/>(Traces · Tool Trees · Cost)"]
```

---

## Quickstart

### 1. Install

Homebrew is the quickest option on macOS and Linux:

```bash
brew install duncankmckinnon/tap/thirdeye
```

Or install on macOS, Linux, or Windows with `uv`, `pipx`, or `pip`:

```bash
uv tool install thrdi
```

```bash
pipx install thrdi
pip install thrdi
```

### 2. Run Guided Setup

One interactive command wires up your entire workflow:

```bash
thirdeye setup
```

`thirdeye setup` walks you through:

1. **Agent tracing** — picks the tools on your machine and registers passive hooks cleanly.
2. **Bundled skills** — symlinks thirdeye's agent skills into the matching harness skill directories.
3. **Pydantic Logfire** — connects your Logfire write token for live OpenTelemetry trace export.
4. **Cloud Agents** — optionally enables the always-on background watcher for remote Cloud runs and Admin billing reconciliation.

You can add or remove individual tools anytime with `thirdeye add --<platform>` and `thirdeye remove --<platform>`, or re-run `thirdeye setup` later.

---

## Always-On Cloud Agents

Monitor autonomous Cloud Agent VMs continuously without keeping a terminal tab open, or embed zero-dependency in-VM hooks straight into your repo:

- **Automatic background watcher (host-side)** — Enable once via `thirdeye setup` or `thirdeye grok cloud enable`:
  - **macOS:** Installs a `launchd` LaunchAgent (`KeepAlive` + `RunAtLoad`).
  - **Linux:** Installs a `systemd --user` unit (with automatic detached-process fallback in containers).
  - **Windows:** Registers an `ONLOGON` Task Scheduler entry.
  - Polls and streams active Cloud runs over REST/SSE, reconciles Team/Enterprise Admin billing usage, reloads credentials from `~/.thirdeye/config.yaml` (`0600`), and retries transient boot/wake network blips.
- **In-VM project hooks (repo-level)** — Scaffold fail-open `.grok/hooks/` and `.cursor/` shims plus automatic `uv` + `thrdi` container installation:

```bash
thirdeye grok cloud enable                  # save Cloud API keys and start OS background watcher
thirdeye grok cloud status                  # check background service state, PID, and sync watermark
thirdeye grok cloud disable                 # stop & remove watcher (--clear-keys removes saved keys)
thirdeye grok cloud init --with-environment # scaffold .grok/hooks/ + .cursor/ hooks & uv env in a repo
```

*(Compatible `thirdeye cursor ...` aliases remain supported across all Cloud subcommands.)*

---

## Live Observability with Pydantic Logfire

Connect [Pydantic Logfire](https://logfire.pydantic.dev) during `thirdeye setup` (or later via `thirdeye logfire enable`) to turn captured sessions into full OpenTelemetry GenAI traces:

- **Complete execution trees:** Inspect root sessions, nested turns, model requests, tool invocations, errors, and spawned subagents side by side.
- **Accurate token & cost accounting:** Normalizes cache-inclusive token math and attributes model pricing (including provider billing data and Antigravity reasoning effort).
- **Non-blocking by default:** Local hooks hand export off to a detached background worker; inside ephemeral Cloud VMs, set `THIRDEYE_OTEL_SYNC=1` to flush spans before teardown.

---

## Explore, Search, UI & Evals

Everything captured locally is immediately queryable from your terminal or browser:

```bash
thirdeye list --tree                 # browse recent sessions & subagent hierarchies
thirdeye tail <id>                   # stream live events from an active session
thirdeye search "timeout" --tag bug  # full-text search filtered by platform, repo, or tag
thirdeye stats <id>                  # inspect turn timing, tool mix, and token breakdown
thirdeye usage                       # view local token and cost rollups across harnesses
thirdeye ui                          # launch the local interactive web explorer
thirdeye eval run <id> --using default --agent claude --background
```

See the [Web UI Guide](docs/ui.md) and [third3y3.com](https://third3y3.com) for full command reference and screenshots.

---

## Bundled Agent Skills

Give your coding agents direct access to their own flight recorder:

| Skill | Purpose |
| :--- | :--- |
| **`use-thirdeye`** | Inspect sessions, search events, debug tool calls, configure Cloud Agents, and analyze token usage. |
| **`thirdeye-evals`** | Create evaluation rubrics, dispatch evaluators, and inspect per-turn findings. |
| **`thirdeye-review`** | Audit traced sessions for bottlenecks or wasted tokens and propose concrete harness/skill improvements. |
| **`thirdeye-filter`** | Translate natural-language UI queries into structured session and search filters. |
| **`thirdeye-logfire`** | Configure, verify, and troubleshoot live Logfire export and MCP access. |

```bash
thirdeye skills list   # inspect bundled skills and installation targets
thirdeye skills add    # symlink skills into Claude, Codex, Grok, Antigravity, or shared .agents
```

---

## Contributing

Contributions are welcome! Check [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for local setup, hermetic test conventions, and `pre-commit` validation.
