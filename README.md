<div align="center">

<a href="https://third3y3.com">
  <img src="https://raw.githubusercontent.com/duncankmckinnon/thirdeye/main/docs/img/logo_transparent.png" alt="thirdeye" width="160" />
</a>

**See everything your coding agents actually do.**

One durable, local-first flight recorder for every AI coding agent on your machine and in the cloud — searchable from the terminal, inspectable in a local UI, gradable by agents, and streamed live to Pydantic Logfire or any OpenTelemetry backend.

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
- **Zero-drag capture:** Passive hooks and a detached OpenTelemetry worker keep network I/O and export latency completely out of your agent's hot path.
- **Local + Cloud parity:** Trace interactive terminal/desktop runs alongside autonomous remote Cloud Agents under one turn model and timeline.
- **Built for humans _and_ agents:** Inspect sessions in the Web UI or Pydantic Logfire, debug regressions from the CLI, or let agents self-audit and run rubrics with bundled skills and `thirdeye eval`.

---

## Supported Tools & Harnesses

| Tool | Works in | Setup | Captured via |
| :--- | :--- | :--- | :--- |
| **Claude Code** | CLI · IDE · App | `thirdeye add --claude` | Hooks + transcripts |
| **Codex** | CLI · IDE · App | `thirdeye add --codex` | Hooks + `notify` + rollout files |
| **Grok Build** | CLI · IDE · App | `thirdeye add --grok` | Hooks + session files |
| **Cursor** | CLI · IDE · App | `thirdeye add --cursor` | Hooks + local history |
| **Antigravity** | CLI · IDE · App | `thirdeye add --antigravity` | Hooks + transcripts |
| **Copilot** | CLI · IDE | `thirdeye add --copilot` | Hooks + transcripts + database |
| **OpenCode** | CLI · IDE · App | `thirdeye add --opencode` | Plugin + database |
| **Pi** | CLI | `thirdeye add --pi` | Extension + session files |

**Cloud Agents** run on remote VMs, so they are captured differently: by a background watcher on your machine, by hooks inside the VM, or, for Claude Code cloud sessions, by both together. See [Always-On Cloud Agents](#always-on-cloud-agents).

---

## How It Works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart LR
    LOCAL["<b>Local Agents</b><br/>Claude · Codex · Grok<br/>Cursor · Antigravity<br/>Copilot · OpenCode · Pi"] --> STORE["<b>~/.thirdeye</b><br/>Append-Only<br/>Local Store"]
    CLOUD["<b>Cloud Agents</b><br/>In-VM Hooks<br/>or Auto Watcher"] --> STORE
    STORE -. "completed<br/>turns" .-> WORKER{{"<b>Export Worker</b><br/>Routes by Agent"}}
    WORKER -. "all agents" .-> LF["<b>Pydantic Logfire</b><br/>Traces · Tool Trees · Cost"]
    WORKER -. "all or chosen agents" .-> OTEL["<b>OpenTelemetry Endpoint</b><br/>e.g. Full Content"]
    WORKER -. "all or chosen agents" .-> OTEL2["<b>Another Endpoint</b><br/>e.g. Metadata Only"]
    STORE --> CLI["<b>CLI & Web UI</b><br/>list · search · usage · ui"]
    STORE --> EVAL["<b>Skills & Evals</b><br/>thirdeye eval · review"]
```

Export is optional. Turn on Logfire, any number of [OpenTelemetry endpoints](docs/otel.md), or both. Each endpoint has its own agents and content level.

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
3. **Live export** — sends traces to Pydantic Logfire, to any other OpenTelemetry endpoint, or to both.
4. **Cloud Agents** — optionally enables the always-on background watcher for remote Cloud runs and Admin billing reconciliation.
5. **Claude Code cloud sessions** — optionally saves a Logfire read token, starts the watcher that copies cloud sessions to this machine, and offers to add the hooks to the repository you run it in.

You can add or remove individual tools anytime with `thirdeye add --<platform>` and `thirdeye remove --<platform>`, or re-run `thirdeye setup` later.

---

## Always-On Cloud Agents

One command sets up cloud capture for a repository, the same way for every platform:

```bash
thirdeye cloud add --claude --cursor --grok --copilot   # any of the four
thirdeye cloud status                                   # hooks, watchers, and sync state
thirdeye cloud sync                                     # pull new sessions now
thirdeye cloud list --tree                              # cloud sessions in the local store
thirdeye cloud watch --claude                           # pull on an interval in the foreground
thirdeye cloud setup --copilot                          # print what installs thirdeye in the cloud VM
thirdeye cloud remove --cursor                          # take a platform's hooks out again
```

`thirdeye cloud add` does two things for each platform you name:

- **Repository hooks** — writes hooks into the repository, plus the file that installs `thrdi` in the cloud VM (`.cursor/environment.json`, `.github/workflows/copilot-setup-steps.yml`). Commit them.
- **Watcher** — starts the background watcher that copies cloud sessions to this machine, asking for a credential only if none is saved. Cursor and Grok Build share one watcher; Copilot needs none. It runs as a `launchd` agent on macOS, a `systemd --user` unit on Linux, and a Task Scheduler entry on Windows.

It ends with the list of secrets to set in each platform's cloud environment, which is the one step thirdeye cannot do for you. `--no-hooks` and `--no-watcher` do one half only, and `--dir` points at another repository.

Cursor and Grok Build keep a few commands of their own for what only they have, such as `thirdeye grok sync --agent-id ID` to pull one agent and `thirdeye grok sync-usage` for billing reconciliation. *(`thirdeye cursor ...` aliases remain supported.)*

**Copilot** has its own commands for VS Code and a background watcher for local sessions:

```bash
thirdeye copilot vscode install             # capture Copilot Chat in VS Code
thirdeye copilot enable                     # keep CLI and VS Code capture running in the background
```

See the [Copilot guide](docs/copilot-capture.md).

**Claude Code** cloud sessions are captured by hooks committed to your repository, which send each turn through Logfire to the watcher on your machine. In the Claude Code cloud environment settings, allow your region's Logfire host (for example `logfire-us.pydantic.dev`) and set `THIRDEYE_LOGFIRE_TOKEN` to a Logfire write token.

Shortly after each turn ends, the session's events and token usage are in your local store, tagged `cloud` and linked back to the session on claude.ai. Turn traces go to Logfire from the VM, as they do for local sessions. This works for single-repo cloud sessions, which are the ones that read a repository's hooks.

To set up a whole cloud environment instead of one repository at a time, paste a setup script into the environment's settings:

```bash
thirdeye cloud setup --claude   # prints the script; notes go to stderr
```

It installs thirdeye in the VM and adds the hooks there, so nothing is committed to the repositories. A repository that also has the hooks is still recorded once. Start the watcher with `thirdeye cloud add --claude --no-hooks`.

See the [Claude Code cloud guide](docs/claude-cloud.md), or let an agent walk you through it with the `thirdeye-cloud-setup` skill.

---

## Live Observability with Pydantic Logfire

Connect [Pydantic Logfire](https://logfire.pydantic.dev) during `thirdeye setup` (or later via `thirdeye logfire enable`) to turn captured sessions into full OpenTelemetry GenAI traces:

- **Complete execution trees:** Inspect root sessions, nested turns, model requests, tool invocations, errors, and spawned subagents side by side.
- **Accurate token & cost accounting:** Normalizes cache-inclusive token math and attributes model pricing (including provider billing data and Antigravity reasoning effort).
- **Non-blocking by default:** Local hooks hand export off to a detached background worker; inside ephemeral Cloud VMs, set `THIRDEYE_OTEL_SYNC=1` to flush spans before teardown.

### Any OpenTelemetry backend

Send the same traces to an OpenTelemetry Collector or any backend that accepts OTLP over HTTP, with or without Logfire. `thirdeye setup` walks you through it, or use the commands:

```bash
thirdeye otel enable --endpoint http://localhost:4318
thirdeye otel test
```

Choose which agents to export, add headers and resource attributes, or send only metadata (models, tokens, cost, timing) without prompts or tool data. Add more endpoints with `--name`, each with its own settings. See the [OpenTelemetry guide](docs/otel.md).

---

## Explore, Search, UI & Evals

Everything captured locally is immediately queryable from your terminal or browser:

```bash
thirdeye list --tree                 # browse recent sessions & subagent hierarchies
thirdeye tail <id>                   # stream live events from an active session
thirdeye search "timeout" --tag bug  # full-text search filtered by platform, repo, or tag
thirdeye stats <id>                  # inspect turn timing, tool mix, and token breakdown
thirdeye opencode sync               # import existing OpenCode sessions
thirdeye pi sync                     # import existing Pi sessions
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
| **`use-thirdeye`** | Inspect sessions, search events, debug tools, set up Cloud Agents, and analyze usage. |
| **`thirdeye-evals`** | Define rubrics, run evaluators, and inspect per-turn findings. |
| **`thirdeye-review`** | Audit sessions for bottlenecks or token waste and suggest concrete improvements. |
| **`thirdeye-filter`** | Translate natural-language UI queries into structured session and search filters. |
| **`thirdeye-logfire`** | Configure, verify, and troubleshoot live Logfire export and MCP access. |
| **`thirdeye-cloud-setup`** | Walk through capture setup for cloud agents on any supported platform. |

```bash
thirdeye skills list   # inspect bundled skills and installation targets
thirdeye skills add    # symlink skills into Claude, Codex, Grok, Antigravity, or shared .agents
```

---

## Contributing

Contributions are welcome! Check [CONTRIBUTING.md](CONTRIBUTING.md) and [AGENTS.md](AGENTS.md) for local setup, hermetic test conventions, and `pre-commit` validation.
