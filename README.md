<div align="center">

<a href="https://third3y3.com">
  <img src="https://raw.githubusercontent.com/duncankmckinnon/thirdeye/main/docs/img/logo_transparent.png" alt="thirdeye" width="160" />
</a>

**See everything your coding agents actually do.**

One durable, local-first flight recorder for every AI coding agent on your machine and in the cloud — searchable from the terminal, inspectable in a local UI, gradable by agents, and streamed live to any OpenTelemetry backend, Pydantic Logfire included.

[![PyPI](https://img.shields.io/pypi/v/thrdi.svg)](https://pypi.org/project/thrdi/)
[![Homebrew](https://img.shields.io/badge/homebrew-duncankmckinnon%2Ftap-orange)](https://github.com/duncankmckinnon/homebrew-tap)
[![CI](https://github.com/duncankmckinnon/thirdeye/actions/workflows/test.yml/badge.svg)](https://github.com/duncankmckinnon/thirdeye/actions/workflows/test.yml)
[![codecov](https://codecov.io/gh/duncankmckinnon/thirdeye/branch/main/graph/badge.svg)](https://codecov.io/gh/duncankmckinnon/thirdeye)
[![Python](https://img.shields.io/pypi/pyversions/thrdi.svg)](https://pypi.org/project/thrdi/)
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Supported Tools](#supported-tools--harnesses) · [Quickstart](#quickstart) · [Cloud Agents](#always-on-cloud-agents) · [OpenTelemetry In](#trace-any-agent-with-opentelemetry) · [OpenTelemetry Out](#live-export-with-opentelemetry) · [CLI & Web UI](#explore-search-ui--evals) · [Agent Skills](#bundled-agent-skills) · [Docs](https://third3y3.com)

</div>

---

## Why `thirdeye`?

Coding agents move fast across terminals, desktop apps, and ephemeral cloud VMs — and once a process exits, context scatters across tool-specific logs and SQLite stores. **`thirdeye`** unifies all of it into a single source of truth:

- **Local-first & append-only:** Every prompt, response, reasoning step, tool call, subagent, token count, and cost lands in an immutable local store (`~/.thirdeye`) you own and query even offline.
- **Zero-drag capture:** Passive hooks and a detached OpenTelemetry worker keep network I/O and export latency completely out of your agent's hot path.
- **Local + Cloud parity:** Trace interactive terminal/desktop runs alongside autonomous remote Cloud Agents under one turn model and timeline.
- **Built for humans _and_ agents:** Inspect sessions in the Web UI or your OpenTelemetry backend, debug regressions from the CLI, or let agents self-audit and run rubrics with bundled skills and `thirdeye eval`.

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
| **OpenTelemetry** | Any | `thirdeye receiver start` | OTLP traces |

**Any other agent** that emits OpenTelemetry traces is captured by a local receiver, whatever provider or framework it is built on. See [Trace Any Agent with OpenTelemetry](#trace-any-agent-with-opentelemetry).

**Cloud Agents** run on remote VMs, so they are captured differently: by a background watcher on your machine, by hooks inside the VM, or by both together. See [Always-On Cloud Agents](#always-on-cloud-agents).

---

## How It Works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 320}}}%%
flowchart LR
    LOCAL["<b>Local Agents</b><br/>Claude · Codex · Grok<br/>Cursor · Antigravity<br/>Copilot · OpenCode · Pi"] --> STORE["<b>~/.thirdeye</b><br/>Append-Only<br/>Local Store"]
    SDK["<b>Any Agent</b><br/>OpenTelemetry"] --> STORE
    CLOUD["<b>Cloud Agents</b><br/>In-VM Hooks<br/>or Auto Watcher"] --> STORE
    STORE -. "completed<br/>turns" .-> WORKER{{"<b>Export Worker</b><br/>Routes by Agent"}}
    WORKER -. "all or chosen agents" .-> OTEL["<b>OpenTelemetry Endpoint</b><br/>e.g. Full Content"]
    WORKER -. "all or chosen agents" .-> OTEL2["<b>Another Endpoint</b><br/>e.g. Metadata Only"]
    WORKER -. "all agents" .-> LF["<b>Pydantic Logfire</b><br/>Traces · Tool Trees · Cost"]
    STORE --> CLI["<b>CLI & Web UI</b><br/>list · search · usage · ui"]
    STORE --> EVAL["<b>Skills & Evals</b><br/>thirdeye eval · review"]
```

Export is optional. Turn on any number of [OpenTelemetry endpoints](#live-export-with-opentelemetry), Pydantic Logfire, or both. Each endpoint has its own agents and content level.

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
3. **Live export** — sends traces to any OpenTelemetry endpoint, to Pydantic Logfire, or to both.
4. **Cloud Agents** — optionally enables the always-on background watcher for remote Cloud runs and Admin billing reconciliation.

You can add or remove individual tools anytime with `thirdeye add --<platform>` and `thirdeye remove --<platform>`, or re-run `thirdeye setup` later.

---

## Always-On Cloud Agents

One command sets up cloud capture for a repository, the same way for every platform:

```bash
thirdeye cloud add --cursor --grok --copilot            # any of the three
thirdeye cloud status                                   # hooks, watchers, and sync state
thirdeye cloud sync                                     # pull new sessions now
thirdeye cloud list --tree                              # cloud sessions in the local store
thirdeye cloud watch --grok                             # pull on an interval in the foreground
thirdeye cloud setup --copilot                          # print what installs thirdeye in the cloud VM
thirdeye cloud remove --cursor                          # take a platform's hooks out again
```

`thirdeye cloud add` does two things for each platform you name:

- **Repository hooks** — writes hooks into the repository, plus the file that installs `thrdi` in the cloud VM (`.cursor/environment.json`, `.github/workflows/copilot-setup-steps.yml`). Commit them.
- **Watcher** — starts the background watcher that copies cloud sessions to this machine, asking for a credential only if none is saved. Cursor and Grok Build share one watcher; Copilot needs none. It runs as a `launchd` agent on macOS, a `systemd --user` unit on Linux, and a Task Scheduler entry on Windows.

It ends with the list of secrets to set in each platform's cloud environment, which is the one step thirdeye cannot do for you. The list follows where your traces go: Logfire, or any other OpenTelemetry endpoint with `--destination otlp`. `--no-hooks` and `--no-watcher` do one half only, and `--dir` points at another repository.

Cursor and Grok Build keep a few commands of their own for what only they have, such as `thirdeye grok sync --agent-id ID` to pull one agent and `thirdeye grok sync-usage` for billing reconciliation. *(`thirdeye cursor ...` aliases remain supported.)*

**Copilot** has its own commands for VS Code and a background watcher for local sessions:

```bash
thirdeye copilot vscode install             # capture Copilot Chat in VS Code
thirdeye copilot enable                     # keep CLI and VS Code capture running in the background
```

See the [Copilot guide](docs/copilot-capture.md).

Let an agent walk you through the setup with the `thirdeye-cloud-setup` skill.

---

## Trace Any Agent with OpenTelemetry

Agents without a thirdeye adapter come in through a local OTLP receiver. Anything that emits OpenTelemetry [GenAI spans](https://opentelemetry.io/docs/specs/semconv/gen-ai/) becomes an ordinary session, whatever provider, SDK, or framework it is built on.

Start the receiver:

```bash
thirdeye receiver start     # run it as a background service
thirdeye receiver status    # address and spans received
```

Then point the agent's OTLP exporter at it:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
export OTEL_SERVICE_NAME=release-bot    # the name its sessions are filed under
```

- **Sessions like any other:** Received agents show up in `thirdeye list`, search, the Web UI, `thirdeye usage`, and evals, next to your hook-captured agents.
- **Reads the GenAI conventions:** `invoke_agent` spans become turns, model spans become model calls with their messages and token usage, and `execute_tool` spans become tool calls. A session carries whatever the spans carry.
- **Exported onward:** Received turns go to the same export destinations as every other agent.

The receiver listens on this machine only. See the [OpenTelemetry guide](docs/otel.md#receiving-opentelemetry-traces).

---

## Live Export with OpenTelemetry

thirdeye turns captured sessions into full OpenTelemetry GenAI traces and sends them to any backend that accepts OTLP over HTTP: an OpenTelemetry Collector, an observability vendor, or several at once. `thirdeye setup` walks you through it, or use the commands:

```bash
thirdeye otel enable --endpoint https://otel.example.com
thirdeye otel test
```

- **Complete execution trees:** Inspect root sessions, nested turns, model requests, tool invocations, errors, and spawned subagents side by side.
- **Accurate token & cost accounting:** Normalizes cache-inclusive token math and attributes model pricing (including provider billing data and Antigravity reasoning effort).
- **Per-endpoint control:** Choose which agents each endpoint receives, add headers and resource attributes, or send only metadata (models, tokens, cost, timing) without prompts or tool data. Add more endpoints with `--name`.
- **Non-blocking by default:** Local hooks hand export off to a detached background worker; inside ephemeral Cloud VMs, set `THIRDEYE_OTEL_SYNC=1` to flush spans before teardown.

See the [OpenTelemetry guide](docs/otel.md).

### Pydantic Logfire

[Pydantic Logfire](https://logfire.pydantic.dev) has its own integration, alongside any other endpoints or on its own. thirdeye signs in and saves a write token for you, so there is no endpoint or header to configure:

```bash
thirdeye logfire enable
thirdeye logfire status
```

The bundled `thirdeye-logfire` skill lets an agent configure, verify, and troubleshoot the export.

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
