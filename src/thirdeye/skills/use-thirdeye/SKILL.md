---
name: use-thirdeye
description: Use when an agent needs to set up, verify, or remove thirdeye tracing hooks (Claude Code local and cloud sessions, Codex, Cursor local and Cloud Agents, Copilot, Antigravity, Grok Build CLI, OpenCode, Pi, or headless/remote VMs) or inspect, search, or evaluate past agent sessions captured by the thirdeye CLI — including Claude Code cloud session sync, Cloud Agent REST/SSE sync and Admin usage capture, debugging tool calls, analyzing token usage, reviewing session efficiency, and running evaluations.
---

## Overview

`thirdeye` (PyPI: `thrdi`) captures events from agentic tools (Claude Code, Codex, Cursor, Copilot, Antigravity, Grok Build, OpenCode, Pi)
into a unified per-session event store on disk. Each session's data lives under
`<thirdeye_home>/traces/<platform>/<sid>/` and contains a sequential log of all events the
agent emitted during that session. Sessions are addressable by any unique prefix of their session ID,
so `thirdeye events abc123` works as long as `abc123` is unambiguous.

## Setting up tracing

Use this when you need to enable, verify, or disable thirdeye tracing for a platform or Cloud VM so sessions are captured automatically:

- [setup-and-tracing.md](references/setup-and-tracing.md) — installing `thirdeye`, interactive `thirdeye setup`, per-platform local hook registration (`add`/`remove`), Copilot archive capture, verifying live traces, and the `<thirdeye_home>` storage layout.
- [grok-and-cloud-setup.md](references/grok-and-cloud-setup.md) — dedicated setup and explanation for each Grok Build and Cloud mode: Local Grok Build CLI (`grok`), Headless / Persistent Linux VMs (Grok Bot), Grok Build / Cursor Cloud Agents in-VM project hooks (`.grok/hooks/` + `.cursor/hooks.json` + pure `/bin/sh` shims + `uv` environment), automatic background watcher service (`thirdeye grok cloud enable` / `thirdeye setup`), and Host-Side Cloud REST/SSE sync + Admin usage capture.
- [Claude Code cloud sessions](references/grok-and-cloud-setup.md#claude-code-cloud-sessions) — repository hooks, cloud environment settings, the local watcher that brings cloud sessions into the store, and troubleshooting.

```bash
# Enable local hooks for a platform (or run `thirdeye setup`)
thirdeye add --claude
thirdeye add --codex
thirdeye add --cursor
thirdeye add --copilot
thirdeye add --antigravity
thirdeye add --grok
thirdeye add --opencode
thirdeye add --pi

# Install bundled thirdeye skills for an agent harness
thirdeye skills add --grok    # .grok/skills (also supports --claude, --codex, or default .agents/skills)

# Claude Code cloud sessions (repo hooks + local watcher, through Logfire)
thirdeye claude cloud init            # add hooks to this repo (commit them)
thirdeye claude cloud setup-script    # or print a setup script for a whole cloud environment
thirdeye claude cloud enable          # save a Logfire read token and start the watcher
thirdeye claude cloud status          # hooks, read token, watcher, and sync state
thirdeye claude cloud sync --since 7d # pull once, re-reading the last 7 days
thirdeye claude cloud disable         # stop the watcher (--clear-token removes the token)
thirdeye claude cloud remove          # remove the hooks from this repo

# Grok Build / Cursor Cloud Agents (automatic background watcher, in-VM hooks & REST/SSE sync)
thirdeye grok cloud enable            # persist Cloud API keys and start OS background watcher
thirdeye grok cloud status            # inspect Cloud API config & background watcher service
thirdeye grok cloud disable           # stop and remove background watcher (--clear-keys removes saved keys)
thirdeye grok cloud init --with-environment   # scaffold .grok/hooks/ + .cursor/ hooks & uv env
thirdeye grok cloud remove
thirdeye grok status                  # also aliased under `thirdeye cursor ...`
thirdeye grok sync
thirdeye grok watch
thirdeye grok sync-usage

# Copilot CLI, VS Code, Cloud Agent & background watcher
thirdeye copilot enable                         # start OS background watcher (CLI + VS Code OTel)
thirdeye copilot disable                        # stop and remove background watcher
thirdeye copilot vscode install                 # configure VS Code Copilot OTel file exporter
thirdeye copilot vscode sync                    # ingest new VS Code OTel spans
thirdeye copilot vscode status                  # check VS Code OTel settings & outfile
thirdeye copilot cloud init --with-workflow     # scaffold .github/hooks/ & copilot-setup-steps.yml
thirdeye copilot status --source-home "$COPILOT_HOME"
thirdeye copilot sync --source-home "$COPILOT_HOME"
thirdeye copilot reconcile
thirdeye copilot watch --source-home "$COPILOT_HOME" --interval 1
thirdeye copilot sync --export --source-home "$COPILOT_HOME"

# OpenCode and Pi: import sessions from before thirdeye was installed (safe to repeat)
thirdeye opencode sync --since 30d
thirdeye pi sync --since 30d

# Remove hooks
thirdeye remove --claude
thirdeye remove --codex
thirdeye remove --cursor
thirdeye remove --copilot
thirdeye remove --antigravity
thirdeye remove --grok
thirdeye remove --opencode
thirdeye remove --pi
```

## Searching and retrieving session data

Use this to find sessions, page through events, or pull specific events for further inspection.
See [searching-and-retrieval.md](references/searching-and-retrieval.md) for full filter and
output format details.

Key commands:

```bash
thirdeye list                          # list recent sessions
thirdeye list --platform claude --since 2024-01-01
thirdeye events <id>                   # stream all events for a session
thirdeye tail <id>                     # follow live events
thirdeye event <id> <seq>              # fetch one event by sequence number
thirdeye search "<query>"              # full-text search across sessions
thirdeye search "<query>" --platform claude --cwd /my/repo --tag reviewed
```

Available filters: `--platform`, `--cwd`, `--tag`, `--since`, `--until`. Add `--json` to any
command for machine-parseable output.

## Debugging tool calls

When a past agent ran a tool that failed, hung, or returned wrong data, use this workflow to
locate the relevant events and reconstruct the tool's input and output. See
[tool-call-debugging.md](references/tool-call-debugging.md) for the step-by-step workflow,
including how to narrow to tool events and read input/output payloads.

```bash
thirdeye events <id> --json | jq 'select(.type == "tool_use")'
thirdeye event <id> <seq>
```

## Analyzing token usage

When investigating high-cost sessions or comparing token efficiency across runs, use the token
analysis workflow in [token-use-analysis.md](references/token-use-analysis.md). It covers
reading usage fields from events, aggregating across a session, and comparing sessions with
`thirdeye stats`.

```bash
thirdeye stats <id>
thirdeye stats <id> --json
```

## Reviewing session efficiency

When asked to improve agent performance, reduce token usage, or suggest new skills based on
recorded behavior, use the workflow in
[session-efficiency-review.md](references/session-efficiency-review.md). It covers population
selection, tool-mix analysis, red-flag thresholds, and how to turn findings into skill or
plan updates.

```bash
thirdeye list --json --cwd "$PWD" --since 2026-05-01 | jq 'select(.event_count > 80)'
thirdeye events <id> --json | jq -r 'select(.t == "tool_call") | .data.tool_name' | sort | uniq -c
```

## Running evaluations

When grading agent behavior against a rubric — accuracy of edits, adherence to instructions,
tool-selection correctness — across a set of sessions, use the workflow in
[evaluation-workflows.md](references/evaluation-workflows.md). It covers selecting a session
set, extracting relevant events, and applying structured criteria.

```bash
thirdeye list --tag eval-candidate --json
thirdeye events <id> --json
```

## Tagging and curation

Tags let you annotate individual events and then use those annotations as filters in search
and evaluation workflows.

```bash
thirdeye tag <id> <seq> --add reviewed,correct
thirdeye tag <id> <seq> --add needs-investigation
thirdeye tags                          # list all tags in use
thirdeye search "<query>" --tag reviewed
```

Use `thirdeye tags` to discover what tags exist across your sessions. Any tag added with
`thirdeye tag` is immediately available as a `--tag` filter on `list`, `events`, and `search`.
