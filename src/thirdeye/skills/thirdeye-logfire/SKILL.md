---
name: thirdeye-logfire
description: Set up, verify, disable, or troubleshoot thirdeye's live Pydantic Logfire export and Logfire MCP access for Claude Code, Codex, Cursor, Copilot, Antigravity, Grok Build (grok CLI), OpenCode, or Pi. Use for thirdeye Logfire tokens, missing spans, export status, MCP connection, Cursor Cloud / remote VM installs, and integration diagnostics; do not use for instrumenting unrelated applications directly with the Logfire SDK.
---

# Set up thirdeye Logfire export

Use thirdeye's built-in integration. Do not add application-level Logfire
instrumentation when the request is only about exporting thirdeye traces.

For any other OpenTelemetry backend, use `thirdeye otel` instead (see the
`use-thirdeye` skill). Both can be on at once.

## Inspect before changing

Run:

```bash
thirdeye logfire status
```

Treat export as active only when `package installed`, `enabled`, and `active`
are all true. Respect `THIRDEYE_HOME`; configuration is persisted in
`<thirdeye_home>/config.yaml` and applies to future captured turns.

## Enable

If Logfire dependencies are missing, reinstall thirdeye in the environment
that owns the `thirdeye` executable:

```bash
pip install --upgrade --force-reinstall thrdi
```

Enabling persists a Logfire project write token (gateway key):

```bash
thirdeye logfire enable
```

If a token is already saved, the command offers to reuse it. Otherwise it wraps
`logfire auth`, lets the user pick a writable project, and mints a write token.
Do not paste a token into the shell or process arguments.

To sign in again (different account or expired login):

```bash
thirdeye logfire enable --auth
```

Never invent, search broadly for, print, or commit a token. If browser login
cannot run, the user can still paste a gateway key on the Settings page in
`thirdeye ui`.

Ensure tracing hooks are installed for each requested harness (`thirdeye add
--codex`, `--claude`, or another supported platform). Logfire export does not
create sessions by itself.

An `OTEL_EXPORTER_OTLP_ENDPOINT` set in the agent's shell belongs to the project
being worked on, so thirdeye ignores it and sends nothing there.

## Verify end to end

After enabling, confirm status again, then complete a new agent turn. Export
is asynchronous, so allow the detached worker a brief opportunity to flush.
Verify both sides:

- The session and completed turn exist locally with `thirdeye list` and
  `thirdeye events <sid>`.
- The corresponding trace appears in the configured Logfire project.

For local Cursor IDE and CLI sessions, expect the child of a `Task` call to be
its own Task-parented `invoke_agent` span — including background, parallel, and
nested children. CLI tool calls attach when they share the derived child
generation. IDE tool calls live in the child conversation and are joined when
that session's transcript ends with `turn_ended` (Cursor often skips
`subagentStop` for backgrounded Tasks). Missing or unreadable transcripts still
produce the Task-parented child turn from lifecycle hooks. When a child
transcript is present it backfills the first user and last assistant text; it
does not supply span timing, tool IDs, token usage, or extra model-call
boundaries unless those events were captured in the child session. When
assistant text is absent, the child output falls back to a summary.

Do not claim success from `status` alone: it validates local configuration,
not delivery. If direct Logfire access is unavailable, state that the remote
appearance still needs user verification.

## Cursor trace content

New Cursor turns export the captured interaction stream into Logfire. Each
thirdeye session is one trace with this hierarchy:

`session → invoke_agent → chat → tool`

Interaction spans (reasoning, user and assistant messages, subagent lifecycle
events, and similar) nest under the turn's `invoke_agent` span. Each chat span
carries cumulative conversation context in `gen_ai.input.messages` — the full
session history up to that call's response, not just the current turn.

thirdeye exports complete raw captured payloads on interaction spans as
structured `thirdeye.interaction.payload` attributes (user prompts, assistant
text, reasoning, and lifecycle details). Tool arguments and results export on
tool spans (`thirdeye.tool.call.payload` / `thirdeye.tool.result.payload`) and
in chat `gen_ai.input.messages`. thirdeye does not scrub or truncate this
content, and it turns off the Logfire SDK's scrubbing, so payloads arrive
exactly as captured. That includes anything sensitive an agent read or wrote,
such as API keys in a config file it edited.

Live interaction and tool spans can arrive before their turn or chat parents.
At `turn_stop`, thirdeye uploads the turn and chat spans; Logfire joins
temporarily orphaned children by trace and span ID. thirdeye never keeps OTel
spans open across hook processes.

Identical reasoning events from the same hook callback are deduplicated: when
kind, timestamp, generation ID, correlation ID, and normalized content all
match, thirdeye emits one span and records duplicate source sequences in
`thirdeye.interaction.duplicate_seqs`. Repeated reasoning with the same text at
a different timestamp or with distinct IDs remains separate spans.

Only newly captured turns receive this interaction export. Existing Logfire
traces are not retroactively updated or backfilled.

## Grok Build (`grok` CLI), Cursor Cloud, and Persistent Linux VMs

- **Grok Build (`grok` CLI)**: Register hooks with `thirdeye add --grok` (writes `$GROK_HOME/hooks/thirdeye.json`, defaulting to `~/.grok/hooks/thirdeye.json`). Turns export under agent name `grok-build` (provider inferred per model: `xai`, `anthropic`, `google`, or `openai`), carry trusted `costUsdTicks / 1e10` as `operation.cost` and `thirdeye.cost_usd`, and keep hook stdout completely empty.
- **Cursor Cloud**: Run `thirdeye cloud add --cursor` (it also writes `.cursor/environment.json`, which installs `thrdi` in the container) to scaffold project-scoped `.cursor/` hooks, and configure `THIRDEYE_LOGFIRE_TOKEN` and `THIRDEYE_OTEL_SYNC=1` (plus `THIRDEYE_CURSOR_CLOUD=1`) as Cloud Agent Runtime Secrets so headless containers export and flush spans before exit; verify `thirdeye logfire status` inside the target environment.
- **Persistent Grok Bot Linux VM**: Install `thrdi` persistently for the bot service user (e.g., `pipx install thrdi` or `uv tool install thrdi` on `PATH`), run `thirdeye add --grok` against the bot's `GROK_HOME` (default `~/.grok`), and supply a Logfire write token via `THIRDEYE_LOGFIRE_TOKEN` (with `THIRDEYE_OTEL_SYNC=1` for short-lived hook runs) or `<thirdeye_home>/config.yaml` (`THIRDEYE_HOME` or `~/.thirdeye`) so headless runs export without browser OAuth.

## Troubleshoot missing spans

Check `<thirdeye_home>/logs/usage-errors.jsonl` for recent entries whose
`phase` contains `logfire`, `otel`, or `export`. Keep tokens and unrelated
captured content out of diagnostic output. Distinguish these failure classes:

- No local session: repair or reinstall the platform tracing hooks.
- No completed turn: finish a new turn; export is triggered from captured
  turn and live-span events.
- Inactive status: install the optional package, enable export, or supply a
  token as indicated by `thirdeye logfire status`.
- Worker/export error: report the phase, exception class, and concise message,
  then address that concrete cause.
- Local export succeeds but nothing appears remotely: verify project/token
  selection and network access, then generate one fresh turn rather than
  repeatedly changing configuration.

Disable export without deleting the saved token using:

```bash
thirdeye logfire disable
```

Report what was changed, the resulting status, what was verified locally,
and whether remote delivery was actually observed.

## Logfire MCP access

The export integration writes telemetry; the Logfire MCP server lets Claude
Code, Codex, or Antigravity query it. These are separate connections with
separate authentication. When the user requests MCP setup, read
[references/mcp-server.md](references/mcp-server.md) and follow only the
section for their client and Logfire region.
