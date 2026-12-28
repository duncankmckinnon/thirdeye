---
name: thirdeye-cloud-setup
description: Use when a user wants agent sessions that run in the cloud, not on their machine, captured by thirdeye — Cursor or Grok Build Cloud Agents, GitHub Copilot coding agent, or an agent on a headless or remote VM — or when such sessions are missing from the local store. Not for local tracing (`thirdeye add`) or for Logfire export of local sessions (`thirdeye-logfire`).
---

# Set up thirdeye capture for cloud agents

A cloud agent runs on a machine thirdeye is not installed on. Every setup has
the same three parts, and it is not done until all three are in place and one
real session has come through:

1. **Capture in the cloud** — hooks the cloud agent will run, plus thirdeye
   installed there.
2. **A way out** — credentials and network access in the cloud provider's
   settings. Only the user can enter these.
3. **Arrival on this machine** — a background watcher, where the platform has one.

## Rules for every platform

- Inspect before changing: run `thirdeye cloud status` first.
- `thirdeye cloud add --<platform>` does parts 1 and 3 for each platform named,
  and prints the names for part 2.
- The tables below name the Logfire secret. For any other OpenTelemetry
  endpoint, run `cloud add` with `--destination otlp`; it then prints
  `THIRDEYE_OTEL_ENDPOINT` and `THIRDEYE_OTEL_HEADERS` in place of
  `THIRDEYE_LOGFIRE_TOKEN`, and the host to allow is that endpoint's.
- Never ask for a token in chat, put one in a command argument (the `--api-key`
  option included), print one, or commit one. Cloud-side
  secrets are typed by the user into the provider's settings page.
- `thirdeye cloud add` asks for a missing token at a hidden prompt, which your
  shell cannot answer. Run it with `--no-watcher` to write the hooks yourself,
  and give the user the `--no-hooks` command to run in their own terminal.
- If the user pastes a token into the chat, do not use it. Tell them it is now
  in the transcript, and to revoke it and create a new one.
- You cannot edit a cloud provider's settings. Hand those steps to the user as
  one numbered list with the exact names below, then wait for them to confirm.
- Scaffolded files only work once they are committed and on the branch the
  cloud agent checks out. Show the user the files; commit or push only if they
  ask.
- Use the variable names below exactly. Do not guess others.

## Pick the platform

| The sessions run in | Section |
| :--- | :--- |
| Cursor Cloud Agents, Grok Build Cloud Agents | Cursor and Grok Build |
| GitHub Copilot coding agent | Copilot |
| Any agent CLI on a VM, container, or CI runner you control | Headless VM |

If the user names more than one, do them one at a time.

Claude Code cloud sessions (claude.ai/code, `claude --remote`) are not captured.
thirdeye traces Claude Code on the user's own machine with `thirdeye add --claude`.

## Cursor and Grok Build

Every `thirdeye grok ...` command also exists as `thirdeye cursor ...`.

**1. Capture:** `thirdeye cloud add --cursor --grok` at the repo root (either
flag alone covers one of them).
Commit the `.grok/hooks/` and `.cursor/` files it writes, including
`.cursor/environment.json`, which installs thirdeye in the VM.

**2. Way out — user adds these as Cloud Agent Runtime Secrets:**

| Secret | Value |
| :--- | :--- |
| `THIRDEYE_LOGFIRE_TOKEN` | A Logfire write token |
| `THIRDEYE_OTEL_SYNC` | `1` |
| `THIRDEYE_GROK_CLOUD` | `1` |
| `THIRDEYE_CURSOR_CLOUD` | `1` |

If the agent's outbound network is restricted, the Logfire host must be allowed.

**3. Arrival:** the same `thirdeye cloud add` prompts for a Cloud API key (and an
optional Admin API key for usage and cost) and starts the watcher, which pulls
runs over the provider's API. This part works without the in-VM hooks and
without Logfire; the hooks add detail the API does not carry.

**Check:** `thirdeye cloud status --cursor --grok`; `thirdeye cloud sync --grok` pulls once.

## Copilot

**1. Capture:** `thirdeye cloud add --copilot` at the repo root.
Commit `.github/hooks/thirdeye.json`, `.github/hooks/thirdeye_hook.sh` and
`.github/workflows/copilot-setup-steps.yml`. If the repo already has its own
`copilot-setup-steps.yml`, thirdeye leaves it alone; show the user the conflict
and the install step to add to it.

**2. Way out — user adds these to the repository's Copilot agent environment:**
`THIRDEYE_LOGFIRE_TOKEN` (a Logfire write token) as a secret, and allows the
Logfire host if the agent's firewall is on.

**3. Arrival:** there is no watcher that brings these runs to the local store;
they are read in Logfire. `thirdeye copilot enable` is for Copilot sessions on
this machine.

**Check:** the run's trace appears in the Logfire project.

## Headless VM

For an agent CLI on a machine the user controls, install thirdeye there as the
user that runs the agent and use the normal local setup:

```bash
uv tool install thrdi
thirdeye add --<platform>
```

Supply `THIRDEYE_LOGFIRE_TOKEN` and `THIRDEYE_OTEL_SYNC=1` in that user's
service environment. Sessions are stored on the VM and exported to Logfire;
nothing copies them to another machine.

## Verify with a real session

Status commands show configuration, not delivery. To finish:

1. Ask the user to start a **new** cloud session after the setup and send a
   prompt containing a marker you choose, such as `THIRDEYE-CHECK-7`.
2. When they say it has finished a turn, wait a minute, then run
   `thirdeye search "THIRDEYE-CHECK-7" --tag cloud` and `thirdeye list --tag cloud`.
   The tag keeps this setup conversation, which also contains the marker, out
   of the result.
3. Report which of the three parts you confirmed and which you could not. Say
   "set up, not yet confirmed" until the marker session is in the local store
   (or, for Copilot, in Logfire).

When the marker does not arrive, check in this order: the scaffolded files are
on the branch the session used; the secrets are named exactly as above; the
Logfire host is allowed; the watcher is running; then
`<thirdeye_home>/logs/usage-errors.jsonl` for recent entries
(`<thirdeye_home>` is `$THIRDEYE_HOME`, or `~/.thirdeye`).
