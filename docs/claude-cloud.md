# Claude Code cloud sessions

Claude Code can run a session on a cloud VM instead of your machine: Claude Code
on the web, `claude --remote`, and cloud sessions started from the desktop app.
thirdeye captures those sessions inside the VM and brings a copy to your local
store, where they sit beside your local sessions, tagged `cloud`.

## How it works

1. **Capture in the VM.** Hooks run thirdeye inside the cloud VM, which records
   events there the same way it does locally.
2. **Out through Logfire.** When a turn ends, the hook sends that turn's raw
   events and token usage to your [Pydantic Logfire](https://logfire.pydantic.dev)
   project. Turn traces are exported from the VM too, as they are for local
   sessions.
3. **Arrival on your machine.** A background watcher reads new records from
   Logfire every 30 seconds and appends them to the local store.

The local copy needs Logfire, because the watcher reads the records back from
it. Traces can also go to any [OpenTelemetry endpoint](otel.md#environment-variables)
set in the VM, with or without Logfire, but an endpoint alone gives no local
copy.

## Set up

### 1. Add the hooks and start the watcher

Run this at the top of the repository:

```bash
thirdeye cloud add --claude                # asks for a Logfire read token
thirdeye cloud add --claude --owner NAME   # pull only that owner's sessions
```

`thirdeye setup` offers the same step. It writes three files; commit them:

| File | Purpose |
| :--- | :--- |
| `.claude/settings.json` | Registers the hooks. |
| `.claude/hooks/thirdeye_hook.sh` | Runs thirdeye, installing it in a cloud VM. |
| `.claude/hooks/.gitattributes` | Keeps the script's line endings. |

Existing entries in `.claude/settings.json` are kept. On a machine that already
has `thirdeye add --claude`, the repository hooks stand down, so a local session
is recorded once.

It then starts the watcher that copies sessions to this machine. The read token
is a separate token for the same Logfire project, saved in
`~/.thirdeye/config.yaml`. The watcher runs as a `launchd` agent on macOS, a
`systemd --user` service on Linux, and a Task Scheduler entry on Windows. In
further repositories the watcher is already running, so the command only writes
the hooks.

### 2. Configure the cloud environment

In the environment's settings at claude.ai/code:

| Setting | Value |
| :--- | :--- |
| Network access | Your region's Logfire host. |
| `THIRDEYE_LOGFIRE_TOKEN` | A Logfire **write** token. |
| `THIRDEYE_CLOUD_OWNER` | Optional: your name. |

The Logfire hosts are `logfire-us.pydantic.dev` and `logfire-eu.pydantic.dev`.
Keep package managers allowed, since the VM installs thirdeye from PyPI.

Everyone who can use the environment can read its variables, so use a write-only
token there. Set `THIRDEYE_CLOUD_OWNER` when several people send to one Logfire
project and each wants only their own sessions.

### 3. Check it

```bash
thirdeye cloud status --claude
```

Then start a new cloud session, let it finish a turn, and look for it:

```bash
thirdeye cloud list --claude --tree
```

## A whole environment at once

Repository hooks cover one repository at a time. To cover every repository that
uses a cloud environment, paste a setup script into the environment's **Setup
script** field:

```bash
thirdeye claude cloud setup-script
```

The script goes to standard output, so it can be piped to the clipboard. It
installs thirdeye in the VM and adds the hooks there, and nothing is committed to
the repositories. A repository that also has the repository hooks is still
recorded once.

Step 2 above still applies. Start the watcher without writing repository hooks:

```bash
thirdeye cloud add --claude --no-hooks
```

To confirm the script works by itself, start a session in a repository that does
not have the repository hooks.

`--package` chooses what the VM installs, for a version that is not on PyPI:

```bash
thirdeye claude cloud setup-script --package "thrdi @ git+https://github.com/duncankmckinnon/thirdeye.git@main"
```

The host it downloads from must be allowed in the environment's network access.

## Commands

| Command | Does |
| :--- | :--- |
| `thirdeye cloud add --claude` | Add the hooks and start the watcher. |
| `thirdeye cloud remove --claude` | Remove the hooks. |
| `thirdeye cloud status --claude` | Show hooks, watcher, and sync state. |
| `thirdeye cloud sync --claude` | Pull cloud sessions once. |
| `thirdeye cloud list --claude` | List the cloud sessions stored locally. |
| `thirdeye claude cloud watch` | Pull on an interval in the foreground. |
| `thirdeye claude cloud setup-script` | Print the environment setup script. |

- Every `thirdeye cloud` command takes other platform flags (`--cursor`,
  `--grok`, `--copilot`) alongside `--claude`. `status`, `sync`, and `list`
  cover every platform when none is named.
- `add`, `remove`, and `status` take `--dir` for a repository other than the
  current directory.
- `add --no-watcher` only writes the hooks; `add --no-hooks` only starts the
  watcher.
- `add --owner NAME` sets the owner filter and `add --all-owners` clears it.
- `remove --watcher` also stops the watcher, and `--clear-credentials` removes
  the saved read token with it. `remove --watcher --no-hooks` leaves the
  repository alone. To replace a token, clear it and run `add` again.
- `sync` and `watch` take `--owner NAME` or `--all-owners`; without either they
  use the owner given to `add`.
- `sync --since 7d` fetches from that long ago instead of continuing from the
  last pass.
- `watch` takes `--interval` in seconds (default 30, minimum 5).

## What is covered

- Repository hooks cover single-repo cloud sessions, which are the ones that
  read a repository's hooks.
- Events and token usage arrive as they do for local sessions.
- Each session keeps a link back to its page on claude.ai.

## When a session does not arrive

1. `thirdeye cloud status --claude` shows whether the hooks, read token, and
   watcher are in place, and the last error from a sync.
2. `thirdeye cloud sync --claude --since 1h` pulls once and prints what it found.
3. Check that the hook files are on the branch the session checked out.
4. Check the variable names and the allowed Logfire host in the environment.
5. `~/.thirdeye/logs/usage-errors.jsonl` holds recent capture and export errors.

An agent can run this setup with you through the bundled
`thirdeye-cloud-setup` skill (`thirdeye skills add`).
