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

`thirdeye setup` offers steps 1 and 3. The commands are:

### 1. Add the hooks to a repository

```bash
thirdeye claude cloud init
```

Commit the files it writes:

| File | Purpose |
| :--- | :--- |
| `.claude/settings.json` | Registers the hooks. |
| `.claude/hooks/thirdeye_hook.sh` | Runs thirdeye, installing it in a cloud VM. |
| `.claude/hooks/.gitattributes` | Keeps the script's line endings. |

Existing entries in `.claude/settings.json` are kept. On a machine that already
has `thirdeye add --claude`, the repository hooks stand down, so a local session
is recorded once.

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

### 3. Start the watcher

```bash
thirdeye claude cloud enable                # asks for a Logfire read token
thirdeye claude cloud enable --owner NAME   # pull only that owner's sessions
```

The read token is a separate token for the same project. It is saved in
`~/.thirdeye/config.yaml`. The watcher runs as a `launchd` agent on macOS, a
`systemd --user` service on Linux, and a Task Scheduler entry on Windows.

### 4. Check it

```bash
thirdeye claude cloud status
```

Then start a new cloud session, let it finish a turn, and look for it:

```bash
thirdeye list --tag cloud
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

Steps 2 and 3 above still apply. To confirm the script works by itself, start a
session in a repository that does not have the repository hooks.

`--package` chooses what the VM installs, for a version that is not on PyPI:

```bash
thirdeye claude cloud setup-script --package "thrdi @ git+https://github.com/duncankmckinnon/thirdeye.git@main"
```

The host it downloads from must be allowed in the environment's network access.

## Commands

| Command | Does |
| :--- | :--- |
| `thirdeye claude cloud init` | Add the hooks to a repository. |
| `thirdeye claude cloud remove` | Remove them. |
| `thirdeye claude cloud enable` | Save a read token and start the watcher. |
| `thirdeye claude cloud disable` | Stop and remove the watcher. |
| `thirdeye claude cloud status` | Show hooks, watcher, and sync state. |
| `thirdeye claude cloud sync` | Pull cloud sessions once. |
| `thirdeye claude cloud watch` | Pull on an interval in the foreground. |
| `thirdeye claude cloud setup-script` | Print the environment setup script. |

- `init`, `remove`, and `status` take `--dir` for a repository other than the
  current directory.
- `enable` and `watch` take `--interval` in seconds (default 30, minimum 5).
- `sync` and `watch` take `--owner NAME` or `--all-owners`; without either they
  use the owner given to `enable`.
- `sync --since 7d` fetches from that long ago instead of continuing from the
  last pass.
- `disable --clear-token` also removes the saved read token. Run it before
  `enable` to replace a token.

## What is covered

- Repository hooks cover single-repo cloud sessions, which are the ones that
  read a repository's hooks.
- Events and token usage arrive as they do for local sessions.
- Each session keeps a link back to its page on claude.ai.

## When a session does not arrive

1. `thirdeye claude cloud status` shows whether the hooks, read token, and
   watcher are in place, and the last error from a sync.
2. `thirdeye claude cloud sync --since 1h` pulls once and prints what it found.
3. Check that the hook files are on the branch the session checked out.
4. Check the variable names and the allowed Logfire host in the environment.
5. `~/.thirdeye/logs/usage-errors.jsonl` holds recent capture and export errors.

An agent can run this setup with you through the bundled
`thirdeye-cloud-setup` skill (`thirdeye skills add`).
