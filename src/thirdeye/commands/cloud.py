"""`thirdeye cloud`: set up capture for cloud agents, the same way for every platform."""

from __future__ import annotations

import contextlib
import json
import math
import re
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click

from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.commands.reads import _parse_when_or_die, echo_session
from thirdeye.config import Config, CursorSettings
from thirdeye.platforms.copilot import project_install as copilot_project
from thirdeye.platforms.cursor import install as cursor_install
from thirdeye.platforms.cursor.cloud.cli_helpers import enable_cloud_watch
from thirdeye.platforms.cursor.cloud.cli_helpers import watch_cmd as agents_watch_command
from thirdeye.platforms.cursor.cloud.client import CursorCloudApiError
from thirdeye.platforms.cursor.cloud.config import load_cursor_cloud_config, redact_secret_status
from thirdeye.platforms.cursor.cloud.service import (
    cloud_watch_service_status,
    uninstall_cloud_watch_service,
)
from thirdeye.platforms.cursor.cloud.state import count_synced_cloud_sessions
from thirdeye.platforms.cursor.cloud.state import read_sync_state as read_agents_sync_state
from thirdeye.platforms.cursor.cloud.sync import sync_cloud_agents
from thirdeye.platforms.grok import install as grok_install
from thirdeye.store import Store

_SERVICE_ERRORS = (ServiceError, ValueError, OSError, subprocess.SubprocessError)

# Where a cloud session's traces go.
LOGFIRE = "logfire"
OTLP = "otlp"
DESTINATIONS = (LOGFIRE, OTLP)
_SINCE_RE = re.compile(r"(\d+)([dhm])")
_SINCE_UNITS = {"d": "days", "h": "hours", "m": "minutes"}


def _saved_destination(config: Config) -> str | None:
    """Where this machine's own traces go, when that is one kind of place."""
    logfire = config.persisted_logfire_settings()
    has_otlp = any(endpoint.endpoint for endpoint in config.persisted_otel_endpoints().values())
    if bool(logfire.token) == has_otlp:
        return None
    return LOGFIRE if logfire.token else OTLP


def _parse_since(ctx: click.Context, param: click.Parameter, value: str | None) -> timedelta | None:
    if value is None:
        return None
    match = _SINCE_RE.fullmatch(value)
    if match:
        with contextlib.suppress(OverflowError):
            duration = timedelta(**{_SINCE_UNITS[match[2]]: int(match[1])})
            # Also reject a duration that reaches back past the first date.
            datetime.now(UTC) - duration
            return duration
    raise click.BadParameter("use a number of days, hours or minutes, such as 7d, 12h or 30m")


# -- repository hooks ---------------------------------------------------------


def _write_agent_environment(hooks: cursor_install.CursorProjectHooks) -> None:
    """Cursor and Grok Build both install from ``.cursor/environment.json``."""
    hooks._update_environment()
    click.echo(f"  Wrote {hooks.environment_file}")


def _echo_environment_kept(hooks: cursor_install.CursorProjectHooks) -> None:
    if hooks.environment_file.is_file():
        click.echo(f"  {hooks.environment_file} is left untouched")


def _cursor_add(repo: Path, with_install: bool) -> None:
    hooks = cursor_install.CursorProjectHooks(repo)
    try:
        cursor_install._load_strict(hooks.hooks_file)
        summary = hooks.install()
        click.echo(f"  Wrote {summary['hooks_file']}")
        click.echo(f"  Wrote {summary['shim_file']}")
        if with_install:
            _write_agent_environment(hooks)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


def _cursor_remove(repo: Path) -> None:
    hooks = cursor_install.CursorProjectHooks(repo)
    try:
        if hooks.hooks_file.exists():
            cursor_install._load_strict(hooks.hooks_file)
        hooks.uninstall()
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Removed the Cursor hooks from {repo}")
    _echo_environment_kept(hooks)


def _cursor_hooks(repo: Path) -> dict[str, Any]:
    try:
        return {"installed": cursor_install.CursorProjectHooks(repo).is_installed()}
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


def _grok_add(repo: Path, with_install: bool) -> None:
    hooks = grok_install.GrokProjectHooks(repo)
    try:
        hooks.validate()
        summary = hooks.install()
        click.echo(f"  Wrote {summary['hooks_file']}")
        click.echo(f"  Wrote {summary['shim_file']}")
        if with_install:
            _write_agent_environment(cursor_install.CursorProjectHooks(repo))
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


def _grok_remove(repo: Path) -> None:
    hooks = grok_install.GrokProjectHooks(repo)
    try:
        hooks.validate()
        hooks.uninstall()
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Removed the Grok Build hooks from {repo}")
    _echo_environment_kept(cursor_install.CursorProjectHooks(repo))


def _grok_hooks(repo: Path) -> dict[str, Any]:
    try:
        return {"installed": grok_install.GrokProjectHooks(repo).is_installed()}
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc


def _copilot_add(repo: Path, with_install: bool) -> None:
    try:
        result = copilot_project.install_project_hooks(repo, with_workflow=with_install)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Wrote {result['hooks_path']}")
    click.echo(f"  Wrote {result['shim_path']}")
    if result["workflow_written"]:
        click.echo(f"  Wrote {result['workflow_path']}")
    elif result["workflow_skipped_reason"]:
        click.echo(
            f"  Left {result['workflow_path']} as it is: it is not managed by thirdeye. "
            "Add a step to it that runs `uv tool install thrdi`."
        )


def _copilot_remove(repo: Path) -> None:
    try:
        copilot_project.uninstall_project_hooks(repo)
    except (ValueError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Removed the Copilot hooks from {repo}")


def _copilot_hooks(repo: Path) -> dict[str, Any]:
    status = copilot_project.project_hooks_status(repo)
    return {"installed": status["installed"], "workflow": status["workflow_managed"]}


# -- what installs thirdeye in the cloud environment --------------------------


def _agents_setup() -> tuple[str, str]:
    document = {"install": cursor_install._ENVIRONMENT_INSTALL_CMD}
    return json.dumps(document, indent=2) + "\n", (
        "Save this as .cursor/environment.json in the repository; Cursor and Grok Build cloud\n"
        "agents run its install command when they build the environment.\n"
        "`thirdeye cloud add --cursor` writes it for you and keeps an install command you have."
    )


def _copilot_setup() -> tuple[str, str]:
    return copilot_project._WORKFLOW_YAML, (
        "Save this as .github/workflows/copilot-setup-steps.yml in the repository; the Copilot\n"
        "coding agent runs it before it starts.\n"
        "`thirdeye cloud add --copilot` writes it for you."
    )


# -- watchers -----------------------------------------------------------------


def _service(status: ServiceStatus) -> dict[str, Any]:
    return {
        "backend": status.backend,
        "installed": status.installed,
        "running": status.running,
        "pid": status.pid,
        "log_path": str(status.log_path) if status.log_path else None,
        "detail": status.detail,
    }


def _echo_started(status: ServiceStatus) -> None:
    click.echo(f"  Watcher started ({status.backend})")
    if status.log_path:
        click.echo(f"  Watcher log: {status.log_path}")
    if status.detail:
        click.echo(f"  {status.detail}")


def _agents_credential(config: Config) -> bool:
    return bool(redact_secret_status(load_cursor_cloud_config(config))["has_api_key"])


def _agents_sync(config: Config, since: timedelta | None) -> None:
    start = None if since is None else datetime.now(UTC) - since
    try:
        found = sync_cloud_agents(config, since=start)
    except (ValueError, CursorCloudApiError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"  {found.agents_seen} agents, {found.runs_seen} runs: {found.runs_synced} synced, "
        f"{found.runs_skipped} skipped, {found.runs_active} active, {found.runs_errored} errored"
    )


_AGENTS_INTERVAL_S = 5.0
_AGENTS_MIN_INTERVAL_S = 0.1


def _agents_watch(ctx: click.Context, interval: float | None, service: bool) -> None:
    if interval is None:
        interval = _AGENTS_INTERVAL_S
    if not math.isfinite(interval) or interval < _AGENTS_MIN_INTERVAL_S:
        raise click.BadParameter(
            f"must be a finite number of at least {_AGENTS_MIN_INTERVAL_S:g} seconds",
            param_hint="--interval",
        )
    ctx.invoke(
        agents_watch_command,
        interval=interval,
        agent_id=None,
        no_export=False,
        no_usage=False,
        service=service,
    )


def _agents_start(config: Config) -> None:
    try:
        current = cloud_watch_service_status(config)
        if current.installed and current.running:
            click.echo(f"  Watcher already running ({current.backend})")
            return
        _, started = enable_cloud_watch(config, interactive=True)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    _echo_started(started)


def _agents_stop(config: Config, clear: bool) -> None:
    try:
        uninstall_cloud_watch_service(config)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("  Watcher stopped and removed")
    if clear:
        config.write_cursor_settings(CursorSettings())
        click.echo("  Removed the saved Cloud API keys")


def _agents_watcher(config: Config) -> dict[str, Any]:
    try:
        service = cloud_watch_service_status(config)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    state = read_agents_sync_state(config.root)
    return {
        "service": _service(service),
        "credential": _agents_credential(config),
        "sessions": count_synced_cloud_sessions(config.root),
        "sync": {"last_run": state["last_sync_ts"], "watermark": state["high_water_ts"]},
    }


@dataclass(frozen=True)
class _Watcher:
    credential: str
    start: Callable[[Config], None]
    stop: Callable[[Config, bool], None]
    status: Callable[[Config], dict[str, Any]]
    has_credential: Callable[[Config], bool]
    sync: Callable[[Config, timedelta | None], None]
    watch: Callable[[click.Context, float | None, bool], None]


# Cursor and Grok Build cloud agents are read through one API, by one watcher.
_WATCHERS = {
    "agents": _Watcher(
        "Cloud API key",
        _agents_start,
        _agents_stop,
        _agents_watcher,
        _agents_credential,
        _agents_sync,
        _agents_watch,
    ),
}


# What a cloud environment needs so that its sessions' traces are sent, by destination.
_EXPORT = {
    LOGFIRE: ["THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>"],
    OTLP: [
        "THIRDEYE_OTEL_ENDPOINT=<OTLP/HTTP URL>",
        "THIRDEYE_OTEL_HEADERS=<name=value,...>  (optional, the endpoint's credentials)",
        "THIRDEYE_OTEL_CONTENT=full  (optional, to send prompts and output too)",
    ],
}


@dataclass(frozen=True)
class _Platform:
    label: str
    watcher: str | None
    add: Callable[[Path, bool], None]
    remove: Callable[[Path], None]
    hooks: Callable[[Path], dict[str, Any]]
    setup: Callable[[], tuple[str, str]]
    # Where the settings are, then the lines to set; ``{prefix}`` goes before a variable.
    where: str
    prefix: str = ""
    after: tuple[str, ...] = ()

    def environment(self, destination: str | None) -> str:
        if destination is None:
            lines = [*_EXPORT[LOGFIRE], "or, for another OTLP endpoint:", *_EXPORT[OTLP]]
        else:
            lines = _EXPORT[destination]
        named = [self.prefix + line if line.startswith("THIRDEYE_") else line for line in lines]
        return "\n".join([self.where, *(f"  {line}" for line in [*named, *self.after])])


_PLATFORMS = {
    "cursor": _Platform(
        "Cursor",
        "agents",
        _cursor_add,
        _cursor_remove,
        _cursor_hooks,
        _agents_setup,
        "Cursor (Cloud Agent settings, Runtime Secrets)",
        after=(
            "THIRDEYE_OTEL_SYNC=1",
            "THIRDEYE_CURSOR_CLOUD=1",
            "THIRDEYE_CURSOR_ADMIN_API_KEY=<Admin API key>  (optional, for usage)",
        ),
    ),
    "grok": _Platform(
        "Grok Build",
        "agents",
        _grok_add,
        _grok_remove,
        _grok_hooks,
        _agents_setup,
        "Grok Build (Cloud Agent settings, Runtime Secrets)",
        after=("THIRDEYE_OTEL_SYNC=1", "THIRDEYE_GROK_CLOUD=1"),
    ),
    "copilot": _Platform(
        "Copilot",
        None,
        _copilot_add,
        _copilot_remove,
        _copilot_hooks,
        _copilot_setup,
        "Copilot (repository settings, Environments, copilot)",
        prefix="Secret ",
    ),
}


# -- commands -----------------------------------------------------------------


def _platform_flags(fn: Callable[..., Any]) -> Callable[..., Any]:
    for name in reversed(_PLATFORMS):
        fn = click.option(f"--{name}", is_flag=True, help=f"{_PLATFORMS[name].label}.")(fn)
    return fn


_dir_option = click.option(
    "--dir",
    "project_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Repository to act on. Defaults to the current directory.",
)


def _chosen(flags: dict[str, bool], *, default_all: bool = False) -> list[str]:
    names = [name for name in _PLATFORMS if flags.get(name)]
    if names or default_all:
        return names or list(_PLATFORMS)
    raise click.UsageError("Pick a platform: " + ", ".join(f"--{name}" for name in _PLATFORMS))


def _watchers(names: list[str]) -> list[tuple[str, str]]:
    """Each watcher the platforms use, once, with the labels of the platforms it serves."""
    found: dict[str, list[str]] = {}
    for name in names:
        key = _PLATFORMS[name].watcher
        if key is not None:
            found.setdefault(key, []).append(_PLATFORMS[name].label)
    return [(key, " and ".join(labels)) for key, labels in found.items()]


def environment_notes(
    names: list[str], *, hooks: bool = True, destination: str | None = None
) -> str:
    """What to set in each platform's cloud environment, which thirdeye cannot set itself.

    Without a ``destination``, both ways to send traces are shown.
    """
    start = "Commit the new files, then set these" if hooks else "Set these"
    lines = [f"{start} in each cloud environment:"]
    lines += [_PLATFORMS[name].environment(destination) for name in names]
    return "\n".join(lines)


class _Steps:
    """Runs each step, so that one platform's failure does not stop the others."""

    def __init__(self) -> None:
        self.failed = False

    def run(self, step: Callable[..., None], *args: Any) -> None:
        try:
            step(*args)
        except click.ClickException as exc:
            self.failed = True
            click.echo(f"  Error: {exc.format_message()}", err=True)

    def finish(self) -> None:
        if self.failed:
            raise click.exceptions.Exit(1)


@click.group(name="cloud", help="Capture cloud agent sessions: repository hooks and watchers.")
def cloud_group() -> None:
    pass


@cloud_group.command("add", help="Add a platform's hooks to a repository and start its watcher.")
@_platform_flags
@_dir_option
@click.option("--no-hooks", is_flag=True, help="Only start the watchers.")
@click.option("--no-watcher", is_flag=True, help="Only write the repository hooks.")
@click.option(
    "--no-install",
    is_flag=True,
    help="Do not write the file that installs thirdeye in the cloud VM "
    "(.cursor/environment.json, .github/workflows/copilot-setup-steps.yml).",
)
@click.option(
    "--destination",
    type=click.Choice(DESTINATIONS),
    help="Where cloud sessions send traces: Logfire, or another OTLP endpoint. "
    "Without it, the notes follow your saved export settings, or show both.",
)
def add(
    project_dir: Path | None,
    destination: str | None,
    no_hooks: bool,
    no_watcher: bool,
    no_install: bool,
    **flags: bool,
) -> None:
    names = _chosen(flags)
    if no_hooks and no_watcher:
        raise click.UsageError("--no-hooks and --no-watcher leave nothing to do")
    repo = project_dir or Path.cwd()
    steps = _Steps()
    # Hooks first: a credential prompt that is cancelled then loses nothing.
    if not no_hooks:
        for name in names:
            click.echo(f"{_PLATFORMS[name].label} hooks")
            steps.run(_PLATFORMS[name].add, repo, not no_install)
    config = Config.load()
    if not no_watcher:
        for key, labels in _watchers(names):
            click.echo(f"{labels} watcher")
            steps.run(_WATCHERS[key].start, config)
    click.echo()
    destination = destination or _saved_destination(config)
    click.echo(environment_notes(names, hooks=not no_hooks, destination=destination))
    steps.finish()


@cloud_group.command("remove", help="Remove a platform's hooks from a repository.")
@_platform_flags
@_dir_option
@click.option("--watcher", is_flag=True, help="Also stop and remove the platform's watcher.")
@click.option("--no-hooks", is_flag=True, help="With --watcher, leave the repository hooks.")
@click.option(
    "--clear-credentials",
    is_flag=True,
    help="With --watcher, also remove the credentials saved for it.",
)
def remove(
    project_dir: Path | None,
    watcher: bool,
    no_hooks: bool,
    clear_credentials: bool,
    **flags: bool,
) -> None:
    names = _chosen(flags)
    if clear_credentials and not watcher:
        raise click.UsageError("--clear-credentials needs --watcher")
    if no_hooks and not watcher:
        raise click.UsageError("--no-hooks without --watcher leaves nothing to do")
    repo = project_dir or Path.cwd()
    steps = _Steps()
    if not no_hooks:
        for name in names:
            click.echo(f"{_PLATFORMS[name].label} hooks")
            steps.run(_PLATFORMS[name].remove, repo)
    if watcher:
        config = Config.load()
        for key, labels in _watchers(names):
            click.echo(f"{labels} watcher")
            steps.run(_WATCHERS[key].stop, config, clear_credentials)
    steps.finish()


def _watcher_line(service: dict[str, Any]) -> str:
    if not service["installed"]:
        return "not installed"
    return f"{'running' if service['running'] else 'stopped'} ({service['backend']})"


def _echo_status(name: str, report: dict[str, Any], repo: Path) -> None:
    click.echo(_PLATFORMS[name].label)
    hooks = report["hooks"]
    line = "installed" if hooks["installed"] else "not installed"
    click.echo(f"  hooks        : {line} in {repo}")
    watcher = report["watcher"]
    if watcher is None:
        click.echo("  watcher      : none needed")
        return
    credential = _WATCHERS[_PLATFORMS[name].watcher or ""].credential
    click.echo(f"  watcher      : {_watcher_line(watcher['service'])}")
    click.echo(f"  credential   : {credential} {'saved' if watcher['credential'] else 'missing'}")
    if "sessions" in watcher:
        click.echo(f"  sessions     : {watcher['sessions']}")
    sync = watcher["sync"]
    click.echo(f"  last sync    : {sync['last_run'] or 'never'}")
    click.echo(f"  synced up to : {sync['watermark'] or 'never'}")


@cloud_group.command("status", help="Show each platform's hooks, watcher and sync state.")
@_platform_flags
@_dir_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON.")
def status(project_dir: Path | None, as_json: bool, **flags: bool) -> None:
    names = _chosen(flags, default_all=True)
    repo = project_dir or Path.cwd()
    config = Config.load()
    watchers: dict[str, dict[str, Any]] = {}
    platforms: dict[str, dict[str, Any]] = {}
    for name in names:
        platform = _PLATFORMS[name]
        key = platform.watcher
        if key is not None and key not in watchers:
            watchers[key] = _WATCHERS[key].status(config)
        platforms[name] = {
            "hooks": platform.hooks(repo),
            "watcher": watchers[key] if key is not None else None,
        }
    if as_json:
        click.echo(json.dumps({"dir": str(repo), "platforms": platforms}, indent=2))
        return
    for name, report in platforms.items():
        _echo_status(name, report, repo)


@cloud_group.command("sync", help="Pull cloud sessions into the local store once.")
@_platform_flags
@click.option(
    "--since",
    callback=_parse_since,
    help="Fetch from this long ago, such as 7d, 12h or 30m, instead of continuing.",
)
def sync(since: timedelta | None, **flags: bool) -> None:
    named = any(flags.values())
    names = _chosen(flags, default_all=True)
    config = Config.load()
    targets = _watchers(names)
    if not named:
        # With no platform named, pull whatever has been set up.
        targets = [target for target in targets if _WATCHERS[target[0]].has_credential(config)]
        if not targets:
            raise click.ClickException(
                "no cloud credentials are saved; run `thirdeye cloud add` first"
            )
    elif "copilot" in names:
        click.echo("Copilot\n  Nothing to pull: Copilot cloud runs are not copied to this machine")
    steps = _Steps()
    for key, labels in targets:
        click.echo(labels)
        steps.run(_WATCHERS[key].sync, config, since)
    steps.finish()


@cloud_group.command("list", help="List the cloud sessions in the local store.")
@_platform_flags
@click.option("--since", default=None, help="Include sessions active at/after this time.")
@click.option("--until", default=None, help="Include sessions active at/before this time.")
@click.option("--json", "json_mode", is_flag=True, help="JSON-per-line output (default).")
@click.option("--tree", is_flag=True, help="Human-readable tree output.")
def list_cloud(
    since: str | None, until: str | None, json_mode: bool, tree: bool, **flags: bool
) -> None:
    names = _chosen(flags, default_all=True)
    sessions = Store(Config.load()).list_sessions(
        tags={"cloud"},
        since=_parse_when_or_die(since, "--since"),
        until=_parse_when_or_die(until, "--until"),
    )
    for meta in sessions:
        if meta.platform in names:
            echo_session(meta, tree=tree)


@cloud_group.command("watch", help="Pull a platform's cloud sessions on an interval until stopped.")
@_platform_flags
@click.option("--interval", type=float, help="Seconds between passes.")
@click.option("--service", is_flag=True, help="Run quietly, as the background service does.")
@click.pass_context
def watch(ctx: click.Context, interval: float | None, service: bool, **flags: bool) -> None:
    targets = _watchers(_chosen(flags))
    if not targets:
        raise click.ClickException(
            "Copilot cloud runs are not copied to this machine, so there is nothing to watch"
        )
    # Cursor and Grok Build share the one watcher there is.
    [(key, _)] = targets
    _WATCHERS[key].watch(ctx, interval, service)


@cloud_group.command(
    "setup", help="Print what installs thirdeye in a platform's cloud environment."
)
@_platform_flags
def setup(**flags: bool) -> None:
    renderers = list(dict.fromkeys(_PLATFORMS[name].setup for name in _chosen(flags)))
    if len(renderers) > 1:
        raise click.UsageError("setup prints one platform's file at a time")
    text, notes = renderers[0]()
    # Only the file goes to stdout, so it can be piped to a file or the clipboard.
    click.echo(text, nl=False)
    click.echo(notes, err=True)
