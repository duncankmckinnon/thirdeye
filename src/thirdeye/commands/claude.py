"""`thirdeye claude cloud`: capture Claude Code cloud sessions."""

from __future__ import annotations

import contextlib
import json
import math
import re
import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from time import monotonic
from typing import Any

import click

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.config import Config
from thirdeye.platforms.claude.cloud_records import LogfireTransport
from thirdeye.platforms.claude.cloud_service import (
    DEFAULT_INTERVAL_S,
    MIN_INTERVAL_S,
    install_watch_service,
    uninstall_watch_service,
    watch,
    watch_service_status,
)
from thirdeye.platforms.claude.cloud_setup_script import DEFAULT_PACKAGE, render_setup_script
from thirdeye.platforms.claude.cloud_sync import (
    SyncResult,
    read_default_owner,
    read_sync_state,
    sync_once,
    write_default_owner,
)
from thirdeye.platforms.claude.project_install import (
    PROJECT_ATTRIBUTES_REL,
    PROJECT_SETTINGS_REL,
    PROJECT_SHIM_REL,
    ProjectSettingsError,
    install_project_hooks,
    project_hooks_status,
    uninstall_project_hooks,
)
from thirdeye.usage.errlog import log_capture_error

CHECKLIST = """\
Commit .claude/settings.json, .claude/hooks/thirdeye_hook.sh and .claude/hooks/.gitattributes.
In your Claude Code cloud environment settings:
  1. Network access: allow the Logfire host for your region (for example logfire-us.pydantic.dev).
  2. Environment variables: THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>
     Anyone who can use this environment can read it; use a write-only token.
  3. Optional, for shared Logfire projects: THIRDEYE_CLOUD_OWNER=<your name>
Then on this machine:  thirdeye claude cloud enable
Only single-repo cloud sessions read these hooks."""

_IGNORED_WARNING = (
    "Warning: .claude/ is ignored by git in this repository; the hooks reach a cloud session "
    "only if .claude/settings.json and the files in .claude/hooks/ are committed."
)
_SINCE_RE = re.compile(r"(\d+)([dhm])")
_SINCE_UNITS = {"d": "days", "h": "hours", "m": "minutes"}
_FAILURE_LOG_S = 3600.0

_dir_option = click.option(
    "--dir",
    "project_dir",
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Repository to act on. Defaults to the current directory.",
)


def _scrub(text: str, *tokens: str | None) -> str:
    """Remove tokens from text that came from somewhere else, such as an error."""
    for token in tokens:
        if token:
            text = text.replace(token, "********")
    return text


def _ignored_by_git(repo: Path) -> bool:
    """Whether git ignores a scaffolded file; false when that cannot be told."""
    for path in (PROJECT_SETTINGS_REL, PROJECT_SHIM_REL, PROJECT_ATTRIBUTES_REL):
        try:
            # ``-q`` accepts only one path at a time.
            result = subprocess.run(
                ["git", "check-ignore", "-q", path.as_posix()],
                cwd=repo,
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return False
        if result.returncode == 0:
            return True
    return False


def _below_git_root(directory: Path) -> bool:
    """Whether this is a subdirectory of a git work tree; false when that cannot be told."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--show-prefix"],
            cwd=directory,
            capture_output=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


def _summary(result: SyncResult) -> str:
    return (
        f"{result.sessions} sessions, {result.events} events, "
        f"{result.usage_rows} usage rows, {result.gaps} gaps"
    )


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


def _check_interval(ctx: click.Context, param: click.Parameter, value: float) -> float:
    if not math.isfinite(value) or value < MIN_INTERVAL_S:
        raise click.BadParameter(f"must be a finite number of at least {MIN_INTERVAL_S:g} seconds")
    return value


_interval_option = click.option(
    "--interval",
    type=float,
    default=DEFAULT_INTERVAL_S,
    show_default=True,
    callback=_check_interval,
    help=f"Seconds between passes, at least {MIN_INTERVAL_S:g}.",
)
_owner_option = click.option(
    "--owner",
    help="Only pull sessions sent with this THIRDEYE_CLOUD_OWNER. "
    "Defaults to the one given to enable.",
)
_all_owners_option = click.option(
    "--all-owners", is_flag=True, help="Pull every session, whatever owner enable was given."
)


def _owner_filter(config: Config, owner: str | None, all_owners: bool) -> str | None:
    if all_owners:
        if owner is not None:
            raise click.UsageError("--owner and --all-owners cannot be used together")
        return None
    return owner or read_default_owner(config)


class _PassLog:
    """Logs failed passes, leaving out repeats of one failure within an hour."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self._logged: tuple[str, str] | None = None
        self._logged_at = 0.0
        self._failing = False

    def record(self, outcome: SyncResult | Exception) -> None:
        if isinstance(outcome, Exception):
            failure = (type(outcome).__name__, str(outcome))
            now = monotonic()
            if failure == self._logged and now - self._logged_at < _FAILURE_LOG_S:
                return
            self._write(error=outcome)
            self._logged, self._logged_at, self._failing = failure, now, True
        elif self._failing:
            self._write(message="passes succeed again", level="info")
            self._failing = False

    def _write(self, **entry: Any) -> None:
        log_capture_error(
            thirdeye_home=self._root, phase="claude_cloud_watch", platform="claude", **entry
        )


@click.group(name="claude", help="Claude Code features beyond local tracing.")
def claude_group() -> None:
    pass


@claude_group.group(name="cloud", help="Capture Claude Code cloud sessions through Logfire.")
def cloud_group() -> None:
    pass


@cloud_group.command("init", help="Add thirdeye's hooks to a repository.")
@_dir_option
def init(project_dir: Path | None) -> None:
    repo = project_dir or Path.cwd()
    try:
        written = install_project_hooks(repo)
    except ProjectSettingsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Wrote {written['settings']} ({written['added']} hook events added)")
    click.echo(f"Wrote {written['shim']}")
    click.echo(f"Wrote {repo / PROJECT_ATTRIBUTES_REL}")
    if _below_git_root(repo):
        click.echo(
            f"Warning: {repo.absolute()} is not the top of its git repository; "
            "Claude Code reads hooks from the repository root.",
            err=True,
        )
    if _ignored_by_git(repo):
        click.echo(_IGNORED_WARNING, err=True)
    click.echo()
    click.echo(CHECKLIST)


_SETUP_SCRIPT_NOTES = """\
Paste the script into your Claude Code cloud environment's "Setup script" (claude.ai/code,
environment settings). In the same settings:
  1. Network access: allow the Logfire host for your region (for example logfire-us.pydantic.dev).
  2. Environment variables: THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>
Then on this machine:  thirdeye claude cloud enable"""


@cloud_group.command(
    "setup-script",
    help="Print a setup script that captures every session in a cloud environment.",
)
@click.option(
    "--package",
    default=DEFAULT_PACKAGE,
    show_default=True,
    help="What to install in the VM: a pip requirement or URL.",
)
def setup_script(package: str) -> None:
    try:
        script = render_setup_script(package)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--package") from exc
    # Only the script goes to stdout, so it can be piped to a file or the clipboard.
    click.echo(script, nl=False)
    click.echo(_SETUP_SCRIPT_NOTES, err=True)


@cloud_group.command("remove", help="Remove thirdeye's hooks from a repository.")
@_dir_option
def remove(project_dir: Path | None) -> None:
    try:
        result = uninstall_project_hooks(project_dir or Path.cwd())
    except ProjectSettingsError as exc:
        raise click.ClickException(str(exc)) from exc
    shim = "shim removed" if result["shim_removed"] else "no shim to remove"
    click.echo(f"Removed {result['removed']} hook entries; {shim}")


def enable_cloud_capture(
    config: Config,
    token: str,
    *,
    owner: str | None = None,
    interval: float = DEFAULT_INTERVAL_S,
) -> ServiceStatus:
    """Save the read token, check it against Logfire and start the watcher."""
    persisted = config.persisted_logfire_settings()
    # The result holds the saved settings, without environment overrides, so
    # the check below uses the token the watcher will use.
    config = config.write_logfire_settings(replace(persisted, read_token=token))
    try:
        # Nothing has arrived since now, so this is one query. ``limit`` would
        # only set the page size.
        LogfireTransport(config).fetch(after=datetime.now(UTC))
    except Exception as exc:
        raise click.ClickException(
            f"could not query Logfire: {_scrub(str(exc), token)}. The watcher was not installed."
        ) from None
    try:
        write_default_owner(config, owner)
    except LockTimeout:
        raise click.ClickException(
            "another sync is running; try again shortly. The watcher was not installed."
        ) from None
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc
    try:
        return install_watch_service(config, interval=interval, owner=owner)
    except (ServiceError, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException(_scrub(str(exc), token)) from exc


@cloud_group.command("enable", help="Save a read token and start the background watcher.")
@click.option("--read-token", help="Logfire read token. Prompted for if none is saved.")
@click.option("--owner", help="Only pull sessions sent with this THIRDEYE_CLOUD_OWNER.")
@_interval_option
def enable(read_token: str | None, owner: str | None, interval: float) -> None:
    config = Config.load()
    token = (read_token or "").strip() or config.persisted_logfire_settings().read_token
    if not token:
        token = click.prompt("Logfire read token", hide_input=True).strip()
    if not token:
        raise click.ClickException("a Logfire read token is required")
    status = enable_cloud_capture(config, token, owner=owner, interval=interval)
    click.echo(f"Cloud watcher enabled ({status.backend})")
    if status.log_path:
        click.echo(f"Watcher log: {status.log_path}")
    if status.detail:
        click.echo(status.detail)


@cloud_group.command("disable", help="Stop and remove the background watcher.")
@click.option("--clear-token", is_flag=True, help="Also remove the saved read token.")
def disable(clear_token: bool) -> None:
    config = Config.load()
    try:
        uninstall_watch_service(config)
    except (ServiceError, ValueError, OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("Cloud watcher disabled")
    if clear_token:
        persisted = config.persisted_logfire_settings()
        config.write_logfire_settings(replace(persisted, read_token=None))
        click.echo("Removed the saved read token")


@cloud_group.command("status", help="Show hooks, watcher and sync state.")
@_dir_option
@click.option("--json", "as_json", is_flag=True, help="Print JSON.")
def status_command(project_dir: Path | None, as_json: bool) -> None:
    repo = project_dir or Path.cwd()
    config = Config.load()
    try:
        project = project_hooks_status(repo)
        service = watch_service_status(config)
    except (ProjectSettingsError, ServiceError, OSError, subprocess.SubprocessError) as exc:
        raise click.ClickException(str(exc)) from exc
    owner = read_default_owner(config)
    sync_state: dict[str, Any] = read_sync_state(config, owner)
    tokens = (config.logfire.read_token, config.persisted_logfire_settings().read_token)
    if sync_state["last_error"] is not None:
        sync_state["last_error"] = _scrub(str(sync_state["last_error"]), *tokens)
    report = {
        "project": {"dir": str(repo), **project},
        "read_token": bool(config.logfire.read_token),
        "service": {
            "backend": service.backend,
            "installed": service.installed,
            "running": service.running,
            "pid": service.pid,
            "log_path": str(service.log_path) if service.log_path else None,
            "detail": service.detail,
        },
        "owner": owner,
        "sync": sync_state,
    }
    if as_json:
        click.echo(json.dumps(report, indent=2))
        return
    hooks = "installed" if project["installed"] else "not installed"
    state = "running" if service.running else "stopped"
    watcher = f"{state} ({service.backend})" if service.installed else "not installed"
    scope = f"owner {owner}" if owner else "no owner filter"
    click.echo(f"project hooks : {hooks} ({project['events']} events) in {repo}")
    click.echo(f"read token    : {'present' if report['read_token'] else 'missing'}")
    click.echo(f"watcher       : {watcher}")
    click.echo(f"owner filter  : {owner or '(none)'}")
    click.echo(f"last sync     : {sync_state['last_run'] or 'never'}")
    click.echo(f"synced up to  : {sync_state['watermark'] or 'never'} ({scope})")
    click.echo(f"last error    : {sync_state['last_error'] or '(none)'}")


@cloud_group.command("sync", help="Pull cloud sessions into the local store once.")
@_owner_option
@_all_owners_option
@click.option(
    "--since",
    callback=_parse_since,
    help="Fetch from this long ago, such as 7d, 12h or 30m, instead of continuing.",
)
def sync(owner: str | None, all_owners: bool, since: timedelta | None) -> None:
    config = Config.load()
    owner = _owner_filter(config, owner, all_owners)
    window: dict[str, datetime] = {} if since is None else {"since": datetime.now(UTC) - since}
    try:
        result = sync_once(config, LogfireTransport(config), owner=owner, **window)
    except LockTimeout:
        raise click.ClickException("another sync is running") from None
    except Exception as exc:
        raise click.ClickException(_scrub(str(exc), config.logfire.read_token)) from None
    click.echo(_summary(result))


@cloud_group.command("watch", help="Pull cloud sessions on an interval until interrupted.")
@_interval_option
@_owner_option
@_all_owners_option
@click.option("--service", is_flag=True, help="Run quietly, as the background service does.")
def watch_command(interval: float, owner: str | None, all_owners: bool, service: bool) -> None:
    config = Config.load()
    owner = _owner_filter(config, owner, all_owners)
    pass_log = _PassLog(config.root)

    def on_pass(outcome: SyncResult | Exception) -> None:
        # An exception from here would end the watcher.
        with contextlib.suppress(Exception):
            pass_log.record(outcome)
            if service:
                return
            if isinstance(outcome, Exception):
                message = _scrub(str(outcome), config.logfire.read_token)
                click.echo(f"sync failed: {message}", err=True)
            else:
                click.echo(_summary(outcome))

    try:
        watch(config, LogfireTransport(config), interval=interval, owner=owner, on_pass=on_pass)
    except LockTimeout:
        raise click.ClickException("another watcher is already running") from None
