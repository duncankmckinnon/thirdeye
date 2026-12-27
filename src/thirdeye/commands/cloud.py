"""`thirdeye cloud`: set up capture for cloud agents, the same way for every platform."""

from __future__ import annotations

import json
import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import click

from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.commands import claude as claude_commands
from thirdeye.commands.reads import _parse_when_or_die, echo_session
from thirdeye.config import Config, CursorSettings
from thirdeye.platforms.claude import project_install as claude_project
from thirdeye.platforms.claude.cloud_service import (
    uninstall_watch_service,
    watch_service_status,
)
from thirdeye.platforms.claude.cloud_sync import read_default_owner
from thirdeye.platforms.claude.cloud_sync import read_sync_state as read_claude_sync_state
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

# -- repository hooks ---------------------------------------------------------


def _claude_add(repo: Path, with_install: bool) -> None:
    # The hook script installs thirdeye in the VM itself, so there is no install file.
    try:
        written = claude_project.install_project_hooks(repo)
    except claude_project.ProjectSettingsError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Wrote {written['settings']} ({written['added']} hook events added)")
    click.echo(f"  Wrote {written['shim']}")
    click.echo(f"  Wrote {repo / claude_project.PROJECT_ATTRIBUTES_REL}")
    if claude_commands.below_git_root(repo):
        click.echo(
            f"Warning: {repo.absolute()} is not the top of its git repository; "
            "Claude Code reads hooks from the repository root.",
            err=True,
        )
    if claude_commands.ignored_by_git(repo):
        click.echo(claude_commands.IGNORED_WARNING, err=True)


def _claude_remove(repo: Path) -> None:
    try:
        result = claude_project.uninstall_project_hooks(repo)
    except claude_project.ProjectSettingsError as exc:
        raise click.ClickException(str(exc)) from exc
    shim = "shim removed" if result["shim_removed"] else "no shim to remove"
    click.echo(f"  Removed {result['removed']} hook entries; {shim}")


def _claude_hooks(repo: Path) -> dict[str, Any]:
    try:
        return claude_project.project_hooks_status(repo)
    except claude_project.ProjectSettingsError as exc:
        raise click.ClickException(str(exc)) from exc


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


def _claude_setup(package: str | None) -> tuple[str, str]:
    return claude_commands.setup_script(package)


def _no_package(package: str | None) -> None:
    if package is not None:
        raise click.UsageError("--package applies to Claude Code")


def _agents_setup(package: str | None) -> tuple[str, str]:
    _no_package(package)
    document = {"install": cursor_install._ENVIRONMENT_INSTALL_CMD}
    return json.dumps(document, indent=2) + "\n", (
        "Save this as .cursor/environment.json in the repository; Cursor and Grok Build cloud\n"
        "agents run its install command when they build the environment.\n"
        "`thirdeye cloud add --cursor` writes it for you and keeps an install command you have."
    )


def _copilot_setup(package: str | None) -> tuple[str, str]:
    _no_package(package)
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


def _claude_start(config: Config, owner: str | None, all_owners: bool) -> None:
    try:
        current = watch_service_status(config)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    if current.installed and current.running and owner is None and not all_owners:
        click.echo(f"  Watcher already running ({current.backend})")
        return
    token = config.persisted_logfire_settings().read_token
    if not token:
        token = click.prompt(
            "  Logfire read token, to pull Claude Code cloud sessions", hide_input=True
        ).strip()
    if not token:
        raise click.ClickException("a Logfire read token is required")
    keep = None if all_owners else owner or read_default_owner(config)
    _echo_started(claude_commands.enable_cloud_capture(config, token, owner=keep))


def _claude_stop(config: Config, clear: bool) -> None:
    try:
        uninstall_watch_service(config)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("  Watcher stopped and removed")
    if clear:
        persisted = config.persisted_logfire_settings()
        config.write_logfire_settings(replace(persisted, read_token=None))
        click.echo("  Removed the saved Logfire read token")


def _claude_watcher(config: Config) -> dict[str, Any]:
    try:
        service = watch_service_status(config)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    owner = read_default_owner(config)
    sync: dict[str, Any] = read_claude_sync_state(config, owner)
    tokens = (config.logfire.read_token, config.persisted_logfire_settings().read_token)
    if sync["last_error"] is not None:
        sync["last_error"] = claude_commands.scrub(str(sync["last_error"]), *tokens)
    return {
        "service": _service(service),
        "credential": bool(config.logfire.read_token),
        "owner": owner,
        "sync": sync,
    }


def _claude_sync(
    config: Config, owner: str | None, all_owners: bool, since: timedelta | None
) -> None:
    summary = claude_commands.pull_once(config, owner=owner, all_owners=all_owners, since=since)
    click.echo(f"  {summary}")


def _agents_credential(config: Config) -> bool:
    return bool(redact_secret_status(load_cursor_cloud_config(config))["has_api_key"])


def _agents_sync(
    config: Config, owner: str | None, all_owners: bool, since: timedelta | None
) -> None:
    start = None if since is None else datetime.now(UTC) - since
    try:
        found = sync_cloud_agents(config, since=start)
    except (ValueError, CursorCloudApiError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"  {found.agents_seen} agents, {found.runs_seen} runs: {found.runs_synced} synced, "
        f"{found.runs_skipped} skipped, {found.runs_active} active, {found.runs_errored} errored"
    )


def _claude_watch(
    ctx: click.Context, interval: float | None, owner: str | None, all_owners: bool, service: bool
) -> None:
    claude_commands.run_watch(interval, owner, all_owners, service)


_AGENTS_INTERVAL_S = 5.0
_AGENTS_MIN_INTERVAL_S = 0.1


def _agents_watch(
    ctx: click.Context, interval: float | None, owner: str | None, all_owners: bool, service: bool
) -> None:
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


def _agents_start(config: Config, owner: str | None, all_owners: bool) -> None:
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
    start: Callable[[Config, str | None, bool], None]
    stop: Callable[[Config, bool], None]
    status: Callable[[Config], dict[str, Any]]
    has_credential: Callable[[Config], bool]
    sync: Callable[[Config, str | None, bool, timedelta | None], None]
    watch: Callable[[click.Context, float | None, str | None, bool, bool], None]


# Cursor and Grok Build cloud agents are read through one API, by one watcher.
_WATCHERS = {
    "claude": _Watcher(
        "Logfire read token",
        _claude_start,
        _claude_stop,
        _claude_watcher,
        lambda config: bool(config.logfire.read_token),
        _claude_sync,
        _claude_watch,
    ),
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


@dataclass(frozen=True)
class _Platform:
    label: str
    watcher: str | None
    add: Callable[[Path, bool], None]
    remove: Callable[[Path], None]
    hooks: Callable[[Path], dict[str, Any]]
    setup: Callable[[str | None], tuple[str, str]]
    environment: str


_PLATFORMS = {
    "claude": _Platform(
        "Claude Code",
        "claude",
        _claude_add,
        _claude_remove,
        _claude_hooks,
        _claude_setup,
        """\
Claude Code (claude.ai/code, environment settings)
  Network access: allow the Logfire host for your region (for example logfire-us.pydantic.dev)
  THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>
  THIRDEYE_CLOUD_OWNER=<your name>  (optional, for shared Logfire projects)
  Anyone who can use the environment can read these; use a write-only token.
  Only single-repo cloud sessions read the repository's hooks.""",
    ),
    "cursor": _Platform(
        "Cursor",
        "agents",
        _cursor_add,
        _cursor_remove,
        _cursor_hooks,
        _agents_setup,
        """\
Cursor (Cloud Agent settings, Runtime Secrets)
  THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>
  THIRDEYE_OTEL_SYNC=1
  THIRDEYE_CURSOR_CLOUD=1
  THIRDEYE_CURSOR_ADMIN_API_KEY=<Admin API key>  (optional, for usage)""",
    ),
    "grok": _Platform(
        "Grok Build",
        "agents",
        _grok_add,
        _grok_remove,
        _grok_hooks,
        _agents_setup,
        """\
Grok Build (Cloud Agent settings, Runtime Secrets)
  THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>
  THIRDEYE_OTEL_SYNC=1
  THIRDEYE_GROK_CLOUD=1""",
    ),
    "copilot": _Platform(
        "Copilot",
        None,
        _copilot_add,
        _copilot_remove,
        _copilot_hooks,
        _copilot_setup,
        """\
Copilot (repository settings, Environments, copilot)
  Secret THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>""",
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


def environment_notes(names: list[str], *, hooks: bool = True) -> str:
    """What to set in each platform's cloud environment, which thirdeye cannot set itself."""
    start = "Commit the new files, then set these" if hooks else "Set these"
    lines = [f"{start} in each cloud environment:"]
    lines += [_PLATFORMS[name].environment for name in names]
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
    "--owner", help="Claude Code: only pull sessions sent with this THIRDEYE_CLOUD_OWNER."
)
@click.option("--all-owners", is_flag=True, help="Claude Code: pull every session again.")
def add(
    project_dir: Path | None,
    no_hooks: bool,
    no_watcher: bool,
    no_install: bool,
    owner: str | None,
    all_owners: bool,
    **flags: bool,
) -> None:
    names = _chosen(flags)
    if no_hooks and no_watcher:
        raise click.UsageError("--no-hooks and --no-watcher leave nothing to do")
    if owner is not None and all_owners:
        raise click.UsageError("--owner and --all-owners cannot be used together")
    if (owner is not None or all_owners) and ("claude" not in names or no_watcher):
        raise click.UsageError("--owner and --all-owners apply to the Claude Code watcher")
    repo = project_dir or Path.cwd()
    steps = _Steps()
    # Hooks first: a credential prompt that is cancelled then loses nothing.
    if not no_hooks:
        for name in names:
            click.echo(f"{_PLATFORMS[name].label} hooks")
            steps.run(_PLATFORMS[name].add, repo, not no_install)
    if not no_watcher:
        config = Config.load()
        for key, labels in _watchers(names):
            click.echo(f"{labels} watcher")
            steps.run(_WATCHERS[key].start, config, owner, all_owners)
    click.echo()
    click.echo(environment_notes(names, hooks=not no_hooks))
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
    if "events" in hooks:
        line += f" ({hooks['events']} events)"
    click.echo(f"  hooks        : {line} in {repo}")
    watcher = report["watcher"]
    if watcher is None:
        click.echo("  watcher      : none needed")
        return
    credential = _WATCHERS[_PLATFORMS[name].watcher or ""].credential
    click.echo(f"  watcher      : {_watcher_line(watcher['service'])}")
    click.echo(f"  credential   : {credential} {'saved' if watcher['credential'] else 'missing'}")
    if "owner" in watcher:
        click.echo(f"  owner filter : {watcher['owner'] or '(none)'}")
    if "sessions" in watcher:
        click.echo(f"  sessions     : {watcher['sessions']}")
    sync = watcher["sync"]
    click.echo(f"  last sync    : {sync['last_run'] or 'never'}")
    click.echo(f"  synced up to : {sync['watermark'] or 'never'}")
    if "last_error" in sync:
        click.echo(f"  last error   : {sync['last_error'] or '(none)'}")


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
    callback=claude_commands.parse_since,
    help="Fetch from this long ago, such as 7d, 12h or 30m, instead of continuing.",
)
@click.option("--owner", help="Claude Code: only pull sessions sent with this owner.")
@click.option("--all-owners", is_flag=True, help="Claude Code: ignore the saved owner filter.")
def sync(since: timedelta | None, owner: str | None, all_owners: bool, **flags: bool) -> None:
    named = any(flags.values())
    names = _chosen(flags, default_all=True)
    if owner is not None and all_owners:
        raise click.UsageError("--owner and --all-owners cannot be used together")
    if (owner is not None or all_owners) and "claude" not in names:
        raise click.UsageError("--owner and --all-owners apply to Claude Code")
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
        steps.run(_WATCHERS[key].sync, config, owner, all_owners, since)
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
@click.option("--owner", help="Claude Code: only pull sessions sent with this owner.")
@click.option("--all-owners", is_flag=True, help="Claude Code: ignore the saved owner filter.")
@click.option("--service", is_flag=True, help="Run quietly, as the background service does.")
@click.pass_context
def watch(
    ctx: click.Context,
    interval: float | None,
    owner: str | None,
    all_owners: bool,
    service: bool,
    **flags: bool,
) -> None:
    targets = _watchers(_chosen(flags))
    if not targets:
        raise click.ClickException(
            "Copilot cloud runs are not copied to this machine, so there is nothing to watch"
        )
    if len(targets) > 1:
        raise click.UsageError(
            "watch runs one watcher at a time: --claude, or --cursor and --grok (which share one)"
        )
    [(key, _)] = targets
    if owner is not None and all_owners:
        raise click.UsageError("--owner and --all-owners cannot be used together")
    if (owner is not None or all_owners) and key != "claude":
        raise click.UsageError("--owner and --all-owners apply to Claude Code")
    _WATCHERS[key].watch(ctx, interval, owner, all_owners, service)


@cloud_group.command(
    "setup", help="Print what installs thirdeye in a platform's cloud environment."
)
@_platform_flags
@click.option("--package", help="Claude Code: what to install in the VM, a pip requirement or URL.")
def setup(package: str | None, **flags: bool) -> None:
    renderers = list(dict.fromkeys(_PLATFORMS[name].setup for name in _chosen(flags)))
    if len(renderers) > 1:
        raise click.UsageError("setup prints one platform's file at a time")
    text, notes = renderers[0](package)
    # Only the file goes to stdout, so it can be piped to a file or the clipboard.
    click.echo(text, nl=False)
    click.echo(notes, err=True)
