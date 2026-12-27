"""Click command helpers for Cursor Cloud Agents sync, watch, and status."""

from __future__ import annotations

import math
import os
import signal
import threading
from pathlib import Path
from typing import Any

import click

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceStatus
from thirdeye.commands import prompts
from thirdeye.config import Config, CursorSettings
from thirdeye.platforms.cursor import install as cursor_install
from thirdeye.platforms.cursor.cloud.admin_usage import (
    AdminUsageAPIError,
    sync_usage_window,
)
from thirdeye.platforms.cursor.cloud.client import CursorCloudApiError
from thirdeye.platforms.cursor.cloud.config import (
    load_cursor_cloud_config,
    redact_secret_status,
    validate_api_base,
)
from thirdeye.platforms.cursor.cloud.service import (
    DEFAULT_SERVICE_INTERVAL_S,
    acquire_watch_instance_lock,
    cloud_watch_service_status,
    install_cloud_watch_service,
)
from thirdeye.platforms.cursor.cloud.state import count_synced_cloud_sessions, read_sync_state
from thirdeye.platforms.cursor.cloud.sync import sync_cloud_agents
from thirdeye.platforms.cursor.cloud.watch import watch_cloud_agents
from thirdeye.platforms.grok import install as grok_install

_MIN_WATCH_INTERVAL = 0.1


def _validate_interval(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    if not math.isfinite(value) or value < _MIN_WATCH_INTERVAL:
        raise click.BadParameter(
            f"interval must be finite and at least {_MIN_WATCH_INTERVAL} seconds"
        )
    return value


@click.command(name="sync", help="One-shot sync of Cursor Cloud agent runs.")
@click.option("--agent-id", default=None, help="Sync a single Cursor Cloud agent ID.")
@click.option(
    "--since",
    default=None,
    help="Only sync runs updated/created at or after this ISO-8601 timestamp.",
)
@click.option(
    "--limit",
    type=int,
    default=50,
    show_default=True,
    help="Page size for Cursor Cloud API requests.",
)
@click.option(
    "--no-export",
    is_flag=True,
    default=False,
    help="Persist events locally without exporting turns.",
)
@click.option(
    "--no-usage",
    is_flag=True,
    default=False,
    help="Skip automatic Cursor Admin API usage reconciliation during sync.",
)
def sync_cmd(
    agent_id: str | None,
    since: str | None,
    limit: int,
    no_export: bool,
    no_usage: bool,
) -> None:
    config = Config.load()
    try:
        summary = sync_cloud_agents(
            config,
            agent_id=agent_id,
            since=since,
            limit=limit,
            export=not no_export,
            include_usage=not no_usage,
        )
    except (ValueError, CursorCloudApiError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"agents_seen={summary.agents_seen} "
        f"runs_seen={summary.runs_seen} "
        f"runs_synced={summary.runs_synced} "
        f"runs_skipped={summary.runs_skipped} "
        f"runs_active={summary.runs_active} "
        f"runs_errored={summary.runs_errored}"
    )
    if summary.high_water_ts:
        click.echo(f"high_water_ts={summary.high_water_ts}")


@click.command(name="watch", help="Poll and stream Cursor Cloud agent runs until interrupted.")
@click.option(
    "--interval",
    type=float,
    default=5.0,
    show_default=True,
    callback=_validate_interval,
    help="Seconds between polls. Must be finite and at least 0.1.",
)
@click.option("--agent-id", default=None, help="Watch a single Cursor Cloud agent ID.")
@click.option(
    "--no-export",
    is_flag=True,
    default=False,
    help="Persist events locally without exporting turns.",
)
@click.option(
    "--no-usage",
    is_flag=True,
    default=False,
    help="Skip automatic Cursor Admin API usage reconciliation during watch.",
)
@click.option(
    "--service",
    is_flag=True,
    default=False,
    hidden=True,
    help="Run under background service supervision (single-instance lock + live config reload).",
)
def watch_cmd(
    interval: float,
    agent_id: str | None,
    no_export: bool,
    no_usage: bool,
    service: bool,
) -> None:
    config = Config.load()
    if not service:
        click.echo(f"Watching Cursor Cloud agents every {interval}s. Ctrl-C to stop.")
        try:
            watch_cloud_agents(
                config,
                interval=interval,
                agent_id=agent_id,
                export=not no_export,
                include_usage=not no_usage,
            )
        except KeyboardInterrupt:
            pass
        except (ValueError, CursorCloudApiError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo("Stopped watching Cursor Cloud agents.")
        return

    try:
        lock_ctx = acquire_watch_instance_lock(config)
        lock_ctx.__enter__()
    except LockTimeout:
        click.echo("Cloud background watcher is already running; exiting.")
        return

    stop_event = threading.Event()
    prev_handler: Any = None
    installed_handler = False
    try:
        try:
            prev_handler = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGTERM, lambda _signum, _frame: stop_event.set())
            installed_handler = True
        except (ValueError, OSError, AttributeError):
            installed_handler = False

        try:
            watch_cloud_agents(
                config,
                interval=interval,
                agent_id=agent_id,
                export=not no_export,
                include_usage=not no_usage,
                stop_event=stop_event,
                reload_config=True,
            )
        except KeyboardInterrupt:
            pass
        except (ValueError, CursorCloudApiError) as exc:
            raise click.ClickException(str(exc)) from exc
    finally:
        if installed_handler:
            try:
                signal.signal(signal.SIGTERM, prev_handler)
            except (ValueError, OSError, AttributeError):
                pass
        lock_ctx.__exit__(None, None, None)


def _clean_opt(value: str | None) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def enable_cloud_watch(
    config: Config,
    *,
    api_key: str | None = None,
    admin_api_key: str | None = None,
    api_base: str | None = None,
    interval: float = DEFAULT_SERVICE_INTERVAL_S,
    export: bool = True,
    include_usage: bool = True,
    reconfigure: bool = False,
    interactive: bool = True,
) -> tuple[CursorSettings, ServiceStatus]:
    """Resolve/persist Cloud API credentials and install + start the background watcher."""
    persisted = config.persisted_cursor_settings()
    env_api_key = (
        _clean_opt(os.environ.get("THIRDEYE_GROK_CLOUD_API_KEY"))
        or _clean_opt(os.environ.get("THIRDEYE_CURSOR_API_KEY"))
        or _clean_opt(os.environ.get("CURSOR_API_KEY"))
    )
    env_admin_key = (
        _clean_opt(os.environ.get("THIRDEYE_GROK_ADMIN_API_KEY"))
        or _clean_opt(os.environ.get("THIRDEYE_CURSOR_ADMIN_API_KEY"))
        or _clean_opt(os.environ.get("CURSOR_ADMIN_API_KEY"))
    )
    env_api_base = _clean_opt(os.environ.get("THIRDEYE_GROK_CLOUD_API_BASE")) or _clean_opt(
        os.environ.get("THIRDEYE_CURSOR_API_BASE")
    )

    prompted_api_key = False
    resolved_api_key = _clean_opt(api_key)
    if not resolved_api_key and not reconfigure:
        resolved_api_key = _clean_opt(persisted.api_key)
    if not resolved_api_key:
        resolved_api_key = env_api_key
    if not resolved_api_key and interactive:
        resolved_api_key = _clean_opt(
            prompts.secret("Grok Build / Cursor Cloud API key:", prompts.required)
        )
        prompted_api_key = True
    if not resolved_api_key:
        raise ValueError("A Cloud API key is required.")

    resolved_admin_key: str | None
    if admin_api_key is not None:
        resolved_admin_key = _clean_opt(admin_api_key)
    else:
        resolved_admin_key = None if reconfigure else _clean_opt(persisted.admin_api_key)
        if not resolved_admin_key:
            resolved_admin_key = env_admin_key
        if not resolved_admin_key and interactive and (prompted_api_key or reconfigure):
            resolved_admin_key = _clean_opt(
                prompts.secret("Admin API key (optional, Enter to skip):", str)
            )

    raw_base = _clean_opt(api_base)
    if not raw_base and not reconfigure:
        raw_base = _clean_opt(persisted.api_base)
    if not raw_base:
        raw_base = env_api_base
    resolved_base = validate_api_base(raw_base) if raw_base else None

    settings = CursorSettings(
        api_key=resolved_api_key,
        admin_api_key=resolved_admin_key,
        api_base=resolved_base,
    )
    updated_cfg = config.write_cursor_settings(settings)
    svc_status = install_cloud_watch_service(
        updated_cfg,
        interval=interval,
        export=export,
        include_usage=include_usage,
    )
    return settings, svc_status


def _echo_service_status_lines(svc: ServiceStatus) -> None:
    line = (
        f"Background watcher: installed={svc.installed} running={svc.running} backend={svc.backend}"
    )
    if svc.pid is not None:
        line += f" pid={svc.pid}"
    click.echo(line)
    if svc.detail:
        click.echo(f"Background watcher note: {svc.detail}")
    if svc.installed or svc.running:
        click.echo(f"Background watcher log: {svc.log_path}")


@click.command(name="status", help="Show hooks, Cloud API config, watcher, and sync status.")
def status_cmd() -> None:
    config = Config.load()
    global_hooks_file = cursor_install.HOOKS_FILE
    global_installed = cursor_install.CursorPlatform(hooks_file=global_hooks_file).is_installed()

    grok_global_platform = grok_install.GrokPlatform()
    grok_global_file = grok_global_platform.hooks_file
    grok_global_installed = grok_global_platform.is_installed()

    project_dir = Path.cwd()
    project_hooks_file = project_dir / ".cursor" / "hooks.json"
    project_exists = project_hooks_file.exists()
    project_installed = (
        (
            cursor_install.CursorProjectHooks(project_dir).is_installed()
            or cursor_install.CursorPlatform(hooks_file=project_hooks_file).is_installed()
        )
        if project_exists
        else False
    )

    grok_project_hooks = grok_install.GrokProjectHooks(project_dir)
    grok_project_exists = grok_project_hooks.hooks_file.exists()
    grok_project_installed = grok_project_hooks.is_installed() if grok_project_exists else False

    cloud_cfg = load_cursor_cloud_config(config)
    secret_status = redact_secret_status(cloud_cfg)
    sync_state = read_sync_state(config.root)
    synced_sessions = count_synced_cloud_sessions(config.root)
    svc = cloud_watch_service_status(config)

    click.echo(f"Grok global hooks ({grok_global_file}): installed={grok_global_installed}")
    if grok_project_exists:
        click.echo(
            f"Grok project hooks ({grok_project_hooks.hooks_file}): "
            f"present=True installed={grok_project_installed}"
        )
    else:
        click.echo(f"Grok project hooks ({grok_project_hooks.hooks_file}): present=False")
    click.echo(f"Global hooks ({global_hooks_file}): installed={global_installed}")
    if project_exists:
        click.echo(
            f"Project hooks ({project_hooks_file}): present=True installed={project_installed}"
        )
    else:
        click.echo(f"Project hooks ({project_hooks_file}): present=False")
    click.echo(f"Cloud API base: {cloud_cfg.api_base}")
    click.echo(f"Cloud API key configured: {secret_status['has_api_key']}")
    click.echo(f"Cloud Admin API key configured: {secret_status['has_admin_api_key']}")
    click.echo(f"Synced cloud sessions: {synced_sessions}")
    click.echo(f"Last sync: {sync_state['last_sync_ts'] or 'none'}")
    click.echo(f"High-water timestamp: {sync_state['high_water_ts'] or 'none'}")
    _echo_service_status_lines(svc)


@click.command(
    name="sync-usage",
    help="Pull Cursor Team/Enterprise Admin API usage events into local sessions and configured exports.",
)
@click.option(
    "--since",
    default=None,
    help="Start timestamp (ISO-8601) for filtering Admin usage events.",
)
@click.option(
    "--until",
    default=None,
    help="End timestamp (ISO-8601) for filtering Admin usage events.",
)
@click.option(
    "--agent-id",
    default=None,
    help="Filter usage events to a single Cursor Cloud agent ID.",
)
@click.option(
    "--no-export",
    is_flag=True,
    default=False,
    help="Persist usage rows locally without exporting billing spans.",
)
def sync_usage_cmd(
    since: str | None,
    until: str | None,
    agent_id: str | None,
    no_export: bool,
) -> None:
    from datetime import UTC, datetime, timedelta

    config = Config.load()
    effective_since = since.strip() if isinstance(since, str) and since.strip() else None
    effective_until = until.strip() if isinstance(until, str) and until.strip() else None
    if effective_since is None and effective_until is None:
        now = datetime.now(UTC)
        effective_since = (now - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%S.") + (
            f"{now.microsecond // 1000:03d}Z"
        )
        effective_until = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"
    try:
        result = sync_usage_window(
            config,
            since=effective_since,
            until=effective_until,
            agent_id=agent_id,
            export=not no_export,
        )
    except (ValueError, AdminUsageAPIError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(
        f"fetched={result.fetched} "
        f"matched={result.matched} "
        f"appended={result.appended} "
        f"exported={result.exported} "
        f"skipped_inline={result.skipped_inline} "
        f"skipped_duplicate={result.skipped_duplicate}"
    )
