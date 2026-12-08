"""Click command helpers for Cursor Cloud Agents sync, watch, and status."""

from __future__ import annotations

import math
from pathlib import Path

import click

from thirdeye.config import Config
from thirdeye.platforms.cursor import install as cursor_install
from thirdeye.platforms.cursor.cloud.client import CursorCloudApiError
from thirdeye.platforms.cursor.cloud.config import load_cursor_cloud_config, redact_secret_status
from thirdeye.platforms.cursor.cloud.state import count_synced_cloud_sessions, read_sync_state
from thirdeye.platforms.cursor.cloud.sync import sync_cloud_agents
from thirdeye.platforms.cursor.cloud.watch import watch_cloud_agents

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
    help="Persist events locally without exporting turns to Logfire.",
)
def sync_cmd(
    agent_id: str | None,
    since: str | None,
    limit: int,
    no_export: bool,
) -> None:
    config = Config.load()
    try:
        summary = sync_cloud_agents(
            config,
            agent_id=agent_id,
            since=since,
            limit=limit,
            export=not no_export,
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
    help="Persist events locally without exporting turns to Logfire.",
)
def watch_cmd(
    interval: float,
    agent_id: str | None,
    no_export: bool,
) -> None:
    config = Config.load()
    click.echo(f"Watching Cursor Cloud agents every {interval}s. Ctrl-C to stop.")
    try:
        watch_cloud_agents(
            config,
            interval=interval,
            agent_id=agent_id,
            export=not no_export,
        )
    except KeyboardInterrupt:
        pass
    except (ValueError, CursorCloudApiError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("Stopped watching Cursor Cloud agents.")


@click.command(name="status", help="Show Cursor hooks, Cloud API config, and sync status.")
def status_cmd() -> None:
    config = Config.load()
    global_hooks_file = cursor_install.HOOKS_FILE
    global_installed = cursor_install.CursorPlatform(hooks_file=global_hooks_file).is_installed()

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

    cloud_cfg = load_cursor_cloud_config(config)
    secret_status = redact_secret_status(cloud_cfg)
    sync_state = read_sync_state(config.root)
    synced_sessions = count_synced_cloud_sessions(config.root)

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
