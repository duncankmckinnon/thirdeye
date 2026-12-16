from __future__ import annotations

import sqlite3
from pathlib import Path

import click

from thirdeye.config import Config
from thirdeye.platforms.opencode.constants import default_database
from thirdeye.platforms.opencode.database import OpenCodeDatabase
from thirdeye.platforms.opencode.sync import is_valid_session_id, sync_session
from thirdeye.timeparse import parse_when


@click.group(name="opencode", help="OpenCode session capture.")
def opencode_group() -> None:
    pass


@opencode_group.command(name="sync")
@click.argument("session_id", required=False)
@click.option("--since", default=None, help="Only sessions updated since this time (e.g. 7d).")
@click.option(
    "--database",
    "database_path",
    type=click.Path(path_type=Path),
    default=None,
    help="OpenCode database file. Defaults to OPENCODE_DB or OpenCode's data directory.",
)
@click.option(
    "--export",
    is_flag=True,
    help="Also send newly captured turns to Logfire. Off by default.",
)
def sync(
    session_id: str | None, since: str | None, database_path: Path | None, export: bool
) -> None:
    """Import OpenCode sessions, including those from before thirdeye was installed.

    Safe to repeat: only events that are not in the local store yet are added.
    """
    path = database_path or default_database()
    if not path.is_file():
        raise click.ClickException(f"OpenCode database not found: {path}")
    if session_id is not None and not is_valid_session_id(session_id):
        raise click.BadParameter(f"not an OpenCode session id: {session_id!r}")
    try:
        start = parse_when(since)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--since") from exc
    since_ms = int(start.timestamp() * 1000) if start is not None else 0

    config = Config.load()
    database = OpenCodeDatabase(path)
    try:
        session_ids = [session_id] if session_id else database.sessions(since_ms=since_ms)
    except sqlite3.Error as exc:
        raise click.ClickException(f"Cannot read {path}: {exc}") from exc

    changed = events = failed = 0
    for current in session_ids:
        try:
            outcome = sync_session(config, database, current, export="all" if export else "none")
        except (OSError, ValueError, sqlite3.Error) as exc:
            failed += 1
            click.echo(f"{current}: {exc}", err=True)
            continue
        if not outcome.found:
            failed += 1
            click.echo(f"{current}: not found", err=True)
            continue
        events += outcome.events
        changed += outcome.events > 0
    click.echo(f"Checked {len(session_ids)} sessions: {changed} updated, {events} events added")
    if failed:
        raise SystemExit(1)
