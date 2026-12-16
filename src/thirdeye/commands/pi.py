from __future__ import annotations

from pathlib import Path

import click

from thirdeye.config import Config
from thirdeye.platforms.pi.constants import sessions_dir
from thirdeye.platforms.pi.session_file import is_valid_session_id, session_files
from thirdeye.platforms.pi.sync import sync_file
from thirdeye.timeparse import parse_when


@click.group(name="pi", help="Pi session capture.")
def pi_group() -> None:
    pass


@pi_group.command(name="sync")
@click.argument("session_id", required=False)
@click.option("--since", default=None, help="Only sessions updated since this time (e.g. 7d).")
@click.option(
    "--sessions-dir",
    "directory",
    type=click.Path(path_type=Path),
    default=None,
    help="Folder of Pi session files. Defaults to the one Pi is configured to use.",
)
@click.option(
    "--export",
    is_flag=True,
    help="Also send newly captured turns to Logfire. Off by default.",
)
def sync(session_id: str | None, since: str | None, directory: Path | None, export: bool) -> None:
    """Import Pi sessions, including those from before thirdeye was installed.

    Safe to repeat: only events that are not in the local store yet are added.
    """
    root = directory or sessions_dir()
    if not root.is_dir():
        raise click.ClickException(f"Pi sessions folder not found: {root}")
    if session_id is not None and not is_valid_session_id(session_id):
        raise click.BadParameter(f"not a Pi session id: {session_id!r}")
    try:
        start = parse_when(since)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="--since") from exc

    files = session_files(root)
    if session_id is not None:
        files = [path for path in files if path.stem.endswith(f"_{session_id}")]
        if not files:
            raise click.ClickException(f"{session_id}: not found in {root}")
    elif start is not None:
        files = [path for path in files if path.stat().st_mtime >= start.timestamp()]

    config = Config.load()
    changed = events = failed = 0
    for path in files:
        try:
            added = sync_file(config, path, export="all" if export else "none")
        except (OSError, ValueError) as exc:
            failed += 1
            click.echo(f"{path.name}: {exc}", err=True)
            continue
        events += added
        changed += added > 0
    click.echo(f"Checked {len(files)} sessions: {changed} updated, {events} events added")
    if failed:
        raise SystemExit(1)
