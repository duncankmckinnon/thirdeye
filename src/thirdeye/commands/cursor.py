from __future__ import annotations

from pathlib import Path

import click

from thirdeye._compat import fsops
from thirdeye.platforms.cursor.cloud.cli_helpers import (
    status_cmd,
    sync_cmd,
    sync_usage_cmd,
    watch_cmd,
)
from thirdeye.platforms.cursor.install import CursorProjectHooks


@click.group(name="cursor", help="Cursor / Grok Build Cloud Agent tracing helpers.")
def cursor_group() -> None:
    pass


cursor_group.add_command(sync_cmd)
cursor_group.add_command(sync_usage_cmd)
cursor_group.add_command(watch_cmd)
cursor_group.add_command(status_cmd)


@cursor_group.group(name="cloud", help="Manage project-scoped Cursor Cloud Agent hooks.")
def cloud_group() -> None:
    pass


@cloud_group.command("init", help="Scaffold project-scoped .cursor/ hooks for Cloud Agents.")
@click.option(
    "--dir",
    "project_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=Path("."),
    show_default=True,
    help="Project directory containing .cursor/.",
)
@click.option(
    "--with-environment",
    is_flag=True,
    default=False,
    help="Create or update .cursor/environment.json to install thrdi.",
)
def cloud_init(project_dir: Path, with_environment: bool) -> None:
    try:
        summary = CursorProjectHooks(Path(project_dir)).install(with_environment=with_environment)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Installed Cursor Cloud hook shim: {summary['shim_file']}")
    click.echo(f"Updated Cursor hooks config: {summary['hooks_file']}")
    if "environment_file" in summary:
        click.echo(f"Updated Cursor environment config: {summary['environment_file']}")
    click.echo("")
    click.echo("Configure these Runtime Secrets in Cursor / Grok Build Cloud Agent settings:")
    click.echo("  THIRDEYE_LOGFIRE_TOKEN=<your-logfire-write-token>")
    click.echo("  THIRDEYE_OTEL_SYNC=1")
    click.echo("  THIRDEYE_CURSOR_CLOUD=1")
    click.echo("  THIRDEYE_CURSOR_ADMIN_API_KEY=<optional-cursor-admin-api-key>")


@cloud_group.command("remove", help="Remove project-scoped .cursor/ Cloud Agent hooks.")
@click.option(
    "--dir",
    "project_dir",
    type=click.Path(exists=True, file_okay=False, dir_okay=True, path_type=Path),
    default=Path("."),
    show_default=True,
    help="Project directory containing .cursor/.",
)
def cloud_remove(project_dir: Path) -> None:
    hooks = CursorProjectHooks(Path(project_dir))
    try:
        hooks.uninstall()
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"Removed Cursor Cloud hooks from {Path(project_dir)}")
    if hooks.environment_file.is_file():
        try:
            env_text = fsops.read_text(hooks.environment_file, encoding="utf-8")
        except (OSError, UnicodeError):
            env_text = ""
        if "thrdi" in env_text:
            click.echo(
                f"Note: {hooks.environment_file} still references thrdi and was left untouched."
            )
