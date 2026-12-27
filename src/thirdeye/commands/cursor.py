from __future__ import annotations

import click

from thirdeye.platforms.cursor.cloud.cli_helpers import (
    status_cmd,
    sync_cmd,
    sync_usage_cmd,
    watch_cmd,
)


@click.group(name="cursor", help="Cursor / Grok Build Cloud Agent tracing helpers.")
def cursor_group() -> None:
    pass


cursor_group.add_command(sync_cmd)
cursor_group.add_command(sync_usage_cmd)
cursor_group.add_command(watch_cmd)
cursor_group.add_command(status_cmd)
