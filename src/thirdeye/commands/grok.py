from __future__ import annotations

import click

from thirdeye.platforms.cursor.cloud.cli_helpers import (
    status_cmd,
    sync_cmd,
    sync_usage_cmd,
    watch_cmd,
)


@click.group(name="grok", help="Grok Build Cloud Agents tracing and background watcher helpers.")
def grok_group() -> None:
    pass


grok_group.add_command(sync_cmd)
grok_group.add_command(sync_usage_cmd)
grok_group.add_command(watch_cmd)
grok_group.add_command(status_cmd)
