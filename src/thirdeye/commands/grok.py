from __future__ import annotations

import click

from thirdeye.platforms.cursor.cloud.cli_helpers import (
    cloud_disable_cmd,
    cloud_enable_cmd,
    cloud_init_cmd,
    cloud_remove_cmd,
    cloud_status_cmd,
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


@grok_group.group(
    name="cloud",
    help="Manage background Cloud Agents watcher service and project-scoped hooks.",
)
def grok_cloud_group() -> None:
    pass


grok_cloud_group.add_command(cloud_enable_cmd)
grok_cloud_group.add_command(cloud_disable_cmd)
grok_cloud_group.add_command(cloud_status_cmd)
grok_cloud_group.add_command(cloud_init_cmd)
grok_cloud_group.add_command(cloud_remove_cmd)
