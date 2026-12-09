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


cloud_group.add_command(cloud_enable_cmd)
cloud_group.add_command(cloud_disable_cmd)
cloud_group.add_command(cloud_status_cmd)
cloud_group.add_command(cloud_init_cmd)
cloud_group.add_command(cloud_remove_cmd)
