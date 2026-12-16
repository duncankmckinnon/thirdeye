"""Install a harness integration that is one JavaScript file thirdeye owns."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import click

from thirdeye._compat import fsops
from thirdeye.platforms.base import Platform, resolve_command

_COMMAND_PLACEHOLDER = "__THIRDEYE_HOOK__"


def render(source: str, command: str) -> str:
    """Fill the hook command into ``source`` as a JavaScript string literal."""
    return source.replace(_COMMAND_PLACEHOLDER, json.dumps(command))


class PluginFilePlatform(Platform):
    """A platform whose whole integration is one file.

    ``source`` must start with ``marker``, which is how a file thirdeye wrote is
    told apart from one the user did.
    """

    marker: str
    source: str
    hook_bin: str

    def __init__(self, plugin_file: Path) -> None:
        self._plugin_file = plugin_file

    @property
    def plugin_file(self) -> Path:
        return self._plugin_file

    def _owns_plugin_file(self) -> bool:
        try:
            return fsops.read_text(self._plugin_file, encoding="utf-8").startswith(self.marker)
        except (OSError, UnicodeError):
            return False

    def install(self) -> None:
        if self._plugin_file.exists() and not self._owns_plugin_file():
            raise click.ClickException(
                f"{self._plugin_file} exists and was not written by thirdeye; "
                "move it aside and try again"
            )
        self._plugin_file.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=self._plugin_file.parent, prefix=f".{self._plugin_file.name}.", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(render(self.source, resolve_command(self.hook_bin)))
            fsops.replace(tmp_name, self._plugin_file)
        except BaseException:
            fsops.unlink(Path(tmp_name), missing_ok=True)
            raise

    def uninstall(self) -> None:
        if self._owns_plugin_file():
            fsops.unlink(self._plugin_file, missing_ok=True)

    def is_installed(self) -> bool:
        return self._owns_plugin_file()
