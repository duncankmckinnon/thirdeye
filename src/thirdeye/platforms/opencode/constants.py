from __future__ import annotations

import os
from pathlib import Path

PLATFORM_NAME = "opencode"
DISPLAY_NAME = "OpenCode"

HOOK_BIN_NAME = "thirdeye-opencode-hook"

DATABASE_ENV = "OPENCODE_DB"
CONFIG_DIR_ENV = "OPENCODE_CONFIG_DIR"
DATABASE_NAME = "opencode.db"

# OpenCode 1 and 2 both discover single-file plugins in this directory.
PLUGIN_DIR_NAME = "plugins"
PLUGIN_FILE_NAME = "thirdeye.js"


def _xdg_dir(variable: str, *fallback: str) -> Path:
    # OpenCode resolves XDG directories the same way on every platform,
    # Windows included, so there is no APPDATA branch here.
    override = os.environ.get(variable, "").strip()
    return Path(override) if override else Path.home().joinpath(*fallback)


def data_dir() -> Path:
    return _xdg_dir("XDG_DATA_HOME", ".local", "share") / "opencode"


def default_database() -> Path:
    """OpenCode's session database, honouring ``OPENCODE_DB`` as OpenCode does."""
    override = os.environ.get(DATABASE_ENV, "").strip()
    if override and override != ":memory:":
        path = Path(override)
        return path if path.is_absolute() else data_dir() / path
    return data_dir() / DATABASE_NAME


def default_config_dir() -> Path:
    override = os.environ.get(CONFIG_DIR_ENV, "").strip()
    if override:
        return Path(override)
    return _xdg_dir("XDG_CONFIG_HOME", ".config") / "opencode"


def default_plugin_file() -> Path:
    return default_config_dir() / PLUGIN_DIR_NAME / PLUGIN_FILE_NAME
