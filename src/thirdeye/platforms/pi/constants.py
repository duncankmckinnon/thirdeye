from __future__ import annotations

import json
import os
from pathlib import Path

PLATFORM_NAME = "pi"
DISPLAY_NAME = "Pi"

HOOK_BIN_NAME = "thirdeye-pi-hook"

AGENT_DIR_ENV = "PI_CODING_AGENT_DIR"
SESSION_DIR_ENV = "PI_CODING_AGENT_SESSION_DIR"


def agent_dir() -> Path:
    override = os.environ.get(AGENT_DIR_ENV, "").strip()
    return Path(override).expanduser() if override else Path.home() / ".pi" / "agent"


def sessions_dir() -> Path:
    """Where Pi saves sessions, honouring its environment variable and setting.

    A relative ``sessionDir`` setting means a different folder in every
    project, so it cannot be followed from here.
    """
    override = os.environ.get(SESSION_DIR_ENV, "").strip()
    if not override:
        try:
            settings = json.loads((agent_dir() / "settings.json").read_text(encoding="utf-8"))
        except (OSError, ValueError, RecursionError):
            settings = None
        configured = settings.get("sessionDir") if isinstance(settings, dict) else None
        if isinstance(configured, str) and Path(configured).expanduser().is_absolute():
            override = configured
    return Path(override).expanduser() if override else agent_dir() / "sessions"


def default_extension_file() -> Path:
    return agent_dir() / "extensions" / "thirdeye.js"
