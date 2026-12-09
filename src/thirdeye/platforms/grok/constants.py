from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

PLATFORM_NAME = "grok"
DISPLAY_NAME = "Grok Build"

HOOK_BIN_NAME = "thirdeye-grok-hook"
HOOK_TIMEOUT_S = 10
GROK_HOME_ENV = "GROK_HOME"

# Passive / non-blocking hook events for xai-org/grok-build.
# PreToolUse is intentionally omitted so thirdeye never acts as a permission gate.
TRACED_EVENTS: tuple[str, ...] = (
    "SessionStart",
    "UserPromptSubmit",
    "PostToolUse",
    "PostToolUseFailure",
    "PermissionDenied",
    "Stop",
    "StopFailure",
    "StopCancelled",
    "SubagentStart",
    "SubagentStop",
    "PreCompact",
    "PostCompact",
    "SessionEnd",
)

# Routing/noisy envelope fields omitted from stored event payloads.
STRIP_KEYS = frozenset(
    {
        "sessionId",
        "session_id",
        "cwd",
        "workspaceRoot",
        "transcriptPath",
        "transcript_path",
        "hookEventName",
        "hook_event_name",
    }
)

GROK_HOOKS_FILE = Path.home() / ".grok" / "hooks" / "thirdeye.json"


def grok_home() -> Path:
    """Resolve Grok Build's home directory dynamically from ``GROK_HOME`` or ``~/.grok``."""
    override = os.environ.get(GROK_HOME_ENV, "").strip()
    if override:
        return Path(override).expanduser()
    return Path.home() / ".grok"


def default_hooks_file() -> Path:
    """Default user-level Grok Build hook file (``$GROK_HOME/hooks/thirdeye.json``)."""
    return grok_home() / "hooks" / "thirdeye.json"


def sessions_dir() -> Path:
    """Root directory where Grok Build stores session transcripts and summaries."""
    return grok_home() / "sessions"


def _is_truthy_env(environ: Mapping[str, str], name: str) -> bool:
    return environ.get(name, "").strip().lower() in {"1", "true", "yes"}


def is_cloud_hosting(env: Mapping[str, str] | None = None) -> bool:
    """Return True when Grok / Cursor Cloud VM hosting is indicated by environment."""
    environ = os.environ if env is None else env
    for key in (
        "THIRDEYE_GROK_CLOUD",
        "GROK_CLOUD",
        "THIRDEYE_CURSOR_CLOUD",
        "CURSOR_CLOUD",
    ):
        if _is_truthy_env(environ, key):
            return True
    for key in ("GROK_TRACE_HOSTING", "CURSOR_TRACE_HOSTING"):
        if environ.get(key, "").strip().lower() == "cloud":
            return True
    return False
