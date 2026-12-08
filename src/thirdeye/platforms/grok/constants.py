from __future__ import annotations

import os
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
