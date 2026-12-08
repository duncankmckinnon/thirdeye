from __future__ import annotations

from pathlib import Path

PLATFORM_NAME = "antigravity"
DISPLAY_NAME = "Antigravity"

PLUGIN_DIR_NAME = "thirdeye"
PLUGIN_NAME = "thirdeye"
PLUGIN_DISPLAY_NAME = "thirdeye"
PLUGIN_DESCRIPTION = (
    "Capture local session traces, token usage, and optional Logfire exports from Antigravity."
)
PLUGIN_HOMEPAGE = "https://github.com/duncankmckinnon/thirdeye"
PLUGIN_REPOSITORY = "https://github.com/duncankmckinnon/thirdeye"

HOOK_KEY = "thirdeye"
HOOK_BIN_NAME = "thirdeye-antigravity-hook"
HOOK_TIMEOUT_S = 10

# Flat events take a direct list of hook handler objects in hooks.json.
FLAT_EVENTS: tuple[str, ...] = (
    "SessionStart",
    "PreInvocation",
    "PostInvocation",
    "Stop",
)

# Tool events take a list of matcher groups ({matcher, hooks}) in hooks.json.
# PreToolUse is intentionally omitted because Antigravity requires an explicit
# permission decision ("allow"|"deny"|"ask"|"force_ask") rather than passive
# observation; PostToolUse + transcript_full.jsonl provide complete tool spans.
TOOL_EVENTS: tuple[str, ...] = ("PostToolUse",)

TRACED_EVENTS: tuple[str, ...] = FLAT_EVENTS + TOOL_EVENTS

# Routing/noisy fields omitted from stored event payloads.
STRIP_KEYS = frozenset(
    {
        "conversationId",
        "conversation_id",
        "cwd",
        "workspacePaths",
        "transcriptPath",
        "transcript_path",
        "artifactDirectoryPath",
        "hookEventName",
        "hook_event_name",
    }
)


def default_config_dir() -> Path:
    """Global Antigravity configuration directory (resolved dynamically from HOME)."""
    return Path.home() / ".gemini" / "config"


def default_plugin_dir() -> Path:
    """Global install directory for the thirdeye Antigravity plugin."""
    return default_config_dir() / "plugins" / PLUGIN_DIR_NAME


def default_skills_dir() -> Path:
    """Bundled skills directory inside the thirdeye Antigravity plugin."""
    return default_plugin_dir() / "skills"


def default_antigravity_config_file() -> Path:
    """Antigravity's user config.json (read-only; thirdeye never mutates it)."""
    return default_config_dir() / "config.json"
