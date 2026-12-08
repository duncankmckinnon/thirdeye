"""Pure helpers for classifying hook payload provenance."""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

from thirdeye.platforms.copilot.constants import CLI_HOOK_EVENT_ALIASES

_KNOWN_PLATFORMS = frozenset({"claude", "codex", "cursor", "copilot", "antigravity", "grok"})
_CURSOR_MARKERS = ("cursor_version", "composer_mode")
# Copilot CLI natively emits camelCase hook names.  Those names are not Cursor
# evidence when the expected platform is Copilot; Cursor-only camelCase events
# remain foreign.
_COPILOT_CAMEL_EVENTS = frozenset(CLI_HOOK_EVENT_ALIASES)
_GROK_SNAKE_EVENTS = frozenset(
    {
        "session_start",
        "session_end",
        "user_prompt_submit",
        "pre_tool_use",
        "post_tool_use",
        "post_tool_use_failure",
        "permission_denied",
        "notification",
        "subagent_start",
        "subagent_stop",
        "stop",
        "stop_failure",
        "stop_cancelled",
        "pre_compact",
        "post_compact",
    }
)


def foreign_payload_reason(
    payload: dict[str, Any],
    expected: str,
    *,
    env: Mapping[str, str] | None = None,
) -> str | None:
    """Return positive evidence of a foreign origin, otherwise ``None``.

    The classifier intentionally fails open: fields that do not provide an
    unambiguous platform signal are ignored.
    """
    if expected not in _KNOWN_PLATFORMS:
        return None

    active_env = env if env is not None else os.environ
    grok_event = active_env.get("GROK_HOOK_EVENT")
    if expected != "grok" and isinstance(grok_event, str) and grok_event.strip():
        return f"Grok hook environment GROK_HOOK_EVENT={grok_event} received for {expected}"

    if expected != "cursor":
        for marker in _CURSOR_MARKERS:
            if marker in payload:
                return f"Cursor marker {marker} present"

    event_name = payload.get("hook_event_name")
    if not isinstance(event_name, str) or not event_name:
        return None

    first_character = event_name[0]
    if first_character.islower() and expected != "cursor":
        if expected == "copilot" and event_name in _COPILOT_CAMEL_EVENTS:
            return None
        if expected == "grok" and (
            event_name in _GROK_SNAKE_EVENTS
            or (isinstance(grok_event, str) and bool(grok_event.strip()))
        ):
            return None
        return f"Cursor event {event_name} received for {expected}"
    if first_character.isupper() and expected == "cursor":
        return f"PascalCase event {event_name} received for cursor"

    return None
