"""Stable Copilot platform identifiers and CLI hook vocabulary.

Paths are intentionally absent from this module.  Source paths are resolved at
invocation time by :func:`thirdeye.platforms.copilot.identity.resolve_sources`.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

PLATFORM_NAME = "copilot"
DISPLAY_NAME = "GitHub Copilot CLI"
SOURCE_SCHEMA_VERSION = 1
# Compatibility-friendly names for consumers that refer to the record/event
# envelope rather than the source format.  All three are the same V1 contract.
SCHEMA_VERSION = SOURCE_SCHEMA_VERSION
SOURCE_RECORD_SCHEMA_VERSION = SOURCE_SCHEMA_VERSION
EVENT_ENVELOPE_VERSION = SOURCE_SCHEMA_VERSION

COPILOT_HOME_ENV = "COPILOT_HOME"
HOOKS_DIRECTORY_NAME = "hooks"
OWNED_HOOK_FILENAME = "thirdeye.json"
FOLLOWUP_LEASE_FILENAME = "copilot.followup.json"
HOOK_CONFIG_VERSION = 1
HOOK_TIMEOUT_S = 5

# This is a single dispatcher entrypoint.  The event name is passed as an
# explicit argument rather than needing one installed binary per hook event.
# Runtime registration is deliberately owned by the later composition task.
HOOK_BIN_NAME = "thirdeye-copilot-hook"

# Copilot CLI 1.0.83's documented hook names are camelCase.  The aliases are
# intentionally data-only: installation and hook runtime decide which events
# they support without importing source-resolution code.
CLI_HOOK_EVENT_ALIASES: dict[str, str] = {
    "sessionStart": "session_start",
    "userPromptSubmitted": "user_prompt_submitted",
    "preToolUse": "pre_tool_use",
    "postToolUse": "post_tool_use",
    "postToolUseFailure": "post_tool_use_failure",
    "agentStop": "agent_stop",
    "subagentStart": "subagent_start",
    "subagentStop": "subagent_stop",
    "sessionEnd": "session_end",
    "errorOccurred": "error_occurred",
    "permissionRequest": "permission_request",
    "notification": "notification",
    "preCompact": "pre_compact",
}

CLI_HOOK_EVENTS = tuple(CLI_HOOK_EVENT_ALIASES)
HOOK_EVENT_ALIASES = CLI_HOOK_EVENT_ALIASES
HOOK_EVENTS = CLI_HOOK_EVENTS

# Events installed into repository-local ``.github/hooks/thirdeye.json`` for
# VS Code Agent hooks and GitHub Copilot Coding Agent cloud runners.
PROJECT_HOOK_EVENTS: tuple[str, ...] = (
    "sessionStart",
    "sessionEnd",
    "userPromptSubmitted",
    "preToolUse",
    "postToolUse",
    "postToolUseFailure",
    "agentStop",
    "subagentStart",
    "subagentStop",
    "preCompact",
    "errorOccurred",
)

CLOUD_ENV_VARS: tuple[str, ...] = (
    "THIRDEYE_COPILOT_CLOUD",
    "COPILOT_CLOUD",
    "COPILOT_AGENT_CLOUD",
)


def is_cloud_hosting(env: Mapping[str, str] | None = None) -> bool:
    """Return True when environment variables indicate Copilot Cloud execution."""

    source = env if env is not None else os.environ
    for name in CLOUD_ENV_VARS:
        value = source.get(name, "")
        if isinstance(value, str) and value.strip().lower() in {"1", "true", "yes"}:
            return True
    return False
