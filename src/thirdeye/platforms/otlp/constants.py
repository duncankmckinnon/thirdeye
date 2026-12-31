"""Fixed values shared by the OTLP receiver."""

from __future__ import annotations

# The agents thirdeye has an adapter for. Received sessions never use their names.
BUILTIN_PLATFORMS = frozenset(
    {"claude", "codex", "cursor", "copilot", "antigravity", "grok", "opencode", "pi"}
)
PLATFORM_FALLBACK = "otlp"
DEFAULT_PORT = 4318
MAX_BODY_BYTES = 16 * 1024 * 1024
OWN_SCOPE_NAME = "thirdeye"
LOG_RETENTION_MS = 7 * 24 * 60 * 60 * 1000
