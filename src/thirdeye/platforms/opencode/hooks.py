"""Fail-open entry point run by the OpenCode plugin.

The plugin only says which session moved and whether it went idle; everything
else is read from OpenCode's database. It starts this process detached and
ignores its output, so nothing here can slow down or break a run.
"""

from __future__ import annotations

import io
import json
import sys
import time
from typing import Any

from thirdeye.config import Config
from thirdeye.platforms.opencode.constants import PLATFORM_NAME, default_database
from thirdeye.platforms.opencode.database import OpenCodeDatabase
from thirdeye.platforms.opencode.sync import now_ms, sync_session
from thirdeye.usage.errlog import log_capture_error

# OpenCode may announce an event moments before the row behind it is readable.
_RETRY_DELAYS_S = (0.1, 0.4, 1.5)


def _read_stdin() -> dict[str, Any]:
    try:
        buffer = getattr(sys.stdin, "buffer", None)
        raw = (
            sys.stdin.read()
            if buffer is None
            else io.TextIOWrapper(buffer, encoding="utf-8").read()
        )
        value = json.loads(raw)
    except (OSError, ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def dispatch(payload: dict[str, Any]) -> None:
    session_id = payload.get("sessionID")
    if not isinstance(session_id, str) or not session_id:
        return
    config = Config.load()
    try:
        path = default_database()
        if not path.is_file():
            raise FileNotFoundError(f"OpenCode database not found: {path}")
        database = OpenCodeDatabase(path)
        at = payload.get("at")
        idle_at = (at if isinstance(at, int) else now_ms()) if payload.get("idle") is True else None
        for delay in (*_RETRY_DELAYS_S, None):
            outcome = sync_session(
                config,
                database,
                session_id,
                idle_at_ms=idle_at,
                close_idle=payload.get("api") == 1,
            )
            if delay is None or (outcome.found and not outcome.pending):
                return
            time.sleep(delay)
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="opencode_sync",
            error=exc,
            platform=PLATFORM_NAME,
            session_id=session_id,
            silent_fallback=True,
        )


def main() -> None:
    try:
        dispatch(_read_stdin())
    except Exception:
        pass
    sys.exit(0)
