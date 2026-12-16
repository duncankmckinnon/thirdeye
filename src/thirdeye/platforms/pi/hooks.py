"""Fail-open entry point run by the Pi extension.

The extension only says which session file moved and whether Pi finished
working; everything else is read from that file, which Pi has already written by
then. It starts this process detached and ignores its output, so nothing here
can slow down or break a run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from thirdeye.config import Config
from thirdeye.platforms.pi.constants import PLATFORM_NAME
from thirdeye.platforms.pi.sync import sync_file
from thirdeye.platforms.snapshot import now_ms
from thirdeye.usage.errlog import log_capture_error


def _read_argument(argv: list[str]) -> dict[str, Any]:
    try:
        value = json.loads(argv[0])
    except (IndexError, ValueError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def dispatch(payload: dict[str, Any]) -> None:
    file = payload.get("file")
    if not isinstance(file, str) or not file:
        return
    config = Config.load()
    try:
        at = payload.get("at")
        idle_at = (at if isinstance(at, int) else now_ms()) if payload.get("idle") is True else None
        sync_file(config, Path(file), idle_at_ms=idle_at)
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="pi_sync",
            error=exc,
            platform=PLATFORM_NAME,
            silent_fallback=True,
        )


def main() -> None:
    try:
        dispatch(_read_argument(sys.argv[1:]))
    except Exception:
        pass
    sys.exit(0)
