"""Copy OpenCode sessions into thirdeye's store.

Live capture and importing history are the same operation: read a session from
OpenCode's database and append whatever the store does not have yet (see
``snapshot_store``).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.opencode.constants import PLATFORM_NAME
from thirdeye.platforms.opencode.database import OpenCodeDatabase
from thirdeye.platforms.snapshot import Session, Turn, build_turn, now_ms
from thirdeye.platforms.snapshot_store import ExportMode, close_if_stale, store_session, to_export

_MAX_PARENT_DEPTH = 16
# Session ids become directory names.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


def is_valid_session_id(value: object) -> bool:
    return isinstance(value, str) and _SESSION_ID_RE.fullmatch(value) is not None


@dataclass
class SyncOutcome:
    found: bool = False
    events: int = 0
    # A turn OpenCode said had ended by ``idle_at_ms`` is still open in the
    # database, so it is worth reading again in a moment.
    pending: bool = False


def _dispatching_tool(database: OpenCodeDatabase, session: Session) -> tuple[str, str] | None:
    """``(root session id, tool call id)`` a subagent session hangs from."""
    tool_id: str | None = None
    child_id, parent_id = session.id, session.parent_id
    for _ in range(_MAX_PARENT_DEPTH):
        if parent_id is None:
            return (child_id, tool_id) if tool_id else None
        if not is_valid_session_id(parent_id):
            return None
        parent = database.read(parent_id)
        if parent is None:
            return None
        if tool_id is None:
            tool_id = next(
                (
                    tool.id
                    for turn in parent.turns
                    for call in turn.calls
                    for tool in call.tools
                    if tool.child_session_id == session.id
                ),
                None,
            )
            if tool_id is None:
                return None
        child_id, parent_id = parent.id, parent.parent_id
    return None


def _export(
    config: Config, database: OpenCodeDatabase, sd: Path, session: Session, turns: list[Turn]
) -> None:
    from thirdeye.otel_export import export_subagent_turn, export_turn

    if not turns or not config.logfire.enabled or not config.logfire.token:
        return
    dispatch = _dispatching_tool(database, session) if session.parent_id else None
    for turn in turns:
        if dispatch is None:
            built = build_turn(PLATFORM_NAME, session, turn, trace_session_id=session.id)
            export_turn(config, sd, session.id, PLATFORM_NAME, session.cwd, built)
            continue
        # A subagent runs in its own OpenCode session, and in V2 can outlive
        # the turn that started it, so it is exported on its own and attached
        # to the tool call that launched it.
        root_id, tool_id = dispatch
        root_dir = session_dir(config.root, PLATFORM_NAME, root_id)
        built = build_turn(PLATFORM_NAME, session, turn, trace_session_id=root_id)
        export_subagent_turn(
            config, root_dir, root_id, PLATFORM_NAME, session.cwd, built, tool_use_id=tool_id
        )


def sync_session(
    config: Config,
    database: OpenCodeDatabase,
    session_id: str,
    *,
    idle_at_ms: int | None = None,
    close_idle: bool = False,
    export: ExportMode = "recent",
) -> SyncOutcome:
    """Bring thirdeye's copy of one session up to date.

    ``idle_at_ms`` is when OpenCode reported the session idle, if it did.
    ``close_idle`` says that report is the only evidence there will be, which
    is the case for OpenCode 1; OpenCode 2 also writes it to the database.
    """
    if not is_valid_session_id(session_id):
        return SyncOutcome()
    sd = session_dir(config.root, PLATFORM_NAME, session_id)
    if database.read(session_id) is None:
        return SyncOutcome()
    sd.mkdir(parents=True, exist_ok=True)
    with locked(sd / "opencode-sync.lock", LockMode.EXCLUSIVE):
        # Read under the lock, so a slower process cannot append older data.
        session = database.read(session_id)
        if session is None:
            return SyncOutcome()
        pending = False
        now = now_ms()
        for turn in session.turns:
            if turn.status is not None:
                continue
            if idle_at_ms is not None and turn.last_activity_ms <= idle_at_ms:
                if close_idle:
                    turn.close()
                else:
                    pending = True
                continue
            # OpenCode 1 does not record going idle.
            close_if_stale(session, turn, now)
        extra: dict[str, Any] = {"opencode_version": session.version}
        if session.parent_id:
            extra["parent_session_id"] = session.parent_id
        count, ended = store_session(config, PLATFORM_NAME, session, extra=extra)
    _export(config, database, sd, session, to_export(ended, export, now))
    return SyncOutcome(found=True, events=count, pending=pending)
