"""Copy Pi sessions into thirdeye's store.

Live capture and importing history are the same operation: read a session file
and append whatever the store does not have yet (see ``snapshot_store``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.pi.constants import PLATFORM_NAME
from thirdeye.platforms.pi.session_file import read_session
from thirdeye.platforms.snapshot import build_turn, now_ms
from thirdeye.platforms.snapshot_store import ExportMode, close_if_stale, store_session, to_export


def sync_file(
    config: Config,
    path: Path,
    *,
    idle_at_ms: int | None = None,
    export: ExportMode = "recent",
) -> int:
    """Bring thirdeye's copy of one session up to date. Returns events added.

    ``idle_at_ms`` is when Pi reported that it had finished working, if it did.
    """
    sd = session_dir(config.root, PLATFORM_NAME, read_session(path).id)
    sd.mkdir(parents=True, exist_ok=True)
    with locked(sd / "pi-sync.lock", LockMode.EXCLUSIVE):
        # Read again under the lock, so a slower process cannot append older data.
        session = read_session(path)
        now = now_ms()
        for turn in session.turns:
            if idle_at_ms is not None and turn.last_activity_ms <= idle_at_ms:
                turn.close()
            elif turn.status is None:
                close_if_stale(session, turn, now)
        extra: dict[str, Any] = {}
        if session.forked_from:
            extra["forked_from"] = session.forked_from
        count, ended = store_session(config, PLATFORM_NAME, session, extra=extra)

    if config.logfire.enabled and config.logfire.token:
        from thirdeye.otel_export import export_turn

        for turn in to_export(ended, export, now):
            built = build_turn(PLATFORM_NAME, session, turn, trace_session_id=session.id)
            export_turn(config, sd, session.id, PLATFORM_NAME, session.cwd, built)
    return count
