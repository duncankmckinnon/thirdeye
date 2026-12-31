"""Write the complete turns of received traces to the session store and export them.

The span log is the source: every pass translates a trace again from the start,
and ``store_session`` skips the events the store already has.
"""

from __future__ import annotations

from typing import Any

from thirdeye import otel_export
from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms import snapshot
from thirdeye.platforms.snapshot_store import (
    _SETTLED_AFTER_MS,
    ABANDONED_AFTER_MS,
    ExportMode,
    store_session,
)
from thirdeye.usage.errlog import log_capture_error

from . import spanlog
from .translate import SessionDraft, drafts_from_trace


def sync_trace(
    config: Config,
    trace_id: str,
    *,
    now_ms: int | None = None,
    export: ExportMode = "recent",
) -> int:
    """Store the trace's complete turns. Returns events added.

    A turn is exported when it is first written, however long ago it ended: it
    may have waited for the spans above it. ``export="all"`` does the same.
    """
    now = snapshot.now_ms() if now_ms is None else now_ms
    # The trace is locked only to read it here and to record the outcome below.
    # A request that delivers spans waits for this lock, and must not wait for
    # sessions to be stored.
    with spanlog.trace_lock(config.root, trace_id):
        state = spanlog.read_state(config.root, trace_id)
        if state.closed:
            return 0
        spans = spanlog.read_spans(config.root, trace_id)
    if not spans:
        return 0

    quiet_ms = now - state.last_received_ms
    abandoned = quiet_ms >= ABANDONED_AFTER_MS
    drafts = drafts_from_trace(spans, abandoned=abandoned, settled=quiet_ms >= _SETTLED_AFTER_MS)
    already_written = set(state.written_turn_ids)
    added = 0
    first_written: list[tuple[SessionDraft, snapshot.Turn]] = []
    for draft in drafts:
        count, ended = _store(config, draft)
        added += count
        first_written.extend((draft, turn) for turn in ended if turn.id not in already_written)

    turn_ids = [turn.id for draft in drafts for turn in draft.session.turns]
    if added or abandoned or not already_written.issuperset(turn_ids):
        _record(config, trace_id, turn_ids, added=added, now=now, close=abandoned)
    if export != "none":
        for draft, turn in first_written:
            _export(config, draft, turn)
    return added


def sync_due(config: Config, *, now_ms: int | None = None, export: ExportMode = "recent") -> int:
    """Sync every trace that may have something new, then delete expired logs.

    Returns events added. A trace that fails is reported and tried again next time.
    """
    now = snapshot.now_ms() if now_ms is None else now_ms
    added = 0
    for trace_id in spanlog.trace_ids(config.root):
        try:
            added += sync_trace(config, trace_id, now_ms=now, export=export)
        except Exception as exc:
            log_capture_error(
                thirdeye_home=config.root,
                phase="otlp_sync",
                error=exc,
                source_path=trace_id,
            )
    spanlog.sweep(config.root, now_ms=now)
    return added


def _store(config: Config, draft: SessionDraft) -> tuple[int, list[snapshot.Turn]]:
    extra: dict[str, Any] = {"service_name": draft.service_name, "trace_ids": [draft.trace_id]}
    if draft.conversation_id and draft.conversation_id != draft.session.id:
        extra["conversation_id"] = draft.conversation_id
    sd = session_dir(config.root, draft.platform, draft.session.id)
    with locked(sd / "otlp-sync.lock", LockMode.EXCLUSIVE):
        return store_session(config, draft.platform, draft.session, extra=extra)


def _record(
    config: Config, trace_id: str, turn_ids: list[str], *, added: int, now: int, close: bool
) -> None:
    """Note what was written, keeping what an append has changed in the meantime."""
    with spanlog.trace_lock(config.root, trace_id):
        state = spanlog.read_state(config.root, trace_id)
        new_ids = [turn_id for turn_id in turn_ids if turn_id not in state.written_turn_ids]
        state.written_turn_ids.extend(new_ids)
        # Ids can be new without added events, if the last pass stopped before this.
        if added or new_ids:
            state.last_written_ms = now
        state.closed = state.closed or close
        spanlog.write_state(config.root, trace_id, state)


def _export(config: Config, draft: SessionDraft, turn: snapshot.Turn) -> None:
    session, platform = draft.session, draft.platform
    try:
        if not config.exports(platform):
            return
        built = snapshot.build_turn(platform, session, turn, trace_session_id=session.id)
        sd = session_dir(config.root, platform, session.id)
        otel_export.export_turn(config, sd, session.id, platform, session.cwd, built)
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="otlp_export",
            error=exc,
            platform=platform,
            session_id=session.id,
        )
