"""Copy OpenCode sessions into thirdeye's store.

Live capture and importing history are the same operation: read a session from
OpenCode's database and append whatever the store does not have yet. Every
stored event carries the OpenCode id it came from in ``source_id``, so the
append-only log is itself the record of what has been captured. Repeated,
concurrent and out-of-order triggers are all harmless.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.meta import read_meta, write_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.opencode.constants import PLATFORM_NAME
from thirdeye.platforms.opencode.database import ModelCall, OpenCodeDatabase, Session, Turn
from thirdeye.platforms.opencode.tracing import (
    build_turn,
    final_text,
    iso_ms,
    provider_name,
    tool_data,
)
from thirdeye.reader import SessionReader
from thirdeye.store import Store
from thirdeye.tags import TagStore, extract_hashtags
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow

ExportMode = Literal["recent", "none", "all"]

# Installing thirdeye, or resuming an old session, captures that session's
# whole history locally. Only work that just finished is also exported, so
# neither floods Logfire with old turns.
_EXPORT_WINDOW_MS = 10 * 60 * 1000
# OpenCode 1 does not record going idle, so without its signal a turn is over
# once its final answer has stood this long.
_SETTLED_AFTER_MS = 60 * 1000
# Without a signal from OpenCode, an unfinished turn in a session untouched
# for this long was abandoned rather than still running.
_ABANDONED_AFTER_MS = 60 * 60 * 1000
_MAX_PARENT_DEPTH = 16
# Session ids become directory names.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}")


def is_valid_session_id(value: object) -> bool:
    return isinstance(value, str) and _SESSION_ID_RE.fullmatch(value) is not None


def now_ms() -> int:
    return time.time_ns() // 1_000_000


@dataclass
class SyncOutcome:
    found: bool = False
    events: int = 0
    # A turn OpenCode said had ended by ``idle_at_ms`` is still open in the
    # database, so it is worth reading again in a moment.
    pending: bool = False


def _captured_ids(sd: Path) -> set[str]:
    if meta_path(sd).is_file():
        return {
            str(data["source_id"])
            for event in SessionReader(sd).iter_events()
            if isinstance(data := event.get("data"), dict) and data.get("source_id")
        }
    return set()


def _turn_events(turn: Turn) -> list[tuple[str, str, int, dict[str, Any], ModelCall | None]]:
    """``(type, source id, time, data, call)`` for everything settled so far."""
    events: list[tuple[str, str, int, dict[str, Any], ModelCall | None]] = []
    for index, prompt in enumerate(turn.prompts):
        data: dict[str, Any] = {"prompt": prompt.text}
        if prompt.source != "user":
            data["source"] = prompt.source
        if prompt.files:
            data["files"] = prompt.files
        # Only the first prompt opens a turn; `user_message` is what readers
        # split turns on.
        event_type = "user_message" if index == 0 else "steering_message"
        events.append((event_type, f"prompt:{prompt.id}", prompt.ts_ms, data, None))
    for call in turn.calls:
        if call.end_ms is None and turn.status is None:
            continue
        step: dict[str, Any] = {"model": call.model, "provider": provider_name(call)}
        for key, value in (
            ("text", call.text),
            ("reasoning", call.reasoning),
            ("agent", call.agent),
            ("finish", call.finish),
            ("error", call.error),
            ("usage", call.usage),
            ("cost_usd", call.cost_usd),
        ):
            if value:
                step[key] = value
        event_type = "assistant_step" if call.kind == "chat" else "compaction"
        events.append((event_type, f"step:{call.id}", call.start_ms, step, call))
        for tool in call.tools:
            if tool.settled or turn.status is not None:
                at = tool.end_ms or tool.start_ms
                events.append(("tool_result", f"tool:{tool.id}", at, tool_data(tool), None))
    # Stable, so a step stays ahead of its own tools when their times tie.
    events.sort(key=lambda event: event[2])
    if turn.status is not None:
        end: dict[str, Any] = {"response": final_text(turn), "status": turn.status}
        if turn.error:
            end["error"] = turn.error
        end_ms = turn.end_ms or turn.last_activity_ms
        events.append(("assistant_message", f"end:{turn.id}", end_ms, end, None))
    return events


def _usage_row(session: Session, call: ModelCall, seq: int) -> UsageRow | None:
    usage = call.usage
    if not usage.get("input_tokens") and not usage.get("output_tokens"):
        return None
    return UsageRow(
        session_id=session.id,
        seq=seq,
        call_id=call.id,
        ts=iso_ms(call.end_ms or call.start_ms),
        platform=PLATFORM_NAME,
        provider_name=provider_name(call),
        response_model=call.model or "unknown",
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        operation_name="chat",
        cache_read_input_tokens=usage.get("cache_read_input_tokens"),
        cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
        reasoning_output_tokens=usage.get("reasoning_output_tokens"),
    )


def _store_session(config: Config, sd: Path, session: Session) -> tuple[int, list[Turn]]:
    """Append what is missing. Returns the count and the turns that just ended."""
    captured = _captured_ids(sd)
    pending = [
        (turn, event)
        for turn in session.turns
        for event in _turn_events(turn)
        if event[1] not in captured
    ]
    if not pending:
        return 0, []

    is_new = not meta_path(sd).is_file()
    extra: dict[str, Any] = {"opencode_version": session.version}
    if session.parent_id:
        extra["parent_session_id"] = session.parent_id
    writer = Store(config).open_session(
        session.id, platform=PLATFORM_NAME, cwd=session.cwd, extra=extra
    )
    usage_rows: list[UsageRow] = []
    ended: list[Turn] = []
    tags: list[tuple[int, str]] = []
    try:
        if is_new:
            writer._meta.started_at = iso_ms(session.created_ms)
        writer._meta.extra["title"] = session.title
        for turn, (event_type, source_id, at_ms, data, call) in pending:
            seq = writer.append(
                event_type,
                {**data, "turn_id": turn.id, "source_id": source_id},
                ts=iso_ms(at_ms),
            )
            if call is not None and (row := _usage_row(session, call, seq)) is not None:
                usage_rows.append(row)
            if event_type in ("user_message", "steering_message") and "source" not in data:
                tags.extend((seq, tag) for tag in extract_hashtags(data["prompt"]))
            if event_type == "assistant_message":
                ended.append(turn)
    finally:
        writer.flush_and_detach()

    UsageStore(sd).append(usage_rows)
    if tags:
        store = TagStore(sd)
        for seq, tag in tags:
            store.add(seq, tag, source="auto")
        meta = read_meta(meta_path(sd))
        if meta is not None:
            meta.tag_count = store.tagged_seq_count()
            write_meta(meta_path(sd), meta)
    return len(pending), ended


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
            built = build_turn(session, turn, trace_session_id=session.id)
            export_turn(config, sd, session.id, PLATFORM_NAME, session.cwd, built)
            continue
        # A subagent runs in its own OpenCode session, and in V2 can outlive
        # the turn that started it, so it is exported on its own and attached
        # to the tool call that launched it.
        root_id, tool_id = dispatch
        root_dir = session_dir(config.root, PLATFORM_NAME, root_id)
        built = build_turn(session, turn, trace_session_id=root_id)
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
            answered = bool(turn.calls) and turn.calls[-1].is_final
            if (answered and turn.last_activity_ms < now - _SETTLED_AFTER_MS) or (
                session.updated_ms < now - _ABANDONED_AFTER_MS
            ):
                turn.close()
        count, ended = _store_session(config, sd, session)
    if export == "recent":
        ended = [turn for turn in ended if (turn.end_ms or 0) >= now - _EXPORT_WINDOW_MS]
    if export != "none":
        _export(config, database, sd, session, ended)
    return SyncOutcome(found=True, events=count, pending=pending)
