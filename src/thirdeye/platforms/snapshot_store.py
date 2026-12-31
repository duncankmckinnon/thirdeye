"""Append a harness session to thirdeye's store, skipping what it already has.

Live capture and importing history are the same operation: read the session
from the harness's own storage and append whatever is missing. Every stored
event carries the harness id it came from in ``source_id``, so the append-only
log is itself the record of what has been captured. Repeated, concurrent and
out-of-order triggers are all harmless.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from thirdeye.config import Config
from thirdeye.meta import read_meta, write_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.snapshot import (
    ModelCall,
    Note,
    Session,
    Turn,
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
# Without a signal that the harness went idle, a turn is over once its final
# answer has stood this long.
_SETTLED_AFTER_MS = 60 * 1000
# Without that signal, an unfinished turn in a session untouched for this long
# was abandoned rather than still running.
ABANDONED_AFTER_MS = 60 * 60 * 1000

# ``(type, source id, time, data, call)``
_Event = tuple[str, str, int, dict[str, Any], ModelCall | None]


def close_if_stale(session: Session, turn: Turn, now: int) -> None:
    """Settle a turn nothing has reported finished, once it clearly is."""
    answered = bool(turn.calls) and turn.calls[-1].is_final
    if (answered and turn.last_activity_ms < now - _SETTLED_AFTER_MS) or (
        session.updated_ms < now - ABANDONED_AFTER_MS
    ):
        turn.close()


def to_export(turns: list[Turn], mode: ExportMode, now: int) -> list[Turn]:
    if mode == "none":
        return []
    if mode == "all":
        return turns
    return [turn for turn in turns if (turn.end_ms or 0) >= now - _EXPORT_WINDOW_MS]


def _captured_ids(sd: Path) -> set[str]:
    if meta_path(sd).is_file():
        return {
            str(data["source_id"])
            for event in SessionReader(sd).iter_events()
            if isinstance(data := event.get("data"), dict) and data.get("source_id")
        }
    return set()


def _turn_events(turn: Turn) -> list[_Event]:
    """``(type, source id, time, data, call)`` for everything settled so far."""
    events: list[_Event] = []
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
            *call.extra.items(),
        ):
            if value not in (None, "", {}):
                step[key] = value
        event_type = "assistant_step" if call.kind == "chat" else "compaction"
        events.append((event_type, f"step:{call.id}", call.start_ms, step, call))
        for tool in call.tools:
            if tool.settled or turn.status is not None:
                at = tool.end_ms or tool.start_ms
                data = {**tool_data(tool), **tool.extra}
                events.append(("tool_result", f"tool:{tool.id}", at, data, tool.nested))
    if turn.status is not None:
        events.extend(
            (extra.type, f"extra:{extra.id}", extra.ts_ms, extra.data, None)
            for extra in turn.extras
        )
    # Stable, so a step stays ahead of its own tools when their times tie.
    events.sort(key=lambda event: event[2])
    if turn.status is not None:
        end: dict[str, Any] = {"response": final_text(turn), "status": turn.status}
        if turn.error:
            end["error"] = turn.error
        end_ms = turn.end_ms or turn.last_activity_ms
        events.append(("assistant_message", f"end:{turn.id}", end_ms, end, None))
    return events


def _usage_row(platform: str, session: Session, call: ModelCall, seq: int) -> UsageRow | None:
    usage = call.usage
    if not usage.get("input_tokens") and not usage.get("output_tokens"):
        return None
    return UsageRow(
        session_id=session.id,
        seq=seq,
        call_id=call.id,
        ts=iso_ms(call.end_ms or call.start_ms),
        platform=platform,
        provider_name=provider_name(call),
        response_model=call.model or "unknown",
        input_tokens=usage.get("input_tokens", 0),
        output_tokens=usage.get("output_tokens", 0),
        operation_name="chat",
        cache_read_input_tokens=usage.get("cache_read_input_tokens"),
        cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
        reasoning_output_tokens=usage.get("reasoning_output_tokens"),
    )


def _pending(session: Session, captured: set[str]) -> list[tuple[Turn | None, _Event]]:
    """Everything the store lacks, oldest first."""
    pending: list[tuple[Turn | None, _Event]] = []
    notes = sorted(session.notes, key=lambda note: note.ts_ms)
    for turn in session.turns:
        while notes and notes[0].ts_ms < turn.start_ms:
            pending.append((None, _note_event(notes.pop(0))))
        pending.extend((turn, event) for event in _turn_events(turn))
    pending.extend((None, _note_event(note)) for note in notes)
    return [(turn, event) for turn, event in pending if event[1] not in captured]


def _note_event(note: Note) -> _Event:
    return note.type, f"note:{note.id}", note.ts_ms, note.data, note.call


def _merge_list_meta(current: dict[str, Any], extra: dict[str, Any]) -> None:
    """Add the new items of each list in ``extra`` to the same list in ``current``."""
    for key, value in extra.items():
        if not isinstance(value, list) or not isinstance(current.get(key, []), list):
            continue
        merged: list[Any] = []
        for item in [*current.get(key, []), *value]:
            if item not in merged:
                merged.append(item)
        current[key] = merged


def store_session(
    config: Config, platform: str, session: Session, *, extra: dict[str, Any]
) -> tuple[int, list[Turn]]:
    """Append what is missing. Returns the count and the turns that just ended.

    Call it holding the session's sync lock, with a ``session`` read under that
    same lock, so a slower process cannot append older data.
    """
    sd = session_dir(config.root, platform, session.id)
    captured = _captured_ids(sd)
    pending = _pending(session, captured)
    if not pending:
        return 0, []

    is_new = not meta_path(sd).is_file()
    writer = Store(config).open_session(session.id, platform=platform, cwd=session.cwd, extra=extra)
    usage_rows: list[UsageRow] = []
    ended: list[Turn] = []
    tags: list[tuple[int, str]] = []
    try:
        if is_new:
            writer._meta.started_at = iso_ms(session.created_ms)
        else:
            # `open_session` ignores `extra` for a session that already exists.
            _merge_list_meta(writer._meta.extra, extra)
        if session.title:
            writer._meta.extra["title"] = session.title
        for turn, (event_type, source_id, at_ms, data, call) in pending:
            owner = {"turn_id": turn.id} if turn is not None else {}
            seq = writer.append(
                event_type, {**data, **owner, "source_id": source_id}, ts=iso_ms(at_ms)
            )
            if call is not None and (row := _usage_row(platform, session, call, seq)) is not None:
                usage_rows.append(row)
            if event_type in ("user_message", "steering_message") and "source" not in data:
                tags.extend((seq, tag) for tag in extract_hashtags(data["prompt"]))
            if turn is not None and event_type == "assistant_message":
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
