"""Read OpenCode sessions from its SQLite database, read-only.

OpenCode 1 and OpenCode 2 share one database file but not one schema:

- V1 keeps ``session``, ``message`` and ``part``. Each assistant message names
  the user message it answers in ``parentID``, which is what makes a turn.
- V2 keeps ``session_v2``, ``session_message`` and ``session_part``. An
  ``idle`` row closes each turn and carries its outcome.

Upgrading copies V1 sessions into the V2 tables under the same session,
message and tool call ids, but without ``idle`` rows and with message content
inline instead of in ``session_part``. Both readers below therefore produce
the same ids for the same work, and the V2 reader also splits turns where a
new prompt follows a finished answer.

Nothing here writes to the database, and nothing here knows about thirdeye's
store.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from thirdeye.tracing.model import TurnStatus, UsageDict

_BUSY_TIMEOUT_S = 5.0
# Finish reasons after which the model is called again in the same turn.
_CONTINUING_FINISHES = frozenset({"tool-calls", "unknown", ""})
_ABORT_ERRORS = frozenset({"MessageAbortedError", "AbortError", "aborted", "interrupted"})
_SETTLED_TOOL_STATUSES = frozenset({"completed", "error"})


@dataclass
class ToolCall:
    id: str
    name: str
    status: str
    start_ms: int
    end_ms: int | None
    input: Any = None
    output: Any = None
    error: str | None = None
    child_session_id: str | None = None

    @property
    def settled(self) -> bool:
        return self.status in _SETTLED_TOOL_STATUSES


@dataclass
class ModelCall:
    """One model request: an assistant message, or a compaction."""

    id: str
    provider: str
    model: str
    agent: str
    start_ms: int
    end_ms: int | None
    finish: str = ""
    text: str = ""
    reasoning: str = ""
    tools: list[ToolCall] = field(default_factory=list)
    usage: UsageDict = field(default_factory=lambda: UsageDict())
    cost_usd: float | None = None
    error: str | None = None
    aborted: bool = False
    kind: str = "chat"  # "chat" | "compaction"

    @property
    def is_final(self) -> bool:
        """Whether OpenCode would not call the model again after this."""
        if self.end_ms is None:
            return False
        return self.error is not None or self.finish not in _CONTINUING_FINISHES


@dataclass
class Prompt:
    id: str
    text: str
    ts_ms: int
    source: str = "user"  # "user" | "subagent" | "synthetic" | "compaction"
    files: list[str] = field(default_factory=list)


@dataclass
class Turn:
    """Everything between one prompt and OpenCode going idle."""

    id: str
    start_ms: int
    prompts: list[Prompt] = field(default_factory=list)
    calls: list[ModelCall] = field(default_factory=list)
    # None while the turn may still be running.
    status: TurnStatus | None = None
    end_ms: int | None = None
    error: str | None = None

    @property
    def last_activity_ms(self) -> int:
        times = [self.start_ms, *(prompt.ts_ms for prompt in self.prompts)]
        for call in self.calls:
            times.append(call.end_ms or call.start_ms)
            times.extend(tool.end_ms or tool.start_ms for tool in call.tools)
        return max(times)

    def close(self, *, end_ms: int | None = None) -> None:
        """Settle a turn that OpenCode left without an explicit outcome."""
        if self.status is not None:
            return
        last = self.calls[-1] if self.calls else None
        if last is not None and last.aborted:
            self.status = "interrupted"
        elif last is not None and last.error is not None:
            self.status = "errored"
        elif last is not None and last.is_final:
            self.status = "completed"
        else:
            self.status = "interrupted"
        self.error = self.error or (last.error if last is not None else None)
        self.end_ms = end_ms if end_ms is not None else self.last_activity_ms


@dataclass
class Session:
    id: str
    parent_id: str | None
    cwd: str
    title: str
    version: str
    created_ms: int
    updated_ms: int
    turns: list[Turn] = field(default_factory=list)


def _loads(value: object) -> dict[str, Any]:
    if not isinstance(value, str):
        return {}
    try:
        loaded = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _int(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return int(value)


def _usage(tokens: object) -> UsageDict:
    """Convert OpenCode token counts to thirdeye's inclusive convention.

    OpenCode reports disjoint buckets: ``input`` excludes cache reads and
    writes, and ``output`` excludes reasoning. ``UsageRow``, ``genai-prices``
    and the OTel export all expect totals that include them.
    """
    raw = _dict(tokens)
    if not raw:
        return {}
    cache = _dict(raw.get("cache"))
    read, write = _int(cache.get("read")) or 0, _int(cache.get("write")) or 0
    reasoning = _int(raw.get("reasoning")) or 0
    return {
        "input_tokens": (_int(raw.get("input")) or 0) + read + write,
        "output_tokens": (_int(raw.get("output")) or 0) + reasoning,
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write,
        "reasoning_output_tokens": reasoning,
    }


def _cost(value: object) -> float | None:
    # OpenCode records 0 both for free models and for models it cannot price,
    # so a zero says nothing.
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        return None
    return float(value)


def _error(value: object) -> tuple[str | None, bool]:
    """Return ``(message, was_aborted)`` for a V1 or V2 error object."""
    raw = _dict(value)
    if not raw:
        return None, False
    kind = str(raw.get("name") or raw.get("type") or "error")
    message = _dict(raw.get("data")).get("message") or raw.get("message") or kind
    aborted = kind in _ABORT_ERRORS or kind.rsplit(".", 1)[-1] in _ABORT_ERRORS
    return str(message), aborted


def _child_session_id(state: dict[str, Any]) -> str | None:
    metadata = _dict(state.get("metadata"))
    value = metadata.get("sessionId") or metadata.get("sessionID")
    return value if isinstance(value, str) and value else None


def _has_columns(db: sqlite3.Connection, table: str, *columns: str) -> bool:
    present = {str(row["name"]) for row in db.execute(f'PRAGMA table_info("{table}")')}
    return set(columns) <= present


class OpenCodeDatabase:
    """Read-only view of one OpenCode database file."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _connect(self) -> sqlite3.Connection:
        # Not immutable=1: that would ignore rows still in OpenCode's live WAL.
        uri = self.path.resolve().as_uri() + "?mode=ro"
        db = sqlite3.connect(uri, uri=True, timeout=_BUSY_TIMEOUT_S)
        db.row_factory = sqlite3.Row
        return db

    def sessions(self, *, since_ms: int = 0) -> list[str]:
        """Ids of sessions updated at or after ``since_ms``, oldest first."""
        found: dict[str, int] = {}
        with closing(self._connect()) as db:
            for table in ("session", "session_v2"):
                if not _has_columns(db, table, "id", "time_created", "time_updated"):
                    continue
                for row in db.execute(
                    f"SELECT id, time_created FROM {table} WHERE time_updated >= ?", (since_ms,)
                ):
                    found[str(row["id"])] = int(row["time_created"])
        return sorted(found, key=lambda session_id: (found[session_id], session_id))

    def read(self, session_id: str) -> Session | None:
        """Read one session from whichever schema holds it, newest first."""
        with closing(self._connect()) as db:
            # One transaction, so a session being written is read consistently.
            db.execute("BEGIN")
            for table, read_turns in (("session_v2", _read_v2_turns), ("session", _read_v1_turns)):
                if not _has_columns(db, table, "id", "directory", "time_created"):
                    continue
                row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (session_id,)).fetchone()
                if row is None:
                    continue
                return Session(
                    id=session_id,
                    parent_id=row["parent_id"] or None,
                    cwd=str(row["directory"]),
                    title=str(row["title"] or ""),
                    version=str(row["version"] or ""),
                    created_ms=int(row["time_created"]),
                    updated_ms=int(row["time_updated"]),
                    turns=read_turns(db, session_id),
                )
        return None


# --- OpenCode 1 -------------------------------------------------------------


def _v1_prompt(message_id: str, created_ms: int, parts: list[dict[str, Any]]) -> Prompt:
    texts = [part for part in parts if part.get("type") == "text" and not part.get("ignored")]
    # OpenCode adds synthetic text parts around a prompt, such as the contents
    # of an attached file. Only a message made entirely of them is synthetic.
    typed = [part for part in texts if not part.get("synthetic")]
    if any(part.get("type") == "compaction" for part in parts):
        source = "compaction"
    else:
        source = "user" if typed or not texts else "synthetic"
    return Prompt(
        id=message_id,
        text="\n".join(str(part.get("text") or "") for part in typed or texts),
        ts_ms=created_ms,
        source=source,
        files=[
            str(part.get("filename") or part.get("url") or "")
            for part in parts
            if part.get("type") == "file"
        ],
    )


def _v1_tool(part: dict[str, Any], fallback_ms: int) -> ToolCall:
    state = _dict(part.get("state"))
    time = _dict(state.get("time"))
    status = str(state.get("status") or "")
    error = state.get("error")
    return ToolCall(
        id=str(part.get("callID") or part.get("id") or ""),
        name=str(part.get("tool") or "tool"),
        status=status,
        start_ms=_int(time.get("start")) or fallback_ms,
        end_ms=_int(time.get("end")),
        input=state.get("input"),
        output=state.get("output"),
        error=str(error or "tool failed") if status == "error" else None,
        child_session_id=_child_session_id(state),
    )


def _v1_call(message_id: str, data: dict[str, Any], parts: list[dict[str, Any]]) -> ModelCall:
    time = _dict(data.get("time"))
    start_ms = _int(time.get("created")) or 0
    error, aborted = _error(data.get("error"))
    return ModelCall(
        id=message_id,
        provider=str(data.get("providerID") or ""),
        model=str(data.get("modelID") or ""),
        agent=str(data.get("agent") or data.get("mode") or ""),
        start_ms=start_ms,
        end_ms=_int(time.get("completed")),
        finish=str(data.get("finish") or ""),
        text="".join(str(p.get("text") or "") for p in parts if p.get("type") == "text"),
        reasoning="".join(str(p.get("text") or "") for p in parts if p.get("type") == "reasoning"),
        tools=[_v1_tool(p, start_ms) for p in parts if p.get("type") == "tool"],
        usage=_usage(data.get("tokens")),
        cost_usd=_cost(data.get("cost")),
        error=error,
        aborted=aborted,
        kind="compaction" if data.get("summary") is True else "chat",
    )


def _read_v1_turns(db: sqlite3.Connection, session_id: str) -> list[Turn]:
    parts: dict[str, list[dict[str, Any]]] = {}
    for row in db.execute(
        "SELECT id, message_id, data FROM part WHERE session_id = ? ORDER BY message_id, id",
        (session_id,),
    ):
        parts.setdefault(str(row["message_id"]), []).append(
            {"id": str(row["id"]), **_loads(row["data"])}
        )

    turns: list[Turn] = []
    by_prompt: dict[str, Turn] = {}
    for row in db.execute(
        "SELECT id, time_created, data FROM message WHERE session_id = ? ORDER BY time_created, id",
        (session_id,),
    ):
        message_id, data = str(row["id"]), _loads(row["data"])
        if data.get("role") == "user":
            created_ms = int(row["time_created"])
            turn = Turn(
                id=message_id,
                start_ms=created_ms,
                prompts=[_v1_prompt(message_id, created_ms, parts.get(message_id, []))],
            )
            turns.append(turn)
            by_prompt[message_id] = turn
        elif data.get("role") == "assistant":
            owner = by_prompt.get(str(data.get("parentID") or "")) or (turns[-1] if turns else None)
            if owner is not None:
                owner.calls.append(_v1_call(message_id, data, parts.get(message_id, [])))
    _close_superseded(turns)
    return turns


def _close_superseded(turns: list[Turn]) -> None:
    """Close every turn that can no longer receive work.

    A turn is over once a later one has started answering; a prompt queued
    behind a running turn does not end it. The newest answered turn stays open
    even when its last answer looks final, because only OpenCode going idle,
    which the caller may know about, settles that.
    """
    newest_answered = max((i for i, turn in enumerate(turns) if turn.calls), default=-1)
    for turn in turns[: max(newest_answered, 0)]:
        turn.close()


# --- OpenCode 2 -------------------------------------------------------------


def _v2_tool(part: dict[str, Any]) -> ToolCall:
    state, time = _dict(part.get("state")), _dict(part.get("time"))
    status = str(state.get("status") or "")
    error, _ = _error(state.get("error"))
    content = state.get("content")
    output: Any = content
    if isinstance(content, list) and all(_dict(item).get("type") == "text" for item in content):
        output = "\n".join(str(item.get("text") or "") for item in content)
    start_ms = _int(time.get("ran")) or _int(time.get("created")) or 0
    return ToolCall(
        id=str(part.get("id") or ""),
        name=str(part.get("name") or "tool"),
        status=status,
        start_ms=start_ms,
        end_ms=_int(time.get("completed")),
        input=state.get("input"),
        output=output,
        error=(error or "tool failed") if status == "error" else None,
        child_session_id=_child_session_id(state),
    )


def _v2_call(message_id: str, data: dict[str, Any], parts: list[dict[str, Any]]) -> ModelCall:
    time, model = _dict(data.get("time")), _dict(data.get("model"))
    error, aborted = _error(data.get("error"))
    return ModelCall(
        id=message_id,
        provider=str(model.get("providerID") or ""),
        model=str(model.get("id") or ""),
        agent=str(data.get("agent") or ""),
        start_ms=_int(time.get("created")) or 0,
        end_ms=_int(time.get("completed")),
        finish=str(data.get("finish") or ""),
        text="".join(str(p.get("text") or "") for p in parts if p.get("type") == "text"),
        reasoning="".join(str(p.get("text") or "") for p in parts if p.get("type") == "reasoning"),
        tools=[_v2_tool(p) for p in parts if p.get("type") == "tool"],
        usage=_usage(data.get("tokens")),
        cost_usd=_cost(data.get("cost")),
        error=error,
        aborted=aborted,
    )


def _v2_compaction(message_id: str, data: dict[str, Any], created_ms: int) -> ModelCall | None:
    if data.get("status") not in ("completed", "failed"):
        return None
    model = _dict(data.get("model"))
    error, aborted = _error(data.get("error"))
    return ModelCall(
        id=message_id,
        provider=str(model.get("providerID") or ""),
        model=str(model.get("id") or ""),
        agent="compaction",
        start_ms=created_ms,
        end_ms=created_ms,
        finish="stop",
        text=str(data.get("summary") or ""),
        usage=_usage(data.get("tokens")),
        cost_usd=_cost(data.get("cost")),
        error=error,
        aborted=aborted,
        kind="compaction",
    )


def _v2_prompt(row_type: str, message_id: str, data: dict[str, Any], created_ms: int) -> Prompt:
    source = "user"
    if row_type == "synthetic":
        is_subagent = _dict(data.get("metadata")).get("source") == "subagent"
        source = "subagent" if is_subagent else "synthetic"
    files = data.get("files")
    return Prompt(
        id=message_id,
        text=str(data.get("text") or ""),
        ts_ms=created_ms,
        source=source,
        files=[
            str(_dict(item).get("name") or _dict(item).get("uri") or "")
            for item in (files if isinstance(files, list) else [])
        ],
    )


def _read_v2_turns(db: sqlite3.Connection, session_id: str) -> list[Turn]:
    parts: dict[str, list[dict[str, Any]]] = {}
    if _has_columns(db, "session_part", "message_id", "ordinal", "data"):
        for row in db.execute(
            "SELECT message_id, data FROM session_part WHERE session_id = ? "
            "ORDER BY message_id, ordinal",
            (session_id,),
        ):
            parts.setdefault(str(row["message_id"]), []).append(_loads(row["data"]))

    turns: list[Turn] = []
    current: Turn | None = None

    def open_turn(message_id: str, created_ms: int) -> Turn:
        turn = Turn(id=message_id, start_ms=created_ms)
        turns.append(turn)
        return turn

    for row in db.execute(
        "SELECT id, type, time_created, data FROM session_message WHERE session_id = ? ORDER BY seq",
        (session_id,),
    ):
        message_id, row_type, data = str(row["id"]), str(row["type"]), _loads(row["data"])
        created_ms = _int(_dict(data.get("time")).get("created")) or int(row["time_created"])
        if row_type in ("user", "synthetic"):
            # Sessions migrated from V1 have no idle rows to end a turn on.
            if current is not None and current.calls and current.calls[-1].is_final:
                current.close()
                current = None
            current = current or open_turn(message_id, created_ms)
            current.prompts.append(_v2_prompt(row_type, message_id, data, created_ms))
        elif row_type in ("assistant", "compaction"):
            if row_type == "assistant":
                inline = data.get("content")
                content = parts.get(message_id) or [
                    item for item in (inline if isinstance(inline, list) else []) if _dict(item)
                ]
                call: ModelCall | None = _v2_call(message_id, data, content)
            else:
                call = _v2_compaction(message_id, data, created_ms)
            if call is not None:
                current = current or open_turn(message_id, created_ms)
                current.calls.append(call)
        elif row_type == "idle" and current is not None:
            outcome = str(data.get("outcome") or "")
            current.status = {"succeeded": "completed", "failed": "errored"}.get(
                outcome, "interrupted"
            )
            current.error = _error(data.get("error"))[0]
            current.end_ms = created_ms
            current = None
    return turns
