"""Read a Pi session file.

Pi appends every entry of a session to one JSONL file. Entries form a tree:
each names its parent, and going back to an earlier point (``/tree``) simply
continues from there in the same file. So which turn an entry belongs to
follows from its parent, not from the line above it.

``/fork`` and ``/clone`` start a new file by copying entries, with their
original ids and times, under a header that names the file they came from. That
work was already done and paid for in the original session, so it is left out
here; only what the fork itself added is read.

Nothing here writes to Pi's files, and nothing here knows about thirdeye's
store.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thirdeye.platforms.snapshot import ModelCall, Note, Prompt, Session, ToolCall, Turn
from thirdeye.platforms.snapshot_store import ABANDONED_AFTER_MS
from thirdeye.tracing.model import UsageDict

# Entries had no ids before version 2. Pi rewrites such a file when it opens it.
_MIN_VERSION = 2
# Session ids become directory names. Pi allows the same characters.
_SESSION_ID_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?")


class UnreadableSession(ValueError):
    """The file is not a Pi session this version of thirdeye can read."""


def is_valid_session_id(value: object) -> bool:
    return isinstance(value, str) and _SESSION_ID_RE.fullmatch(value) is not None


def _dict(value: object) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: object) -> list[Any]:
    return value if isinstance(value, list) else []


def _int(value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _iso_to_ms(value: object) -> int | None:
    if not isinstance(value, str):
        return None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=UTC)
    return round(moment.timestamp() * 1000)


def _lines(path: Path) -> Iterator[dict[str, Any]]:
    # Split on newlines alone: a message may contain U+2028, which
    # str.splitlines() would also break on.
    for line in path.read_bytes().split(b"\n"):
        try:
            value = json.loads(line)
        except (ValueError, RecursionError):
            continue  # blank, or still being written
        if isinstance(value, dict):
            yield value


def _text(content: object) -> str:
    """The readable part of message content; images become a placeholder."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in _list(content):
        block = _dict(block)
        if block.get("type") == "text":
            parts.append(str(block.get("text") or ""))
        elif block.get("type") == "image":
            parts.append(f"[image: {block.get('mimeType') or 'unknown type'}]")
    return "\n".join(parts)


def _usage(raw: object) -> UsageDict:
    """Convert Pi token counts to thirdeye's inclusive convention.

    Pi's ``input`` excludes cache reads and writes; ``output`` already includes
    reasoning.
    """
    usage = _dict(raw)
    if not usage:
        return {}
    read, write = _int(usage.get("cacheRead")), _int(usage.get("cacheWrite"))
    converted: UsageDict = {
        "input_tokens": _int(usage.get("input")) + read + write,
        "output_tokens": _int(usage.get("output")),
        "cache_read_input_tokens": read,
        "cache_creation_input_tokens": write,
    }
    if "reasoning" in usage:
        converted["reasoning_output_tokens"] = _int(usage["reasoning"])
    return converted


def _cost(raw: object) -> float | None:
    """What Pi says the tokens cost, including a genuine zero."""
    usage = _usage(raw)
    total = _dict(_dict(raw).get("cost")).get("total")
    if isinstance(total, bool) or not isinstance(total, (int, float)) or total < 0:
        return None
    if not usage.get("input_tokens") and not usage.get("output_tokens"):
        return None  # the request failed before using any
    return float(total)


class _Reader:
    """Builds turns from entries, in the order Pi wrote them."""

    def __init__(self) -> None:
        self.turns: list[Turn] = []
        self.notes: list[Note] = []
        # The turn each entry belongs to, which its children then join.
        self._turn_of: dict[str, Turn | None] = {}
        # The last entry of each turn, by turn id.
        self._tip: dict[str, str] = {}
        # Extension messages sent while idle, waiting to see whether the model
        # is asked to answer them.
        self._waiting: dict[str, list[Prompt]] = {}
        self._tools: dict[str, ToolCall] = {}
        self._provider = self._model = ""

    def add(self, entry: dict[str, Any], at: int) -> None:
        entry_id, parent_id = str(entry["id"]), str(entry.get("parentId") or "")
        turn = self._turn_of.get(parent_id)
        waiting = self._waiting.get(parent_id, [])
        message = _dict(entry.get("message"))
        kind = str(message.get("role") if entry.get("type") == "message" else entry.get("type"))

        if kind == "user":
            prompt = Prompt(entry_id, _text(message.get("content")), at)
            if turn is not None and self._is_running(turn, parent_id, at):
                turn.prompts.append(prompt)
            else:
                turn = self._open(entry_id, [prompt, *waiting])
            waiting = []
        elif kind in ("custom_message", "custom", "hookMessage") and "customType" in (
            message or entry
        ):
            # An entry of type "custom" is extension state, never shown to the model.
            if entry.get("type") != "custom":
                source = message or entry
                prompt = Prompt(entry_id, _text(source.get("content")), at, "extension")
                if turn is not None and self._is_running(turn, parent_id, at):
                    turn.prompts.append(prompt)
                else:
                    waiting = [*waiting, prompt]
        elif kind == "assistant":
            if waiting or turn is None or turn.status is not None:
                turn = self._open(waiting[0].id if waiting else entry_id, waiting, at)
                waiting = []
            turn.calls.append(self._assistant(entry_id, message, at))
        elif kind == "toolResult":
            self._tool_result(message, at)
        elif kind == "bashExecution":
            # `!!` keeps a command from the model; keep it out of here too.
            if not message.get("excludeFromContext"):
                self.notes.append(self._shell(entry_id, message, at))
        elif kind == "model_change":
            self._provider = str(entry.get("provider") or "")
            self._model = str(entry.get("modelId") or "")
        elif kind == "compaction":
            call = self._summary(entry_id, entry, at)
            if turn is not None and self._is_running(turn, parent_id, at, retrying=True):
                turn.calls.append(call)
            else:
                data = {"summary": call.text}
                self.notes.append(Note(entry_id, "compaction", at, data, call))
        elif kind == "branch_summary":
            call = self._summary(entry_id, entry, at)
            data = {"summary": call.text}
            self.notes.append(Note(entry_id, "branch_summary", at, data, call))
        elif kind == "usage":
            self.notes.append(self._extra_usage(entry_id, entry, at))

        self._turn_of[entry_id] = turn
        if turn is not None:
            self._tip[turn.id] = entry_id
        if waiting:
            self._waiting[entry_id] = waiting

    def _open(self, turn_id: str, prompts: list[Prompt], at: int | None = None) -> Turn:
        # Pi runs one turn at a time, so whatever came before is over.
        for earlier in self.turns:
            earlier.close()
        start = min([prompt.ts_ms for prompt in prompts] or [at or 0])
        turn = Turn(id=turn_id, start_ms=start, prompts=list(prompts))
        self.turns.append(turn)
        return turn

    def _is_running(self, turn: Turn, parent_id: str, at: int, *, retrying: bool = False) -> bool:
        """Whether an entry after ``parent_id`` continues ``turn``, not a new one."""
        if turn.status is not None or self._tip.get(turn.id) != parent_id:
            return False  # later work exists, so this goes back to an earlier point
        if at - turn.last_activity_ms > ABANDONED_AFTER_MS:
            return False  # Pi was killed mid-turn and the session resumed much later
        last = turn.calls[-1] if turn.calls else None
        if last is None or not last.is_final:
            return True
        # Pi compacts and tries again after running out of context.
        return retrying and not last.aborted and (last.error is not None or last.finish == "length")

    def _assistant(self, entry_id: str, message: dict[str, Any], at: int) -> ModelCall:
        started = min(_int(message.get("timestamp")) or at, at)
        finish = str(message.get("stopReason") or "")
        failed = finish in ("error", "aborted")
        text: list[str] = []
        reasoning: list[str] = []
        tools: list[ToolCall] = []
        for block in map(_dict, _list(message.get("content"))):
            if block.get("type") == "text":
                text.append(str(block.get("text") or ""))
            elif block.get("type") == "thinking":
                reasoning.append(str(block.get("thinking") or ""))
            elif block.get("type") == "toolCall":
                tool = ToolCall(
                    id=str(block.get("id") or ""),
                    name=str(block.get("name") or "unknown"),
                    status="pending",
                    start_ms=at,
                    end_ms=None,
                    input=block.get("arguments"),
                )
                tools.append(tool)
                self._tools[tool.id] = tool
        extra: dict[str, Any] = {}
        if message.get("thinkingLevel"):
            extra["thinking_level"] = message["thinkingLevel"]
        if message.get("responseModel") not in (None, message.get("model")):
            extra["response_model"] = message["responseModel"]
        raw_usage = message.get("usage")
        return ModelCall(
            id=entry_id,
            provider=str(message.get("provider") or ""),
            model=str(message.get("model") or ""),
            agent="",
            start_ms=started,
            end_ms=at,
            finish=finish,
            text="\n".join(part for part in text if part),
            reasoning="\n".join(part for part in reasoning if part),
            tools=tools,
            usage=_usage(raw_usage),
            cost_usd=_cost(raw_usage),
            error=str(message.get("errorMessage") or finish) if failed else None,
            aborted=finish == "aborted",
            extra=extra,
        )

    def _tool_result(self, message: dict[str, Any], at: int) -> None:
        tool = self._tools.get(str(message.get("toolCallId")))
        if tool is None or tool.settled:
            return
        output = _text(message.get("content"))
        failed = message.get("isError") is True
        tool.status = "error" if failed else "completed"
        tool.output = output
        tool.error = (output or "tool failed") if failed else None
        tool.end_ms = at
        if "durationMs" in message:
            tool.start_ms = max(at - _int(message["durationMs"]), 0)
        usage = _usage(message.get("usage"))
        if usage:
            # Such as running a subagent. Pi does not say with which model.
            tool.nested = ModelCall(
                id=f"{tool.id}:nested",
                provider="",
                model="",
                agent="",
                start_ms=tool.start_ms,
                end_ms=at,
                usage=usage,
                cost_usd=_cost(message.get("usage")),
            )
        if nested := _list(_dict(message.get("nestedCalls")).get("calls")):
            tool.extra["nested_calls"] = nested

    def _shell(self, entry_id: str, message: dict[str, Any], at: int) -> Note:
        data = {"command": message.get("command"), "output": message.get("output")}
        if message.get("exitCode") is not None:
            data["exit_code"] = message["exitCode"]
        return Note(entry_id, "user_bash", at, data)

    def _summary(self, entry_id: str, entry: dict[str, Any], at: int) -> ModelCall:
        """The model call behind a compaction or branch summary.

        Pi does not record which model wrote it, so this is the selected one.
        """
        kind = str(entry["type"])
        return ModelCall(
            id=entry_id,
            provider=self._provider,
            model=self._model,
            agent="",
            start_ms=at,
            end_ms=at,
            # The turn goes on after being compacted.
            finish="",
            text=str(entry.get("summary") or ""),
            usage=_usage(entry.get("usage")),
            cost_usd=_cost(entry.get("usage")),
            kind=kind,
        )

    def _extra_usage(self, entry_id: str, entry: dict[str, Any], at: int) -> Note:
        call = ModelCall(
            id=entry_id,
            provider=str(entry.get("provider") or ""),
            model=str(entry.get("model") or ""),
            agent="",
            start_ms=at,
            end_ms=at,
            usage=_usage(entry.get("usage")),
            cost_usd=_cost(entry.get("usage")),
        )
        data: dict[str, Any] = {
            "kind": entry.get("kind"),
            "provider": call.provider,
            "model": call.model,
            "usage": call.usage,
        }
        if call.cost_usd is not None:
            data["cost_usd"] = call.cost_usd
        if entry.get("note"):
            data["note"] = entry["note"]
        return Note(entry_id, "usage", at, data, call)


def read_session(path: Path) -> Session:
    """Read one session file. Raises ``UnreadableSession`` or ``OSError``."""
    entries = _lines(path)
    header = next(entries, {})
    session_id, created = header.get("id"), _iso_to_ms(header.get("timestamp"))
    if header.get("type") != "session" or not is_valid_session_id(session_id) or created is None:
        raise UnreadableSession("not a Pi session file")
    if _int(header.get("version")) < _MIN_VERSION:
        raise UnreadableSession("saved by an old version of Pi; open it in Pi once to update it")

    forked_from = header.get("parentSession")
    session = Session(
        id=str(session_id),
        parent_id=None,
        cwd=str(header.get("cwd") or ""),
        title="",
        version="",
        created_ms=created,
        updated_ms=created,
        forked_from=Path(forked_from).stem.rpartition("_")[2] if forked_from else None,
    )
    reader = _Reader()
    for entry in entries:
        at = _iso_to_ms(entry.get("timestamp"))
        if at is None or not entry.get("id"):
            continue
        if entry.get("type") == "session_info":
            session.title = str(entry.get("name") or "")
        if forked_from and at < created:
            continue
        session.updated_ms = max(session.updated_ms, at)
        reader.add(entry, at)
    session.turns, session.notes = reader.turns, reader.notes
    return session


def session_files(root: Path) -> list[Path]:
    """Every session file under ``root``, oldest first.

    Pi groups files by project in its default folder, but not in a custom one.
    """
    found = [*root.glob("*.jsonl"), *root.glob("*/*.jsonl")]
    return sorted(found, key=lambda path: path.name)
