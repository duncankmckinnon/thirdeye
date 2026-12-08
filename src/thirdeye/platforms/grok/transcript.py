"""Helpers for reading Grok Build's ACP ``updates.jsonl`` and ``summary.json`` files.

Grok Build stores per-session artifacts under
``$GROK_HOME/sessions/<encoded-cwd>/<session-id>/``:

- ``summary.json``: session metadata (``info.id``, ``info.cwd``, ``current_model_id``,
  ``generated_title``, ``session_summary``, ``parent_session_id``).
- ``updates.jsonl``: append-only ACP ``SessionNotification`` lines
  (``{"sessionId": ..., "update": {"sessionUpdate": "...", ...}}``).
- ``subagents/<id>/meta.json``: optional subagent linkage/metadata.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thirdeye.platforms.grok.constants import sessions_dir

_DATETIME_RE = re.compile(r"\d{4}-?\d{2}-?\d{2}[T ]\d{2}:?\d{2}")


@dataclass(frozen=True)
class UpdateRecord:
    """One parsed ``updates.jsonl`` line together with its byte start offset."""

    offset: int
    timestamp: str
    update: dict[str, Any]
    raw: dict[str, Any]


def is_safe_id(value: str) -> bool:
    """Guard path components resolved from session or subagent identifiers."""
    return (
        bool(value)
        and value not in {".", ".."}
        and "/" not in value
        and "\\" not in value
        and ":" not in value
        and not Path(value).drive
    )


def parse_iso(value: object) -> datetime | None:
    """Parse an ISO-8601 date-time string into a ``datetime``, else ``None``."""
    if not isinstance(value, str) or not _DATETIME_RE.match(value):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def normalize_iso_ms(value: object) -> str:
    """Format an ISO-8601 timestamp as UTC ``YYYY-MM-DDTHH:MM:SS.mmmZ``, else ``""``."""
    dt = parse_iso(value)
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    else:
        dt = dt.astimezone(UTC)
    return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def extract_chunk_text(content: object) -> str:
    """Extract plain text from an ACP ``*_chunk`` ``content`` payload."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        if isinstance(text, str):
            return text
        nested = content.get("content")
        if isinstance(nested, str):
            return nested
        if isinstance(nested, (dict, list)):
            return extract_chunk_text(nested)
        return ""
    if isinstance(content, list):
        return "".join(extract_chunk_text(item) for item in content)
    return ""


def resolve_transcript_path(
    transcript_path: str | None,
    *,
    session_id: str | None = None,
) -> Path | None:
    """Resolve Grok Build's ``updates.jsonl`` from an explicit path or ``$GROK_HOME/sessions``."""
    if transcript_path:
        candidate = Path(transcript_path)
        if candidate.is_file():
            return candidate
        if candidate.is_dir():
            updates = candidate / "updates.jsonl"
            if updates.is_file():
                return updates

    if session_id and is_safe_id(session_id):
        root = sessions_dir()
        if root.is_dir():
            for cwd_dir in root.iterdir():
                if not cwd_dir.is_dir():
                    continue
                updates = cwd_dir / session_id / "updates.jsonl"
                if updates.is_file():
                    return updates
    return None


def read_summary(transcript_path: Path | None) -> dict[str, Any]:
    """Read sibling ``summary.json`` next to ``updates.jsonl``, returning ``{}`` on error."""
    if transcript_path is None:
        return {}
    summary_path = transcript_path.parent / "summary.json"
    if not summary_path.is_file():
        return {}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def summary_model_id(summary: dict[str, Any]) -> str:
    """Return ``current_model_id`` from ``summary.json`` if present."""
    model = summary.get("current_model_id")
    if isinstance(model, str) and model.strip():
        return model.strip()
    return ""


def read_subagent_meta(session_dir_path: Path, subagent_id: str) -> dict[str, Any]:
    """Read ``subagents/<subagent_id>/meta.json`` when present and valid."""
    if not is_safe_id(subagent_id):
        return {}
    meta_file = session_dir_path / "subagents" / subagent_id / "meta.json"
    if not meta_file.is_file():
        return {}
    try:
        data = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def find_subagent_transcript(
    parent_transcript: Path | None,
    *,
    child_session_id: str | None = None,
    subagent_id: str | None = None,
) -> Path | None:
    """Locate a subagent's ``updates.jsonl`` from parent session directory or ``$GROK_HOME``."""
    if parent_transcript is not None:
        parent_dir = parent_transcript.parent
        if subagent_id and is_safe_id(subagent_id):
            sub_dir = parent_dir / "subagents" / subagent_id
            direct = sub_dir / "updates.jsonl"
            if direct.is_file():
                return direct
            meta = read_subagent_meta(parent_dir, subagent_id)
            meta_tx = meta.get("transcriptPath") or meta.get("transcript_path")
            if isinstance(meta_tx, str) and meta_tx:
                resolved = resolve_transcript_path(meta_tx)
                if resolved is not None:
                    return resolved
            meta_sid = meta.get("sessionId") or meta.get("childSessionId") or meta.get("session_id")
            if isinstance(meta_sid, str) and meta_sid and not child_session_id:
                child_session_id = meta_sid

        if child_session_id and is_safe_id(child_session_id):
            sibling = parent_dir.parent / child_session_id / "updates.jsonl"
            if sibling.is_file():
                return sibling

    if child_session_id and is_safe_id(child_session_id):
        return resolve_transcript_path(None, session_id=child_session_id)
    return None


def _extract_update(obj: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    raw_update = obj.get("update")
    if isinstance(raw_update, dict) and "sessionUpdate" in raw_update:
        ts = normalize_iso_ms(
            raw_update.get("timestamp")
            or raw_update.get("ts")
            or obj.get("timestamp")
            or obj.get("ts")
        )
        return raw_update, ts
    if "sessionUpdate" in obj:
        ts = normalize_iso_ms(obj.get("timestamp") or obj.get("ts"))
        return obj, ts
    return None, ""


def read_update_lines(path: Path, offset: int = 0) -> tuple[list[UpdateRecord], int]:
    """Tail-read ``updates.jsonl`` starting at ``offset``, returning ``(records, new_offset)``."""
    if not path.is_file():
        return [], 0

    size = path.stat().st_size
    start = offset if 0 <= offset <= size else 0
    records: list[UpdateRecord] = []
    with path.open("rb") as fh:
        fh.seek(start)
        while True:
            line_offset = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            if not raw.endswith(b"\n"):
                fh.seek(line_offset)
                break
            text = raw.decode("utf-8", errors="replace").strip()
            if not text:
                continue
            try:
                obj = json.loads(text)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            update, ts = _extract_update(obj)
            if update is None:
                continue
            records.append(UpdateRecord(offset=line_offset, timestamp=ts, update=update, raw=obj))
        new_offset = fh.tell()
    return records, new_offset


def latest_turn_start_offset(
    transcript_path: str | None,
    *,
    session_id: str | None = None,
) -> int:
    """Return the byte offset of the latest turn start or ``0``."""
    resolved = resolve_transcript_path(transcript_path, session_id=session_id)
    if resolved is None:
        return 0
    records, new_offset = read_update_lines(resolved, 0)
    turn_start = 0
    seen_output = False
    for idx, rec in enumerate(records):
        kind = str(rec.update.get("sessionUpdate") or "")
        if kind == "turn_completed":
            turn_start = records[idx + 1].offset if idx + 1 < len(records) else new_offset
            seen_output = False
        elif kind == "user_message_chunk":
            if seen_output:
                turn_start = rec.offset
                seen_output = False
        elif kind in {
            "agent_thought_chunk",
            "agent_message_chunk",
            "tool_call",
            "tool_call_update",
            "subagent_spawned",
        }:
            seen_output = True
    return turn_start


def slice_turn_updates(
    transcript_path: str | None,
    *,
    offset: int = 0,
    prompt_id: str | None = None,
    session_id: str | None = None,
) -> list[UpdateRecord]:
    """Read ACP updates belonging to one turn starting at ``offset``."""
    resolved = resolve_transcript_path(transcript_path, session_id=session_id)
    if resolved is None:
        return []
    records, _ = read_update_lines(resolved, offset)
    if not records:
        return []

    turn_records: list[UpdateRecord] = []
    seen_turn_content = False
    for rec in records:
        kind = str(rec.update.get("sessionUpdate") or "")
        if kind == "turn_completed":
            rec_prompt_id = str(rec.update.get("promptId") or "")
            if prompt_id and rec_prompt_id and rec_prompt_id != prompt_id:
                # Stale previous-turn completion (and any prior turn records before it).
                turn_records = []
                seen_turn_content = False
                continue
            turn_records.append(rec)
            break
        if (
            kind == "user_message_chunk"
            and seen_turn_content
            and any(r.update.get("sessionUpdate") == "turn_completed" for r in turn_records)
        ):
            break
        turn_records.append(rec)
        if kind in {
            "user_message_chunk",
            "agent_thought_chunk",
            "agent_message_chunk",
            "tool_call",
            "tool_call_update",
        }:
            seen_turn_content = True
    return turn_records


def latest_assistant_text_since(
    transcript_path: str | None,
    *,
    offset: int = 0,
    prompt_id: str | None = None,
    session_id: str | None = None,
) -> str:
    """Return the last contiguous assistant message text from ``agent_message_chunk`` updates."""
    records = slice_turn_updates(
        transcript_path,
        offset=offset,
        prompt_id=prompt_id,
        session_id=session_id,
    )
    chunks: list[str] = []
    in_assistant_run = False
    for rec in records:
        kind = str(rec.update.get("sessionUpdate") or "")
        if kind == "agent_message_chunk":
            if not in_assistant_run:
                chunks = []
                in_assistant_run = True
            text = extract_chunk_text(rec.update.get("content"))
            if text:
                chunks.append(text)
        elif kind != "agent_thought_chunk":
            in_assistant_run = False
    return "".join(chunks).strip()
