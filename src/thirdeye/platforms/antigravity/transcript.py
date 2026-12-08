"""Helpers for reading Antigravity's append-only JSONL conversation transcripts.

Antigravity writes two sibling files under
``<appDataDir>/brain/<conversation-id>/.system_generated/logs/``:

- ``transcript.jsonl`` (compact): truncates large ``content`` fields and stores
  ``tool_calls[].args`` values as JSON-encoded strings.
- ``transcript_full.jsonl`` (full): untruncated content and decoded tool args.

Hook payloads deliver ``transcriptPath`` pointing to ``transcript.jsonl``. We
prefer the sibling ``transcript_full.jsonl`` whenever it exists and fall back
cleanly to ``transcriptPath`` otherwise.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

_DATETIME_RE = re.compile(r"\d{4}-?\d{2}-?\d{2}[T ]\d{2}:?\d{2}")
_USER_REQUEST_RE = re.compile(r"<USER_REQUEST>\s*(.*?)\s*</USER_REQUEST>", re.DOTALL)
_TIMESTAMP_HEADER_RE = re.compile(r"^(Created At|Completed At):\s*(.+?)\s*$")


@dataclass(frozen=True)
class TranscriptStep:
    """One parsed JSONL line together with its byte start offset."""

    offset: int
    data: dict[str, Any]


def resolve_transcript_path(transcript_path: str | None) -> tuple[Path | None, bool]:
    """Return ``(path, is_full)``, preferring sibling ``transcript_full.jsonl``."""
    if not transcript_path:
        return None, False
    candidate = Path(transcript_path)
    if candidate.name == "transcript_full.jsonl":
        return (candidate, True) if candidate.is_file() else (None, False)
    if candidate.name == "transcript.jsonl":
        full = candidate.with_name("transcript_full.jsonl")
        if full.is_file():
            return full, True
    if candidate.is_file():
        return candidate, False
    return None, False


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


def extract_user_request(content: object) -> str:
    """Strip Antigravity's ``<USER_REQUEST>`` XML wrapper when present."""
    if not isinstance(content, str):
        return ""
    match = _USER_REQUEST_RE.search(content)
    if match is not None:
        return match.group(1)
    return content.strip()


def parse_generic_step_content(content: object) -> tuple[str, str, str]:
    """Extract ``(start_ts, end_ts, body)`` from a ``GENERIC`` tool result step.

    Antigravity prefixes tool outputs with ``Created At: ...`` and
    ``Completed At: ...`` header lines (sometimes duplicated). Strip those
    leading timestamp headers so spans get real tool start/end bounds and a
    clean result body.
    """
    if not isinstance(content, str) or not content:
        return "", "", ""

    start_ts = ""
    end_ts = ""
    lines = content.splitlines()
    idx = 0
    while idx < len(lines):
        match = _TIMESTAMP_HEADER_RE.match(lines[idx])
        if match is None:
            break
        label, raw_ts = match.group(1), match.group(2)
        normalized = normalize_iso_ms(raw_ts)
        if label == "Created At" and not start_ts and normalized:
            start_ts = normalized
        elif label == "Completed At" and normalized:
            end_ts = normalized
        idx += 1

    body = "\n".join(lines[idx:])
    return start_ts, end_ts, body


def decode_tool_args(args: object, *, is_full: bool) -> dict[str, Any]:
    """Return tool arguments as a dict, decoding compact JSON-string values."""
    if not isinstance(args, dict):
        return {}
    if is_full:
        return dict(args)
    decoded: dict[str, Any] = {}
    for key, value in args.items():
        if isinstance(value, str):
            try:
                decoded[key] = json.loads(value)
            except (json.JSONDecodeError, ValueError):
                decoded[key] = value
        else:
            decoded[key] = value
    return decoded


def read_transcript_steps(
    path: Path,
    offset: int = 0,
) -> tuple[list[TranscriptStep], int]:
    """Tail-read JSONL steps starting from ``offset``, returning ``(steps, new_offset)``.

    Malformed lines are skipped safely. If ``offset`` exceeds the current file
    size (for example after a source swap or truncation), scanning resets to 0.
    """
    if not path.is_file():
        return [], 0

    size = path.stat().st_size
    start = offset if 0 <= offset <= size else 0
    steps: list[TranscriptStep] = []
    with path.open("rb") as fh:
        fh.seek(start)
        while True:
            line_offset = fh.tell()
            raw = fh.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                steps.append(TranscriptStep(offset=line_offset, data=obj))
        new_offset = fh.tell()
    return steps, new_offset


def latest_user_input_step(transcript_path: str | None) -> tuple[int | None, int, str | None]:
    """Return ``(step_index, byte_offset, source_name)`` for the latest ``USER_INPUT`` step.

    Used when opening a turn marker on ``PreInvocation`` so ``build_turn`` starts
    right at the triggering ``USER_INPUT`` frame even if the transcript already
    contains it before the hook runs. Returns ``(None, size, source_name)`` if
    no ``USER_INPUT`` step is present yet.
    """
    path, _ = resolve_transcript_path(transcript_path)
    if path is None:
        return None, 0, None
    steps, end_offset = read_transcript_steps(path, 0)
    for step in reversed(steps):
        if step.data.get("type") == "USER_INPUT":
            step_idx = step.data.get("step_index")
            idx_int = (
                step_idx if isinstance(step_idx, int) and not isinstance(step_idx, bool) else None
            )
            return idx_int, step.offset, path.name
    return None, end_offset, path.name
