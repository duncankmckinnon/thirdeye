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
# Antigravity introduces the block with a sentence that itself names the tag,
# so only a tag alone on its line opens the message.
_SYSTEM_MESSAGE_RE = re.compile(
    r"^<SYSTEM_MESSAGE>[ \t]*\r?\n(.*)</SYSTEM_MESSAGE>", re.DOTALL | re.MULTILINE
)
_TIMESTAMP_HEADER_RE = re.compile(r"^(Created At|Completed At):\s*(.+?)\s*$")
COMPACTION_STEP_TYPES = frozenset({"CHECKPOINT", "COMPACT", "COMPACTION"})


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


def extract_system_message(content: object) -> str:
    """Strip the preamble and ``<SYSTEM_MESSAGE>`` wrapper from a ``SYSTEM_MESSAGE`` step.

    Antigravity delivers a subagent's task, and messages between agents, as
    system messages rather than user input.
    """
    if not isinstance(content, str):
        return ""
    match = _SYSTEM_MESSAGE_RE.search(content)
    if match is not None:
        return match.group(1).strip()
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


def turn_start_step(transcript_path: str | None) -> tuple[int | None, int, str | None]:
    """Locate where the turn now starting begins in the transcript.

    Returns ``(user_step_index, byte_offset, source_name)``. ``byte_offset`` is
    where ``build_turn`` starts reading; ``user_step_index`` is the latest
    ``USER_INPUT`` step anywhere in the transcript, which tells a new typed
    prompt from another invocation of the same turn.

    Called on ``PreInvocation``. Whatever started the turn follows the model's
    last response: a typed prompt (``USER_INPUT``), which Antigravity has
    usually written by now, or a ``SYSTEM_MESSAGE`` (a subagent's task, a
    message from another agent), which it usually writes afterwards. With
    neither there yet, the turn starts where the file ends. Anchoring at an
    older prompt instead would hand this turn every step since that prompt.
    """
    path, _ = resolve_transcript_path(transcript_path)
    if path is None:
        return None, 0, None
    steps, end_offset = read_transcript_steps(path, 0)

    user_step_idx: int | None = None
    for step in reversed(steps):
        if step.data.get("type") == "USER_INPUT":
            raw_idx = step.data.get("step_index")
            if isinstance(raw_idx, int) and not isinstance(raw_idx, bool):
                user_step_idx = raw_idx
            break

    unanswered: list[TranscriptStep] = []
    for step in reversed(steps):
        if step.data.get("type") == "PLANNER_RESPONSE":
            break
        unanswered.append(step)
    unanswered.reverse()

    for step in reversed(unanswered):
        if step.data.get("type") == "USER_INPUT":
            return user_step_idx, step.offset, path.name
    for step in unanswered:
        if step.data.get("type") == "SYSTEM_MESSAGE":
            return user_step_idx, step.offset, path.name
    return user_step_idx, end_offset, path.name


def slice_turn_steps(
    transcript_path: str | None,
    *,
    offset: int | None = None,
    source_name: str | None = None,
) -> tuple[list[dict[str, Any]], bool]:
    """Read the current turn's transcript steps, stopping before any subsequent ``USER_INPUT``."""
    resolved, is_full = resolve_transcript_path(transcript_path)
    if resolved is None:
        return [], False

    if offset is not None and source_name in (None, resolved.name):
        raw_steps, _ = read_transcript_steps(resolved, offset)
        steps = [s.data for s in raw_steps]
    else:
        all_steps, _ = read_transcript_steps(resolved, 0)
        last_user_pos = 0
        for idx, step in enumerate(all_steps):
            if step.data.get("type") == "USER_INPUT":
                last_user_pos = idx
        steps = [s.data for s in all_steps[last_user_pos:]]

    turn_steps: list[dict[str, Any]] = []
    seen_turn_content = False
    for step in steps:
        if step.get("type") == "USER_INPUT" and seen_turn_content:
            break
        turn_steps.append(step)
        if step.get("type") in {"USER_INPUT", "PLANNER_RESPONSE"}:
            seen_turn_content = True
    return turn_steps, is_full


def latest_assistant_text_since(
    transcript_path: str | None,
    *,
    offset: int | None = None,
    source_name: str | None = None,
) -> str:
    """Return the last non-empty ``PLANNER_RESPONSE.content`` text for the current turn."""
    steps, _ = slice_turn_steps(transcript_path, offset=offset, source_name=source_name)
    for step in reversed(steps):
        if step.get("type") == "PLANNER_RESPONSE":
            content = step.get("content")
            if isinstance(content, str) and content.strip():
                return content
    return ""


def find_step_by_index(
    transcript_path: str | None,
    step_index: int,
    *,
    offset: int = 0,
    source_name: str | None = None,
) -> dict[str, Any] | None:
    """Locate a transcript step by its ``step_index``, searching from ``offset`` first."""
    resolved, _ = resolve_transcript_path(transcript_path)
    if resolved is None:
        return None
    start = offset if source_name in (None, resolved.name) else 0
    steps, _ = read_transcript_steps(resolved, start)
    for step in reversed(steps):
        if step.data.get("step_index") == step_index:
            return step.data
    if start > 0:
        all_steps, _ = read_transcript_steps(resolved, 0)
        for step in reversed(all_steps):
            if step.data.get("step_index") == step_index:
                return step.data
    return None


def extract_compaction_steps(steps: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return compaction / checkpoint steps from a sequence of transcript steps."""
    return [step for step in steps if str(step.get("type") or "").upper() in COMPACTION_STEP_TYPES]


REASONING_EFFORT_ATTR = "thirdeye.reasoning_effort"
_REASONING_EFFORT_LEVELS: tuple[str, ...] = (
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)
_UNSPLIT_MODEL_PREFIXES: tuple[str, ...] = (
    "mistral-",
    "magistral-",
    "qwen",
    "fugu-",
)


def split_model_reasoning_effort(model: str) -> tuple[str, str | None]:
    """Split a trailing Antigravity reasoning-effort suffix from ``model``.

    Examples:
    - ``"gemini-4-neon-high"`` -> ``("gemini-4-neon", "high")``
    - ``"gemini-4-hydrogen-xhigh"`` -> ``("gemini-4-hydrogen", "xhigh")``
    - ``"gemini-3.1-pro-low"`` -> ``("gemini-3.1-pro", "low")``
    - ``"gpt-oss-120b-medium"`` -> ``("gpt-oss-120b", "medium")``
    - ``"claude-opus-4-6-thinking-high"`` -> ``("claude-opus-4-6-thinking", "high")``
    - ``"claude-opus-4-6-thinking"`` -> ``("claude-opus-4-6-thinking", None)``
    - ``"claude-opus-4-8-fast"`` -> ``("claude-opus-4-8-fast", None)``
    - ``"mistral-medium"`` / ``"qwen3-max"`` -> unchanged ``(model, None)``
    """
    cleaned = model.strip()
    if not cleaned:
        return "", None
    tail = cleaned.lower().rsplit("/", 1)[-1]
    if tail.startswith(_UNSPLIT_MODEL_PREFIXES):
        return cleaned, None
    head, sep, suffix = cleaned.rpartition("-")
    if not sep or not head:
        return cleaned, None
    lowered_suffix = suffix.lower()
    if lowered_suffix in _REASONING_EFFORT_LEVELS:
        return head, lowered_suffix
    return cleaned, None
