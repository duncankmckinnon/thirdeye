"""Local token usage capture from Antigravity conversation transcripts.

Antigravity records per-invocation token metrics directly on ``PLANNER_RESPONSE``
steps in ``transcript_full.jsonl`` / ``transcript.jsonl``. Critically, its
``input_tokens`` field is **cache-exclusive** (uncached prompt tokens only),
whereas ``cache_read_tokens`` holds the cached prefix. thirdeye's ``UsageRow``
and OTel GenAI / ``genai-prices`` conventions require **cache-inclusive**
``input_tokens``, so we add ``cache_read_tokens`` back in here.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

from thirdeye.paths import session_dir
from thirdeye.platforms.antigravity.constants import PLATFORM_NAME
from thirdeye.platforms.antigravity.transcript import (
    normalize_iso_ms,
    read_transcript_steps,
    resolve_transcript_path,
    split_model_reasoning_effort,
)
from thirdeye.usage.errlog import log_capture_error, safe_capture
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow

PROVIDER_NAME = "google"


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _extract_row(step: dict[str, Any], session_id: str, triggering_seq: int) -> UsageRow | None:
    """Convert one ``PLANNER_RESPONSE`` transcript step into a cache-inclusive ``UsageRow``."""
    if step.get("type") != "PLANNER_RESPONSE":
        return None

    raw_model = step.get("model")
    if not isinstance(raw_model, str) or not raw_model.strip():
        return None
    response_model, _ = split_model_reasoning_effort(raw_model)

    raw_input = _as_int(step.get("input_tokens"))
    raw_output = _as_int(step.get("output_tokens"))
    cache_read = _as_int(step.get("cache_read_tokens"))
    if raw_input is None and raw_output is None:
        return None

    step_index = _as_int(step.get("step_index"))
    if step_index is None:
        return None

    # Antigravity logs uncached input tokens separately from cache_read_tokens;
    # sum them for OTel GenAI's cache-inclusive `gen_ai.usage.input_tokens`.
    input_tokens = (raw_input or 0) + (cache_read or 0)
    output_tokens = raw_output or 0
    ts = normalize_iso_ms(step.get("created_at"))

    return UsageRow(
        session_id=session_id,
        seq=triggering_seq,
        call_id=f"{session_id}:step:{step_index}",
        ts=ts,
        platform=PLATFORM_NAME,
        provider_name=PROVIDER_NAME,
        response_model=response_model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        operation_name="chat",
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=None,
        reasoning_output_tokens=None,
    )


@safe_capture(phase="parse_transcript", platform=PLATFORM_NAME)
def parse_new_usage_rows_antigravity(
    *,
    thirdeye_home: Path,
    session_id: str,
    transcript_path: str | None,
) -> tuple[list[UsageRow], int | None, str | None] | None:
    """Tail-parse Antigravity's transcript for new usage rows since the stored offset."""
    if not transcript_path:
        return [], None, None

    resolved, _ = resolve_transcript_path(transcript_path)
    if resolved is None:
        log_capture_error(
            thirdeye_home=thirdeye_home,
            phase="open_source",
            message=f"transcript file does not exist: {transcript_path}",
            platform=PLATFORM_NAME,
            session_id=session_id,
            source_path=str(transcript_path),
        )
        return [], None, None

    sd = session_dir(thirdeye_home, PLATFORM_NAME, session_id)
    state = UsageStore(sd).read_state()
    prev_source = state.get("transcript_source")
    # Reset offset if we switched from compact transcript.jsonl to transcript_full.jsonl.
    offset = int(state.get("transcript_offset", 0)) if prev_source in (None, resolved.name) else 0

    steps, new_offset = read_transcript_steps(resolved, offset)
    rows: list[UsageRow] = []
    for step in steps:
        row = _extract_row(step.data, session_id, 0)
        if row is not None:
            rows.append(row)
    return rows, new_offset, resolved.name


@safe_capture(phase="parse_transcript", platform=PLATFORM_NAME)
def persist_usage_rows_antigravity(
    *,
    thirdeye_home: Path,
    session_id: str,
    rows: list[UsageRow],
    new_offset: int,
    source_name: str | None,
    triggering_seq: int,
) -> int:
    """Stamp ``rows`` with ``triggering_seq`` and persist them plus the transcript bookmark."""
    sd = session_dir(thirdeye_home, PLATFORM_NAME, session_id)
    store = UsageStore(sd)
    stamped = [dataclasses.replace(row, seq=triggering_seq) for row in rows]
    if stamped:
        store.append(stamped)
    state = store.read_state()
    extra: dict[str, Any] = {}
    if source_name:
        extra["transcript_source"] = source_name
    store.write_state(
        transcript_offset=new_offset,
        last_seq=triggering_seq if stamped else state.get("last_seq", -1),
        **extra,
    )
    return len(stamped)


def capture_usage_antigravity(
    *,
    thirdeye_home: Path,
    session_id: str,
    transcript_path: str | None,
    triggering_seq: int,
) -> int | None:
    """Parse and persist any new Antigravity usage rows in one call."""
    parsed = parse_new_usage_rows_antigravity(
        thirdeye_home=thirdeye_home,
        session_id=session_id,
        transcript_path=transcript_path,
    )
    if parsed is None:
        return None
    rows, new_offset, source_name = parsed
    if new_offset is None:
        return 0
    return persist_usage_rows_antigravity(
        thirdeye_home=thirdeye_home,
        session_id=session_id,
        rows=rows,
        new_offset=new_offset,
        source_name=source_name,
        triggering_seq=triggering_seq,
    )
