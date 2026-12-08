"""Local token usage capture and cost helpers for Grok Build (``grok`` CLI).

Grok Build records per-turn token metrics on ``turn_completed`` updates inside
``$GROK_HOME/sessions/<encoded-cwd>/<session-id>/updates.jsonl``.

Upstream token semantics (``xai-org/grok-build``):
- ``inputTokens`` is ALREADY cache-inclusive (includes ``cachedReadTokens`` and
  ``cacheCreationTokens``).
- ``outputTokens`` ALREADY includes ``reasoningTokens``.
- ``costUsdTicks`` is denominated in 1e-10 USD ticks (``ticks / 1e10`` USD) and
  should only be trusted when neither ``usageIsIncomplete`` nor
  ``costIsPartial`` is true.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thirdeye.paths import session_dir
from thirdeye.platforms.grok.constants import PLATFORM_NAME
from thirdeye.platforms.grok.transcript import (
    UpdateRecord,
    normalize_iso_ms,
    read_summary,
    read_update_lines,
    resolve_transcript_path,
    summary_model_id,
)
from thirdeye.tracing.model import UsageDict
from thirdeye.usage.errlog import log_capture_error, safe_capture
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow
from thirdeye.writer import utc_iso_ms

PROVIDER_NAME = "xai"
_OPENAI_SHORT_RE = re.compile(r"(?:^|[/\-_])(o1|o3|o4)(?:$|[/\-_])")
_TICKS_PER_USD = 1e10


@dataclass(frozen=True)
class ModelUsageEntry:
    """Parsed per-model usage and optional trusted USD cost from ``turn_completed``."""

    model: str
    provider: str
    call_id: str
    ts: str
    usage: UsageDict
    input_tokens: int
    output_tokens: int
    cache_read_input_tokens: int | None
    cache_creation_input_tokens: int | None
    reasoning_output_tokens: int | None
    cost_usd: float | None


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def infer_provider_name(model: str) -> str:
    """Infer OTel ``gen_ai.provider.name`` from a Grok Build model identifier."""
    lowered = model.strip().lower()
    if "claude" in lowered:
        return "anthropic"
    if "gemini" in lowered:
        return "google"
    if "gpt" in lowered or _OPENAI_SHORT_RE.search(lowered):
        return "openai"
    return PROVIDER_NAME


def ticks_to_usd(ticks: object) -> float | None:
    """Convert ``costUsdTicks`` (1e-10 USD) to USD float, or ``None`` if invalid."""
    val = _as_int(ticks)
    if val is None or val < 0:
        return None
    return val / _TICKS_PER_USD


def _build_usage_dict(
    *,
    input_tokens: int,
    output_tokens: int,
    cache_read: int | None,
    cache_creation: int | None,
    reasoning: int | None,
) -> UsageDict:
    usage: UsageDict = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }
    if cache_read is not None:
        usage["cache_read_input_tokens"] = cache_read
    if cache_creation is not None:
        usage["cache_creation_input_tokens"] = cache_creation
    if reasoning is not None:
        usage["reasoning_output_tokens"] = reasoning
    return usage


def _summary_ts(summary: dict[str, Any]) -> str:
    if not isinstance(summary, dict):
        return ""
    info = summary.get("info")
    candidates: list[object] = []
    if isinstance(info, dict):
        candidates.extend(
            info.get(k)
            for k in ("updatedAt", "updated_at", "timestamp", "ts", "createdAt", "created_at")
        )
    candidates.extend(
        summary.get(k)
        for k in (
            "updatedAt",
            "updated_at",
            "timestamp",
            "ts",
            "last_ts",
            "createdAt",
            "created_at",
            "started_at",
        )
    )
    for raw in candidates:
        norm = normalize_iso_ms(raw)
        if norm:
            return norm
    return ""


def extract_turn_completed_entries(
    record: UpdateRecord,
    *,
    session_id: str,
    fallback_model: str = "",
    fallback_ts: str | None = None,
) -> list[ModelUsageEntry]:
    """Extract per-model usage entries from one ``turn_completed`` update record."""
    update = record.update
    if update.get("sessionUpdate") != "turn_completed":
        return []
    raw_usage = update.get("usage")
    if not isinstance(raw_usage, dict):
        return []

    prompt_id = str(update.get("promptId") or f"line-{record.offset}")
    ts = (
        record.timestamp
        or normalize_iso_ms(update.get("timestamp") or update.get("ts"))
        or (normalize_iso_ms(fallback_ts) if fallback_ts else "")
        or utc_iso_ms()
    )
    trust_cost = not bool(raw_usage.get("usageIsIncomplete")) and not bool(
        raw_usage.get("costIsPartial")
    )

    entries: list[ModelUsageEntry] = []
    model_usage = raw_usage.get("modelUsage")
    if isinstance(model_usage, dict) and model_usage:
        for raw_model, raw_entry in model_usage.items():
            if not isinstance(raw_entry, dict):
                continue
            model_id = str(raw_model).strip()
            if not model_id:
                continue
            raw_in = _as_int(raw_entry.get("inputTokens"))
            raw_out = _as_int(raw_entry.get("outputTokens"))
            if raw_in is None and raw_out is None:
                continue
            input_tokens = raw_in or 0
            output_tokens = raw_out or 0
            cache_read = _as_int(raw_entry.get("cachedReadTokens"))
            cache_creation = _as_int(raw_entry.get("cacheCreationTokens"))
            reasoning = _as_int(raw_entry.get("reasoningTokens"))
            cost_usd = ticks_to_usd(raw_entry.get("costUsdTicks")) if trust_cost else None
            entries.append(
                ModelUsageEntry(
                    model=model_id,
                    provider=infer_provider_name(model_id),
                    call_id=f"{session_id}:prompt:{prompt_id}:{model_id}",
                    ts=ts,
                    usage=_build_usage_dict(
                        input_tokens=input_tokens,
                        output_tokens=output_tokens,
                        cache_read=cache_read,
                        cache_creation=cache_creation,
                        reasoning=reasoning,
                    ),
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    cache_read_input_tokens=cache_read,
                    cache_creation_input_tokens=cache_creation,
                    reasoning_output_tokens=reasoning,
                    cost_usd=cost_usd,
                )
            )
        if entries:
            return entries

    # Fallback to top-level usage totals + summary/session model id.
    raw_in = _as_int(raw_usage.get("inputTokens"))
    raw_out = _as_int(raw_usage.get("outputTokens"))
    if raw_in is None and raw_out is None:
        return []
    model_id = fallback_model.strip() or "grok"
    input_tokens = raw_in or 0
    output_tokens = raw_out or 0
    cache_read = _as_int(raw_usage.get("cachedReadTokens"))
    cache_creation = _as_int(raw_usage.get("cacheCreationTokens"))
    reasoning = _as_int(raw_usage.get("reasoningTokens"))
    cost_usd = ticks_to_usd(raw_usage.get("costUsdTicks")) if trust_cost else None
    return [
        ModelUsageEntry(
            model=model_id,
            provider=infer_provider_name(model_id),
            call_id=f"{session_id}:prompt:{prompt_id}:{model_id}",
            ts=ts,
            usage=_build_usage_dict(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                cache_read=cache_read,
                cache_creation=cache_creation,
                reasoning=reasoning,
            ),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_input_tokens=cache_read,
            cache_creation_input_tokens=cache_creation,
            reasoning_output_tokens=reasoning,
            cost_usd=cost_usd,
        )
    ]


def entry_to_usage_row(
    entry: ModelUsageEntry,
    *,
    session_id: str,
    triggering_seq: int,
) -> UsageRow:
    return UsageRow(
        session_id=session_id,
        seq=triggering_seq,
        call_id=entry.call_id,
        ts=entry.ts,
        platform=PLATFORM_NAME,
        provider_name=entry.provider,
        response_model=entry.model,
        input_tokens=entry.input_tokens,
        output_tokens=entry.output_tokens,
        operation_name="chat",
        cache_read_input_tokens=entry.cache_read_input_tokens,
        cache_creation_input_tokens=entry.cache_creation_input_tokens,
        reasoning_output_tokens=entry.reasoning_output_tokens,
    )


@safe_capture(phase="parse_transcript", platform=PLATFORM_NAME)
def parse_new_usage_rows_grok(
    *,
    thirdeye_home: Path,
    session_id: str,
    transcript_path: str | None,
    fallback_model: str = "",
    fallback_ts: str | None = None,
) -> tuple[list[UsageRow], int | None] | None:
    """Tail-parse Grok Build's ``updates.jsonl`` for new ``turn_completed`` usage rows."""
    resolved = resolve_transcript_path(transcript_path, session_id=session_id)
    if resolved is None:
        if transcript_path:
            log_capture_error(
                thirdeye_home=thirdeye_home,
                phase="open_source",
                message=f"transcript file does not exist: {transcript_path}",
                platform=PLATFORM_NAME,
                session_id=session_id,
                source_path=str(transcript_path),
            )
        return [], None

    summary = read_summary(resolved)
    model_hint = summary_model_id(summary) or fallback_model
    effective_fallback_ts = (
        (normalize_iso_ms(fallback_ts) if fallback_ts else "")
        or _summary_ts(summary)
        or utc_iso_ms()
    )

    sd = session_dir(thirdeye_home, PLATFORM_NAME, session_id)
    state = UsageStore(sd).read_state()
    offset = int(state.get("transcript_offset", 0))

    records, new_offset = read_update_lines(resolved, offset)
    rows: list[UsageRow] = []
    for rec in records:
        for entry in extract_turn_completed_entries(
            rec,
            session_id=session_id,
            fallback_model=model_hint,
            fallback_ts=effective_fallback_ts,
        ):
            rows.append(entry_to_usage_row(entry, session_id=session_id, triggering_seq=0))
    return rows, new_offset


@safe_capture(phase="parse_transcript", platform=PLATFORM_NAME)
def persist_usage_rows_grok(
    *,
    thirdeye_home: Path,
    session_id: str,
    rows: list[UsageRow],
    new_offset: int,
    triggering_seq: int,
) -> int:
    """Stamp ``rows`` with ``triggering_seq`` and persist them plus the transcript bookmark."""
    sd = session_dir(thirdeye_home, PLATFORM_NAME, session_id)
    store = UsageStore(sd)
    stamped = [dataclasses.replace(row, seq=triggering_seq) for row in rows]
    if stamped:
        store.append(stamped)
    state = store.read_state()
    store.write_state(
        transcript_offset=new_offset,
        last_seq=triggering_seq if stamped else state.get("last_seq", -1),
    )
    return len(stamped)


def capture_usage_grok(
    *,
    thirdeye_home: Path,
    session_id: str,
    transcript_path: str | None,
    triggering_seq: int,
    fallback_model: str = "",
    fallback_ts: str | None = None,
) -> int | None:
    """Parse and persist any new Grok Build usage rows in one call."""
    parsed = parse_new_usage_rows_grok(
        thirdeye_home=thirdeye_home,
        session_id=session_id,
        transcript_path=transcript_path,
        fallback_model=fallback_model,
        fallback_ts=fallback_ts,
    )
    if parsed is None:
        return None
    rows, new_offset = parsed
    if new_offset is None:
        return 0
    return persist_usage_rows_grok(
        thirdeye_home=thirdeye_home,
        session_id=session_id,
        rows=rows,
        new_offset=new_offset,
        triggering_seq=triggering_seq,
    )
