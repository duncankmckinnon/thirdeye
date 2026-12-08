"""Assemble a Grok Build turn into a generic ``TurnSpanDict`` for OTel export."""

from __future__ import annotations

from collections.abc import Collection
from datetime import UTC, timedelta
from pathlib import Path
from typing import Any

from thirdeye.platforms.grok.constants import PLATFORM_NAME
from thirdeye.platforms.grok.transcript import (
    UpdateRecord,
    extract_chunk_text,
    find_subagent_transcript,
    normalize_iso_ms,
    parse_iso,
    read_subagent_meta,
    read_summary,
    read_update_lines,
    resolve_transcript_path,
    slice_turn_updates,
    summary_model_id,
)
from thirdeye.platforms.grok.usage import (
    ModelUsageEntry,
    entry_to_usage_row,
    extract_turn_completed_entries,
    infer_provider_name,
)
from thirdeye.platforms.hook_fields import hook_span_attributes
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.tracing.model import (
    AccountingCallSpanDict,
    LlmCallSpanDict,
    OrphanToolCallDict,
    PermissionRequestSpanDict,
    ToolCallSpanDict,
    TurnSpanDict,
    TurnStatus,
    UsageDict,
    last_assistant_text,
    total_usage,
)

_INTERRUPTED_REASONS = frozenset(
    {
        "cancelled",
        "canceled",
        "user_interrupt",
        "interrupted",
        "permission_rejected",
        "permission_cancelled",
        "max_turns",
        "no_progress",
    }
)
_ERROR_REASONS = frozenset(
    {
        "error",
        "failed",
        "rate_limit",
        "authentication_failed",
    }
)
_TOOL_ERROR_STATUSES = frozenset({"failed", "error", "cancelled", "canceled", "denied", "rejected"})
TERMINAL_TOOL_STATUSES = frozenset({"completed", *_TOOL_ERROR_STATUSES})
_MAX_SUBAGENT_DEPTH = 4


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def _is_before(left: str, right: str) -> bool:
    left_dt = parse_iso(left)
    right_dt = parse_iso(right)
    if left_dt is None or right_dt is None:
        return False
    return left_dt < right_dt


def _clamp_not_before(ts: str, floor_ts: str) -> str:
    if not ts:
        return floor_ts
    if floor_ts and _is_before(ts, floor_ts):
        return floor_ts
    return ts


def _subtract_ms(end_ts: str, duration_ms: int | None) -> str:
    if not end_ts or duration_ms is None or duration_ms <= 0:
        return ""
    dt = parse_iso(end_ts)
    if dt is None:
        return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    start_dt = dt - timedelta(milliseconds=duration_ms)
    return start_dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def stop_to_status(
    event_name: str,
    payload: dict[str, Any] | None = None,
    turn_completed: dict[str, Any] | None = None,
) -> TurnStatus:
    """Map Grok Build stop event + ``turn_completed`` outcome to thirdeye's ``TurnStatus``."""
    if event_name == "StopFailure":
        return "errored"
    if event_name == "StopCancelled":
        return "interrupted"

    if isinstance(turn_completed, dict):
        if turn_completed.get("errorKind"):
            return "errored"
        stop_reason = str(turn_completed.get("stopReason") or "").strip().lower()
        if stop_reason in _INTERRUPTED_REASONS:
            return "interrupted"
        if stop_reason in _ERROR_REASONS:
            return "errored"

    if isinstance(payload, dict):
        reason = str(payload.get("reason") or "").strip().lower()
        if reason in _INTERRUPTED_REASONS:
            return "interrupted"
        if reason in _ERROR_REASONS or payload.get("error"):
            return "errored"

    return "completed"


def _index_tool_events(
    events: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    ordered: list[dict[str, Any]] = []
    for ev in events:
        if ev.get("t") != "tool_result":
            continue
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        tool_use_id = str(data.get("tool_use_id") or "")
        if tool_use_id:
            by_id[tool_use_id] = ev
        ordered.append(ev)
    return by_id, ordered


def _build_tool_span_from_parts(
    *,
    session_id: str,
    tool_call_id: str,
    name: str,
    status: str,
    raw_input: Any,
    raw_output: Any,
    tx_error: object,
    tx_start_ts: str,
    tx_end_ts: str,
    hook_event: dict[str, Any] | None,
    fallback_ts: str,
) -> ToolCallSpanDict:
    hook_data = hook_event.get("data") if isinstance(hook_event, dict) else None
    hook_data = hook_data if isinstance(hook_data, dict) else {}

    resolved_name = str(hook_data.get("tool_name") or name or "tool")
    resolved_id = str(
        hook_data.get("tool_use_id") or tool_call_id or f"{session_id}:tool:{resolved_name}"
    )

    tool_input = raw_input
    if hook_data.get("tool_input") not in (None, {}) and tool_input in (None, {}):
        tool_input = hook_data.get("tool_input")
    elif tool_input is None and "tool_input" in hook_data:
        tool_input = hook_data.get("tool_input")

    tool_response = raw_output
    if tool_response in (None, "") and hook_data.get("tool_response") not in (None, ""):
        tool_response = hook_data.get("tool_response")

    hook_ts = normalize_iso_ms(hook_event.get("ts")) if isinstance(hook_event, dict) else ""
    duration_ms = _as_int(hook_data.get("duration_ms"))

    end_ts = hook_ts or tx_end_ts or tx_start_ts or fallback_ts
    start_ts = tx_start_ts
    if not start_ts and duration_ms is not None and end_ts:
        start_ts = _subtract_ms(end_ts, duration_ms)
    start_ts = start_ts or end_ts or fallback_ts
    end_ts = _clamp_not_before(end_ts, start_ts)

    error_msg: str | None = None
    if hook_data.get("error"):
        error_msg = str(hook_data["error"])
    elif tx_error:
        error_msg = str(tx_error)
    elif status.strip().lower() in _TOOL_ERROR_STATUSES:
        error_msg = f"tool {status.strip().lower()}"

    raw_attrs: dict[str, Any] = dict(hook_data)
    raw_attrs["tool_name"] = resolved_name
    raw_attrs["tool_use_id"] = resolved_id
    if tool_input is not None:
        raw_attrs["tool_input"] = tool_input
    if tool_response is not None and tool_response != "":
        raw_attrs["tool_response"] = tool_response

    is_backgrounded = bool(raw_attrs.pop("is_backgrounded", False))
    attributes = hook_span_attributes(raw_attrs)
    if is_backgrounded:
        attributes["grok.tool.backgrounded"] = True
    if status:
        attributes["grok.tool.status"] = status

    span: ToolCallSpanDict = {
        "tool_call_id": resolved_id,
        "name": resolved_name,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "attributes": attributes,
    }
    if error_msg:
        span["error"] = error_msg
    return span


def _extract_permission_requests(
    events: list[dict[str, Any]],
    *,
    fallback_ts: str,
) -> list[PermissionRequestSpanDict]:
    perms: list[PermissionRequestSpanDict] = []
    for ev in events:
        if ev.get("t") != "permission_denied":
            continue
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        tool_name = str(data.get("tool_name") or "unknown")
        attrs: dict[str, Any] = {
            "thirdeye.permission.decision": "denied",
        }
        if data.get("tool_use_id"):
            attrs["gen_ai.tool.call.id"] = str(data["tool_use_id"])
        if "tool_input" in data:
            attrs["gen_ai.tool.call.arguments"] = data["tool_input"]
        if data.get("reason"):
            attrs["thirdeye.permission.reason"] = str(data["reason"])
        perms.append(
            {
                "ts": normalize_iso_ms(ev.get("ts")) or fallback_ts,
                "tool_name": tool_name,
                "attributes": attrs,
            }
        )
    return perms


def extract_turn_details(
    records: list[UpdateRecord],
    *,
    session_id: str,
    model_id: str,
    tool_events: list[dict[str, Any]],
    turn_scope: str | int = 0,
    fallback_start_ts: str = "",
    fallback_end_ts: str = "",
    include_unmatched_hook_tools: bool = True,
) -> tuple[
    list[LlmCallSpanDict],
    str,
    dict[str, Any] | None,
    list[ModelUsageEntry],
    list[dict[str, Any]],
]:
    """Reconstruct ``(llm_calls, tx_user_text, turn_completed, usage_entries, spawned_subagents)``."""
    by_id, ordered_hook_tools = _index_tool_events(tool_events)
    matched_hook_ids: set[str] = set()

    model_str = model_id.strip()
    provider_str = infer_provider_name(model_str) if model_str else infer_provider_name("grok")

    user_chunks: list[str] = []
    turn_user_chunks: list[str] = []
    turn_completed_update: dict[str, Any] | None = None
    usage_entries: list[ModelUsageEntry] = []
    spawned_subagents: list[dict[str, Any]] = []

    calls: list[LlmCallSpanDict] = []
    pending_input_parts: list[dict[str, Any]] = []
    pending_input_role = "user"
    prev_ts = fallback_start_ts

    # Active LLM step accumulator
    thought_chunks: list[str] = []
    message_chunks: list[str] = []
    step_tool_order: list[str] = []
    step_tools: dict[str, dict[str, Any]] = {}
    step_start_ts = ""
    step_end_ts = ""
    seen_tool_update_in_step = False
    seen_terminal_tool_in_step = False

    def _has_step_content() -> bool:
        return bool(thought_chunks or message_chunks or step_tool_order)

    def _consume_turn_user_input() -> None:
        nonlocal turn_user_chunks, pending_input_parts, pending_input_role
        if turn_user_chunks and not pending_input_parts:
            user_text_now = "".join(turn_user_chunks).strip()
            if user_text_now:
                pending_input_parts = [{"type": "text", "content": user_text_now}]
                pending_input_role = "user"
            turn_user_chunks = []

    def _flush_step(*, is_final: bool = False) -> None:
        nonlocal thought_chunks, message_chunks, step_tool_order, step_tools
        nonlocal step_start_ts, step_end_ts, seen_tool_update_in_step, seen_terminal_tool_in_step
        nonlocal pending_input_parts, pending_input_role, prev_ts

        if not _has_step_content():
            return

        call_idx = len(calls)
        call_id = f"{session_id}:turn:{turn_scope}:call:{call_idx}"
        output_parts: list[dict[str, Any]] = []
        reasoning_text = "".join(thought_chunks).strip()
        if reasoning_text:
            output_parts.append({"type": "reasoning", "content": reasoning_text})
        assistant_text = "".join(message_chunks).strip()
        if assistant_text:
            output_parts.append({"type": "text", "content": assistant_text})

        tool_spans: list[ToolCallSpanDict] = []
        next_tool_responses: list[dict[str, Any]] = []
        first_tool_start = ""
        last_tool_end = ""

        for tc_id in step_tool_order:
            t_state = step_tools[tc_id]
            hook_ev = by_id.get(tc_id)
            if hook_ev is not None:
                matched_hook_ids.add(tc_id)
            t_span = _build_tool_span_from_parts(
                session_id=session_id,
                tool_call_id=tc_id,
                name=t_state["name"],
                status=t_state["status"],
                raw_input=t_state["raw_input"],
                raw_output=t_state["raw_output"],
                tx_error=t_state["error"],
                tx_start_ts=t_state["start_ts"],
                tx_end_ts=t_state["end_ts"],
                hook_event=hook_ev,
                fallback_ts=_clamp_not_before(
                    step_end_ts or step_start_ts or prev_ts or fallback_end_ts,
                    fallback_start_ts,
                ),
            )
            tool_spans.append(t_span)
            output_parts.append(
                {
                    "type": "tool_call",
                    "id": t_span["tool_call_id"],
                    "name": t_span["name"],
                    "arguments": t_span["attributes"].get("gen_ai.tool.call.arguments"),
                }
            )
            result_payload = t_span["attributes"].get("gen_ai.tool.call.result", "")
            next_tool_responses.append(
                {
                    "type": "tool_call_response",
                    "id": t_span["tool_call_id"],
                    "response": result_payload,
                }
            )
            if not first_tool_start and t_span["start_ts"]:
                first_tool_start = t_span["start_ts"]
            if t_span["end_ts"] and (
                not last_tool_end or _is_before(last_tool_end, t_span["end_ts"])
            ):
                last_tool_end = t_span["end_ts"]

        input_messages = (
            [{"role": pending_input_role, "parts": pending_input_parts}]
            if pending_input_parts
            else []
        )
        output_messages = [{"role": "assistant", "parts": output_parts}] if output_parts else []

        call_start = _clamp_not_before(
            prev_ts or step_start_ts or fallback_start_ts, fallback_start_ts
        )
        if first_tool_start:
            call_end = _clamp_not_before(first_tool_start, call_start)
        elif is_final and fallback_end_ts:
            call_end = _clamp_not_before(fallback_end_ts, call_start)
        else:
            call_end = _clamp_not_before(
                step_end_ts or step_start_ts or fallback_end_ts or call_start, call_start
            )

        calls.append(
            {
                "call_id": call_id,
                "provider": provider_str,
                "model": model_str,
                "start_ts": call_start,
                "end_ts": call_end,
                "input_messages": input_messages,
                "output_messages": output_messages,
                "usage": {},
                "tool_calls": tool_spans,
            }
        )

        if next_tool_responses:
            pending_input_parts = next_tool_responses
            pending_input_role = "tool"
        else:
            pending_input_parts = []
            pending_input_role = "user"

        prev_ts = _clamp_not_before(last_tool_end or call_end or prev_ts, fallback_start_ts)
        thought_chunks = []
        message_chunks = []
        step_tool_order = []
        step_tools = {}
        step_start_ts = ""
        step_end_ts = ""
        seen_tool_update_in_step = False
        seen_terminal_tool_in_step = False

    for rec in records:
        update = rec.update
        kind = str(update.get("sessionUpdate") or "")
        rec_ts = rec.timestamp

        if kind == "user_message_chunk":
            text = extract_chunk_text(update.get("content"))
            if text:
                user_chunks.append(text)
                turn_user_chunks.append(text)
            if rec_ts:
                prev_ts = _clamp_not_before(rec_ts, fallback_start_ts)
            continue

        if kind in {"agent_thought_chunk", "agent_message_chunk"}:
            if seen_tool_update_in_step or seen_terminal_tool_in_step:
                _consume_turn_user_input()
                _flush_step(is_final=False)
            _consume_turn_user_input()
            if not step_start_ts and rec_ts:
                step_start_ts = rec_ts
            if rec_ts:
                step_end_ts = rec_ts
            text = extract_chunk_text(update.get("content"))
            if kind == "agent_thought_chunk":
                if text:
                    thought_chunks.append(text)
            else:
                if text:
                    message_chunks.append(text)
            continue

        if kind in {"tool_call", "tool_call_update"}:
            tc_id = str(update.get("toolCallId") or "")
            if not tc_id:
                tc_id = f"{session_id}:txtool:{rec.offset}"
            if tc_id not in step_tools and seen_terminal_tool_in_step:
                _consume_turn_user_input()
                _flush_step(is_final=False)
            _consume_turn_user_input()
            if tc_id not in step_tools:
                if not step_start_ts and rec_ts:
                    step_start_ts = rec_ts
                step_tool_order.append(tc_id)
                step_tools[tc_id] = {
                    "name": str(update.get("name") or update.get("title") or ""),
                    "status": str(update.get("status") or ""),
                    "raw_input": update.get("rawInput"),
                    "raw_output": update.get("rawOutput"),
                    "error": update.get("error"),
                    "start_ts": rec_ts,
                    "end_ts": rec_ts,
                }
            else:
                entry = step_tools[tc_id]
                if update.get("name") or update.get("title"):
                    entry["name"] = str(update.get("name") or update.get("title"))
                if update.get("status"):
                    entry["status"] = str(update["status"])
                if "rawInput" in update and update["rawInput"] is not None:
                    entry["raw_input"] = update["rawInput"]
                if "rawOutput" in update and update["rawOutput"] is not None:
                    entry["raw_output"] = update["rawOutput"]
                if update.get("error"):
                    entry["error"] = update["error"]
                if rec_ts:
                    if not entry["start_ts"]:
                        entry["start_ts"] = rec_ts
                    entry["end_ts"] = rec_ts
            current_status = str(step_tools[tc_id]["status"] or "").strip().lower()
            if kind == "tool_call_update":
                seen_tool_update_in_step = True
            if current_status in TERMINAL_TOOL_STATUSES:
                seen_terminal_tool_in_step = True
                seen_tool_update_in_step = True
            if rec_ts:
                step_end_ts = rec_ts
            continue

        if kind == "subagent_spawned":
            spawned_subagents.append(
                {
                    "subagent_id": str(update.get("agentId") or update.get("subagentId") or ""),
                    "child_session_id": str(
                        update.get("sessionId") or update.get("childSessionId") or ""
                    ),
                    "subagent_type": str(update.get("agentType") or update.get("label") or ""),
                    "description": str(update.get("description") or ""),
                    "ts": rec_ts,
                }
            )
            continue

        if kind == "turn_completed":
            turn_completed_update = update
            usage_entries.extend(
                extract_turn_completed_entries(
                    rec,
                    session_id=session_id,
                    fallback_model=model_str,
                    fallback_ts=fallback_end_ts or fallback_start_ts or None,
                )
            )
            if _has_step_content():
                _consume_turn_user_input()
                if not step_end_ts and rec_ts:
                    step_end_ts = rec_ts
                _flush_step(is_final=False)
            turn_user_chunks = []
            pending_input_parts = []
            pending_input_role = "user"
            if rec_ts:
                prev_ts = _clamp_not_before(rec_ts, fallback_start_ts)
            continue

    _flush_step(is_final=True)

    # Attach any unmatched hook tool_result events conservatively when transcript lacked them.
    if include_unmatched_hook_tools:
        unmatched = [
            ev
            for ev in ordered_hook_tools
            if str((ev.get("data") or {}).get("tool_use_id") or "") not in matched_hook_ids
        ]
        if unmatched:
            extra_tools: list[ToolCallSpanDict] = []
            for idx, ev in enumerate(unmatched):
                data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
                tc_id = str(
                    data.get("tool_use_id") or f"{session_id}:hooktool:{ev.get('seq', idx)}"
                )
                extra_tools.append(
                    _build_tool_span_from_parts(
                        session_id=session_id,
                        tool_call_id=tc_id,
                        name=str(data.get("tool_name") or "tool"),
                        status="",
                        raw_input=data.get("tool_input"),
                        raw_output=data.get("tool_response"),
                        tx_error=data.get("error"),
                        tx_start_ts="",
                        tx_end_ts="",
                        hook_event=ev,
                        fallback_ts=fallback_end_ts or fallback_start_ts,
                    )
                )
            if calls:
                calls[-1]["tool_calls"].extend(extra_tools)
            else:
                tx_user = "".join(user_chunks).strip()
                in_msgs = (
                    [{"role": "user", "parts": [{"type": "text", "content": tx_user}]}]
                    if tx_user
                    else []
                )
                calls.append(
                    {
                        "call_id": f"{session_id}:turn:{turn_scope}:call:0",
                        "provider": provider_str,
                        "model": model_str,
                        "start_ts": fallback_start_ts,
                        "end_ts": fallback_end_ts or fallback_start_ts,
                        "input_messages": in_msgs,
                        "output_messages": [],
                        "usage": {},
                        "tool_calls": extra_tools,
                    }
                )

    tx_user_text = "".join(user_chunks).strip()
    return calls, tx_user_text, turn_completed_update, usage_entries, spawned_subagents


def _apply_usage_entries(
    *,
    calls: list[LlmCallSpanDict],
    usage_entries: list[ModelUsageEntry],
    committed_calls: set[str],
    session_id: str,
    turn_seq: int,
    fallback_input: str,
    fallback_output: str,
    start_ts: str,
    end_ts: str,
) -> tuple[list[LlmCallSpanDict], list[AccountingCallSpanDict], UsageDict]:
    """Attach per-model ``usage`` and trusted ``costUsdTicks`` without double-counting."""
    if not usage_entries:
        return calls, [], total_usage(calls)

    working_calls = [dict(c) for c in calls]
    accounting_calls: list[AccountingCallSpanDict] = []

    for entry in usage_entries:
        target_idx: int | None = None
        for idx in range(len(working_calls) - 1, -1, -1):
            call = working_calls[idx]
            if call["call_id"] in committed_calls:
                continue
            if call.get("model") == entry.model or not call.get("model"):
                target_idx = idx
                break

        if target_idx is None and not working_calls:
            # Synthesize a chat call when turn_completed reported model usage without chunks.
            in_msgs = (
                [{"role": "user", "parts": [{"type": "text", "content": fallback_input}]}]
                if fallback_input
                else []
            )
            out_msgs = (
                [{"role": "assistant", "parts": [{"type": "text", "content": fallback_output}]}]
                if fallback_output
                else []
            )
            new_call: LlmCallSpanDict = {
                "call_id": entry.call_id,
                "provider": entry.provider,
                "model": entry.model,
                "start_ts": start_ts,
                "end_ts": end_ts,
                "input_messages": in_msgs,
                "output_messages": out_msgs,
                "usage": entry.usage,
                "tool_calls": [],
            }
            if entry.cost_usd is not None:
                new_call["attributes"] = {
                    "operation.cost": entry.cost_usd,
                    "thirdeye.cost_usd": entry.cost_usd,
                }
            working_calls.append(new_call)
            continue

        if target_idx is not None and not working_calls[target_idx].get("usage"):
            call = dict(working_calls[target_idx])
            call["model"] = entry.model
            call["provider"] = entry.provider
            call["usage"] = entry.usage
            if entry.cost_usd is not None:
                attrs = dict(call.get("attributes") or {})
                attrs["operation.cost"] = entry.cost_usd
                attrs["thirdeye.cost_usd"] = entry.cost_usd
                call["attributes"] = attrs
            working_calls[target_idx] = call  # type: ignore[assignment]
            continue

        # Either all calls were already committed live or a second model needs its own record.
        row = entry_to_usage_row(entry, session_id=session_id, triggering_seq=turn_seq)
        acc_attrs: dict[str, Any] = {}
        if entry.cost_usd is not None:
            acc_attrs["operation.cost"] = entry.cost_usd
            acc_attrs["thirdeye.cost_usd"] = entry.cost_usd
        accounting_calls.append(
            {
                "accounting_id": entry.call_id,
                "usage": row.to_dict(),
                "attribution_status": "matched",
                "agent_id": None,
                "call_id": None,
                "attributes": acc_attrs,
            }
        )

    agg: dict[str, int] = {}
    for entry in usage_entries:
        for key, value in entry.usage.items():
            if isinstance(value, int) and not isinstance(value, bool):
                agg[key] = agg.get(key, 0) + value
    return working_calls, accounting_calls, agg  # type: ignore[return-value]


def _reconstruct_subagent_turn(
    *,
    subagent_id: str,
    child_session_id: str,
    subagent_type: str,
    description: str,
    start_ts: str,
    end_ts: str,
    last_assistant_msg: str,
    parent_transcript: Path | None,
    depth: int,
    fallback_ts: str = "",
) -> TurnSpanDict | None:
    ident = subagent_id or child_session_id
    if not ident:
        return None

    child_tx = find_subagent_transcript(
        parent_transcript,
        child_session_id=child_session_id or None,
        subagent_id=subagent_id or None,
    )
    calls: list[LlmCallSpanDict] = []
    accounting_calls: list[AccountingCallSpanDict] = []
    usage_totals: UsageDict = {}
    nested_subagents: list[TurnSpanDict] = []
    tx_user = ""
    tx_start = start_ts
    tx_end = end_ts
    status: TurnStatus = "completed"

    if child_tx is not None and depth < _MAX_SUBAGENT_DEPTH:
        records, _ = read_update_lines(child_tx, 0)
        if records:
            first_ts = next((r.timestamp for r in records if r.timestamp), "")
            last_ts = next((r.timestamp for r in reversed(records) if r.timestamp), "")
            tx_start = tx_start or first_ts
            tx_end = tx_end or last_ts or tx_start
            eff_start = tx_start or fallback_ts
            eff_end = tx_end or eff_start
            summary = read_summary(child_tx)
            child_model = summary_model_id(summary)
            calls, tx_user, tc_update, entries, child_spawned = extract_turn_details(
                records,
                session_id=child_session_id or subagent_id,
                model_id=child_model,
                tool_events=[],
                turn_scope=f"sub:{ident}",
                fallback_start_ts=eff_start,
                fallback_end_ts=eff_end,
                include_unmatched_hook_tools=False,
            )
            status = stop_to_status("Stop", None, tc_update)
            calls, accounting_calls, usage_totals = _apply_usage_entries(
                calls=calls,
                usage_entries=entries,
                committed_calls=set(),
                session_id=child_session_id or subagent_id,
                turn_seq=0,
                fallback_input=description or tx_user,
                fallback_output=last_assistant_msg or last_assistant_text(calls),
                start_ts=eff_start,
                end_ts=eff_end,
            )
            if child_spawned and depth + 1 < _MAX_SUBAGENT_DEPTH:
                nested_subagents = _collect_subagents(
                    turn_events=[],
                    spawned=child_spawned,
                    parent_transcript=child_tx,
                    fallback_ts=eff_start,
                    depth=depth + 1,
                )

    tx_start = tx_start or tx_end or fallback_ts
    tx_end = tx_end or tx_start or fallback_ts

    attrs: dict[str, Any] = {"thirdeye.subagent.id": ident}
    if subagent_type:
        attrs["thirdeye.subagent.type"] = subagent_type
    if child_session_id:
        attrs["grok.subagent.session_id"] = child_session_id

    output_msg = last_assistant_text(calls) or last_assistant_msg
    turn: TurnSpanDict = {
        "turn_id": f"{ident}:0",
        "start_ts": tx_start,
        "end_ts": tx_end,
        "input_message": description or tx_user,
        "output_message": output_msg,
        "status": status,
        "llm_calls": calls,
        "permission_requests": [],
        "subagents": nested_subagents,
        "attributes": attrs,
    }
    if accounting_calls:
        turn["accounting_calls"] = accounting_calls
    if usage_totals:
        turn["usage"] = usage_totals
    return turn


def _collect_subagent_meta_links(
    parent_transcript: Path | None,
    candidate_sub_ids: Collection[str],
) -> tuple[dict[str, str], dict[str, str]]:
    """Build bidirectional ``subagent_id`` <-> ``child_session_id`` maps from ``meta.json``."""
    sub_to_child: dict[str, str] = {}
    child_to_sub: dict[str, str] = {}
    if parent_transcript is None:
        return sub_to_child, child_to_sub

    parent_dir = parent_transcript.parent
    subagents_dir = parent_dir / "subagents"
    sub_ids: list[str] = [sid for sid in candidate_sub_ids if sid]
    if subagents_dir.is_dir():
        for entry in sorted(subagents_dir.iterdir()):
            if entry.is_dir() and entry.name not in sub_ids:
                sub_ids.append(entry.name)

    for sub_id in sub_ids:
        meta = read_subagent_meta(parent_dir, sub_id)
        child_sid = meta.get("sessionId") or meta.get("childSessionId") or meta.get("session_id")
        if isinstance(child_sid, str) and child_sid:
            sub_to_child.setdefault(sub_id, child_sid)
            child_to_sub.setdefault(child_sid, sub_id)
    return sub_to_child, child_to_sub


def _collect_subagents(
    *,
    turn_events: list[dict[str, Any]],
    spawned: list[dict[str, Any]],
    parent_transcript: Path | None,
    fallback_ts: str,
    depth: int = 0,
) -> list[TurnSpanDict]:
    if depth >= _MAX_SUBAGENT_DEPTH:
        return []

    candidate_sub_ids: list[str] = []
    for item in spawned:
        sid = str(item.get("subagent_id") or "")
        if sid:
            candidate_sub_ids.append(sid)
    for ev in turn_events:
        if ev.get("t") in {"subagent_start", "subagent_stop"}:
            data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            sid = str(data.get("subagent_id") or "")
            if sid:
                candidate_sub_ids.append(sid)

    sub_to_child, child_to_sub = _collect_subagent_meta_links(parent_transcript, candidate_sub_ids)
    for item in spawned:
        sid = str(item.get("subagent_id") or "")
        csid = str(item.get("child_session_id") or "")
        if sid and csid:
            sub_to_child.setdefault(sid, csid)
            child_to_sub.setdefault(csid, sid)
    for ev in turn_events:
        if ev.get("t") in {"subagent_start", "subagent_stop"}:
            data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
            sid = str(data.get("subagent_id") or "")
            csid = str(data.get("child_session_id") or data.get("childSessionId") or "")
            if sid and csid:
                sub_to_child.setdefault(sid, csid)
                child_to_sub.setdefault(csid, sid)

    by_key: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def _ensure(key: str) -> dict[str, Any]:
        if key not in by_key:
            order.append(key)
            by_key[key] = {
                "subagent_id": "",
                "child_session_id": "",
                "subagent_type": "",
                "description": "",
                "start_ts": "",
                "end_ts": "",
                "last_assistant_message": "",
            }
        return by_key[key]

    for item in spawned:
        raw_sub_id = str(item.get("subagent_id") or "")
        raw_child_sid = str(item.get("child_session_id") or "")
        sub_id = raw_sub_id or child_to_sub.get(raw_child_sid, "")
        child_sid = raw_child_sid or sub_to_child.get(sub_id, "")
        key = sub_id or child_sid
        if not key:
            continue
        entry = _ensure(key)
        if sub_id:
            entry["subagent_id"] = sub_id
        if child_sid:
            entry["child_session_id"] = child_sid
        if item.get("subagent_type"):
            entry["subagent_type"] = str(item["subagent_type"])
        if item.get("description"):
            entry["description"] = str(item["description"])
        if item.get("ts") and not entry["start_ts"]:
            entry["start_ts"] = str(item["ts"])

    for ev in turn_events:
        etype = ev.get("t")
        if etype not in {"subagent_start", "subagent_stop"}:
            continue
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        raw_sub_id = str(data.get("subagent_id") or "")
        raw_child_sid = str(data.get("child_session_id") or data.get("childSessionId") or "")
        sub_id = raw_sub_id or child_to_sub.get(raw_child_sid, "")
        child_sid = raw_child_sid or sub_to_child.get(sub_id, "")
        key = sub_id or child_sid
        if not key:
            continue
        entry = _ensure(key)
        if sub_id:
            entry["subagent_id"] = sub_id
        if child_sid:
            entry["child_session_id"] = child_sid
        if data.get("subagent_type"):
            entry["subagent_type"] = str(data["subagent_type"])
        ev_ts = normalize_iso_ms(ev.get("ts"))
        if etype == "subagent_start":
            if data.get("description"):
                entry["description"] = str(data["description"])
            if ev_ts:
                entry["start_ts"] = ev_ts
        else:
            if data.get("last_assistant_message"):
                entry["last_assistant_message"] = str(data["last_assistant_message"])
            if ev_ts:
                entry["end_ts"] = ev_ts

    subagents: list[TurnSpanDict] = []
    for key in order:
        info = by_key[key]
        sub_turn = _reconstruct_subagent_turn(
            subagent_id=info["subagent_id"] or key,
            child_session_id=info["child_session_id"],
            subagent_type=info["subagent_type"],
            description=info["description"],
            start_ts=info["start_ts"],
            end_ts=info["end_ts"],
            last_assistant_msg=info["last_assistant_message"],
            parent_transcript=parent_transcript,
            depth=depth,
            fallback_ts=fallback_ts,
        )
        if sub_turn is not None:
            subagents.append(sub_turn)
    return subagents


def build_turn(
    *,
    session_dir_: Path,
    session_id: str,
    turn_seq: int,
    stop_seq: int,
    start_ts: str,
    end_ts: str,
    prompt: str,
    transcript_path: str | None,
    transcript_offset: int = 0,
    prompt_id: str | None = None,
    model_id: str = "",
    status: TurnStatus = "completed",
    turn_span_id_override: str | None = None,
    extra_attributes: dict[str, Any] | None = None,
    last_assistant_fallback: str = "",
    committed_call_ids: Collection[str] | None = None,
    committed_tool_use_ids: Collection[str] | None = None,
) -> TurnSpanDict:
    """Assemble one completed, errored, or interrupted Grok Build turn into ``TurnSpanDict``."""
    turn_events = list(
        SessionReader(session_dir_).iter_events(
            seq_range=(turn_seq, stop_seq),
        )
    )
    tool_events = [ev for ev in turn_events if ev.get("t") == "tool_result"]

    resolved_tx = resolve_transcript_path(transcript_path, session_id=session_id)
    summary = read_summary(resolved_tx)
    resolved_model = summary_model_id(summary) or model_id

    records = slice_turn_updates(
        str(resolved_tx) if resolved_tx is not None else transcript_path,
        offset=transcript_offset,
        prompt_id=prompt_id,
        session_id=session_id,
    )

    norm_start = normalize_iso_ms(start_ts) or start_ts
    norm_end = normalize_iso_ms(end_ts) or end_ts or norm_start

    all_llm_calls, tx_user_text, turn_completed_update, usage_entries, spawned = (
        extract_turn_details(
            records,
            session_id=session_id,
            model_id=resolved_model,
            tool_events=tool_events,
            turn_scope=turn_seq,
            fallback_start_ts=norm_start,
            fallback_end_ts=norm_end,
        )
    )

    committed_calls = set(committed_call_ids or ())
    committed_tools = set(committed_tool_use_ids or ())

    input_message = prompt or tx_user_text
    output_message = last_assistant_text(all_llm_calls) or last_assistant_fallback

    attributed_calls, accounting_calls, usage_totals = _apply_usage_entries(
        calls=all_llm_calls,
        usage_entries=usage_entries,
        committed_calls=committed_calls,
        session_id=session_id,
        turn_seq=turn_seq,
        fallback_input=input_message,
        fallback_output=output_message,
        start_ts=norm_start,
        end_ts=norm_end,
    )

    remaining_calls: list[LlmCallSpanDict] = []
    orphan_tool_calls: list[OrphanToolCallDict] = []
    for call in attributed_calls:
        if call["call_id"] in committed_calls:
            for tc in call.get("tool_calls") or []:
                if tc["tool_call_id"] not in committed_tools:
                    orphan_tool_calls.append({"parent_call_id": call["call_id"], "tool_call": tc})
        else:
            if committed_tools:
                filtered_tools = [
                    tc
                    for tc in (call.get("tool_calls") or [])
                    if tc["tool_call_id"] not in committed_tools
                ]
                call = {**call, "tool_calls": filtered_tools}
            remaining_calls.append(call)

    attributes = dict(extra_attributes or {})
    if resolved_model and "model" not in attributes:
        attributes["model"] = resolved_model
    if prompt_id:
        attributes["grok.prompt_id"] = prompt_id
    if isinstance(turn_completed_update, dict):
        if turn_completed_update.get("stopReason"):
            attributes["grok.stop_reason"] = str(turn_completed_update["stopReason"])
        if turn_completed_update.get("errorKind"):
            attributes["grok.error_kind"] = str(turn_completed_update["errorKind"])
        if turn_completed_update.get("elapsedMs") is not None:
            elapsed = _as_int(turn_completed_update.get("elapsedMs"))
            if elapsed is not None:
                attributes["grok.elapsed_ms"] = elapsed
    total_cost = sum(e.cost_usd for e in usage_entries if e.cost_usd is not None)
    if any(e.cost_usd is not None for e in usage_entries):
        attributes["thirdeye.cost_usd"] = total_cost

    compact_events = [ev for ev in turn_events if ev.get("t") == "compact_end"]
    if compact_events:
        attributes["grok.compacted"] = True
        attributes["grok.compaction_count"] = len(compact_events)

    permissions = _extract_permission_requests(turn_events, fallback_ts=norm_end)
    subagents = _collect_subagents(
        turn_events=turn_events,
        spawned=spawned,
        parent_transcript=resolved_tx,
        fallback_ts=norm_start,
    )

    span_id_str = turn_span_id_override or str(turn_span_id(PLATFORM_NAME, session_id, turn_seq))
    turn: TurnSpanDict = {
        "turn_id": str(turn_seq),
        "turn_span_id": span_id_str,
        "start_ts": norm_start,
        "end_ts": norm_end,
        "input_message": input_message,
        "output_message": output_message,
        "status": status,
        "llm_calls": remaining_calls,
        "permission_requests": permissions,
        "subagents": subagents,
        "attributes": attributes,
    }
    if orphan_tool_calls:
        turn["orphan_tool_calls"] = orphan_tool_calls
    if accounting_calls:
        turn["accounting_calls"] = accounting_calls
    if usage_totals:
        turn["usage"] = usage_totals

    return turn
