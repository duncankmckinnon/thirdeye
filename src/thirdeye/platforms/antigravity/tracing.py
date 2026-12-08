"""Assemble an Antigravity turn into a generic ``TurnSpanDict`` for OTel export."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

from thirdeye.platforms.antigravity.constants import PLATFORM_NAME
from thirdeye.platforms.antigravity.transcript import (
    decode_tool_args,
    extract_user_request,
    normalize_iso_ms,
    parse_generic_step_content,
    parse_iso,
    read_transcript_steps,
    resolve_transcript_path,
)
from thirdeye.platforms.antigravity.usage import PROVIDER_NAME
from thirdeye.platforms.hook_fields import hook_span_attributes
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.tracing.model import (
    LlmCallSpanDict,
    ToolCallSpanDict,
    TurnSpanDict,
    TurnStatus,
    UsageDict,
    last_assistant_text,
    total_usage,
)

_ERROR_REASONS = frozenset(
    {
        "ERROR",
        "MAX_INVOCATIONS",
        "MAX_FORCED_INVOCATIONS",
        "MAX_TOKEN_BUDGET_EXCEEDED",
        "TERMINAL_CUSTOM_HOOK",
    }
)


def _as_int(value: object) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def termination_to_status(reason: object, error: object = None) -> TurnStatus:
    """Map Antigravity's ``Stop.terminationReason`` into thirdeye's ``TurnStatus``."""
    normalized = str(reason or "").strip().upper()
    if normalized == "USER_CANCELED":
        return "interrupted"
    if normalized in _ERROR_REASONS:
        return "errored"
    if error and not normalized:
        return "errored"
    return "completed"


def _index_tool_events(
    events: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], deque[dict[str, Any]]]:
    by_step: dict[int, dict[str, Any]] = {}
    fallback: deque[dict[str, Any]] = deque()
    for ev in events:
        if ev.get("t") != "tool_result":
            continue
        data = ev.get("data") if isinstance(ev.get("data"), dict) else {}
        step_idx = _as_int(data.get("step_idx"))
        if step_idx is not None:
            by_step[step_idx] = ev
        else:
            fallback.append(ev)
    return by_step, fallback


def _slice_turn_steps(
    transcript_path: str | None,
    *,
    offset: int | None,
    source_name: str | None,
) -> tuple[list[dict[str, Any]], bool]:
    resolved, is_full = resolve_transcript_path(transcript_path)
    if resolved is None:
        return [], False

    if offset is not None and source_name in (None, resolved.name):
        steps, _ = read_transcript_steps(resolved, offset)
        return [s.data for s in steps], is_full

    # Without a trusted byte offset (or if the transcript switched from compact
    # to full), fall back to the slice starting at the latest USER_INPUT step.
    all_steps, _ = read_transcript_steps(resolved, 0)
    last_user_pos = 0
    for idx, step in enumerate(all_steps):
        if step.data.get("type") == "USER_INPUT":
            last_user_pos = idx
    return [s.data for s in all_steps[last_user_pos:]], is_full


def _build_usage_dict(step: dict[str, Any]) -> UsageDict:
    raw_input = _as_int(step.get("input_tokens"))
    raw_output = _as_int(step.get("output_tokens"))
    cache_read = _as_int(step.get("cache_read_tokens"))

    usage: UsageDict = {}
    if raw_input is not None or cache_read is not None:
        usage["input_tokens"] = (raw_input or 0) + (cache_read or 0)
    if raw_output is not None:
        usage["output_tokens"] = raw_output
    if cache_read is not None:
        usage["cache_read_input_tokens"] = cache_read
    return usage


def _is_before(left: str, right: str) -> bool:
    """True when both ISO timestamps parse and ``left`` is strictly earlier than ``right``."""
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


def _prefer_precise_end(tx_end: str, hook_ts: str, start_ts: str) -> str:
    """Prefer millisecond-precision ``PostToolUse`` timestamp when transcript end is second-rounded."""
    if tx_end and hook_ts:
        tx_dt = parse_iso(tx_end)
        hook_dt = parse_iso(hook_ts)
        if tx_dt is not None and hook_dt is not None:
            delta_s = (hook_dt - tx_dt).total_seconds()
            if 0.0 <= delta_s < 2.0 and not _is_before(hook_ts, start_ts):
                return hook_ts
    return tx_end or hook_ts


def _build_tool_span(
    *,
    session_id: str,
    tc: dict[str, Any],
    generic_step: dict[str, Any] | None,
    hook_event: dict[str, Any] | None,
    fallback_ts: str,
    is_full: bool,
) -> tuple[ToolCallSpanDict, str, str]:
    """Return ``(tool_span, resolved_tool_call_id, clean_result_body)``."""
    hook_data = hook_event.get("data") if isinstance(hook_event, dict) else None
    hook_data = hook_data if isinstance(hook_data, dict) else {}

    step_idx = _as_int(generic_step.get("step_index")) if generic_step else None
    name = str(hook_data.get("tool_name") or tc.get("name") or "")
    tool_call_id = str(
        hook_data.get("tool_use_id")
        or (
            f"{session_id}:step:{step_idx}" if step_idx is not None else f"{session_id}:tool:{name}"
        )
    )

    tx_args = decode_tool_args(tc.get("args"), is_full=is_full)
    tool_args = (
        hook_data.get("tool_input") if isinstance(hook_data.get("tool_input"), dict) else tx_args
    )

    tx_start, tx_end, result_body = (
        parse_generic_step_content(generic_step.get("content"))
        if generic_step is not None
        else ("", "", "")
    )
    generic_created = normalize_iso_ms(generic_step.get("created_at")) if generic_step else ""
    hook_ts = normalize_iso_ms(hook_event.get("ts")) if isinstance(hook_event, dict) else ""

    start_ts = tx_start or generic_created or hook_ts or fallback_ts
    end_ts = _prefer_precise_end(tx_end, hook_ts, start_ts) or generic_created or start_ts
    end_ts = _clamp_not_before(end_ts, start_ts)

    raw_attrs: dict[str, Any] = dict(hook_data)
    raw_attrs["tool_name"] = name
    raw_attrs["tool_use_id"] = tool_call_id
    raw_attrs["tool_input"] = tool_args
    if result_body and "tool_response" not in raw_attrs:
        raw_attrs["tool_response"] = result_body
    if step_idx is not None and "step_idx" not in raw_attrs:
        raw_attrs["step_idx"] = step_idx
    if name == "call_mcp_tool" and isinstance(tool_args, dict):
        server = tool_args.get("ServerName")
        if server and "mcp_server" not in raw_attrs:
            raw_attrs["mcp_server"] = str(server)

    attributes = hook_span_attributes(raw_attrs)
    if name == "call_mcp_tool" and isinstance(tool_args, dict):
        mcp_tool = tool_args.get("ToolName")
        if mcp_tool:
            attributes["thirdeye.tool.mcp_tool"] = str(mcp_tool)

    span: ToolCallSpanDict = {
        "tool_call_id": tool_call_id,
        "name": name,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "attributes": attributes,
    }

    error_val = hook_data.get("error")
    if error_val:
        span["error"] = str(error_val)
    elif generic_step is not None and str(generic_step.get("status") or "").upper() == "ERROR":
        span["error"] = result_body[:500] if result_body else "tool error"

    return span, tool_call_id, result_body


def extract_llm_calls(
    steps: list[dict[str, Any]],
    *,
    session_id: str,
    tool_events: list[dict[str, Any]],
    is_full: bool,
    fallback_start_ts: str = "",
    fallback_end_ts: str = "",
) -> tuple[list[LlmCallSpanDict], str]:
    """Reconstruct ``LlmCallSpanDict`` entries and the user input text from transcript steps."""
    by_step, fallback_events = _index_tool_events(tool_events)
    calls: list[LlmCallSpanDict] = []

    pending_input_parts: list[dict[str, Any]] = []
    pending_input_role = "user"
    first_user_text = ""
    seen_turn_content = False
    prev_ts = fallback_start_ts

    # Limit parsing to the current turn: stop if a subsequent USER_INPUT begins
    # another turn (e.g., when closing an interrupted turn on the next prompt).
    turn_steps: list[dict[str, Any]] = []
    for step in steps:
        if step.get("type") == "USER_INPUT" and seen_turn_content:
            break
        turn_steps.append(step)
        if step.get("type") in {"USER_INPUT", "PLANNER_RESPONSE"}:
            seen_turn_content = True

    last_planner_idx = -1
    for i, step in enumerate(turn_steps):
        if step.get("type") == "PLANNER_RESPONSE":
            last_planner_idx = i

    idx = 0
    n = len(turn_steps)
    while idx < n:
        step = turn_steps[idx]
        step_type = step.get("type")
        step_ts = normalize_iso_ms(step.get("created_at"))

        if step_type == "USER_INPUT":
            text = extract_user_request(step.get("content"))
            if text:
                if not first_user_text:
                    first_user_text = text
                pending_input_parts.append({"type": "text", "content": text})
                pending_input_role = "user"
            if step_ts:
                prev_ts = _clamp_not_before(step_ts, fallback_start_ts)
            idx += 1
            continue

        if step_type == "SYSTEM_MESSAGE":
            content = step.get("content")
            if isinstance(content, str) and content:
                pending_input_parts.append({"type": "text", "content": content})
            if step_ts:
                prev_ts = _clamp_not_before(step_ts, fallback_start_ts)
            idx += 1
            continue

        if step_type != "PLANNER_RESPONSE":
            if step_ts:
                prev_ts = _clamp_not_before(step_ts, fallback_start_ts)
            idx += 1
            continue

        step_index = _as_int(step.get("step_index"))
        call_id = (
            f"{session_id}:step:{step_index}"
            if step_index is not None
            else f"{session_id}:call:{len(calls)}"
        )
        model = str(step.get("model") or "")
        raw_tool_calls = step.get("tool_calls")
        tool_call_list = (
            [tc for tc in raw_tool_calls if isinstance(tc, dict)]
            if isinstance(raw_tool_calls, list)
            else []
        )

        # Collect immediately following GENERIC tool-result steps for this invocation.
        generic_steps: list[dict[str, Any]] = []
        look = idx + 1
        while look < n and turn_steps[look].get("type") == "GENERIC":
            generic_steps.append(turn_steps[look])
            look += 1

        output_parts: list[dict[str, Any]] = []
        thinking = step.get("thinking")
        if isinstance(thinking, str) and thinking:
            output_parts.append({"type": "reasoning", "content": thinking})
        content = step.get("content")
        if isinstance(content, str) and content:
            output_parts.append({"type": "text", "content": content})

        tool_spans: list[ToolCallSpanDict] = []
        next_tool_responses: list[dict[str, Any]] = []
        first_tool_start = ""
        last_tool_end = ""

        for tc_pos, tc in enumerate(tool_call_list):
            g_step = generic_steps[tc_pos] if tc_pos < len(generic_steps) else None
            g_idx = _as_int(g_step.get("step_index")) if g_step is not None else None
            hook_ev = by_step.pop(g_idx, None) if g_idx is not None else None
            if hook_ev is None and fallback_events:
                hook_ev = fallback_events.popleft()

            t_span, tc_id, result_body = _build_tool_span(
                session_id=session_id,
                tc=tc,
                generic_step=g_step,
                hook_event=hook_ev,
                fallback_ts=_clamp_not_before(
                    step_ts or prev_ts or fallback_end_ts, fallback_start_ts
                ),
                is_full=is_full,
            )
            tool_spans.append(t_span)
            output_parts.append(
                {
                    "type": "tool_call",
                    "id": tc_id,
                    "name": t_span["name"],
                    "arguments": t_span["attributes"].get("gen_ai.tool.call.arguments"),
                }
            )
            next_tool_responses.append(
                {
                    "type": "tool_call_response",
                    "id": tc_id,
                    "response": result_body,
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

        # Clamp chat start to the turn's start_ts so 1-second-rounded transcript
        # timestamps never precede their parent invoke_agent span in Logfire.
        call_start = _clamp_not_before(prev_ts or step_ts or fallback_start_ts, fallback_start_ts)
        # For the final response with no tool calls, `created_at` marks when the
        # call started; Stop's timestamp (`fallback_end_ts`) marks when it finished.
        if first_tool_start:
            call_end = _clamp_not_before(first_tool_start, call_start)
        elif idx == last_planner_idx and fallback_end_ts:
            call_end = _clamp_not_before(fallback_end_ts, call_start)
        else:
            call_end = _clamp_not_before(step_ts or fallback_end_ts or call_start, call_start)

        call: LlmCallSpanDict = {
            "call_id": call_id,
            "provider": PROVIDER_NAME,
            "model": model,
            "start_ts": call_start,
            "end_ts": call_end,
            "input_messages": input_messages,
            "output_messages": output_messages,
            "usage": _build_usage_dict(step),
            "tool_calls": tool_spans,
        }
        calls.append(call)

        if next_tool_responses:
            pending_input_parts = next_tool_responses
            pending_input_role = "tool"
        else:
            pending_input_parts = []
            pending_input_role = "user"

        prev_ts = _clamp_not_before(last_tool_end or call_end or prev_ts, fallback_start_ts)
        idx = look

    return calls, first_user_text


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
    transcript_offset: int | None = None,
    transcript_source: str | None = None,
    status: TurnStatus = "completed",
    turn_span_id_override: str | None = None,
    extra_attributes: dict[str, Any] | None = None,
) -> TurnSpanDict:
    """Assemble one completed or interrupted Antigravity turn into a ``TurnSpanDict``."""
    tool_events = list(
        SessionReader(session_dir_).iter_events(
            types={"tool_result"},
            seq_range=(turn_seq, stop_seq),
        )
    )

    steps, is_full = _slice_turn_steps(
        transcript_path,
        offset=transcript_offset,
        source_name=transcript_source,
    )
    norm_start = normalize_iso_ms(start_ts) or start_ts
    norm_end = normalize_iso_ms(end_ts) or end_ts or norm_start

    llm_calls, tx_user_text = extract_llm_calls(
        steps,
        session_id=session_id,
        tool_events=tool_events,
        is_full=is_full,
        fallback_start_ts=norm_start,
        fallback_end_ts=norm_end,
    )

    input_message = prompt or tx_user_text
    output_message = last_assistant_text(llm_calls)
    span_id_str = turn_span_id_override or str(turn_span_id(PLATFORM_NAME, session_id, turn_seq))

    turn: TurnSpanDict = {
        "turn_id": str(turn_seq),
        "turn_span_id": span_id_str,
        "start_ts": norm_start,
        "end_ts": norm_end,
        "input_message": input_message,
        "output_message": output_message,
        "status": status,
        "llm_calls": llm_calls,
        "permission_requests": [],
        "subagents": [],
        "attributes": dict(extra_attributes or {}),
    }

    totals = total_usage(llm_calls)
    if totals:
        turn["usage"] = totals

    return turn
