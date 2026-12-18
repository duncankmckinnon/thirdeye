"""Assemble an Antigravity turn into a generic ``TurnSpanDict`` for OTel export."""

from __future__ import annotations

import re
from collections import Counter, deque
from collections.abc import Collection
from pathlib import Path
from typing import Any

from thirdeye.platforms.antigravity.constants import PLATFORM_NAME
from thirdeye.platforms.antigravity.subagents import (
    SUBAGENT_TOOL_NAMES,
    child_already_handled,
    extract_child_conversation_ids,
    sibling_transcript_path,
)
from thirdeye.platforms.antigravity.transcript import (
    COMPACTION_STEP_TYPES,
    REASONING_EFFORT_ATTR,
    decode_tool_args,
    extract_compaction_steps,
    extract_system_message,
    extract_user_request,
    normalize_iso_ms,
    parse_generic_step_content,
    parse_iso,
    read_transcript_steps,
    slice_turn_steps,
    split_model_reasoning_effort,
)
from thirdeye.platforms.antigravity.usage import PROVIDER_NAME
from thirdeye.platforms.hook_fields import hook_span_attributes
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.tracing.model import (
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

_ERROR_REASONS = frozenset(
    {
        "ERROR",
        "MAX_INVOCATIONS",
        "MAX_FORCED_INVOCATIONS",
        "MAX_TOKEN_BUDGET_EXCEEDED",
        "TERMINAL_CUSTOM_HOOK",
    }
)
_TOOL_ERROR_STATUSES = frozenset({"ERROR", "FAILED", "CANCELED", "CANCELLED", "REJECTED", "DENIED"})
_PERMISSION_DENIED_STATUSES = frozenset({"REJECTED", "DENIED"})
_EXIT_CODE_RE = re.compile(r"^Command exited with code (\d+)\.")
_TOOL_EXEC_ERROR_PREFIX = "Encountered error in tool execution:"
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


def _map_media_parts(media: object) -> list[dict[str, Any]]:
    """Map Antigravity ``step["media"]`` entries into OTel GenAI URI message parts."""
    if not isinstance(media, list):
        return []
    parts: list[dict[str, Any]] = []
    for item in media:
        if not isinstance(item, dict):
            continue
        uri = str(item.get("uri") or "").strip()
        if not uri:
            continue
        mime_type = str(item.get("mime_type") or "").strip()
        modality = mime_type.split("/", 1)[0] if "/" in mime_type else "file"
        part: dict[str, Any] = {"type": "uri", "modality": modality, "uri": uri}
        if mime_type:
            part["mime_type"] = mime_type
        parts.append(part)
    return parts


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


def _detect_tool_error(
    *,
    name: str,
    hook_error: object,
    step_status: str,
    result_body: str,
) -> tuple[str | None, int | None]:
    """Return ``(error_message, exit_code)`` conservatively from harness evidence."""
    exit_code: int | None = None
    first_line = result_body.splitlines()[0].strip() if result_body else ""

    if name == "run_command" and first_line:
        match = _EXIT_CODE_RE.match(first_line)
        if match is not None:
            exit_code = int(match.group(1))

    if hook_error:
        return str(hook_error), exit_code

    if step_status in _TOOL_ERROR_STATUSES:
        return (first_line[:500] if first_line else f"tool {step_status.lower()}"), exit_code

    if exit_code is not None and exit_code != 0:
        return f"Command exited with code {exit_code}", exit_code

    if first_line.startswith(_TOOL_EXEC_ERROR_PREFIX):
        return first_line[:500], exit_code

    return None, exit_code


def _detect_permission_request(
    *,
    name: str,
    tool_call_id: str,
    tool_args: dict[str, Any],
    start_ts: str,
    step_status: str,
    error_msg: str | None,
) -> PermissionRequestSpanDict | None:
    """Recover explicit permission approvals/denials when Antigravity has no passive hook."""
    bypass = name == "run_command" and tool_args.get("BypassSandbox") is True
    denied_status = step_status in _PERMISSION_DENIED_STATUSES
    if not bypass and not denied_status:
        return None

    lowered_err = (error_msg or "").lower()
    was_denied = (
        denied_status
        or step_status in {"CANCELED", "CANCELLED"}
        or any(tok in lowered_err for tok in ("denied", "rejected", "canceled", "cancelled"))
    )
    attrs: dict[str, Any] = {
        "gen_ai.tool.call.id": tool_call_id,
        "thirdeye.permission.decision": "denied" if was_denied else "approved",
    }
    if bypass:
        attrs["antigravity.bypass_sandbox"] = True
    if error_msg and was_denied:
        attrs["thirdeye.permission.reason"] = error_msg
    return {
        "ts": start_ts,
        "tool_name": name,
        "attributes": attrs,
    }


def _build_tool_span(
    *,
    session_id: str,
    tc: dict[str, Any],
    generic_step: dict[str, Any] | None,
    hook_event: dict[str, Any] | None,
    fallback_ts: str,
    is_full: bool,
) -> tuple[ToolCallSpanDict, str, str, PermissionRequestSpanDict | None]:
    """Return ``(tool_span, resolved_tool_call_id, clean_result_body, permission_request)``."""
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

    step_status = str(generic_step.get("status") or "").upper() if generic_step else ""
    error_msg, exit_code = _detect_tool_error(
        name=name,
        hook_error=hook_data.get("error"),
        step_status=step_status,
        result_body=result_body,
    )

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
    if exit_code is not None:
        attributes["thirdeye.tool.exit_code"] = exit_code
    if name == "run_command" and tool_args.get("BypassSandbox") is True:
        attributes["antigravity.bypass_sandbox"] = True
    if step_status == "RUNNING":
        attributes["antigravity.tool.backgrounded"] = True

    span: ToolCallSpanDict = {
        "tool_call_id": tool_call_id,
        "name": name,
        "start_ts": start_ts,
        "end_ts": end_ts,
        "attributes": attributes,
    }
    if error_msg:
        span["error"] = error_msg

    perm = _detect_permission_request(
        name=name,
        tool_call_id=tool_call_id,
        tool_args=tool_args,
        start_ts=start_ts,
        step_status=step_status,
        error_msg=error_msg,
    )
    return span, tool_call_id, result_body, perm


def _turn_reasoning_effort(calls: list[LlmCallSpanDict]) -> str | None:
    """Return the dominant reasoning effort across ``calls`` (ties go to earliest)."""
    efforts: list[str] = []
    for call in calls:
        effort = (call.get("attributes") or {}).get(REASONING_EFFORT_ATTR)
        if isinstance(effort, str) and effort:
            efforts.append(effort)
    return Counter(efforts).most_common(1)[0][0] if efforts else None


def extract_llm_calls(
    steps: list[dict[str, Any]],
    *,
    session_id: str,
    tool_events: list[dict[str, Any]],
    is_full: bool,
    fallback_start_ts: str = "",
    fallback_end_ts: str = "",
) -> tuple[list[LlmCallSpanDict], str]:
    """Reconstruct ``LlmCallSpanDict`` entries and the turn's input text from transcript steps."""
    calls, input_text, _ = extract_turn_details(
        steps,
        session_id=session_id,
        tool_events=tool_events,
        is_full=is_full,
        fallback_start_ts=fallback_start_ts,
        fallback_end_ts=fallback_end_ts,
    )
    return calls, input_text


def extract_turn_details(
    steps: list[dict[str, Any]],
    *,
    session_id: str,
    tool_events: list[dict[str, Any]],
    is_full: bool,
    fallback_start_ts: str = "",
    fallback_end_ts: str = "",
) -> tuple[list[LlmCallSpanDict], str, list[PermissionRequestSpanDict]]:
    """Reconstruct ``(llm_calls, input_text, permission_requests)`` from transcript steps.

    ``input_text`` is what the user typed. A turn nobody typed (a subagent's
    task, a message from another agent) opens with a ``SYSTEM_MESSAGE`` step
    instead, and that message is its input.
    """
    by_step, fallback_events = _index_tool_events(tool_events)
    calls: list[LlmCallSpanDict] = []
    permissions: list[PermissionRequestSpanDict] = []

    pending_input_parts: list[dict[str, Any]] = []
    pending_input_role = "user"
    first_user_text = ""
    opening_system_text = ""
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
            media_parts = _map_media_parts(step.get("media"))
            if media_parts:
                pending_input_parts.extend(media_parts)
                pending_input_role = "user"
            if step_ts:
                prev_ts = _clamp_not_before(step_ts, fallback_start_ts)
            idx += 1
            continue

        if step_type == "SYSTEM_MESSAGE":
            content = step.get("content")
            if isinstance(content, str) and content:
                pending_input_parts.append({"type": "text", "content": content})
                # Only a message ahead of the model's first response can be
                # what started the turn; later ones arrive while it works.
                if not calls and not opening_system_text:
                    opening_system_text = extract_system_message(content)
            if step_ts:
                prev_ts = _clamp_not_before(step_ts, fallback_start_ts)
            idx += 1
            continue

        if str(step_type or "").upper() in COMPACTION_STEP_TYPES:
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
        model, reasoning_effort = split_model_reasoning_effort(str(step.get("model") or ""))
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

            t_span, tc_id, result_body, perm = _build_tool_span(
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
            if perm is not None:
                permissions.append(perm)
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
            if g_step is not None:
                next_tool_responses.extend(_map_media_parts(g_step.get("media")))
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
        if reasoning_effort is not None:
            call["attributes"] = {REASONING_EFFORT_ATTR: reasoning_effort}
        calls.append(call)

        if next_tool_responses:
            pending_input_parts = next_tool_responses
            pending_input_role = "tool"
        else:
            pending_input_parts = []
            pending_input_role = "user"

        prev_ts = _clamp_not_before(last_tool_end or call_end or prev_ts, fallback_start_ts)
        idx = look

    return calls, first_user_text or opening_system_text, permissions


def _reconstruct_child_turn_from_transcript(
    *,
    child_transcript: Path,
    child_session_id: str,
    parent_tool_call_id: str,
    subagent_role: str,
    subagent_type: str,
    thirdeye_home: Path | None,
    parent_session_dir: Path,
    depth: int,
) -> TurnSpanDict | None:
    """Build a fallback nested ``TurnSpanDict`` from a child's sibling transcript."""
    raw_steps, _ = read_transcript_steps(child_transcript, 0)
    if not raw_steps:
        return None
    steps = [s.data for s in raw_steps]
    is_full = child_transcript.name == "transcript_full.jsonl"

    first_ts = ""
    last_ts = ""
    for step in steps:
        ts = normalize_iso_ms(step.get("created_at"))
        if ts:
            if not first_ts:
                first_ts = ts
            last_ts = ts

    calls, user_text, permissions = extract_turn_details(
        steps,
        session_id=child_session_id,
        tool_events=[],
        is_full=is_full,
        fallback_start_ts=first_ts,
        fallback_end_ts=last_ts,
    )
    if not calls and not user_text:
        return None

    attrs: dict[str, Any] = {
        "thirdeye.subagent.id": child_session_id,
        "thirdeye.subagent.parent_tool_call_id": parent_tool_call_id,
    }
    if subagent_type:
        attrs["thirdeye.subagent.type"] = subagent_type
    if subagent_role:
        attrs["thirdeye.subagent.role"] = subagent_role
    child_effort = _turn_reasoning_effort(calls)
    if child_effort is not None:
        attrs[REASONING_EFFORT_ATTR] = child_effort

    nested_subagents = (
        _collect_fallback_subagents(
            llm_calls=calls,
            session_id=child_session_id,
            transcript_path=str(child_transcript),
            thirdeye_home=thirdeye_home,
            parent_session_dir=parent_session_dir,
            depth=depth + 1,
        )
        if depth < _MAX_SUBAGENT_DEPTH
        else []
    )

    child_turn: TurnSpanDict = {
        "turn_id": f"{child_session_id}:0",
        "start_ts": first_ts,
        "end_ts": last_ts or first_ts,
        "input_message": user_text,
        "output_message": last_assistant_text(calls),
        "status": "completed",
        "llm_calls": calls,
        "permission_requests": permissions,
        "subagents": nested_subagents,
        "attributes": attrs,
    }
    totals = total_usage(calls)
    if totals:
        child_turn["usage"] = totals
    return child_turn


def _collect_fallback_subagents(
    *,
    llm_calls: list[LlmCallSpanDict],
    session_id: str,
    transcript_path: str | None,
    thirdeye_home: Path | None,
    parent_session_dir: Path,
    depth: int = 0,
) -> list[TurnSpanDict]:
    """Attach completed subagent transcripts that did not export via their own hooks."""
    if not transcript_path or depth >= _MAX_SUBAGENT_DEPTH:
        return []
    subagents: list[TurnSpanDict] = []
    seen_children: set[str] = set()
    for call in llm_calls:
        for tc in call.get("tool_calls") or []:
            if tc.get("name") not in SUBAGENT_TOOL_NAMES:
                continue
            attrs = tc.get("attributes") or {}
            result = attrs.get("gen_ai.tool.call.result")
            args = attrs.get("gen_ai.tool.call.arguments")
            args_dict = args if isinstance(args, dict) else {}
            role = str(args_dict.get("Role") or args_dict.get("name") or "")
            type_name = str(
                args_dict.get("TypeName") or ("swarm" if tc.get("name") == "swarm" else "")
            )
            for child_id in extract_child_conversation_ids(result, exclude_session_id=session_id):
                if child_id in seen_children:
                    continue
                seen_children.add(child_id)
                if thirdeye_home is not None and child_already_handled(
                    thirdeye_home=thirdeye_home,
                    parent_session_dir=parent_session_dir,
                    child_session_id=child_id,
                ):
                    continue
                child_tx = sibling_transcript_path(transcript_path, child_id)
                if child_tx is None:
                    continue
                child_turn = _reconstruct_child_turn_from_transcript(
                    child_transcript=child_tx,
                    child_session_id=child_id,
                    parent_tool_call_id=tc["tool_call_id"],
                    subagent_role=role,
                    subagent_type=type_name,
                    thirdeye_home=thirdeye_home,
                    parent_session_dir=parent_session_dir,
                    depth=depth,
                )
                if child_turn is not None:
                    subagents.append(child_turn)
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
    transcript_offset: int | None = None,
    transcript_source: str | None = None,
    status: TurnStatus = "completed",
    turn_span_id_override: str | None = None,
    extra_attributes: dict[str, Any] | None = None,
    committed_call_ids: Collection[str] | None = None,
    committed_tool_use_ids: Collection[str] | None = None,
    thirdeye_home: Path | None = None,
) -> TurnSpanDict:
    """Assemble one completed or interrupted Antigravity turn into a ``TurnSpanDict``."""
    tool_events = list(
        SessionReader(session_dir_).iter_events(
            types={"tool_result"},
            seq_range=(turn_seq, stop_seq),
        )
    )

    steps, is_full = slice_turn_steps(
        transcript_path,
        offset=transcript_offset,
        source_name=transcript_source,
    )
    norm_start = normalize_iso_ms(start_ts) or start_ts
    norm_end = normalize_iso_ms(end_ts) or end_ts or norm_start

    all_llm_calls, tx_input_text, permissions = extract_turn_details(
        steps,
        session_id=session_id,
        tool_events=tool_events,
        is_full=is_full,
        fallback_start_ts=norm_start,
        fallback_end_ts=norm_end,
    )

    # Antigravity keeps reporting the last typed prompt on turns nobody typed,
    # so the hook's prompt only describes a turn that has a typed step of its own.
    typed = any(step.get("type") == "USER_INPUT" for step in steps)
    input_message = (prompt or tx_input_text) if typed or not tx_input_text else tx_input_text
    output_message = last_assistant_text(all_llm_calls)
    span_id_str = turn_span_id_override or str(turn_span_id(PLATFORM_NAME, session_id, turn_seq))

    committed_calls = set(committed_call_ids or ())
    committed_tools = set(committed_tool_use_ids or ())

    # Filter out chat/tool spans already exported live so tokens are never
    # double-counted; keep still-uncommitted tools of already-committed chats
    # under `orphan_tool_calls`.
    remaining_calls: list[LlmCallSpanDict] = []
    orphan_tool_calls: list[OrphanToolCallDict] = []
    for call in all_llm_calls:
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
    raw_attr_model = attributes.get("model")
    if isinstance(raw_attr_model, str) and raw_attr_model.strip():
        base_attr_model, attr_effort = split_model_reasoning_effort(raw_attr_model)
        attributes["model"] = base_attr_model
        if attr_effort is not None and REASONING_EFFORT_ATTR not in attributes:
            attributes[REASONING_EFFORT_ATTR] = attr_effort
    turn_effort = _turn_reasoning_effort(all_llm_calls)
    if turn_effort is not None:
        attributes[REASONING_EFFORT_ATTR] = turn_effort
    compactions = extract_compaction_steps(steps)
    if compactions:
        attributes["antigravity.compacted"] = True
        attributes["antigravity.compaction_count"] = len(compactions)

    subagents = _collect_fallback_subagents(
        llm_calls=all_llm_calls,
        session_id=session_id,
        transcript_path=transcript_path,
        thirdeye_home=thirdeye_home,
        parent_session_dir=session_dir_,
    )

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

    totals = total_usage(all_llm_calls)
    if totals:
        turn["usage"] = totals

    return turn
