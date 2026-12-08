"""Live mid-turn OTel span emission for Google Antigravity.

Emits completed ``chat`` and ``tool`` spans during a running turn (on
``PostToolUse`` / ``PostInvocation``) using deterministic span IDs so Logfire
displays long multi-tool turns in real time and joins them cleanly under the
``invoke_agent`` span emitted at ``Stop``.

Only calls whose model output is already complete (calls that requested tools,
or calls already followed by a later step) are committed live; a trailing
tool-less final response waits for ``Stop`` so it receives ``Stop``'s end
timestamp. Committed call/tool IDs are recorded on the open-turn marker so
``Stop`` never double-counts tokens or re-emits spans.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from thirdeye._compat.locking import LockMode
from thirdeye.config import Config
from thirdeye.otel_export import export_spans
from thirdeye.paths import otel_state_path, session_dir
from thirdeye.platforms.antigravity.constants import PLATFORM_NAME
from thirdeye.platforms.antigravity.hooks import (
    _locked_open_turn,
    _read_open_turn_unlocked,
    _record_committed_spans_unlocked,
    committed_call_ids,
    committed_tool_use_ids,
)
from thirdeye.platforms.antigravity.subagents import read_parent_link
from thirdeye.platforms.antigravity.tracing import extract_turn_details
from thirdeye.platforms.antigravity.transcript import normalize_iso_ms, slice_turn_steps
from thirdeye.reader import SessionReader
from thirdeye.span_ids import chat_span_id, tool_span_id, trace_id_for_session
from thirdeye.tracing.model import LlmCallSpanDict, ToolCallSpanDict
from thirdeye.usage.errlog import log_capture_error


def _trace_id(session_dir_: Path, session_id: str) -> int:
    try:
        state = json.loads(otel_state_path(session_dir_).read_text(encoding="utf-8"))
        return int(state["trace_id"], 16)
    except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
        return trace_id_for_session(PLATFORM_NAME, session_id)


def _chat_span(
    export_session_id: str,
    turn_id: int,
    turn_seq: int,
    call: LlmCallSpanDict,
) -> dict[str, Any]:
    model = call.get("model") or ""
    return {
        "name": f"chat {model}" if model else "chat",
        "span_id": chat_span_id(PLATFORM_NAME, export_session_id, call["call_id"]),
        "parent_span_id": turn_id,
        "turn_seq": turn_seq,
        "turn_span_id": str(turn_id),
        "start_ts": call["start_ts"],
        "end_ts": call["end_ts"],
        "attributes": call,
    }


def _tool_span(
    export_session_id: str,
    parent_span_id: int,
    turn_id: int,
    turn_seq: int,
    tool_call: ToolCallSpanDict,
) -> dict[str, Any]:
    tc_id = tool_call["tool_call_id"]
    span: dict[str, Any] = {
        "name": f"tool: {tool_call['name']}",
        "tool_name": tool_call["name"],
        "tool_call_id": tc_id,
        "span_id": tool_span_id(PLATFORM_NAME, export_session_id, tc_id),
        "parent_span_id": parent_span_id,
        "turn_seq": turn_seq,
        "turn_span_id": str(turn_id),
        "start_ts": tool_call["start_ts"],
        "end_ts": tool_call["end_ts"],
        "attributes": tool_call["attributes"],
    }
    if tool_call.get("error"):
        span["error"] = tool_call["error"]
    return span


def _emit_live_spans(
    config: Config,
    session_dir_: Path,
    session_id: str,
    cwd: str,
    *,
    transcript_path: str | None = None,
) -> bool:
    if not config.logfire.enabled or not config.logfire.token:
        return False

    with _locked_open_turn(session_dir_, LockMode.EXCLUSIVE):
        marker = _read_open_turn_unlocked(session_dir_)
        if marker is None:
            return False

        tx_path = transcript_path or marker["transcript_path"]
        steps, is_full = slice_turn_steps(
            tx_path,
            offset=marker["transcript_offset"],
            source_name=marker["transcript_source"],
        )
        if not steps:
            return False

        turn_seq = int(marker["turn_seq"])
        turn_id = int(marker["turn_span_id"])
        tool_events = list(
            SessionReader(session_dir_).iter_events(
                types={"tool_result"},
                seq_range=(turn_seq, 2**63 - 1),
            )
        )
        recorded_tool_ids = {
            str(ev["data"]["tool_use_id"])
            for ev in tool_events
            if isinstance(ev.get("data"), dict) and ev["data"].get("tool_use_id")
        }

        norm_start = normalize_iso_ms(marker["start_ts"]) or marker["start_ts"]
        calls, _, _ = extract_turn_details(
            steps,
            session_id=session_id,
            tool_events=tool_events,
            is_full=is_full,
            fallback_start_ts=norm_start,
            fallback_end_ts="",
        )
        if not calls:
            return False

        parent_link = read_parent_link(session_dir_)
        if parent_link is not None:
            export_sid = parent_link["parent_session_id"]
            export_sd = session_dir(config.root, PLATFORM_NAME, export_sid)
        else:
            export_sid = session_id
            export_sd = session_dir_

        already_calls = set(committed_call_ids(marker))
        already_tools = set(committed_tool_use_ids(marker))

        spans: list[dict[str, Any]] = []
        new_call_ids: list[str] = []
        new_tool_ids: list[str] = []

        for idx, call in enumerate(calls):
            tool_calls = call.get("tool_calls") or []
            is_last = idx == len(calls) - 1
            # Never commit a trailing tool-less response live: let Stop emit it
            # with its real completion timestamp.
            if is_last and not tool_calls:
                continue

            call_id = call["call_id"]
            if call_id not in already_calls:
                spans.append(_chat_span(export_sid, turn_id, turn_seq, call))
                new_call_ids.append(call_id)
                already_calls.add(call_id)

            parent_chat_id = chat_span_id(PLATFORM_NAME, export_sid, call_id)
            for tc in tool_calls:
                tc_id = tc["tool_call_id"]
                if tc_id in already_tools:
                    continue
                # Only emit tools whose completion has been observed via
                # PostToolUse or a completed GENERIC result step.
                has_result = bool(tc.get("attributes", {}).get("gen_ai.tool.call.result"))
                if tc_id not in recorded_tool_ids and not has_result and not tc.get("error"):
                    continue
                spans.append(_tool_span(export_sid, parent_chat_id, turn_id, turn_seq, tc))
                new_tool_ids.append(tc_id)
                already_tools.add(tc_id)

        if not spans:
            return False

        exported = export_spans(
            config,
            export_sd,
            export_sid,
            PLATFORM_NAME,
            cwd,
            _trace_id(export_sd, export_sid),
            spans,
        )
        if exported is False:
            return False

        _record_committed_spans_unlocked(
            session_dir_,
            marker,
            newly_committed_call_ids=new_call_ids,
            newly_committed_tool_use_ids=new_tool_ids,
        )
        return True


def emit_live_spans(
    config: Config,
    session_dir_: Path,
    session_id: str,
    cwd: str,
    *,
    transcript_path: str | None = None,
) -> bool:
    """Best-effort live span emission; never raises or writes to stdout."""
    try:
        return _emit_live_spans(
            config,
            session_dir_,
            session_id,
            cwd,
            transcript_path=transcript_path,
        )
    except Exception as exc:
        try:
            log_capture_error(
                thirdeye_home=config.root,
                phase="emit_live_spans_failed",
                level="error",
                platform=PLATFORM_NAME,
                session_id=session_id,
                error=exc,
            )
        except Exception:
            pass
        return False
