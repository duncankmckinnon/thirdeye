from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from thirdeye.config import Config
from thirdeye.platforms.claude.usage import extract_calls_from_transcript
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
    last_assistant_text,
    total_usage,
)

_PLATFORM = "claude"
_CORRELATED_TYPES = frozenset(
    {
        "tool_call",
        "tool_result",
        "permission_request",
        "permission_denied",
        "subagent_start",
        "subagent_message",
    }
)
_TOOL_AND_PERMISSION_TYPES = frozenset(
    {"tool_call", "tool_result", "permission_request", "permission_denied"}
)
_READ_MARKER = object()
# The subagent-dispatch tool is named "Task" by the Claude Code CLI and
# "Agent" by this SDK/VSCode-harness surface; both are observed in the wild,
# so both must be recognized or Task-to-SubagentStart correlation silently
# never matches on the latter.
_SUBAGENT_DISPATCH_TOOL_NAMES = frozenset({"Task", "Agent"})


def _unmatched_user_message(session_dir_: Path, stop_seq: int) -> dict[str, Any] | None:
    """Return the open user event immediately before the proving event."""
    candidate = None
    for event in SessionReader(session_dir_).iter_events(
        types={"user_message", "assistant_message", "error"},
        seq_range=(0, stop_seq),
    ):
        if event.get("t") == "user_message":
            candidate = event
        else:
            candidate = None
    return candidate


def _tool_use_id(data: Any) -> str | None:
    tu_id = data.get("tool_use_id") if isinstance(data, dict) else None
    return str(tu_id) if tu_id else None


def _pair_tool_calls(events: list[dict[str, Any]]) -> list[ToolCallSpanDict]:
    open_calls: dict[str, dict[str, Any]] = {}
    pairs: list[ToolCallSpanDict] = []
    for ev in events:
        data = ev.get("data") or {}
        if ev.get("t") == "tool_call":
            tu_id = _tool_use_id(data)
            if tu_id:
                open_calls[tu_id] = ev
        elif ev.get("t") == "tool_result":
            tu_id = _tool_use_id(data)
            call_ev = open_calls.pop(tu_id, None) if tu_id else None
            if call_ev is None:
                continue
            call_data = call_ev.get("data") or {}
            pair: ToolCallSpanDict = {
                "tool_call_id": tu_id,
                "name": str(call_data.get("tool_name") or ""),
                "start_ts": str(call_ev.get("ts") or ""),
                "end_ts": str(ev.get("ts") or ""),
                "attributes": hook_span_attributes({**call_data, **data}),
            }
            # PostToolUseFailure delivers the failure as `error` in place of
            # a `tool_response`; PostToolUse never sets it.
            if data.get("error"):
                pair["error"] = str(data["error"])
            pairs.append(pair)
    return pairs


def _tool_call_key(data: dict[str, Any]) -> tuple[str, str]:
    return (
        str(data.get("tool_name") or ""),
        json.dumps(data.get("tool_input"), sort_keys=True, default=str),
    )


def _pair_permission_events(events: list[dict[str, Any]]) -> list[PermissionRequestSpanDict]:
    """One span record per permission request or denial in ``events``.

    PermissionRequest's payload names the tool and its input but not its
    tool_use_id. PreToolUse fires just before it with the same tool and
    input, so the latest such call is the one awaiting permission, and that
    call later running means the request was approved. A call that never
    ran stays undecided: a rejection in the dialog fires no hook, and
    neither does an interrupt.
    """
    ran = {
        tu_id
        for ev in events
        if ev.get("t") == "tool_result" and (tu_id := _tool_use_id(ev.get("data")))
    }
    awaiting: dict[tuple[str, str], str] = {}
    out: list[PermissionRequestSpanDict] = []
    for ev in events:
        data = ev.get("data") or {}
        kind = ev.get("t")
        if kind == "tool_call":
            tu_id = _tool_use_id(data)
            if tu_id:
                awaiting[_tool_call_key(data)] = tu_id
            continue
        if kind not in {"permission_request", "permission_denied"}:
            continue
        attributes = hook_span_attributes(data)
        if kind == "permission_denied":
            attributes["thirdeye.permission.decision"] = "denied"
        elif tu_id := awaiting.get(_tool_call_key(data)):
            attributes["gen_ai.tool.call.id"] = tu_id
            if tu_id in ran:
                attributes["thirdeye.permission.decision"] = "approved"
        out.append(
            {
                "ts": str(ev.get("ts") or ""),
                "tool_name": str(data.get("tool_name") or ""),
                "attributes": attributes,
            }
        )
    return out


def _attach_tool_calls(
    llm_calls: list[LlmCallSpanDict], tool_calls: list[ToolCallSpanDict]
) -> None:
    by_id = {tc["tool_call_id"]: tc for tc in tool_calls}
    for call in llm_calls:
        attached: list[ToolCallSpanDict] = []
        for message in call["output_messages"]:
            for part in message.get("parts", []):
                if part.get("type") != "tool_call":
                    continue
                tc = by_id.get(str(part.get("id") or ""))
                if tc is not None:
                    attached.append(tc)
        call["tool_calls"] = attached


def _first_input_text(llm_calls: list[LlmCallSpanDict]) -> str:
    if not llm_calls:
        return ""
    for message in llm_calls[0]["input_messages"]:
        for part in message.get("parts", []):
            if part.get("type") == "text" and part.get("content"):
                return str(part["content"])
    return ""


def _subagent_windows(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    starts: dict[str, dict[str, Any]] = {}
    tasks: dict[str, dict[str, Any]] = {}
    pending_tasks: list[dict[str, Any]] = []
    windows: list[dict[str, Any]] = []
    for ev in events:
        data = ev.get("data") or {}
        if ev.get("t") == "tool_call" and data.get("tool_name") in _SUBAGENT_DISPATCH_TOOL_NAMES:
            pending_tasks.append(ev)
            continue
        agent_id = data.get("agent_id")
        if not agent_id:
            continue
        agent_id = str(agent_id)
        if ev.get("t") == "subagent_start":
            starts[agent_id] = ev
            if pending_tasks:
                tasks[agent_id] = pending_tasks.pop(0)
        elif ev.get("t") == "subagent_message":
            start_ev = starts.pop(agent_id, None)
            if start_ev is None:
                continue
            windows.append(
                {
                    "start": int(start_ev["seq"]),
                    "stop": int(ev["seq"]),
                    "agent_id": agent_id,
                    "start_ev": start_ev,
                    "stop_ev": ev,
                    "task_ev": tasks.pop(agent_id, None),
                }
            )
    windows.sort(key=lambda w: w["start"])
    return windows


def _owning_agent(ev: dict[str, Any], windows: list[dict[str, Any]]) -> str | None:
    # Newer Claude Code builds tag a subagent's own tool/permission hook
    # events with its agent_id directly -- ground truth, and exact even for
    # genuinely interleaved concurrent subagents. Older builds don't, so the
    # smallest seq-range window containing the event remains the fallback
    # proxy for those (exact for sequential or properly-nested subagents;
    # interleaved concurrent ones sharing overlapping windows can still be
    # misattributed to a sibling).
    tagged = (ev.get("data") or {}).get("agent_id")
    if tagged:
        return str(tagged)
    seq = int(ev["seq"])
    owner = None
    owner_width = None
    for w in windows:
        if w["start"] <= seq <= w["stop"]:
            width = w["stop"] - w["start"]
            if owner_width is None or width < owner_width:
                owner, owner_width = w["agent_id"], width
    return owner


def _partition_events(
    events: list[dict[str, Any]], windows: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    top_level: list[dict[str, Any]] = []
    owned: dict[str, list[dict[str, Any]]] = {w["agent_id"]: [] for w in windows}
    for ev in events:
        if ev.get("t") not in _TOOL_AND_PERMISSION_TYPES:
            continue
        owner = _owning_agent(ev, windows)
        if owner is None or owner not in owned:
            top_level.append(ev)
        else:
            owned[owner].append(ev)
    return top_level, owned


def _build_subagent_turn(
    start_ev: dict[str, Any],
    stop_ev: dict[str, Any],
    tool_calls: list[ToolCallSpanDict],
    permission_requests: list[PermissionRequestSpanDict],
    task_ev: dict[str, Any] | None,
    *,
    session_id: str,
) -> TurnSpanDict:
    start_data = start_ev.get("data") or {}
    stop_data = stop_ev.get("data") or {}
    # `hooks.subagent_stop` renames the SubagentStop payload's
    # `agent_transcript_path` to `agent_transcript` so it survives `_STRIP_KEYS`.
    llm_calls = extract_calls_from_transcript(stop_data.get("agent_transcript"), 0).calls
    _attach_tool_calls(llm_calls, tool_calls)
    task_input = (task_ev.get("data") or {}).get("tool_input") if task_ev else None
    task_input = task_input if isinstance(task_input, dict) else {}
    turn: TurnSpanDict = {
        "turn_id": str(start_ev.get("seq")),
        "turn_span_id": str(turn_span_id(_PLATFORM, session_id, int(start_ev["seq"]))),
        "start_ts": str(start_ev.get("ts") or ""),
        "end_ts": str(stop_ev.get("ts") or ""),
        # The subagent's own transcript opens with its task prompt as a plain
        # user message — more reliable than correlating back to the Task tool
        # call that spawned it, which shares no id with SubagentStart/Stop.
        "input_message": _first_input_text(llm_calls)
        or str(task_input.get("prompt") or task_input.get("description") or ""),
        # Claude Code leaves `last_assistant_message` empty for most
        # subagents; the agent's own transcript still holds what it said.
        "output_message": str(stop_data.get("last_assistant_message") or "")
        or last_assistant_text(llm_calls),
        # A subagent only appears here once its own SubagentStop has fired,
        # so it completed by definition; Claude Code has no "interrupted
        # subagent" signal to check instead.
        "status": "completed",
        "llm_calls": llm_calls,
        "permission_requests": permission_requests,
        "subagents": [],
        "attributes": hook_span_attributes(start_data),
    }
    usage = total_usage(llm_calls)
    if usage:
        turn["usage"] = usage
    return turn


def _already_exported_as_subagent(session_dir_: Path, turn_id: str) -> bool:
    """Whether `resolve_subagent_export`'s own export already claimed this
    subagent turn. Read-only: a stale/pending claim doesn't count here, only
    a confirmed send does, so a failed independent export still falls back
    to being embedded by the caller below."""
    from thirdeye.otel_export import turn_export_sent

    return turn_export_sent(session_dir_, f"subagent:{turn_id}")


def resolve_subagent_export(
    session_dir_: Path, session_id: str, stop_ev: dict[str, Any]
) -> tuple[TurnSpanDict, str] | None:
    """Build a just-finished subagent's own turn plus the tool_use_id that
    dispatched it, or ``None`` if either can't be resolved.

    A subagent can run in the background well past its dispatching turn's
    own Stop -- in one observed session by well over two minutes, with the
    subagent's own tool calls still landing in the same session log long
    after that turn's `[turn_seq, stop_seq)` window had already closed and
    exported without it. `build_turn`'s per-turn window can't see any of
    that; this searches the whole session instead, so SubagentStart/Stop and
    the tool calls between them are found regardless of which turn (if any)
    happens to be open when SubagentStop actually fires.
    """
    data = stop_ev.get("data") or {}
    agent_id = data.get("agent_id")
    if not agent_id:
        return None
    agent_id = str(agent_id)
    stop_seq = int(stop_ev["seq"])

    events = list(
        SessionReader(session_dir_).iter_events(
            types=_CORRELATED_TYPES, seq_range=(0, stop_seq + 1)
        )
    )
    windows = _subagent_windows(events)
    window = next((w for w in windows if w["agent_id"] == agent_id), None)
    if window is None or window["task_ev"] is None:
        return None
    tool_use_id = (window["task_ev"].get("data") or {}).get("tool_use_id")
    if not tool_use_id:
        return None

    owned = [ev for ev in events if _owning_agent(ev, windows) == agent_id]
    turn = _build_subagent_turn(
        window["start_ev"],
        window["stop_ev"],
        _pair_tool_calls(owned),
        _pair_permission_events(owned),
        window["task_ev"],
        session_id=session_id,
    )
    return turn, str(tool_use_id)


def build_turn(
    *,
    config: Config,
    session_dir_: Path,
    session_id: str,
    cwd: str,
    stop_seq: int,
    stop_ts: str,
    transcript_path: str | None,
    final_response: str,
    status: TurnStatus = "completed",
    marker_snapshot: Mapping[str, Any] | None | object = _READ_MARKER,
) -> TurnSpanDict | None:
    from thirdeye.platforms.claude.hooks import _read_open_turn

    marker = _read_open_turn(session_dir_) if marker_snapshot is _READ_MARKER else marker_snapshot
    trusted_cursor = marker is not None
    if marker is not None:
        turn_seq = int(marker["turn_seq"])

    if marker is None:
        from thirdeye.platforms.claude.cloud_sync import LEDGER_NAME

        # Without a marker the turn is found in the log, where it may be one
        # replayed from a cloud session. The VM exports those itself.
        if (session_dir_ / LEDGER_NAME).exists():
            return None
        user_message = _unmatched_user_message(session_dir_, stop_seq)
        if user_message is None:
            return None
        try:
            turn_seq = int(user_message["seq"])
        except (ValueError, TypeError, KeyError):
            return None
        user_data = user_message.get("data") or {}
        marker = {
            "turn_seq": turn_seq,
            "turn_span_id": str(turn_span_id(_PLATFORM, session_id, turn_seq)),
            "start_ts": str(user_message.get("ts") or ""),
            "prompt": str(user_data.get("prompt") or ""),
            "prompt_id": user_data.get("prompt_id"),
            "transcript_path": None,
            "transcript_offset": 0,
            "last_frame_ts": None,
        }

    try:
        derived_turn_span_id = str(int(marker["turn_span_id"]))
    except (ValueError, TypeError, KeyError):
        derived_turn_span_id = str(turn_span_id(_PLATFORM, session_id, turn_seq))

    events = list(
        SessionReader(session_dir_).iter_events(
            types=_CORRELATED_TYPES, seq_range=(turn_seq, stop_seq)
        )
    )
    windows = _subagent_windows(events)
    top_level_events, owned = _partition_events(events, windows)

    # A subagent whose SubagentStop already fired was independently exported
    # from `hooks.subagent_stop` via `resolve_subagent_export`, nested under
    # its dispatching tool span rather than this turn -- embedding it here
    # too would export it twice. This only ever matters for a subagent that
    # both started and stopped inside this turn's own window; one still
    # running when this turn's Stop fires was never a candidate for this list
    # in the first place (its SubagentStop event doesn't exist yet).
    subagents = [
        _build_subagent_turn(
            w["start_ev"],
            w["stop_ev"],
            _pair_tool_calls(owned[w["agent_id"]]),
            _pair_permission_events(owned[w["agent_id"]]),
            w["task_ev"],
            session_id=session_id,
        )
        for w in windows
        if not _already_exported_as_subagent(session_dir_, str(w["start_ev"]["seq"]))
    ]

    tool_calls = _pair_tool_calls(top_level_events)
    permission_requests = _pair_permission_events(top_level_events)

    orphan_tool_calls: list[OrphanToolCallDict] = []
    # Every call the turn made, read from its start rather than from the live
    # cursor, so it includes calls live spans already committed. It is never
    # exported itself: it only feeds orphan recovery, the output fallback and
    # the turn's usage totals below.
    turn_calls: list[LlmCallSpanDict] = []
    if trusted_cursor:
        from thirdeye.platforms.claude.hooks import turn_start_offset as _turn_start_offset

        turn_calls = extract_calls_from_transcript(
            transcript_path or marker.get("transcript_path"),
            _turn_start_offset(marker),
            initial_prev_ts=None,
            incremental=False,
        ).calls
        parsed_calls = extract_calls_from_transcript(
            transcript_path or marker.get("transcript_path"),
            int(marker["transcript_offset"]),
            initial_prev_ts=marker.get("last_frame_ts"),
            incremental=False,
        )
        # A `message.id` split across a `user` frame reopens as a second group
        # after the frame that closed it. When that trailing fragment arrives
        # with no further PostToolUse to consume it, this parse is the one that
        # sees it — but live emission already exported a chat span under the
        # same deterministic id, and re-exporting would double-count its
        # tokens. Read the ids straight off the marker mapping rather than via
        # `hooks`, which imports this module.
        committed = {
            call_id
            for call_id in (marker.get("committed_call_ids") or [])
            if isinstance(call_id, str)
        }
        llm_calls = [call for call in parsed_calls.calls if call["call_id"] not in committed]
        _attach_tool_calls(llm_calls, tool_calls)

        # A parallel tool-dispatch message can fragment across multiple
        # transcript lines sharing one call_id (Claude Code writes each
        # tool_use block as its own frame, and a dispatch acknowledgement
        # between two of them closes and reopens the group). If a live hook
        # committed one fragment's call_id as a chat span before a sibling
        # fragment's own tool_use_id ever got resolved, that sibling's raw
        # tool_call/tool_result is correctly recorded locally but can never
        # be reattached through the path above: `committed` deliberately
        # excludes the whole group above to avoid re-exporting its chat
        # span, which also throws away every tool_use part living in it.
        # Re-derive that group from `turn_start_offset` -- fixed at turn
        # start, unlike `transcript_offset`, which only moves forward as
        # live spans commit and so cannot see bytes it has already advanced
        # past -- purely to recover those tool_use ids, never to rebuild or
        # re-export the chat span itself.
        already_attached = {tc["tool_call_id"] for call in llm_calls for tc in call["tool_calls"]}
        committed_tools = {
            tool_use_id
            for tool_use_id in (marker.get("committed_tool_use_ids") or [])
            if isinstance(tool_use_id, str)
        }
        pending_tool_use_ids = (
            {tc["tool_call_id"] for tc in tool_calls} - already_attached - committed_tools
        )
        if pending_tool_use_ids:
            tool_calls_by_id = {tc["tool_call_id"]: tc for tc in tool_calls}
            for call in turn_calls:
                if call["call_id"] not in committed:
                    continue  # not one of the groups a live commit orphaned
                for message in call["output_messages"]:
                    for part in message.get("parts", []):
                        if part.get("type") != "tool_call":
                            continue
                        candidate_id = str(part.get("id") or "")
                        if candidate_id not in pending_tool_use_ids:
                            continue
                        tc = tool_calls_by_id.get(candidate_id)
                        if tc is None:
                            continue
                        orphan_tool_calls.append(
                            {"parent_call_id": call["call_id"], "tool_call": tc}
                        )
                        pending_tool_use_ids.discard(candidate_id)
    else:
        # A session transcript is append-only across turns. Without the marker's
        # byte cursor, parsing it would attach all historical calls to this turn.
        llm_calls = []
        _attach_tool_calls(llm_calls, tool_calls)

    # Without a final response (always the case for an interrupted or
    # errored turn), the output is the last thing the agent said; `status`
    # is what records that the turn never finished. Live spans may already
    # have committed the call holding that text, so it is read from
    # `turn_calls`, not `llm_calls`.
    output_message = final_response or last_assistant_text(turn_calls)

    turn: TurnSpanDict = {
        "turn_id": str(turn_seq),
        "turn_span_id": derived_turn_span_id,
        "start_ts": str(marker.get("start_ts") or ""),
        "end_ts": stop_ts,
        "input_message": str(marker.get("prompt") or ""),
        "output_message": output_message,
        "status": status,
        "llm_calls": llm_calls,
        "permission_requests": permission_requests,
        "subagents": subagents,
        "attributes": {},
    }
    if orphan_tool_calls:
        turn["orphan_tool_calls"] = orphan_tool_calls
    usage = total_usage(turn_calls)
    if usage:
        turn["usage"] = usage
    return turn
