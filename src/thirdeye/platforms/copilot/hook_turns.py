"""Hook-only turn reconstruction fallback for GitHub Copilot sessions.

When Copilot CLI JSONL transcripts and session stores are unavailable (for
example during VS Code hook-only capture or Copilot Coding Agent cloud runs),
this module reconstructs complete :class:`TurnSpanDict` structures strictly from
captured hook events.  When any transcript evidence exists, callers must keep
the transcript-authoritative path in ``turns.py`` instead of calling this
module so tool calls and turns are never double-counted.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from thirdeye.tracing.model import (
    LlmCallSpanDict,
    PermissionRequestSpanDict,
    ToolCallSpanDict,
    TurnSpanDict,
    TurnStatus,
)

from .hook_payload import _PASCAL_CASE_ALIASES
from .types import CallCandidate, PendingItem, ProjectionDiagnostic, SourceRecord

_PROMPT_KEYS = ("prompt", "userPrompt", "input", "message", "text")
_OUTPUT_KEYS = (
    "last_assistant_message",
    "lastAssistantMessage",
    "response",
    "output",
    "assistant_message",
    "assistantMessage",
)


def _canonical_event(record: SourceRecord) -> str:
    payload = record.get("payload")
    raw_event = ""
    if isinstance(payload, dict):
        event_val = payload.get("event")
        if isinstance(event_val, str):
            raw_event = event_val
    if not raw_event:
        locator = record.get("locator")
        if isinstance(locator, dict) and isinstance(locator.get("event"), str):
            raw_event = locator["event"]
    return _PASCAL_CASE_ALIASES.get(raw_event, raw_event)


def _hook_payload(record: SourceRecord) -> dict[str, Any]:
    payload = record.get("payload")
    if not isinstance(payload, dict):
        return {}
    inner = payload.get("hook_payload")
    return inner if isinstance(inner, dict) else {}


def _ts(record: SourceRecord) -> str:
    value = record.get("ts") or record.get("observed_at")
    return str(value) if isinstance(value, str) else ""


def _first_str(mapping: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _model_from_payload(hp: dict[str, Any]) -> str:
    for key in ("model", "modelName", "selectedModel"):
        val = hp.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _agent_id_from_payload(hp: dict[str, Any]) -> str | None:
    for key in ("agentId", "agent_id", "subagentId", "subagent_id"):
        val = hp.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _agent_name_from_payload(hp: dict[str, Any]) -> str | None:
    for key in ("agentName", "agent_name", "agentType", "subagentName", "name"):
        val = hp.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _tool_name(hp: dict[str, Any]) -> str:
    return _first_str(hp, ("toolName", "tool_name", "name")) or "unknown"


def _tool_call_id(hp: dict[str, Any]) -> str | None:
    val = _first_str(hp, ("toolCallId", "tool_call_id", "callId"))
    return val or None


def _tool_error(hp: dict[str, Any], event: str) -> str | None:
    err = hp.get("error")
    if isinstance(err, str) and err.strip():
        return err.strip()
    if isinstance(err, dict):
        msg = err.get("message") or err.get("name")
        if isinstance(msg, str) and msg.strip():
            return msg.strip()
        return str(err)
    result_type = hp.get("resultType")
    if isinstance(result_type, str) and result_type.strip().lower() in {
        "failure",
        "error",
        "denied",
    }:
        reason = _first_str(hp, ("reason", "message", "toolResult", "result", "output"))
        return reason or f"tool {result_type.strip().lower()}"
    if hp.get("success") is False:
        reason = _first_str(hp, ("reason", "message", "toolResult", "result", "output"))
        return reason or "tool execution failed"
    if event == "postToolUseFailure":
        reason = _first_str(hp, ("reason", "message", "toolResult", "result", "output"))
        return reason or "tool execution failed"
    return None


def _finalize_turn(
    state: dict[str, Any],
    *,
    end_ts: str,
    status: TurnStatus,
    output_message: str,
) -> TurnSpanDict:
    # Close any remaining open subagents first.
    for child in state["subagents_open"]:
        child_turn = _finalize_turn(
            child,
            end_ts=end_ts or child["last_ts"] or child["start_ts"],
            status="interrupted",
            output_message="",
        )
        state["subagents_done"].append(child_turn)
    state["subagents_open"].clear()

    # Close any leftover open tool requests conservatively.
    for open_tool in state["tools_open"]:
        state["tools_done"].append(
            {
                "tool_call_id": open_tool["tool_call_id"],
                "name": open_tool["name"],
                "start_ts": open_tool["start_ts"],
                "end_ts": end_ts or open_tool["start_ts"],
                "attributes": {
                    "copilot.source": "hook_only",
                    "copilot.incomplete_tool": True,
                },
            }
        )
    state["tools_open"].clear()

    resolved_end = end_ts or state["last_ts"] or state["start_ts"]
    llm_calls: list[LlmCallSpanDict] = []
    tools: list[ToolCallSpanDict] = list(state["tools_done"])
    if tools or output_message or state.get("model"):
        llm_calls.append(
            {
                "call_id": f"hook-call:{state['turn_id']}",
                "provider": "copilot",
                "model": state.get("model") or "unknown",
                "start_ts": state["start_ts"],
                "end_ts": resolved_end,
                "input_messages": (
                    [{"role": "user", "parts": [{"type": "text", "content": state["input"]}]}]
                    if state["input"]
                    else []
                ),
                "output_messages": (
                    [{"role": "assistant", "parts": [{"type": "text", "content": output_message}]}]
                    if output_message
                    else []
                ),
                "usage": {},
                "tool_calls": tools,
                "attributes": {
                    "copilot.source": "hook_only",
                    "copilot.synthetic_chat": True,
                },
            }
        )

    attrs: dict[str, Any] = {
        "interaction_id": state["interaction"],
        "agent_id": state["agent_id"],
        "copilot.source": "hook_only",
        "source_ids": list(state["source_ids"]),
    }
    if state.get("agent_name"):
        attrs["agent_name"] = state["agent_name"]
    if state["compaction_count"] > 0:
        attrs["copilot.compacted"] = True
        attrs["copilot.compaction_count"] = state["compaction_count"]

    return {
        "turn_id": state["turn_id"],
        "start_ts": state["start_ts"],
        "end_ts": resolved_end,
        "input_message": state["input"],
        "output_message": output_message,
        "status": status,
        "llm_calls": llm_calls,
        "permission_requests": list(state["permission_requests"]),
        "subagents": list(state["subagents_done"]),
        "attributes": attrs,
        "accounting_calls": [],
    }


def _new_turn_state(
    *,
    interaction: str,
    turn_id: str,
    start_ts: str,
    input_message: str,
    source_id: str,
    model: str,
    agent_id: str | None = None,
    agent_name: str | None = None,
) -> dict[str, Any]:
    return {
        "interaction": interaction,
        "turn_id": turn_id,
        "agent_id": agent_id,
        "agent_name": agent_name,
        "start_ts": start_ts,
        "last_ts": start_ts,
        "input": input_message,
        "source_ids": [source_id],
        "model": model,
        "tools_open": [],
        "tools_done": [],
        "tool_seq": 0,
        "subagents_open": [],
        "subagents_done": [],
        "permission_requests": [],
        "compaction_count": 0,
        "errored": False,
    }


def build_hook_only_turns(
    records: Sequence[SourceRecord],
    prior_state: dict[str, Any] | None = None,
) -> tuple[
    list[TurnSpanDict],
    list[CallCandidate],
    list[PendingItem],
    list[ProjectionDiagnostic],
    dict[str, Any],
]:
    """Reconstruct complete Copilot turns purely from archived hook records."""

    _ = prior_state
    hook_records = [r for r in records if r.get("source_kind") == "hook"]
    ordered = [
        rec
        for _, rec in sorted(
            enumerate(hook_records),
            key=lambda pair: (_ts(pair[1]), pair[0]),
        )
    ]

    completed_turns: list[TurnSpanDict] = []
    pending: list[PendingItem] = []
    diagnostics: list[ProjectionDiagnostic] = []
    active_turn: dict[str, Any] | None = None
    session_model = ""
    turn_seq = 0
    subagent_seq = 0

    for record in ordered:
        event = _canonical_event(record)
        hp = _hook_payload(record)
        ts = _ts(record)
        observed_model = _model_from_payload(hp)
        if observed_model:
            session_model = observed_model
        child_agent_id = _agent_id_from_payload(hp)

        if event == "sessionStart":
            continue

        if event == "subagentStart":
            if active_turn is None:
                pending.append(
                    {
                        "id": f"pending:identity:{record['source_id']}",
                        "kind": "missing_identity",
                        "reason": "subagentStart hook observed without an open main turn",
                        "source_ids": [record["source_id"]],
                        "evidence": [f"agent_id:{child_agent_id or 'unknown'}"],
                    }
                )
                continue
            subagent_seq += 1
            sub_id = child_agent_id or f"subagent-{subagent_seq}"
            child_interaction = f"hook-subagent-{subagent_seq}"
            child_turn_id = (
                f"copilot:turn:hook:{record['native_session_id']}:{child_interaction}:{sub_id}"
            )
            active_turn["source_ids"].append(record["source_id"])
            active_turn["subagents_open"].append(
                _new_turn_state(
                    interaction=child_interaction,
                    turn_id=child_turn_id,
                    start_ts=ts,
                    input_message=_first_str(hp, _PROMPT_KEYS),
                    source_id=record["source_id"],
                    model=observed_model or active_turn.get("model") or session_model,
                    agent_id=sub_id,
                    agent_name=_agent_name_from_payload(hp),
                )
            )
            continue

        if event == "subagentStop":
            if active_turn is None or not active_turn["subagents_open"]:
                pending.append(
                    {
                        "id": f"pending:identity:{record['source_id']}",
                        "kind": "missing_identity",
                        "reason": "subagentStop hook has no matching open subagent",
                        "source_ids": [record["source_id"]],
                        "evidence": [f"agent_id:{child_agent_id or 'unknown'}"],
                    }
                )
                continue
            child_idx = -1
            if child_agent_id is not None:
                for idx in range(len(active_turn["subagents_open"]) - 1, -1, -1):
                    if active_turn["subagents_open"][idx]["agent_id"] == child_agent_id:
                        child_idx = idx
                        break
            child_state = active_turn["subagents_open"].pop(child_idx)
            child_state["source_ids"].append(record["source_id"])
            if observed_model and not child_state.get("model"):
                child_state["model"] = observed_model
            child_status: TurnStatus = "errored" if child_state["errored"] else "completed"
            child_turn = _finalize_turn(
                child_state,
                end_ts=ts,
                status=child_status,
                output_message=_first_str(hp, _OUTPUT_KEYS),
            )
            active_turn["subagents_done"].append(child_turn)
            active_turn["source_ids"].append(record["source_id"])
            if ts:
                active_turn["last_ts"] = ts
            continue

        # A child-attributed prompt/stop without subagentStart/Stop must never create a main turn.
        if child_agent_id is not None and event == "userPromptSubmitted":
            pending.append(
                {
                    "id": f"pending:identity:{record['source_id']}",
                    "kind": "missing_identity",
                    "reason": "child hook cannot open a main turn",
                    "source_ids": [record["source_id"]],
                    "evidence": [f"agent_id:{child_agent_id}"],
                }
            )
            continue

        if event == "userPromptSubmitted":
            if active_turn is not None:
                completed_turns.append(
                    _finalize_turn(
                        active_turn,
                        end_ts=ts or active_turn["last_ts"],
                        status="interrupted",
                        output_message="",
                    )
                )
            turn_seq += 1
            interaction = f"hook-turn-{turn_seq}"
            turn_id = f"copilot:turn:hook:{record['native_session_id']}:{interaction}"
            active_turn = _new_turn_state(
                interaction=interaction,
                turn_id=turn_id,
                start_ts=ts,
                input_message=_first_str(hp, _PROMPT_KEYS),
                source_id=record["source_id"],
                model=observed_model or session_model,
            )
            continue

        if active_turn is None:
            continue

        active_turn["source_ids"].append(record["source_id"])
        if ts:
            active_turn["last_ts"] = ts
        if observed_model and not active_turn.get("model"):
            active_turn["model"] = observed_model

        target = active_turn
        if child_agent_id is not None:
            for candidate in reversed(active_turn["subagents_open"]):
                if candidate["agent_id"] == child_agent_id:
                    target = candidate
                    break

        if event == "preToolUse":
            target["tool_seq"] += 1
            tname = _tool_name(hp)
            tcall_id = _tool_call_id(hp) or f"{target['turn_id']}:tool:{target['tool_seq']}"
            target["tools_open"].append(
                {
                    "tool_call_id": tcall_id,
                    "name": tname,
                    "start_ts": ts,
                    "explicit_id": _tool_call_id(hp) is not None,
                    "args": hp.get("toolArgs")
                    if "toolArgs" in hp
                    else hp.get("tool_input")
                    if "tool_input" in hp
                    else hp.get("arguments"),
                }
            )
        elif event in {"postToolUse", "postToolUseFailure"}:
            tname = _tool_name(hp)
            explicit_id = _tool_call_id(hp)
            matched: dict[str, Any] | None = None
            if explicit_id is not None:
                for idx in range(len(target["tools_open"])):
                    if target["tools_open"][idx]["tool_call_id"] == explicit_id:
                        matched = target["tools_open"].pop(idx)
                        break
            else:
                for idx in range(len(target["tools_open"])):
                    candidate = target["tools_open"][idx]
                    if candidate["name"] == tname and not candidate.get("explicit_id"):
                        matched = target["tools_open"].pop(idx)
                        break
            if matched is None:
                target["tool_seq"] += 1
            call_id = (
                matched["tool_call_id"]
                if matched is not None
                else explicit_id or f"{target['turn_id']}:tool:{target['tool_seq']}"
            )
            tool_attrs: dict[str, Any] = {"copilot.source": "hook_only"}
            args = matched.get("args") if matched is not None else hp.get("toolArgs")
            if args is not None:
                tool_attrs["tool.arguments"] = args
            tool_span: ToolCallSpanDict = {
                "tool_call_id": call_id,
                "name": matched["name"] if matched is not None else tname,
                "start_ts": matched["start_ts"] if matched is not None else ts,
                "end_ts": ts or (matched["start_ts"] if matched is not None else ""),
                "attributes": tool_attrs,
            }
            err = _tool_error(hp, event)
            if err is not None:
                tool_span["error"] = err
            target["tools_done"].append(tool_span)
        elif event == "permissionRequest":
            perm: PermissionRequestSpanDict = {
                "ts": ts,
                "tool_name": _tool_name(hp),
                "attributes": {"copilot.source": "hook_only"},
            }
            active_turn["permission_requests"].append(perm)
        elif event == "preCompact":
            active_turn["compaction_count"] += 1
        elif event == "errorOccurred":
            target["errored"] = True
        elif event == "agentStop" and child_agent_id is not None:
            for idx in range(len(active_turn["subagents_open"]) - 1, -1, -1):
                if active_turn["subagents_open"][idx]["agent_id"] == child_agent_id:
                    child_state = active_turn["subagents_open"].pop(idx)
                    child_state["source_ids"].append(record["source_id"])
                    if observed_model and not child_state.get("model"):
                        child_state["model"] = observed_model
                    child_status: TurnStatus = "errored" if child_state["errored"] else "completed"
                    active_turn["subagents_done"].append(
                        _finalize_turn(
                            child_state,
                            end_ts=ts,
                            status=child_status,
                            output_message=_first_str(hp, _OUTPUT_KEYS),
                        )
                    )
                    break
        elif event in {"agentStop", "sessionEnd"}:
            status: TurnStatus = "errored" if active_turn["errored"] else "completed"
            completed_turns.append(
                _finalize_turn(
                    active_turn,
                    end_ts=ts or active_turn["last_ts"],
                    status=status,
                    output_message=_first_str(hp, _OUTPUT_KEYS),
                )
            )
            active_turn = None

    open_hook_turns: dict[str, Any] = {}
    if active_turn is not None:
        reason = "hook interaction has no agentStop or sessionEnd"
        open_hook_turns[active_turn["interaction"]] = {
            "interaction_id": active_turn["interaction"],
            "turn_id": active_turn["turn_id"],
            "source_ids": list(active_turn["source_ids"]),
            "start_ts": active_turn["start_ts"],
        }
        pending.append(
            {
                "id": f"pending:{active_turn['turn_id']}",
                "kind": "open_interaction",
                "reason": reason,
                "source_ids": list(active_turn["source_ids"]),
                "evidence": [f"interaction_id:{active_turn['interaction']}"],
            }
        )
        diagnostics.append(
            {
                "code": "open_interaction",
                "severity": "info",
                "message": reason,
                "source_ids": list(active_turn["source_ids"]),
                "details": {"interaction_id": active_turn["interaction"]},
            }
        )

    return (
        completed_turns,
        [],
        pending,
        diagnostics,
        {"open_interactions": {}, "open_hook_turns": open_hook_turns},
    )
