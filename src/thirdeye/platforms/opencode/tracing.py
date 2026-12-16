"""Turn an OpenCode turn into the generic ``TurnSpanDict`` for export."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from thirdeye.platforms.hook_fields import hook_span_attributes
from thirdeye.platforms.opencode.constants import PLATFORM_NAME
from thirdeye.platforms.opencode.database import ModelCall, Prompt, Session, ToolCall, Turn
from thirdeye.span_ids import turn_span_id
from thirdeye.tracing.model import (
    LlmCallSpanDict,
    ToolCallSpanDict,
    TurnSpanDict,
    last_assistant_text,
    total_usage,
)


def iso_ms(value: int) -> str:
    moment = datetime.fromtimestamp(value / 1000, UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def provider_name(call: ModelCall) -> str:
    return call.provider or "unknown"


def tool_data(tool: ToolCall) -> dict[str, Any]:
    """The tool fields shared by the stored event and the exported span."""
    data: dict[str, Any] = {"tool_name": tool.name, "tool_use_id": tool.id}
    if tool.input is not None:
        data["tool_input"] = tool.input
    if tool.output is not None:
        data["tool_response"] = tool.output
    if tool.end_ms is not None:
        data["duration_ms"] = max(tool.end_ms - tool.start_ms, 0)
    error = tool_error(tool)
    if error:
        data["error"] = error
    if tool.child_session_id:
        data["child_session_id"] = tool.child_session_id
    return data


def tool_error(tool: ToolCall) -> str | None:
    if tool.error or tool.settled:
        return tool.error
    return "interrupted before the tool finished"


def _tool_span(tool: ToolCall) -> ToolCallSpanDict:
    data = tool_data(tool)
    child = data.pop("child_session_id", None)
    attributes = hook_span_attributes(data)
    if child:
        attributes["opencode.subagent.session_id"] = child
    span: ToolCallSpanDict = {
        "tool_call_id": tool.id,
        "name": tool.name,
        "start_ts": iso_ms(tool.start_ms),
        "end_ts": iso_ms(max(tool.end_ms or tool.start_ms, tool.start_ms)),
        "attributes": attributes,
    }
    if "error" in data:
        span["error"] = data["error"]
    return span


def _text_message(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


def _input_messages(prompts: list[Prompt], previous: ModelCall | None) -> list[dict[str, Any]]:
    messages: list[dict[str, Any]] = []
    if previous is not None and previous.tools:
        messages.append(
            {
                "role": "tool",
                "parts": [
                    {
                        "type": "tool_call_response",
                        "id": tool.id,
                        "name": tool.name,
                        "response": tool.output if tool.output is not None else tool_error(tool),
                    }
                    for tool in previous.tools
                ],
            }
        )
    messages.extend(_text_message("user", prompt.text) for prompt in prompts if prompt.text)
    return messages


def _output_messages(call: ModelCall) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    if call.reasoning:
        parts.append({"type": "reasoning", "content": call.reasoning})
    if call.text:
        parts.append({"type": "text", "content": call.text})
    parts.extend(
        {"type": "tool_call", "id": tool.id, "name": tool.name, "arguments": tool.input}
        for tool in call.tools
    )
    return [{"role": "assistant", "parts": parts}] if parts else []


def _llm_calls(turn: Turn) -> list[LlmCallSpanDict]:
    calls: list[LlmCallSpanDict] = []
    waiting = list(turn.prompts)
    previous: ModelCall | None = None
    for call in turn.calls:
        # A prompt steered into a running turn belongs to the next request.
        sent = [prompt for prompt in waiting if prompt.ts_ms <= call.start_ms]
        waiting = [prompt for prompt in waiting if prompt.ts_ms > call.start_ms]
        attributes: dict[str, Any] = {}
        if call.agent:
            attributes["opencode.agent"] = call.agent
        if call.finish:
            attributes["opencode.finish"] = call.finish
        if call.kind != "chat":
            attributes["opencode.request.kind"] = call.kind
        if call.error:
            attributes["opencode.error"] = call.error
        if call.cost_usd is not None:
            # OpenCode prices each request itself, including custom models.
            attributes["operation.cost"] = call.cost_usd
        calls.append(
            {
                "call_id": call.id,
                "provider": provider_name(call),
                "model": call.model,
                "start_ts": iso_ms(call.start_ms),
                "end_ts": iso_ms(max(call.end_ms or turn.end_ms or call.start_ms, call.start_ms)),
                "input_messages": _input_messages(sent, previous),
                "output_messages": _output_messages(call),
                "usage": call.usage,
                "tool_calls": [_tool_span(tool) for tool in call.tools],
                "attributes": attributes,
            }
        )
        previous = call
    return calls


def final_text(turn: Turn) -> str:
    return next((call.text for call in reversed(turn.calls) if call.text), "")


def build_turn(session: Session, turn: Turn, *, trace_session_id: str) -> TurnSpanDict:
    """Assemble a closed turn.

    ``trace_session_id`` is the session whose trace the turn is exported into:
    the root session for a subagent, otherwise the session itself.
    """
    calls = _llm_calls(turn)
    attributes: dict[str, Any] = {
        "opencode.session.title": session.title,
        "opencode.version": session.version,
    }
    if turn.prompts and turn.prompts[0].source != "user":
        attributes["opencode.prompt.source"] = turn.prompts[0].source
    if session.parent_id:
        attributes["opencode.session.id"] = session.id
        attributes["opencode.session.parent_id"] = session.parent_id
        if turn.calls and turn.calls[0].agent:
            attributes["thirdeye.subagent.type"] = turn.calls[0].agent
    if turn.error:
        attributes["opencode.error"] = turn.error
    costs = [call.cost_usd for call in turn.calls if call.cost_usd is not None]
    if costs:
        attributes["thirdeye.cost_usd"] = sum(costs)

    result: TurnSpanDict = {
        "turn_id": turn.id,
        "turn_span_id": str(turn_span_id(PLATFORM_NAME, trace_session_id, turn.id)),
        "start_ts": iso_ms(turn.start_ms),
        "end_ts": iso_ms(max(turn.end_ms or turn.last_activity_ms, turn.start_ms)),
        "input_message": turn.prompts[0].text if turn.prompts else "",
        "output_message": last_assistant_text(calls),
        "status": turn.status or "interrupted",
        "llm_calls": calls,
        "permission_requests": [],
        "subagents": [],
        "attributes": attributes,
    }
    usage = total_usage(calls)
    if usage:
        result["usage"] = usage
    return result
