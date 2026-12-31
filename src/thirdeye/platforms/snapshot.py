"""A harness session as read from its own storage, and the spans it becomes.

Some harnesses (OpenCode, Pi) keep complete sessions on disk. Their adapters
read that storage into the plain :class:`Session` below; turning it into a
``TurnSpanDict`` here, and into stored events in ``snapshot_store``, is then
the same for all of them.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from thirdeye.platforms.hook_fields import hook_span_attributes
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

# Finish reasons after which the model is called again in the same turn, as
# OpenCode and Pi spell them.
_CONTINUING_FINISHES = frozenset({"tool-calls", "unknown", "", "toolUse"})
_SETTLED_TOOL_STATUSES = frozenset({"completed", "error"})


@dataclass
class ToolCall:
    id: str
    name: str
    status: str
    start_ms: int
    end_ms: int | None
    input: Any = None
    output: Any = None
    error: str | None = None
    child_session_id: str | None = None
    # Harness-specific fields, exported as ``<platform>.tool.<key>``.
    extra: dict[str, Any] = field(default_factory=dict)
    # Model work the tool did itself and reported only as a total.
    nested: ModelCall | None = None

    @property
    def settled(self) -> bool:
        return self.status in _SETTLED_TOOL_STATUSES


@dataclass
class ModelCall:
    """One model request: an assistant message, or a compaction."""

    id: str
    provider: str
    model: str
    agent: str
    start_ms: int
    end_ms: int | None
    finish: str = ""
    text: str = ""
    reasoning: str = ""
    tools: list[ToolCall] = field(default_factory=list)
    usage: UsageDict = field(default_factory=lambda: UsageDict())
    cost_usd: float | None = None
    error: str | None = None
    aborted: bool = False
    kind: str = "chat"  # "chat", or why else the model was called
    # Harness-specific fields, exported as ``<platform>.<key>``.
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def is_final(self) -> bool:
        """Whether the harness would not call the model again after this."""
        if self.end_ms is None:
            return False
        return self.error is not None or self.finish not in _CONTINUING_FINISHES


@dataclass
class Prompt:
    id: str
    text: str
    ts_ms: int
    source: str = "user"  # "user", or what else started the model
    files: list[str] = field(default_factory=list)


@dataclass
class ExtraEvent:
    """Something that happened in a turn and is neither a model call nor a tool."""

    id: str
    type: str
    ts_ms: int
    data: dict[str, Any]


@dataclass
class Turn:
    """Everything between one prompt and the harness going idle."""

    id: str
    start_ms: int
    prompts: list[Prompt] = field(default_factory=list)
    calls: list[ModelCall] = field(default_factory=list)
    # None while the turn may still be running.
    status: TurnStatus | None = None
    end_ms: int | None = None
    error: str | None = None
    # Stored once the turn has a status; not exported.
    extras: list[ExtraEvent] = field(default_factory=list)

    @property
    def last_activity_ms(self) -> int:
        times = [self.start_ms, *(prompt.ts_ms for prompt in self.prompts)]
        for call in self.calls:
            times.append(call.end_ms or call.start_ms)
            times.extend(tool.end_ms or tool.start_ms for tool in call.tools)
        return max(times)

    def close(self, *, end_ms: int | None = None) -> None:
        """Settle a turn the harness left without an explicit outcome."""
        if self.status is not None:
            return
        last = self.calls[-1] if self.calls else None
        if last is not None and last.aborted:
            self.status = "interrupted"
        elif last is not None and last.error is not None:
            self.status = "errored"
        elif last is not None and last.is_final:
            self.status = "completed"
        else:
            self.status = "interrupted"
        self.error = self.error or (last.error if last is not None else None)
        self.end_ms = end_ms if end_ms is not None else self.last_activity_ms


@dataclass
class Note:
    """Something worth storing that belongs to no turn, such as a ``!`` command."""

    id: str
    type: str
    ts_ms: int
    data: dict[str, Any]
    # Set when it spent tokens.
    call: ModelCall | None = None


@dataclass
class Session:
    id: str
    # The session that launched this one as a subagent.
    parent_id: str | None
    cwd: str
    title: str
    version: str
    created_ms: int
    updated_ms: int
    # The session this one was copied from to try something else.
    forked_from: str | None = None
    turns: list[Turn] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)


def now_ms() -> int:
    return time.time_ns() // 1_000_000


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
    if tool.nested is not None:
        data["usage"] = tool.nested.usage
        if tool.nested.cost_usd is not None:
            data["cost_usd"] = tool.nested.cost_usd
    if tool.child_session_id:
        data["child_session_id"] = tool.child_session_id
    return data


def tool_error(tool: ToolCall) -> str | None:
    if tool.error or tool.settled:
        return tool.error
    return "interrupted before the tool finished"


def _tool_span(platform: str, tool: ToolCall) -> ToolCallSpanDict:
    data = tool_data(tool)
    child = data.pop("child_session_id", None)
    nested = {key: data.pop(key) for key in ("usage", "cost_usd") if key in data}
    attributes = hook_span_attributes(data)
    if child:
        attributes[f"{platform}.subagent.session_id"] = child
    attributes.update(
        {f"{platform}.tool.{key}": value for key, value in {**tool.extra, **nested}.items()}
    )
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


def _llm_calls(platform: str, turn: Turn) -> list[LlmCallSpanDict]:
    calls: list[LlmCallSpanDict] = []
    waiting = list(turn.prompts)
    previous: ModelCall | None = None
    for call in turn.calls:
        # A prompt steered into a running turn belongs to the next request.
        sent = [prompt for prompt in waiting if prompt.ts_ms <= call.start_ms]
        waiting = [prompt for prompt in waiting if prompt.ts_ms > call.start_ms]
        attributes: dict[str, Any] = {
            f"{platform}.{key}": value for key, value in call.extra.items()
        }
        if call.agent:
            attributes[f"{platform}.agent"] = call.agent
        if call.finish:
            attributes[f"{platform}.finish"] = call.finish
        if call.kind != "chat":
            attributes[f"{platform}.request.kind"] = call.kind
        if call.error:
            attributes[f"{platform}.error"] = call.error
        if call.cost_usd is not None:
            # The harness's own price, which also covers custom models.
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
                "tool_calls": [_tool_span(platform, tool) for tool in call.tools],
                "attributes": attributes,
            }
        )
        previous = call
    return calls


def final_text(turn: Turn) -> str:
    return next((call.text for call in reversed(turn.calls) if call.text), "")


def build_turn(
    platform: str, session: Session, turn: Turn, *, trace_session_id: str
) -> TurnSpanDict:
    """Assemble a closed turn.

    ``trace_session_id`` is the session whose trace the turn is exported into:
    the root session for a subagent, otherwise the session itself.
    """
    calls = _llm_calls(platform, turn)
    attributes: dict[str, Any] = {}
    if session.title:
        attributes[f"{platform}.session.title"] = session.title
    if session.version:
        attributes[f"{platform}.version"] = session.version
    if turn.prompts and turn.prompts[0].source != "user":
        attributes[f"{platform}.prompt.source"] = turn.prompts[0].source
    if session.parent_id:
        attributes[f"{platform}.session.id"] = session.id
        attributes[f"{platform}.session.parent_id"] = session.parent_id
        if turn.calls and turn.calls[0].agent:
            attributes["thirdeye.subagent.type"] = turn.calls[0].agent
    if turn.error:
        attributes[f"{platform}.error"] = turn.error
    spent = [*turn.calls, *(tool.nested for call in turn.calls for tool in call.tools)]
    costs = [call.cost_usd for call in spent if call is not None and call.cost_usd is not None]
    if costs:
        attributes["thirdeye.cost_usd"] = sum(costs)

    result: TurnSpanDict = {
        "turn_id": turn.id,
        "turn_span_id": str(turn_span_id(platform, trace_session_id, turn.id)),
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
