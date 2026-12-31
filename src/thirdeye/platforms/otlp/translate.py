"""Turn the spans of one received trace into ordinary sessions.

Spans are recognised by their OpenTelemetry GenAI attributes alone, never by
which SDK sent them. The attributes come from third-party code, so a value of
the wrong type is treated as absent.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from thirdeye.codec import encode_event
from thirdeye.platforms.snapshot import ExtraEvent, ModelCall, Prompt, Session, ToolCall, Turn
from thirdeye.tracing.model import UsageDict

from .constants import BUILTIN_PLATFORMS, PLATFORM_FALLBACK
from .decode import ReceivedSpan

_MAX_PLATFORM_LENGTH = 40
_SAFE_SESSION_ID = re.compile(r"[A-Za-z0-9._-]{1,128}")
# Device names on Windows, where no directory can have one, even with an extension.
_RESERVED_NAME = re.compile(r"(con|prn|aux|nul|com[1-9]|lpt[1-9])(\..*)?", re.IGNORECASE)

_AGENT = "invoke_agent"
_TOOL = "execute_tool"
_MODEL = "chat"
_MODEL_OPERATIONS = frozenset({"chat", "text_completion", "generate_content"})
_MAX_PAYLOAD_DEPTH = 64

_USAGE_KEYS = {
    "gen_ai.usage.input_tokens": "input_tokens",
    "gen_ai.usage.output_tokens": "output_tokens",
    "gen_ai.usage.cache_read.input_tokens": "cache_read_input_tokens",
    "gen_ai.usage.cache_creation.input_tokens": "cache_creation_input_tokens",
}


@dataclass
class SessionDraft:
    platform: str
    session: Session  # holds only the turns this trace contributes
    service_name: str
    trace_id: str
    conversation_id: str | None  # as the sender wrote it


def platform_name(service_name: str | None) -> str:
    """The platform an agent's sessions are stored under."""
    name = (service_name or "").lower()
    if name == "unknown_service" or name.startswith("unknown_service:"):
        return PLATFORM_FALLBACK  # what an SDK sends when no name was set
    name = re.sub(r"[^a-z0-9_-]+", "-", name).strip("-")[:_MAX_PLATFORM_LENGTH].strip("-")
    if name in BUILTIN_PLATFORMS or _RESERVED_NAME.fullmatch(name):
        return f"{name}-otlp"
    return name or PLATFORM_FALLBACK


def safe_session_id(conversation_id: str | None, trace_id: str) -> str:
    """A session id that can name a directory."""
    if not conversation_id:
        return trace_id
    if (
        _SAFE_SESSION_ID.fullmatch(conversation_id)
        and not conversation_id.endswith(".")  # also "." and ".."; Windows drops a final dot
        and not _RESERVED_NAME.fullmatch(conversation_id)
    ):
        return conversation_id
    return hashlib.sha256(conversation_id.encode()).hexdigest()[:32]


def drafts_from_trace(
    spans: list[ReceivedSpan],
    *,
    abandoned: bool = False,
    settled: bool = True,
    released: Collection[str] = (),
) -> list[SessionDraft]:
    """The trace's complete turns, grouped into the sessions they belong to.

    Children are sent before their parents, so an agent span waits until every
    span above it has arrived: one of them may be the agent it is nested in.
    ``abandoned`` says nothing more is coming. Waiting agent spans are then turns
    after all, and spans whose turn span never arrived form an interrupted turn.

    ``settled`` says the trace has been quiet for a while. Only a trace without an
    agent span needs it: its root span can end, and arrive, before an agent it
    started, and would then be taken for the turn.

    ``released`` names the turns of an earlier abandoned pass. Each stays a turn of
    its own, even beneath an agent span that has arrived since.
    """
    if not spans:
        return []
    trace = _Trace(spans, abandoned=abandoned, settled=settled, released=released)
    drafts: dict[tuple[str, str], SessionDraft] = {}
    for turn_span, members in trace.turns():
        turn = _finished_turn(trace, turn_span, members)
        _add_turn(drafts, turn, turn_span, members)
    if abandoned and (leftovers := trace.lost_spans()):
        _add_turn(drafts, _abandoned_turn(trace, leftovers), None, leftovers)
    return list(drafts.values())


# --- trace structure ---


class _Trace:
    """The arrived spans of one trace, oldest first, and how they nest."""

    def __init__(
        self,
        spans: list[ReceivedSpan],
        *,
        abandoned: bool,
        settled: bool,
        released: Collection[str],
    ) -> None:
        self.spans = sorted(
            {span.span_id: span for span in spans}.values(),
            key=lambda span: (span.start_ms, span.span_id),
        )
        self._by_id = {span.span_id: span for span in self.spans}
        # Spans with token usage counted somewhere beneath them.
        self._usage_beneath: set[str] = set()
        for span in self.spans:
            if _kind(span) in (_AGENT, _MODEL) and _usage(span):
                self._usage_beneath.update(above.span_id for above in self._ancestors(span))
        self._turns = self._find_turns(abandoned, settled, released)

    def turns(self) -> list[tuple[ReceivedSpan, list[ReceivedSpan]]]:
        """Each turn span with every span in its turn, itself included."""
        return self._turns

    def lost_spans(self) -> list[ReceivedSpan]:
        """Spans whose turn span never arrived.

        Not those around a turn, such as a server request, and none at all in a
        trace that finished: one with a turn and its root span.
        """
        if self._turns and any(span.parent_span_id is None for span in self.spans):
            return []
        placed = {span.span_id for _, members in self._turns for span in members}
        for turn_span, _ in self._turns:
            placed.update(above.span_id for above in self._ancestors(turn_span))
        return [span for span in self.spans if span.span_id not in placed]

    def own_usage(self, span: ReceivedSpan) -> UsageDict:
        """The span's usage, unless spans beneath it report theirs."""
        return UsageDict() if span.span_id in self._usage_beneath else _usage(span)

    def enclosing_agent(self, span: ReceivedSpan) -> ReceivedSpan | None:
        return next((above for above in self._ancestors(span) if _kind(above) == _AGENT), None)

    def _find_turns(
        self, abandoned: bool, settled: bool, released: Collection[str]
    ) -> list[tuple[ReceivedSpan, list[ReceivedSpan]]]:
        for span in self.spans:
            # Released while no agent had arrived, so it holds the whole trace.
            if span.span_id in released and _kind(span) != _AGENT:
                return [(span, self.spans)]
        if not any(_kind(span) == _AGENT for span in self.spans):
            if not abandoned and not (settled and all(map(self._reaches_root, self.spans))):
                return []
            root = next((span for span in self.spans if span.parent_span_id is None), None)
            return [(root, self.spans)] if root is not None else []
        members: dict[str, list[ReceivedSpan]] = {}
        for span in self.spans:
            agents = [s for s in (span, *self._ancestors(span)) if _kind(s) == _AGENT]
            if agents:
                owner = next((s for s in agents if s.span_id in released), agents[-1])
                members.setdefault(owner.span_id, []).append(span)
        return [
            (span, members[span.span_id])
            for span in self.spans
            if span.span_id in released
            or (
                _kind(span) == _AGENT
                and self.enclosing_agent(span) is None
                and (abandoned or self._reaches_root(span))
            )
        ]

    def _reaches_root(self, span: ReceivedSpan) -> bool:
        """Whether every span above this one has arrived."""
        return any(each.parent_span_id is None for each in (span, *self._ancestors(span)))

    def _ancestors(self, span: ReceivedSpan) -> Iterator[ReceivedSpan]:
        """Arrived ancestors, nearest first. Stops if the parents form a loop."""
        seen = {span.span_id}
        above = self._by_id.get(span.parent_span_id or "")
        while above is not None and above.span_id not in seen:
            yield above
            seen.add(above.span_id)
            above = self._by_id.get(above.parent_span_id or "")


def _kind(span: ReceivedSpan) -> str | None:
    operation = _text(span, "gen_ai.operation.name")
    if operation in _MODEL_OPERATIONS:
        return _MODEL
    return operation if operation in (_AGENT, _TOOL) else None


# --- drafts and turns ---


def _add_turn(
    drafts: dict[tuple[str, str], SessionDraft],
    turn: Turn,
    turn_span: ReceivedSpan | None,
    members: list[ReceivedSpan],
) -> None:
    # Only the turn span names the conversation: it is the one whose arrival
    # causes the write, so the id cannot change once something is stored.
    source = turn_span or members[0]
    conversation_id = _text(turn_span, "gen_ai.conversation.id") if turn_span is not None else ""
    service_name = _resource_text(source, "service.name")
    platform = platform_name(service_name)
    session_id = safe_session_id(conversation_id, source.trace_id)
    end_ms = turn.end_ms or turn.start_ms

    draft = drafts.get((platform, session_id))
    if draft is not None:
        draft.session.turns.append(turn)
        draft.session.turns.sort(key=lambda each: each.start_ms)
        draft.session.created_ms = min(draft.session.created_ms, turn.start_ms)
        draft.session.updated_ms = max(draft.session.updated_ms, end_ms)
        return
    drafts[platform, session_id] = SessionDraft(
        platform=platform,
        session=Session(
            id=session_id,
            parent_id=None,
            cwd=_resource_text(source, "process.working_directory"),
            title=_title(turn_span, members),
            version=_resource_text(source, "service.version"),
            created_ms=turn.start_ms,
            updated_ms=end_ms,
            turns=[turn],
        ),
        service_name=service_name,
        trace_id=source.trace_id,
        conversation_id=conversation_id or None,
    )


def _title(turn_span: ReceivedSpan | None, members: list[ReceivedSpan]) -> str:
    if turn_span is not None:
        return _text(turn_span, "gen_ai.agent.name") or turn_span.name
    return next(filter(None, (_text(span, "gen_ai.agent.name") for span in members)), "")


def _finished_turn(trace: _Trace, turn_span: ReceivedSpan, members: list[ReceivedSpan]) -> Turn:
    turn = Turn(
        id=turn_span.span_id,
        start_ms=turn_span.start_ms,
        status="errored" if turn_span.error else "completed",
        end_ms=_end_ms(turn_span),
        error=turn_span.error,
    )
    _fill_turn(trace, turn, turn_span, members)
    if turn.calls and not turn.calls[-1].is_final:
        # The turn is over, whatever reason its last call gave for stopping.
        turn.calls[-1].finish = "stop"
    return turn


def _abandoned_turn(trace: _Trace, members: list[ReceivedSpan]) -> Turn:
    turn = Turn(
        id=f"abandoned:{members[0].trace_id}",
        start_ms=members[0].start_ms,
        status="interrupted",
        end_ms=max(_end_ms(span) for span in members),
    )
    _fill_turn(trace, turn, None, members)
    return turn


def _fill_turn(
    trace: _Trace, turn: Turn, turn_span: ReceivedSpan | None, members: list[ReceivedSpan]
) -> None:
    model_spans = [span for span in members if _kind(span) == _MODEL]
    turn.prompts = [_prompt(turn, [turn_span, *model_spans[:1]])]

    model_calls: list[ModelCall] = []
    for span in model_spans:
        call = _model_call(trace, span, span.span_id)
        call.agent = _nested_agent_name(trace, span, turn_span)
        model_calls.append(call)

    own_call = _stand_in(trace, turn_span, model_calls) if turn_span is not None else None
    nested_calls: list[ModelCall] = []
    for span in members:
        if _kind(span) == _AGENT and span is not turn_span:
            beneath = [
                call
                for model_span, call in zip(model_spans, model_calls, strict=True)
                if trace.enclosing_agent(model_span) is span
            ]
            nested = _stand_in(trace, span, beneath)
            if nested is not None:
                nested.agent = _text(span, "gen_ai.agent.name")
                nested_calls.append(nested)

    requested = _requested_tools(model_spans, model_calls)
    for span in members:
        if _kind(span) != _TOOL:
            continue
        requester = _requester(span, requested, model_calls)
        if requester is None:
            own_call = requester = own_call or _holder_call(trace, turn, turn_span)
        requester.tools.append(_tool_call(span))

    turn.calls = sorted([*model_calls, *nested_calls], key=lambda call: call.start_ms)
    if own_call is not None:
        # An agent's own answer closes the turn, though its span started first.
        turn.calls.insert(len(turn.calls) if own_call.text else 0, own_call)

    turn.extras = [
        _extra_event(span) for span in members if span is not turn_span and _kind(span) is None
    ]


def _prompt(turn: Turn, sources: Iterable[ReceivedSpan | None]) -> Prompt:
    texts = (_last_user_text(span) for span in sources if span is not None)
    text = next(filter(None, texts), "")
    return Prompt(
        id=turn.id,
        text=text,
        ts_ms=turn.start_ms,
        source="user" if text else "otlp",
    )


# --- calls, tools and other spans ---


def _model_call(trace: _Trace, span: ReceivedSpan, call_id: str) -> ModelCall:
    parts = [
        part for message in _messages(span, "gen_ai.output.messages") for part in _parts(message)
    ]
    return ModelCall(
        id=call_id,
        provider=_text(span, "gen_ai.provider.name") or _text(span, "gen_ai.system") or "unknown",
        model=_text(span, "gen_ai.response.model") or _text(span, "gen_ai.request.model"),
        agent="",
        start_ms=span.start_ms,
        end_ms=_end_ms(span),
        finish=_finish_reason(span) or ("" if span.error else "stop"),
        text=_joined(parts, "text"),
        reasoning=_joined(parts, "reasoning"),
        usage=trace.own_usage(span),
        error=span.error,
    )


def _stand_in(trace: _Trace, span: ReceivedSpan, calls: list[ModelCall]) -> ModelCall | None:
    """A call for the usage or answer that only the agent span itself reports.

    When the agent made model calls and none of them has text, its answer goes on
    the last of those instead.
    """
    if _kind(span) in (_MODEL, _TOOL):
        return None  # a root span that is a call in its own right
    own = _model_call(trace, span, f"agent:{span.span_id}")
    if calls:
        if not any(call.text for call in calls):
            calls[-1].text = own.text
        own.text = own.reasoning = ""
    return own if own.usage or own.text or own.reasoning else None


def _holder_call(trace: _Trace, turn: Turn, turn_span: ReceivedSpan | None) -> ModelCall:
    """A call to hold tools that no model call in the turn can have requested."""
    call_id = f"agent:{turn.id}"
    if turn_span is not None:
        call = _model_call(trace, turn_span, call_id)
        # Anything it reported is already in the turn, or it would be a call itself.
        call.text = call.reasoning = ""
        call.usage = UsageDict()
        return call
    return ModelCall(
        id=call_id,
        provider="unknown",
        model="",
        agent="",
        start_ms=turn.start_ms,
        end_ms=turn.end_ms,
    )


def _nested_agent_name(trace: _Trace, span: ReceivedSpan, turn_span: ReceivedSpan | None) -> str:
    agent = trace.enclosing_agent(span)
    if agent is None or agent is turn_span:
        return ""
    return _text(agent, "gen_ai.agent.name")


def _requested_tools(
    model_spans: list[ReceivedSpan], model_calls: list[ModelCall]
) -> dict[str, list[ModelCall]]:
    """Tool call id → the model calls whose output asks for it."""
    requested: dict[str, list[ModelCall]] = {}
    for span, call in zip(model_spans, model_calls, strict=True):
        for message in _messages(span, "gen_ai.output.messages"):
            for part in _parts(message):
                if part.get("type") == "tool_call" and (tool_id := _clean(part.get("id"))):
                    requested.setdefault(tool_id, []).append(call)
    return requested


def _requester(
    span: ReceivedSpan, requested: dict[str, list[ModelCall]], model_calls: list[ModelCall]
) -> ModelCall | None:
    named = requested.get(_text(span, "gen_ai.tool.call.id"))
    if named:
        # Some SDKs number tool calls per request, so an id can recur in a turn.
        return next((c for c in reversed(named) if c.start_ms <= span.start_ms), named[0])
    ended = [call for call in model_calls if (call.end_ms or 0) <= span.start_ms]
    return max(ended, key=lambda call: call.end_ms or 0, default=None)


def _tool_call(span: ReceivedSpan) -> ToolCall:
    return ToolCall(
        # Not the tool call id: some SDKs restart those in every trace, and the
        # store skips an id the session already has.
        id=span.span_id,
        name=_text(span, "gen_ai.tool.name") or span.name,
        status="error" if span.error else "completed",
        start_ms=span.start_ms,
        end_ms=_end_ms(span),
        input=_payload(span.attributes.get("gen_ai.tool.call.arguments")),
        output=_payload(span.attributes.get("gen_ai.tool.call.result")),
        error=span.error,
    )


def _extra_event(span: ReceivedSpan) -> ExtraEvent:
    data: dict[str, Any] = {
        "name": span.name,
        "duration_ms": _end_ms(span) - span.start_ms,
        "attributes": span.attributes,
    }
    if span.error:
        data["error"] = span.error
    return ExtraEvent(id=span.span_id, type="span", ts_ms=span.start_ms, data=data)


# --- attribute values ---


def _end_ms(span: ReceivedSpan) -> int:
    return max(span.start_ms, span.end_ms)


def _clean(value: Any) -> str:
    """``value`` if it is text. JSON can hold lone surrogates; the store cannot."""
    return value.encode("utf-8", "replace").decode() if isinstance(value, str) else ""


def _text(span: ReceivedSpan, key: str) -> str:
    return _clean(span.attributes.get(key))


def _resource_text(span: ReceivedSpan, key: str) -> str:
    return _clean(span.resource.get(key))


def _decoded(value: Any) -> Any:
    """``value`` with JSON text parsed; text that is not JSON stays as it is."""
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except (ValueError, RecursionError):
        return value


def _deeper_than(value: Any, limit: int) -> bool:
    """Whether ``value`` nests lists and dicts more than ``limit`` levels.

    How deep a structure can be written or read back depends on the Python
    build and the stack at that moment, so the cut-off is fixed here instead.
    """
    level: list[Any] = [value]
    for _ in range(limit):
        level = [
            child
            for item in level
            if isinstance(item, (list, dict))
            for child in (item.values() if isinstance(item, dict) else item)
        ]
        if not level:
            return False
    return any(isinstance(item, (list, dict)) for item in level)


def _payload(value: Any) -> Any:
    """Tool input or output, left as text when its parsed form cannot be stored."""
    decoded = _decoded(value)
    if decoded is value or _deeper_than(decoded, _MAX_PAYLOAD_DEPTH):
        return value
    try:
        json.dumps(decoded, allow_nan=False)
        encode_event({"data": {"tool_input": decoded}})
    except (ValueError, OverflowError, RecursionError):
        return value
    return decoded


def _usage(span: ReceivedSpan) -> UsageDict:
    usage = UsageDict()
    for attribute, key in _USAGE_KEYS.items():
        count = span.attributes.get(attribute)
        if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
            usage[key] = count  # type: ignore[literal-required]
    return usage


def _finish_reason(span: ReceivedSpan) -> str:
    reasons = _decoded(span.attributes.get("gen_ai.response.finish_reasons"))
    return _clean(reasons[0] if isinstance(reasons, list) and reasons else reasons)


def _messages(span: ReceivedSpan, key: str) -> list[dict[str, Any]]:
    return _dicts(_decoded(span.attributes.get(key)))


def _parts(message: dict[str, Any]) -> list[dict[str, Any]]:
    return _dicts(message.get("parts"))


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _joined(parts: list[dict[str, Any]], part_type: str) -> str:
    return "".join(_clean(part.get("content")) for part in parts if part.get("type") == part_type)


def _last_user_text(span: ReceivedSpan) -> str:
    """The last user message with text; tool results can also carry that role."""
    texts = (
        _joined(_parts(message), "text")
        for message in reversed(_messages(span, "gen_ai.input.messages"))
        if message.get("role") == "user"
    )
    return next(filter(None, texts), "")
