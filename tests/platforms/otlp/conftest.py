"""Synthetic OTLP span builders shared by the receiver tests."""

from __future__ import annotations

import gzip as gzip_module
import json
import time
from base64 import b64decode
from typing import Any

from google.protobuf import json_format
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, Status

from thirdeye.platforms.otlp.decode import ReceivedSpan, decode_raw

_ID_KEYS = ("traceId", "spanId", "parentSpanId")


def _any_value(value: Any) -> AnyValue:
    if isinstance(value, bool):
        return AnyValue(bool_value=value)
    if isinstance(value, int):
        return AnyValue(int_value=value)
    if isinstance(value, float):
        return AnyValue(double_value=value)
    if isinstance(value, str):
        return AnyValue(string_value=value)
    if isinstance(value, bytes):
        return AnyValue(bytes_value=value)
    out = AnyValue()
    if isinstance(value, dict):
        out.kvlist_value.values.extend(_key_values(value))
    else:
        out.array_value.values.extend(_any_value(item) for item in value)
    return out


def _key_values(attrs: dict[str, Any]) -> list[KeyValue]:
    return [KeyValue(key=key, value=_any_value(value)) for key, value in attrs.items()]


def make_span(
    name: str,
    *,
    trace: str = "a" * 32,
    span: str,
    parent: str | None = None,
    start_ms: int = 1_000,
    end_ms: int = 2_000,
    attrs: dict[str, Any] | None = None,
    resource: dict[str, Any] | None = None,
    scope: str = "my.sdk",
    error: str | None = None,
    events: list[dict[str, Any]] | None = None,
) -> ReceivedSpan:
    """Build a real ``ResourceSpans`` and run it through the true decoder."""
    message = ResourceSpans()
    if resource is None:
        resource = {"service.name": "my-sdk-agent"}
    message.resource.attributes.extend(_key_values(resource))
    scope_spans = message.scope_spans.add()
    scope_spans.scope.name = scope
    proto = scope_spans.spans.add(
        trace_id=bytes.fromhex(trace),
        span_id=bytes.fromhex(span),
        parent_span_id=bytes.fromhex(parent or ""),
        name=name,
        start_time_unix_nano=start_ms * 1_000_000,
        end_time_unix_nano=end_ms * 1_000_000,
        attributes=_key_values(attrs or {}),
    )
    if error is not None:
        proto.status.code = Status.STATUS_CODE_ERROR
        proto.status.message = error
    for event in events or []:
        proto.events.add(
            name=event["name"],
            time_unix_nano=event["ts_ms"] * 1_000_000,
            attributes=_key_values(event.get("attributes") or {}),
        )
    return decode_raw(message.SerializeToString())


def _hex_ids(node: Any) -> Any:
    """Rewrite protobuf-JSON base64 ids as the hex that OTLP/JSON carries."""
    if isinstance(node, list):
        return [_hex_ids(item) for item in node]
    if isinstance(node, dict):
        return {
            key: b64decode(value).hex() if key in _ID_KEYS else _hex_ids(value)
            for key, value in node.items()
        }
    return node


def otlp_body(spans: list[ReceivedSpan], *, as_json: bool = False, gzip: bool = False) -> bytes:
    """Encode spans as an OTLP/HTTP trace export request body."""
    request = ExportTraceServiceRequest(
        resource_spans=[ResourceSpans.FromString(span.raw) for span in spans]
    )
    if as_json:
        payload = json_format.MessageToDict(request, use_integers_for_enums=True)
        body = json.dumps(_hex_ids(payload)).encode()
    else:
        body = request.SerializeToString()
    return gzip_module.compress(body) if gzip else body


TRACE = "a" * 32


def text_message(role: str, text: str) -> dict[str, Any]:
    return {"role": role, "parts": [{"type": "text", "content": text}]}


def genai_trace(*, now: bool = False) -> list[ReceivedSpan]:
    """One turn following the GenAI conventions, with a model call per step.

    ``now`` shifts the trace so that the turn ends at the current time.
    """
    shift = time.time_ns() // 1_000_000 - 9_000 if now else 0
    turn = "1" * 16

    def span(
        name: str, span_id: str, start: int, end: int, attrs: dict[str, Any], parent: str | None
    ) -> ReceivedSpan:
        return make_span(
            name,
            trace=TRACE,
            span=span_id,
            parent=parent,
            start_ms=start + shift,
            end_ms=end + shift,
            attrs=attrs,
        )

    def chat(
        span_id: str, start: int, end: int, usage: tuple[int, int], part: dict[str, Any]
    ) -> ReceivedSpan:
        attrs = {
            "gen_ai.operation.name": "chat",
            "gen_ai.provider.name": "acme",
            "gen_ai.request.model": "model-x",
            "gen_ai.usage.input_tokens": usage[0],
            "gen_ai.usage.output_tokens": usage[1],
            "gen_ai.output.messages": [{"role": "assistant", "parts": [part]}],
            "gen_ai.response.finish_reasons": [
                "tool_call" if part["type"] == "tool_call" else "stop"
            ],
        }
        return span("chat model-x", span_id, start, end, attrs, turn)

    return [
        span(
            "invoke_agent helper",
            turn,
            1_000,
            9_000,
            {
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.conversation.id": "conv-1",
                "gen_ai.agent.name": "helper",
                "gen_ai.request.model": "model-x",
                "gen_ai.input.messages": [text_message("user", "fix the build #ci")],
            },
            None,
        ),
        chat(
            "2" * 16,
            1_100,
            2_000,
            (10, 5),
            {"type": "tool_call", "id": "call_1", "name": "run", "arguments": {"cmd": "make"}},
        ),
        span(
            "execute_tool run",
            "3" * 16,
            2_100,
            3_000,
            {
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "run",
                "gen_ai.tool.call.id": "call_1",
                "gen_ai.tool.call.arguments": '{"cmd": "make"}',
                "gen_ai.tool.call.result": "built",
            },
            turn,
        ),
        span("GET /x", "4" * 16, 3_100, 3_200, {"http.request.method": "GET"}, turn),
        chat("5" * 16, 3_300, 8_000, (20, 5), {"type": "text", "content": "fixed"}),
    ]


def antigravity_trace() -> list[ReceivedSpan]:
    """The Antigravity SDK's shape: usage on the agent span, no model-call spans."""
    session, turn = "a1" * 8, "b1" * 8
    tool = {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": "read_file"}
    return [
        make_span("antigravity.session", trace=TRACE, span=session, start_ms=1_000, end_ms=9_000),
        make_span(
            "invoke_agent",
            trace=TRACE,
            span=turn,
            parent=session,
            start_ms=1_100,
            end_ms=8_000,
            attrs={
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.usage.input_tokens": 100,
                "gen_ai.usage.output_tokens": 20,
                "gen_ai.input.messages": [text_message("user", "read both")],
                "gen_ai.output.messages": [text_message("assistant", "one was missing")],
            },
        ),
        make_span(
            "execute_tool read_file",
            trace=TRACE,
            span="c1" * 8,
            parent=turn,
            start_ms=2_000,
            end_ms=3_000,
            attrs=tool,
        ),
        make_span(
            "execute_tool read_file",
            trace=TRACE,
            span="c2" * 8,
            parent=turn,
            start_ms=4_000,
            end_ms=5_000,
            attrs=tool,
            error="no such file",
        ),
    ]
