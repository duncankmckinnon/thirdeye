"""Synthetic OTLP span builders shared by the receiver tests."""

from __future__ import annotations

import gzip as gzip_module
import json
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
