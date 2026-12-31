"""Turn OTLP/HTTP trace request bodies into plain span records."""

from __future__ import annotations

import json
import zlib
from base64 import b64encode
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from google.protobuf import json_format
from google.protobuf.message import DecodeError
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import (
    ExportTraceServiceRequest,
    ExportTraceServiceResponse,
)
from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans, ScopeSpans, Status

from .constants import MAX_BODY_BYTES

_PROTOBUF = "application/x-protobuf"
_JSON = "application/json"
_TRACE_ID_BYTES = 16
_SPAN_ID_BYTES = 8


@dataclass(frozen=True)
class ReceivedSpan:
    """One span together with the resource and scope it was sent under."""

    trace_id: str  # 32 lowercase hex chars
    span_id: str  # 16 lowercase hex chars
    parent_span_id: str | None
    name: str
    start_ms: int
    end_ms: int
    error: str | None
    attributes: dict[str, Any]
    events: list[dict[str, Any]]  # {"name", "ts_ms", "attributes"}
    resource: dict[str, Any]
    scope_name: str
    raw: bytes  # this span alone as a serialized ResourceSpans


class BodyTooLarge(Exception):
    """The request body exceeds ``MAX_BODY_BYTES`` once decompressed."""


class BadBody(Exception):
    """The request body cannot be read as an OTLP trace export."""


def decode_request(
    body: bytes, content_type: str, content_encoding: str | None
) -> list[ReceivedSpan]:
    """Decode an ``ExportTraceServiceRequest`` body into its spans."""
    body = _decompress(body, content_encoding)
    media_type = _media_type(content_type)
    if media_type == _PROTOBUF:
        request = _parse_protobuf(body)
    elif media_type == _JSON:
        request = _parse_json(body)
    else:
        raise BadBody(f"unsupported content type: {content_type!r}")
    return [
        _received(resource_spans, scope_spans, span_index)
        for resource_spans in request.resource_spans
        for scope_spans in resource_spans.scope_spans
        for span_index in range(len(scope_spans.spans))
    ]


def decode_raw(raw: bytes) -> ReceivedSpan:
    """Rebuild a span from ``ReceivedSpan.raw``."""
    try:
        resource_spans = ResourceSpans.FromString(raw)
        return _received(resource_spans, resource_spans.scope_spans[0], 0)
    except (DecodeError, IndexError) as exc:
        raise BadBody(f"not a single-span ResourceSpans: {exc}") from exc


def success_response(content_type: str) -> tuple[bytes, str]:
    """The empty export response, encoded the way the request was."""
    if _media_type(content_type) == _JSON:
        return b"{}", _JSON
    return ExportTraceServiceResponse().SerializeToString(), _PROTOBUF


def _media_type(content_type: str) -> str:
    return content_type.split(";", 1)[0].strip().lower()


def _decompress(body: bytes, content_encoding: str | None) -> bytes:
    encoding = (content_encoding or "identity").strip().lower()
    if encoding == "gzip":
        inflater = zlib.decompressobj(wbits=31)
        try:
            # Capped one byte past the limit, so a bomb is never fully inflated.
            body = inflater.decompress(body, MAX_BODY_BYTES + 1)
        except zlib.error as exc:
            raise BadBody(f"invalid gzip body: {exc}") from exc
        if len(body) <= MAX_BODY_BYTES and (not inflater.eof or inflater.unused_data):
            raise BadBody("truncated gzip body or data after it")
    elif encoding != "identity":
        raise BadBody(f"unsupported content encoding: {content_encoding!r}")
    if len(body) > MAX_BODY_BYTES:
        raise BodyTooLarge(f"body exceeds {MAX_BODY_BYTES} bytes")
    return body


def _parse_protobuf(body: bytes) -> ExportTraceServiceRequest:
    try:
        return ExportTraceServiceRequest.FromString(body)
    except DecodeError as exc:
        raise BadBody(f"invalid protobuf body: {exc}") from exc


def _parse_json(body: bytes) -> ExportTraceServiceRequest:
    try:
        payload = json.loads(body)
        _ids_to_base64(payload)
        return json_format.ParseDict(
            payload, ExportTraceServiceRequest(), ignore_unknown_fields=True
        )
    except (
        AttributeError,
        TypeError,
        ValueError,
        RecursionError,
        json_format.ParseError,
    ) as exc:
        raise BadBody(f"invalid JSON body: {exc}") from exc


def _ids_to_base64(payload: Any) -> None:
    """OTLP/JSON writes ids in hex; protobuf's JSON mapping reads base64."""
    for resource_spans in payload.get("resourceSpans") or []:
        for scope_spans in resource_spans.get("scopeSpans") or []:
            for span in scope_spans.get("spans") or []:
                for node in (span, *(span.get("links") or [])):
                    for key in ("traceId", "spanId", "parentSpanId"):
                        if key in node:
                            node[key] = b64encode(bytes.fromhex(node[key])).decode()


def _received(
    resource_spans: ResourceSpans, scope_spans: ScopeSpans, span_index: int
) -> ReceivedSpan:
    span = scope_spans.spans[span_index]
    if len(span.trace_id) != _TRACE_ID_BYTES or len(span.span_id) != _SPAN_ID_BYTES:
        raise BadBody(f"span {span.name!r} has a missing or malformed trace or span id")

    alone = ResourceSpans(resource=resource_spans.resource, schema_url=resource_spans.schema_url)
    alone.scope_spans.add(scope=scope_spans.scope, schema_url=scope_spans.schema_url, spans=[span])

    error = None
    if span.status.code == Status.STATUS_CODE_ERROR:
        error = span.status.message or "error"

    return ReceivedSpan(
        trace_id=span.trace_id.hex(),
        span_id=span.span_id.hex(),
        parent_span_id=span.parent_span_id.hex() if any(span.parent_span_id) else None,
        name=span.name,
        start_ms=_ms(span.start_time_unix_nano),
        end_ms=_ms(span.end_time_unix_nano),
        error=error,
        attributes=_attributes(span.attributes),
        events=[
            {
                "name": event.name,
                "ts_ms": _ms(event.time_unix_nano),
                "attributes": _attributes(event.attributes),
            }
            for event in span.events
        ],
        resource=_attributes(resource_spans.resource.attributes),
        scope_name=scope_spans.scope.name,
        raw=alone.SerializeToString(),
    )


def _ms(unix_nano: int) -> int:
    return unix_nano // 1_000_000


def _attributes(pairs: Iterable[KeyValue]) -> dict[str, Any]:
    return {pair.key: _value(pair.value) for pair in pairs}


def _value(value: AnyValue) -> Any:
    kind = value.WhichOneof("value")
    if kind is None:
        return None
    if kind == "array_value":
        return [_value(item) for item in value.array_value.values]
    if kind == "kvlist_value":
        return _attributes(value.kvlist_value.values)
    if kind == "bytes_value":
        return value.bytes_value.hex()
    return getattr(value, kind)
