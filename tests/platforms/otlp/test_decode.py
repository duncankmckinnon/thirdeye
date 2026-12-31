from __future__ import annotations

import gzip
import json

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.proto.trace.v1.trace_pb2 import ResourceSpans

from thirdeye.platforms.otlp.decode import (
    BadBody,
    BodyTooLarge,
    decode_raw,
    decode_request,
    success_response,
)

from .conftest import make_span, otlp_body


def test_protobuf_body_round_trips():
    s = make_span(
        "chat",
        span="b" * 16,
        parent="c" * 16,
        attrs={"gen_ai.operation.name": "chat", "n": 3, "tags": ["x", "y"]},
    )
    [got] = decode_request(otlp_body([s]), "application/x-protobuf", None)
    assert (got.trace_id, got.span_id, got.parent_span_id) == ("a" * 32, "b" * 16, "c" * 16)
    assert got.attributes == {"gen_ai.operation.name": "chat", "n": 3, "tags": ["x", "y"]}
    assert got.resource["service.name"] == "my-sdk-agent" and got.scope_name == "my.sdk"
    assert decode_raw(got.raw) == got


def test_every_value_type_timing_and_events_are_decoded():
    s = make_span(
        "t",
        span="b" * 16,
        start_ms=1_500,
        end_ms=2_500,
        attrs={"f": 1.5, "ok": False, "blob": b"\x01\xff", "map": {"k": [1, {"z": "w"}]}},
        events=[{"name": "gen_ai.choice", "ts_ms": 1_700, "attributes": {"i": 0}}],
    )
    assert (s.name, s.start_ms, s.end_ms, s.error) == ("t", 1_500, 2_500, None)
    assert s.attributes == {"f": 1.5, "ok": False, "blob": "01ff", "map": {"k": [1, {"z": "w"}]}}
    assert s.events == [{"name": "gen_ai.choice", "ts_ms": 1_700, "attributes": {"i": 0}}]


def test_json_ids_match_protobuf_ids():
    s = make_span("chat", span="b" * 16, parent="c" * 16)
    [from_json] = decode_request(otlp_body([s], as_json=True), "application/json", None)
    assert (from_json.trace_id, from_json.span_id, from_json.parent_span_id) == (
        "a" * 32,
        "b" * 16,
        "c" * 16,
    )


def test_json_link_ids_unknown_fields_and_content_type_parameters():
    span = {
        "traceId": "A" * 32,
        "spanId": "b" * 16,
        "name": "linked",
        "somethingNew": 1,
        "links": [{"traceId": "d" * 32, "spanId": "e" * 16}],
    }
    body = json.dumps({"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]}).encode()
    [got] = decode_request(body, "Application/JSON; charset=utf-8", None)
    assert (got.trace_id, got.span_id) == ("a" * 32, "b" * 16)
    [link] = _links(got.raw)
    assert (link.trace_id.hex(), link.span_id.hex()) == ("d" * 32, "e" * 16)


def _links(raw):
    return ResourceSpans.FromString(raw).scope_spans[0].spans[0].links


def test_each_span_keeps_its_own_resource_and_scope():
    first = make_span("one", span="b" * 16, resource={"service.name": "one"}, scope="s1")
    second = make_span("two", span="c" * 16, resource={"service.name": "two"}, scope="s2")
    got = decode_request(otlp_body([first, second]), "application/x-protobuf", None)
    assert got == [first, second]


def test_root_span_has_no_parent():
    [got] = decode_request(
        otlp_body([make_span("root", span="b" * 16)]), "application/x-protobuf", None
    )
    assert got.parent_span_id is None


def test_all_zero_parent_is_no_parent():
    assert make_span("root", span="b" * 16, parent="0" * 16).parent_span_id is None


def test_error_status_is_carried():
    [got] = decode_request(
        otlp_body([make_span("t", span="b" * 16, error="exit code 1")]),
        "application/x-protobuf",
        None,
    )
    assert got.error == "exit code 1"


def test_error_status_without_a_message():
    assert make_span("t", span="b" * 16, error="").error == "error"


def test_gzip_body_is_accepted():
    body = otlp_body([make_span("x", span="b" * 16)], gzip=True)
    assert len(decode_request(body, "application/x-protobuf", "gzip")) == 1


def test_gzip_over_limit_is_rejected_while_inflating(monkeypatch):
    monkeypatch.setattr("thirdeye.platforms.otlp.decode.MAX_BODY_BYTES", 1024)
    bomb = gzip.compress(b"\0" * 1_000_000)
    with pytest.raises(BodyTooLarge):
        decode_request(bomb, "application/x-protobuf", "gzip")


def test_uncompressed_body_over_limit_is_rejected(monkeypatch):
    monkeypatch.setattr("thirdeye.platforms.otlp.decode.MAX_BODY_BYTES", 1024)
    with pytest.raises(BodyTooLarge):
        decode_request(b"\0" * 1025, "application/x-protobuf", None)


@pytest.mark.parametrize(
    "body,ctype",
    [
        (b"\xff\xff\xff", "application/x-protobuf"),
        (b"{not json", "application/json"),
        (b"x", "text/plain"),
        (b"[1]", "application/json"),
        (b'{"resourceSpans": [1]}', "application/json"),
        (
            b'{"resourceSpans": [{"scopeSpans": [{"spans": [{"traceId": "zz"}]}]}]}',
            "application/json",
        ),
        (
            b'{"resourceSpans": [{"scopeSpans": [{"spans": [{"name": "no ids"}]}]}]}',
            "application/json",
        ),
    ],
)
def test_unparseable_body_is_bad(body, ctype):
    with pytest.raises(BadBody):
        decode_request(body, ctype, None)


@pytest.mark.parametrize(
    "body,encoding",
    [
        (b"not gzip", "gzip"),
        (gzip.compress(b"payload")[:-4], "gzip"),
        (gzip.compress(b"") + b"trailing", "gzip"),
        (b"", "br"),
    ],
)
def test_bad_content_encoding_is_bad(body, encoding):
    with pytest.raises(BadBody):
        decode_request(body, "application/x-protobuf", encoding)


def test_success_response_matches_request_encoding():
    assert success_response("application/json") == (b"{}", "application/json")
    body, ctype = success_response("application/x-protobuf")
    assert ctype == "application/x-protobuf"
    assert ExportTraceServiceResponse.FromString(body) == ExportTraceServiceResponse()
