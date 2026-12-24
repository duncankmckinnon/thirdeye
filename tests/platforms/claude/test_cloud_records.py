from __future__ import annotations

import itertools
import json
import re
from dataclasses import replace
from datetime import UTC, datetime, timedelta, timezone

import pytest
import requests
from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import (
    ExportLogsServiceRequest,
    ExportLogsServiceResponse,
)

from thirdeye.config import Config, LogfireSettings
from thirdeye.platforms.claude import cloud_records
from thirdeye.platforms.claude.cloud_records import (
    CHUNK_CHARS,
    Fetched,
    LogfireTransport,
    RawRecord,
    join_records,
    split_record,
)


def _one(**overrides):
    args = {"kind": "event", "session_id": "s", "source": "src", "seq": 0, "payload": {}}
    [record] = split_record(**{**args, **overrides})
    return record


def test_small_payload_is_one_record():
    [r] = split_record(
        kind="event",
        session_id="s",
        source="src",
        seq=3,
        payload={"a": 1},
        t="tool_call",
        ts="2026-01-01T00:00:00.000Z",
    )
    assert (r.part, r.parts, r.seq, r.t) == (0, 1, 3, "tool_call")
    assert join_records([r]) == {"a": 1}


def test_large_payload_round_trips_through_chunks():
    payload = {"text": "é" * 150_000}
    records = split_record(kind="event", session_id="s", source="src", seq=0, payload=payload)
    assert len(records) == 3 and all(len(r.body) <= CHUNK_CHARS for r in records)
    assert join_records(reversed(records)) == payload


def test_join_requires_every_part():
    records = split_record(
        kind="event", session_id="s", source="src", seq=0, payload={"text": "x" * 150_000}
    )
    assert join_records(records[:2]) is None
    assert join_records(records + records[:1]) == {"text": "x" * 150_000}  # duplicates tolerated


def test_join_rejects_conflicting_or_mismatched_parts():
    assert join_records([]) is None
    assert join_records([_one(payload=1), _one(payload=2)]) is None
    assert join_records([_one(seq=0), _one(seq=1)]) is None


def test_attributes_round_trip_and_reject_malformed():
    [r] = split_record(kind="usage", session_id="s", source="src", seq=1, payload=[1], owner="dm")
    attrs = r.attributes()
    assert attrs["thirdeye.raw.owner"] == "dm" and attrs["thirdeye.raw.platform"] == "claude"
    assert RawRecord.from_attributes(attrs) == r
    assert RawRecord.from_attributes({"thirdeye.raw.kind": "event"}) is None
    assert RawRecord.from_attributes({**attrs, "thirdeye.raw.seq": "x"}) is None
    assert RawRecord.from_attributes({**attrs, "thirdeye.raw.kind": "other"}) is None
    assert RawRecord.from_attributes({**attrs, "thirdeye.raw.part": 1}) is None


def test_attributes_carry_the_format_version():
    record = _one()
    attrs = record.attributes()
    assert attrs["thirdeye.raw.v"] == 1
    unversioned = {k: v for k, v in attrs.items() if k != "thirdeye.raw.v"}
    assert RawRecord.from_attributes(unversioned) == record
    for version in (2, 0, "1", True):
        assert RawRecord.from_attributes({**attrs, "thirdeye.raw.v": version}) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"parts": 0},
        {"parts": -1},
        {"part": -1},
        {"part": 1},
        {"part": 2},
        {"seq": -1},
    ],
)
def test_from_attributes_rejects_impossible_numbers(overrides):
    attrs = _one().attributes()
    bad = {f"thirdeye.raw.{key}": value for key, value in overrides.items()}
    assert RawRecord.from_attributes({**attrs, **bad}) is None


def test_join_does_not_trust_a_huge_part_count():
    assert join_records([replace(_one(), parts=10**15)]) is None


def test_logfire_fetch_without_read_token_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="read token"):
        LogfireTransport(Config.load()).fetch(after=datetime.now(UTC))


def _response(status=200, content=b"", content_type="application/x-protobuf"):
    response = requests.Response()
    response.status_code = status
    response.headers["Content-Type"] = content_type
    response._content = content
    return response


def _fake_http(monkeypatch, *outcomes):
    """Replace the HTTP layer. Each post takes the next outcome, then succeeds."""
    posts = []
    queued = list(outcomes)

    def post(session, url, *, data, headers, timeout, allow_redirects):
        posts.append(
            {
                "url": url,
                "headers": headers,
                "timeout": timeout,
                "allow_redirects": allow_redirects,
                "request": ExportLogsServiceRequest.FromString(data),
            }
        )
        outcome = queued.pop(0) if queued else _response()
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(requests.Session, "post", post)
    return posts


def _sending_transport(tmp_path, *, token="write-token", enabled=True, **kwargs):
    settings = LogfireSettings(enabled=enabled, token=token)
    return LogfireTransport(Config(root=tmp_path, logfire=settings), **kwargs)


def _log_records(post):
    [resource_logs] = post["request"].resource_logs
    [scope_logs] = resource_logs.scope_logs
    return scope_logs.log_records


def _value(any_value):
    return getattr(any_value, any_value.WhichOneof("value"))


def _attributes(key_values):
    return {item.key: _value(item.value) for item in key_values}


def _records(count, payload=None):
    return [_one(seq=seq, payload={} if payload is None else payload) for seq in range(count)]


def test_logfire_send_posts_otlp_logs(tmp_path, monkeypatch):
    posts = _fake_http(monkeypatch)
    records = split_record(
        kind="event",
        session_id="s",
        source="src",
        seq=4,
        payload={"text": "é" * 90_000},
        t="tool_call",
        owner="dm",
    )
    before = datetime.now(UTC).timestamp()

    _sending_transport(tmp_path, base_url="http://logfire.test/", timeout_s=2.0).send(records)

    [post] = posts
    assert post["url"] == "http://logfire.test/v1/logs"
    assert post["headers"]["Authorization"] == "write-token"
    assert post["headers"]["Content-Type"] == "application/x-protobuf"
    assert post["allow_redirects"] is False
    assert 0 < post["timeout"] <= 2.0
    resource = post["request"].resource_logs[0].resource
    assert _attributes(resource.attributes) == {"service.name": "claude"}
    logs = _log_records(post)
    assert [_attributes(log.attributes) for log in logs] == [r.attributes() for r in records]
    for log in logs:
        assert log.body.string_value == "thirdeye raw"
        assert (log.severity_number, log.severity_text) == (9, "info")
        assert before - 1 <= log.time_unix_nano / 1e9 <= datetime.now(UTC).timestamp() + 1


@pytest.mark.parametrize(
    ("token", "url"),
    [
        ("pylf_v1_us_abc", "https://logfire-us.pydantic.dev/v1/logs"),
        ("pylf_v1_eu_abc", "https://logfire-eu.pydantic.dev/v1/logs"),
    ],
)
def test_logfire_send_uses_the_region_of_the_token(tmp_path, monkeypatch, token, url):
    # Endpoints named in the agent's shell describe someone else's telemetry.
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://project.test")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT", "http://project.test/v1/logs")
    posts = _fake_http(monkeypatch)
    _sending_transport(tmp_path, token=token).send([_one()])
    assert [post["url"] for post in posts] == [url]


def test_logfire_send_batches_in_order(tmp_path, monkeypatch):
    posts = _fake_http(monkeypatch)
    _sending_transport(tmp_path).send(_records(450))
    assert [len(_log_records(post)) for post in posts] == [200, 200, 50]
    seqs = [
        _attributes(log.attributes)["thirdeye.raw.seq"]
        for post in posts
        for log in _log_records(post)
    ]
    assert seqs == list(range(450))


def test_logfire_send_limits_the_body_size_of_a_batch(tmp_path, monkeypatch):
    posts = _fake_http(monkeypatch)
    # Each body is just under 120,000 bytes, so 33 fit in 4,000,000.
    _sending_transport(tmp_path).send(_records(70, payload="é" * 59_998))
    assert [len(_log_records(post)) for post in posts] == [33, 33, 4]


@pytest.mark.parametrize(
    ("outcome", "match"),
    [
        (_response(500, b"boom", "text/plain"), "HTTP 500.*boom"),
        (_response(401, content_type="text/plain"), "HTTP 401"),
        (_response(307), "HTTP 307"),
        (requests.ConnectionError("secret url"), "ConnectionError"),
        (requests.Timeout("secret url"), "Timeout"),
        (
            _response(
                content=ExportLogsServiceResponse(
                    partial_success={"rejected_log_records": 3, "error_message": "too old"}
                ).SerializeToString()
            ),
            "rejected 3 log records: too old",
        ),
    ],
)
def test_logfire_send_raises_and_stops_on_failure(tmp_path, monkeypatch, outcome, match):
    posts = _fake_http(monkeypatch, outcome)
    with pytest.raises(RuntimeError, match=match) as caught:
        _sending_transport(tmp_path).send(_records(450))
    assert len(posts) == 1
    assert "secret url" not in str(caught.value) and "write-token" not in str(caught.value)


def test_logfire_send_raises_when_a_later_batch_fails(tmp_path, monkeypatch):
    posts = _fake_http(monkeypatch, _response(), _response(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        _sending_transport(tmp_path).send(_records(450))
    assert len(posts) == 2


def test_logfire_send_gives_every_request_the_whole_timeout(tmp_path, monkeypatch):
    posts = _fake_http(monkeypatch)
    # However long earlier batches took, later ones are still sent.
    monkeypatch.setattr(cloud_records.time, "monotonic", itertools.count(step=100).__next__)
    _sending_transport(tmp_path, timeout_s=3.0).send(_records(450))
    assert [post["timeout"] for post in posts] == [3.0, 3.0, 3.0]


def test_logfire_send_carries_lone_surrogates(tmp_path, monkeypatch):
    posts = _fake_http(monkeypatch)
    # A tool output cut inside an emoji.
    payload = json.loads(r'{"o":"a\ud83d","long":"' + "é" * 70_000 + r'"}')
    records = split_record(
        kind="event",
        session_id="s\ud83d",
        source="src\ud83d",
        seq=0,
        payload=payload,
        t="t\ud83d",
        ts="ts\ud83d",
        owner="dm\udcff",
    )

    _sending_transport(tmp_path).send(records)

    [post] = posts
    arrived = [RawRecord.from_attributes(_attributes(log.attributes)) for log in _log_records(post)]
    assert arrived == records
    assert join_records(arrived) == payload
    first = arrived[0]
    assert (first.session_id, first.source, first.t, first.ts, first.owner) == (
        "s?",
        "src?",
        "t?",
        "ts?",
        "dm?",
    )


@pytest.mark.parametrize(
    "settings", [{"enabled": False}, {"token": None}], ids=["disabled", "no-token"]
)
def test_logfire_send_without_export_settings_raises(tmp_path, monkeypatch, settings):
    posts = _fake_http(monkeypatch)
    with pytest.raises(RuntimeError, match="not enabled"):
        _sending_transport(tmp_path, **settings).send([_one()])
    assert posts == []


def _fake_query_client(monkeypatch, rows):
    calls = {"queries": []}

    class FakeClient:
        def __init__(self, *, read_token):
            calls["read_token"] = read_token

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls["closed"] = True

        def query_json_rows(self, sql, *, min_timestamp, max_timestamp, limit):
            calls.update(sql=sql, min_timestamp=min_timestamp, limit=limit)
            calls.setdefault("max_timestamps", []).append(max_timestamp)
            calls["queries"].append(sql)
            page, offset = map(int, re.search(r"LIMIT (\d+) OFFSET (\d+)$", sql).groups())
            assert page == limit
            return {"columns": [], "rows": rows[offset : offset + page]}

    monkeypatch.setattr(cloud_records, "LogfireQueryClient", FakeClient)
    return calls


def _reading_transport(tmp_path):
    config = Config(root=tmp_path, logfire=LogfireSettings(read_token="read-token"))
    return LogfireTransport(config)


def test_logfire_fetch_parses_rows_and_drops_bad_ones(tmp_path, monkeypatch):
    first, second = _one(seq=1), _one(seq=2)
    calls = _fake_query_client(
        monkeypatch,
        [
            {"start_timestamp": "2026-01-01T00:00:00.000001Z", "attributes": first.attributes()},
            {
                "start_timestamp": "2026-01-01T02:00:01+02:00",
                "attributes": json.dumps(second.attributes()),
            },
            {"start_timestamp": "2026-01-01T00:00:02Z", "attributes": "not json"},
            {"start_timestamp": "2026-01-01T00:00:03Z", "attributes": "[1]"},
            {"start_timestamp": "2026-01-01T00:00:04Z", "attributes": None},
            {"start_timestamp": "yesterday", "attributes": first.attributes()},
        ],
    )
    after = datetime(2026, 1, 1, tzinfo=UTC)

    fetched = _reading_transport(tmp_path).fetch(after=after, limit=7)

    assert fetched == [
        Fetched(first, datetime(2026, 1, 1, 0, 0, 0, 1, tzinfo=UTC)),
        Fetched(second, datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC)),
    ]
    assert all(f.received_at.utcoffset() == timedelta(0) for f in fetched)
    assert calls["read_token"] == "read-token" and calls["closed"]
    assert (calls["min_timestamp"], calls["limit"]) == (after, 7)
    assert calls["sql"] == (
        "SELECT start_timestamp, attributes FROM records"
        " WHERE attributes->>'thirdeye.raw.platform' = 'claude'"
        " ORDER BY start_timestamp, attributes->>'thirdeye.raw.session_id',"
        " attributes->>'thirdeye.raw.source', attributes->>'thirdeye.raw.kind',"
        " attributes->>'thirdeye.raw.seq', attributes->>'thirdeye.raw.part'"
        " LIMIT 7 OFFSET 0"
    )


def _logged(tmp_path):
    log = tmp_path / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_logfire_fetch_logs_dropped_rows_once_per_fetch(tmp_path, monkeypatch, capsys):
    rows = _rows(9)
    rows[0] = {"start_timestamp": "yesterday", "attributes": {"note": "private content"}}
    rows[5]["attributes"] = "private content"
    for row in (rows[2], rows[3], rows[8]):
        # A newer format may change any other field.
        row["attributes"] = {"thirdeye.raw.v": 2, "thirdeye.raw.body": "private content"}
    _fake_query_client(monkeypatch, rows)

    fetched = _reading_transport(tmp_path).fetch(after=datetime(2026, 1, 1, tzinfo=UTC), limit=4)

    assert [f.record.seq for f in fetched] == [1, 4, 6, 7]
    entries = {entry["phase"]: entry for entry in _logged(tmp_path)}
    assert len(_logged(tmp_path)) == 2
    assert "2 " in entries["claude_cloud_fetch"]["message"]
    assert "3 " in entries["claude_cloud_fetch_version"]["message"]
    assert "upgrade" in entries["claude_cloud_fetch_version"]["message"]
    assert "private content" not in json.dumps(entries)
    assert capsys.readouterr() == ("", "")


def test_logfire_fetch_logs_nothing_when_every_row_parses(tmp_path, monkeypatch):
    _fake_query_client(monkeypatch, _rows(3))
    _reading_transport(tmp_path).fetch(after=datetime(2026, 1, 1, tzinfo=UTC))
    assert _logged(tmp_path) == []


def test_logfire_fetch_reads_a_naive_timestamp_as_utc(tmp_path, monkeypatch):
    _fake_query_client(
        monkeypatch,
        [{"start_timestamp": "2026-01-01T00:00:00", "attributes": _one().attributes()}],
    )
    zone = timezone(timedelta(hours=5))
    [fetched] = _reading_transport(tmp_path).fetch(after=datetime(2026, 1, 1, tzinfo=zone))
    assert fetched.received_at == datetime(2026, 1, 1, tzinfo=UTC)


def test_logfire_fetch_escapes_the_owner_filter(tmp_path, monkeypatch):
    calls = _fake_query_client(monkeypatch, [])
    _reading_transport(tmp_path).fetch(after=datetime.now(UTC), owner="o'neil' OR '1'='1")
    assert (
        " AND attributes->>'thirdeye.raw.owner' = 'o''neil'' OR ''1''=''1' ORDER BY" in calls["sql"]
    )
    assert calls["limit"] == 10_000


def _rows(count):
    """Rows of one send, which all share a timestamp."""
    return [
        {"start_timestamp": "2026-01-01T00:00:00Z", "attributes": _one(seq=seq).attributes()}
        for seq in range(count)
    ]


def test_logfire_fetch_reads_every_page(tmp_path, monkeypatch):
    calls = _fake_query_client(monkeypatch, _rows(10))
    fetched = _reading_transport(tmp_path).fetch(after=datetime(2026, 1, 1, tzinfo=UTC), limit=4)
    assert [f.record.seq for f in fetched] == list(range(10))
    assert [sql.rsplit(" LIMIT ", 1)[1] for sql in calls["queries"]] == [
        "4 OFFSET 0",
        "4 OFFSET 4",
        "4 OFFSET 8",
    ]


def test_logfire_fetch_bounds_every_page(tmp_path, monkeypatch):
    calls = _fake_query_client(monkeypatch, _rows(10))
    after = datetime(2026, 1, 1, tzinfo=UTC)
    before = after + timedelta(hours=1)
    transport = _reading_transport(tmp_path)
    assert len(transport.fetch(after=after, before=before, limit=4)) == 10
    assert calls["max_timestamps"] == [before] * 3
    assert calls["min_timestamp"] == after

    transport.fetch(after=after)
    assert calls["max_timestamps"][3:] == [None]


def test_logfire_fetch_keeps_paging_past_unparseable_rows(tmp_path, monkeypatch):
    rows = _rows(6)
    rows[1] = {"start_timestamp": "yesterday", "attributes": None}
    calls = _fake_query_client(monkeypatch, rows)
    fetched = _reading_transport(tmp_path).fetch(after=datetime(2026, 1, 1, tzinfo=UTC), limit=4)
    assert [f.record.seq for f in fetched] == [0, 2, 3, 4, 5]
    assert len(calls["queries"]) == 2


@pytest.mark.parametrize("limit", [0, 50_000])
def test_logfire_fetch_keeps_the_page_size_in_range(tmp_path, monkeypatch, limit):
    # The query API returns at most 10,000 rows, which must not read as the end.
    calls = _fake_query_client(monkeypatch, _rows(2))
    fetched = _reading_transport(tmp_path).fetch(after=datetime.now(UTC), limit=limit)
    assert len(fetched) == 2
    assert calls["limit"] == (1 if limit == 0 else 10_000)


def test_logfire_fetch_stops_at_its_row_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(cloud_records, "_MAX_FETCH_ROWS", 8)
    _fake_query_client(monkeypatch, _rows(8))
    transport = _reading_transport(tmp_path)
    assert len(transport.fetch(after=datetime.now(UTC), limit=4)) == 8

    _fake_query_client(monkeypatch, _rows(9))
    with pytest.raises(RuntimeError, match="more than 8 rows"):
        transport.fetch(after=datetime.now(UTC), limit=4)
