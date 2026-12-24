from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta, timezone

import pytest

from thirdeye import otel_export
from thirdeye.config import LOGFIRE, Config, LogfireSettings
from thirdeye.platforms.claude import cloud_records
from thirdeye.platforms.claude.cloud_records import (
    CHUNK_CHARS,
    Fetched,
    LogfireTransport,
    RawRecord,
    join_records,
    split_record,
)


@pytest.fixture(autouse=True)
def _fresh_export_state(monkeypatch):
    """`_get_instance` caches per process; other tests may have filled it."""
    monkeypatch.setattr(
        otel_export, "_state", {"attempted": False, "instance": None, "id_generator": None}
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


def test_logfire_fetch_without_read_token_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    with pytest.raises(RuntimeError, match="read token"):
        LogfireTransport(Config.load()).fetch(after=datetime.now(UTC))


def test_logfire_send_without_instance_raises(tmp_path, monkeypatch):
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))  # Logfire disabled -> no instance
    with pytest.raises(RuntimeError):
        LogfireTransport(Config.load()).send(
            split_record(kind="meta", session_id="s", source="src", seq=0, payload={})
        )


class _FakeInstance:
    def __init__(self, flushed=True):
        self.flushed = flushed
        self.logged = []
        self.timeouts = []

    def info(self, message, **attributes):
        self.logged.append((message, attributes))

    def force_flush(self, timeout_millis):
        self.timeouts.append(timeout_millis)
        return self.flushed


def _use_instance(monkeypatch, instance):
    asked = []

    def get_instance(config, platform):
        asked.append((otel_export._destination.get(), platform))
        return instance

    monkeypatch.setattr(otel_export, "_get_instance", get_instance)
    return asked


def test_logfire_send_logs_each_record_then_flushes_once(tmp_path, monkeypatch):
    instance = _FakeInstance()
    asked = _use_instance(monkeypatch, instance)
    records = split_record(
        kind="event", session_id="s", source="src", seq=0, payload={"text": "x" * 150_000}
    )
    token = otel_export._destination.set("otel:other")
    try:
        LogfireTransport(Config(root=tmp_path), timeout_s=1.5).send(records)
        assert otel_export._destination.get() == "otel:other"
    finally:
        otel_export._destination.reset(token)
    assert asked == [(LOGFIRE, "claude")]
    assert instance.logged == [("thirdeye raw", r.attributes()) for r in records]
    assert instance.timeouts == [1500]


def test_logfire_send_raises_when_flush_fails(tmp_path, monkeypatch):
    _use_instance(monkeypatch, _FakeInstance(flushed=False))
    with pytest.raises(RuntimeError, match="flush"):
        LogfireTransport(Config(root=tmp_path)).send([_one()])


def _fake_query_client(monkeypatch, rows):
    calls = {}

    class FakeClient:
        def __init__(self, *, read_token):
            calls["read_token"] = read_token

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            calls["closed"] = True

        def query_json_rows(self, sql, *, min_timestamp, limit):
            calls.update(sql=sql, min_timestamp=min_timestamp, limit=limit)
            return {"columns": [], "rows": rows}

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
        " ORDER BY start_timestamp"
    )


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
