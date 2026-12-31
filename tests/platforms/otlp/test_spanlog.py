from __future__ import annotations

import dataclasses

import pytest

from thirdeye.paths import received_root, received_trace_dir
from thirdeye.platforms.otlp.constants import LOG_RETENTION_MS
from thirdeye.platforms.otlp.spanlog import (
    TraceState,
    append_spans,
    log_extent,
    read_spans,
    read_state,
    sweep,
    trace_ids,
    trace_lock,
    write_state,
)

from .conftest import make_span


def test_append_then_read(tmp_path):
    a = make_span("a", span="1" * 16, start_ms=20)
    b = make_span("b", span="2" * 16, start_ms=10)
    assert append_spans(tmp_path, [a, b], received_ms=500) == {"a" * 32}
    assert [s.name for s in read_spans(tmp_path, "a" * 32)] == ["b", "a"]
    assert read_state(tmp_path, "a" * 32).last_received_ms == 500


def test_duplicate_span_id_last_wins(tmp_path):
    append_spans(tmp_path, [make_span("old", span="1" * 16)], received_ms=1)
    append_spans(tmp_path, [make_span("new", span="1" * 16)], received_ms=2)
    assert [s.name for s in read_spans(tmp_path, "a" * 32)] == ["new"]


def test_torn_final_entry_is_ignored(tmp_path):
    append_spans(tmp_path, [make_span("ok", span="1" * 16)], received_ms=1)
    with (received_trace_dir(tmp_path, "a" * 32) / "spans.alog").open("ab") as f:
        f.write(b"\x00\x00\x00\x00\x00\x00\x10\x00partial")
    assert [s.name for s in read_spans(tmp_path, "a" * 32)] == ["ok"]


@pytest.mark.parametrize("torn", [b"\x00\x00\x00", b"\x00\x00\x00\x00\x00\x00\x10\x00partial" * 2])
def test_append_after_a_torn_entry_is_readable(tmp_path, torn):
    append_spans(tmp_path, [make_span("ok", span="1" * 16)], received_ms=1)
    with (received_trace_dir(tmp_path, "a" * 32) / "spans.alog").open("ab") as f:
        f.write(torn)
    append_spans(tmp_path, [make_span("later", span="2" * 16)], received_ms=2)
    assert [s.name for s in read_spans(tmp_path, "a" * 32)] == ["ok", "later"]


def test_unreadable_entry_is_skipped(tmp_path):
    append_spans(tmp_path, [make_span("ok", span="1" * 16)], received_ms=1)
    with (received_trace_dir(tmp_path, "a" * 32) / "spans.alog").open("ab") as f:
        f.write(bytes(16))  # zero-filled tail: a complete entry with no span in it
    append_spans(tmp_path, [make_span("later", span="2" * 16)], received_ms=2)
    assert [s.name for s in read_spans(tmp_path, "a" * 32)] == ["ok", "later"]


def test_unknown_trace_reads_as_empty_and_creates_nothing(tmp_path):
    assert read_spans(tmp_path, "a" * 32) == []
    assert read_state(tmp_path, "a" * 32) == TraceState()
    assert trace_ids(tmp_path) == []
    assert not received_root(tmp_path).exists()


def test_append_keeps_the_other_state_fields(tmp_path):
    with trace_lock(tmp_path, "a" * 32):
        write_state(tmp_path, "a" * 32, TraceState(1, ["t1"], 7, True))
    append_spans(tmp_path, [make_span("x", span="1" * 16)], received_ms=9)
    assert read_state(tmp_path, "a" * 32) == TraceState(9, ["t1"], 7, True)


def test_log_extent_counts_complete_entries(tmp_path):
    trace = "a" * 32
    assert log_extent(tmp_path, trace) == (0, 0)
    append_spans(tmp_path, [make_span("a", span="1" * 16)], received_ms=5)
    append_spans(tmp_path, [make_span("b", span="2" * 16)], received_ms=8)
    with (received_trace_dir(tmp_path, trace) / "spans.alog").open("ab") as f:
        f.write(b"\x00" * 7)
    assert log_extent(tmp_path, trace) == (2, 8)
    assert [s.name for s in read_spans(tmp_path, trace, entries=1)] == ["a"]


def test_state_without_newer_fields_or_with_unknown_ones_is_read(tmp_path):
    append_spans(tmp_path, [make_span("a", span="1" * 16)], received_ms=5)
    path = received_trace_dir(tmp_path, "a" * 32) / "state.json"
    path.write_text('{"last_received_ms": 5, "closed": true, "from_later": 1}', encoding="utf-8")
    assert read_state(tmp_path, "a" * 32) == TraceState(last_received_ms=5, closed=True)


@pytest.mark.parametrize(
    "content", [b"", b"{", b"\xff\xfe", b"[]", b'{"written_turn_ids": null}', b'{"closed": 1}']
)
def test_invalid_state_reads_as_new(tmp_path, content):
    trace = "a" * 32
    append_spans(tmp_path, [make_span("a", span="1" * 16)], received_ms=5)
    (received_trace_dir(tmp_path, trace) / "state.json").write_bytes(content)
    assert read_state(tmp_path, trace) == TraceState()
    assert sweep(tmp_path, now_ms=1) == 0
    append_spans(tmp_path, [make_span("b", span="2" * 16)], received_ms=9)
    assert read_state(tmp_path, trace) == TraceState(last_received_ms=9)


def test_state_read_error_keeps_the_state_and_the_appended_span(tmp_path, monkeypatch):
    trace = "a" * 32
    append_spans(tmp_path, [make_span("a", span="1" * 16)], received_ms=5)
    with trace_lock(tmp_path, trace):
        write_state(tmp_path, trace, TraceState(5, ["t1"], 7, True, 1))

    def fail(*_args, **_kwargs):
        raise PermissionError("in use")

    with monkeypatch.context() as patch:
        patch.setattr("thirdeye._compat.fsops.read_text", fail)
        with pytest.raises(PermissionError):
            append_spans(tmp_path, [make_span("b", span="2" * 16)], received_ms=8)
    assert log_extent(tmp_path, trace) == (2, 8)
    assert read_state(tmp_path, trace) == TraceState(5, ["t1"], 7, True, 1)
    append_spans(tmp_path, [make_span("b", span="2" * 16)], received_ms=9)
    assert read_state(tmp_path, trace) == TraceState(9, ["t1"], 7, True, 1)
    assert [s.name for s in read_spans(tmp_path, trace)] == ["a", "b"]


def test_spans_are_split_by_trace(tmp_path):
    touched = append_spans(
        tmp_path,
        [
            make_span("x", trace="a" * 32, span="1" * 16),
            make_span("y", trace="b" * 32, span="2" * 16),
        ],
        received_ms=1,
    )
    assert touched == {"a" * 32, "b" * 32}
    assert sorted(trace_ids(tmp_path)) == ["a" * 32, "b" * 32]


def _three_traces(tmp_path):
    for trace, written in (("a" * 32, 0), ("b" * 32, None), ("c" * 32, LOG_RETENTION_MS)):
        append_spans(tmp_path, [make_span("x", trace=trace, span="1" * 16)], received_ms=1)
        write_state(tmp_path, trace, TraceState(last_received_ms=0, last_written_ms=written))


def test_sweep_removes_only_old_written_traces(tmp_path):
    _three_traces(tmp_path)
    assert sweep(tmp_path, now_ms=LOG_RETENTION_MS + 1) == 1
    assert sorted(trace_ids(tmp_path)) == ["b" * 32, "c" * 32]


@pytest.mark.parametrize(("closed", "removed"), [(False, 0), (True, 1)])
def test_sweep_keeps_an_open_trace_that_received_spans_since(tmp_path, closed, removed):
    append_spans(tmp_path, [make_span("x", span="1" * 16)], received_ms=1)
    state = TraceState(last_received_ms=5, last_written_ms=0, closed=closed)
    write_state(tmp_path, "a" * 32, state)
    assert sweep(tmp_path, now_ms=LOG_RETENTION_MS + 1) == removed


def test_sweep_finishes_a_removal_left_half_done(tmp_path):
    # What Windows leaves behind when the lock file is still open elsewhere.
    with trace_lock(tmp_path, "a" * 32):
        pass
    assert sweep(tmp_path, now_ms=0) == 0
    assert trace_ids(tmp_path) == []


@pytest.mark.parametrize("trace_id", ["../etc", "a" * 31, "g" * 32, "a" * 32 + "\n"])
def test_bad_trace_id_is_refused(tmp_path, trace_id):
    with pytest.raises(ValueError):
        read_spans(tmp_path, trace_id)


def test_bad_trace_id_stops_the_append_before_anything_is_written(tmp_path):
    good = make_span("x", span="1" * 16)
    bad = dataclasses.replace(good, trace_id="../etc")
    with pytest.raises(ValueError):
        append_spans(tmp_path, [good, bad], received_ms=1)
    assert not received_root(tmp_path).exists()
