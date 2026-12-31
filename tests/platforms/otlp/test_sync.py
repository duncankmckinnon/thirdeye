from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from thirdeye.config import Config, LogfireSettings
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, received_trace_dir, session_dir, usage_log_path
from thirdeye.platforms.otlp import spanlog, sync
from thirdeye.platforms.otlp.constants import LOG_RETENTION_MS
from thirdeye.platforms.otlp.decode import ReceivedSpan
from thirdeye.platforms.otlp.spanlog import append_spans, read_state
from thirdeye.platforms.otlp.sync import sync_due, sync_trace
from thirdeye.platforms.snapshot import now_ms
from thirdeye.platforms.snapshot_store import ABANDONED_AFTER_MS, ExportMode
from thirdeye.reader import SessionReader
from thirdeye.tags import TagStore
from thirdeye.usage.read import iter_calls

from .conftest import TRACE, genai_trace, make_span, text_message, wrapped_agent_trace

AGENT = "my-sdk-agent"
TURN_ID = "1" * 16
MINUTE_MS = 60 * 1000


def _config(tmp_path: Path, *, logfire: bool = False) -> Config:
    return Config(
        root=tmp_path / "store",
        logfire=LogfireSettings(enabled=logfire, token="test" if logfire else None),
    )


def _events(config: Config, platform: str, sid: str) -> list[dict[str, Any]]:
    return list(SessionReader(session_dir(config.root, platform, sid)).iter_events())


def _types(config: Config, platform: str, sid: str) -> list[str]:
    return [event["t"] for event in _events(config, platform, sid)]


def _extra(config: Config, platform: str, sid: str) -> dict[str, Any]:
    meta = read_meta(meta_path(session_dir(config.root, platform, sid)))
    assert meta is not None
    return meta.extra


def _turn_span() -> list[ReceivedSpan]:
    return [span for span in genai_trace() if span.span_id == TURN_ID]


def _children() -> list[ReceivedSpan]:
    return [span for span in genai_trace() if span.span_id != TURN_ID]


def _agent_span(
    *,
    trace: str = TRACE,
    span: str = TURN_ID,
    parent: str | None = None,
    end_ms: int = 9_000,
    service: str = AGENT,
    conversation: str = "conv-1",
) -> ReceivedSpan:
    return make_span(
        "invoke_agent helper",
        trace=trace,
        span=span,
        parent=parent,
        start_ms=end_ms - 1_000,
        end_ms=end_ms,
        resource={"service.name": service},
        attrs={
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.conversation.id": conversation,
            "gen_ai.input.messages": [text_message("user", "again")],
            "gen_ai.output.messages": [text_message("assistant", "done")],
        },
    )


@pytest.fixture
def exported(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, ...]]:
    calls: list[tuple[Any, ...]] = []
    monkeypatch.setattr("thirdeye.otel_export.export_turn", lambda *a, **k: calls.append(a))
    return calls


def test_complete_trace_becomes_a_stored_session(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=10) == 6
    assert _types(cfg, AGENT, "conv-1") == [
        "user_message",
        "assistant_step",
        "tool_result",
        "span",
        "assistant_step",
        "assistant_message",
    ]
    extra = _extra(cfg, AGENT, "conv-1")
    assert (extra["trace_ids"], extra["service_name"]) == ([TRACE], AGENT)
    assert "conversation_id" not in extra
    sd = session_dir(cfg.root, AGENT, "conv-1")
    assert sum(row.input_tokens for row in iter_calls(sd)) == 30
    assert "ci" in TagStore(sd).unique_tags()
    state = read_state(cfg.root, TRACE)
    assert (state.written_turn_ids, state.last_written_ms, state.closed) == ([TURN_ID], 10, False)


def test_unsafe_conversation_id_is_kept_in_meta(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, [_agent_span(conversation="user/42")], received_ms=1)
    sync_trace(cfg, TRACE, now_ms=10)
    (sd,) = (cfg.root / "traces" / AGENT).glob("*")
    assert sd.name != "user/42"
    assert _extra(cfg, AGENT, sd.name)["conversation_id"] == "user/42"


def test_nothing_is_written_before_the_turn_span(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, _children(), received_ms=1)
    # Ten minutes of silence is not the end.
    assert sync_trace(cfg, TRACE, now_ms=10 * MINUTE_MS) == 0
    assert not (cfg.root / "traces").exists()


def test_trace_without_an_agent_is_written_once_quiet(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, [make_span("job", trace=TRACE, span="7" * 16)], received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=MINUTE_MS) == 0
    assert sync_trace(cfg, TRACE, now_ms=MINUTE_MS + 1) > 0
    assert _types(cfg, AGENT, TRACE)[-1] == "assistant_message"


def test_turn_waits_for_the_spans_above_it(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    session_span, *rest = wrapped_agent_trace()
    append_spans(cfg.root, rest, received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=10 * MINUTE_MS) == 0
    append_spans(cfg.root, [session_span], received_ms=2)
    assert sync_trace(cfg, TRACE, now_ms=10) > 0
    assert _events(cfg, AGENT, TRACE)[-1]["data"]["response"] == "one was missing"


def test_retried_batch_adds_nothing(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=10) > 0
    append_spans(cfg.root, genai_trace(), received_ms=2)
    assert sync_trace(cfg, TRACE, now_ms=20) == 0
    assert len(list(iter_calls(session_dir(cfg.root, AGENT, "conv-1")))) == 2
    assert read_state(cfg.root, TRACE).last_written_ms == 10


def test_turn_completes_across_restart(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, _children(), received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=5) == 0
    append_spans(cfg.root, _turn_span(), received_ms=6)
    # A new process: nothing held in memory, only the log on disk.
    assert sync_due(Config(root=cfg.root), now_ms=10) > 0
    assert _types(cfg, AGENT, "conv-1")[-1] == "assistant_message"


def test_abandoned_trace_is_closed_after_an_hour(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, _children(), received_ms=0)
    assert sync_due(cfg, now_ms=ABANDONED_AFTER_MS - 1) == 0
    assert sync_due(cfg, now_ms=ABANDONED_AFTER_MS) > 0
    assert _events(cfg, AGENT, TRACE)[-1]["data"]["status"] == "interrupted"
    assert _types(cfg, AGENT, TRACE).count("assistant_message") == 1
    assert read_state(cfg.root, TRACE).closed


def test_turn_span_after_close_writes_nothing(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, _children(), received_ms=0)
    sync_due(cfg, now_ms=ABANDONED_AFTER_MS)
    append_spans(cfg.root, _turn_span(), received_ms=ABANDONED_AFTER_MS + 1)
    assert sync_due(cfg, now_ms=ABANDONED_AFTER_MS + 2) == 0
    assert not session_dir(cfg.root, AGENT, "conv-1").exists()


def test_closed_trace_stays_closed_when_its_state_cannot_be_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, _children(), received_ms=0)
    sync_due(cfg, now_ms=ABANDONED_AFTER_MS)
    append_spans(cfg.root, _turn_span(), received_ms=ABANDONED_AFTER_MS + 1)
    before = read_state(cfg.root, TRACE)

    _fail_once(monkeypatch, spanlog.fsops, "read_text")
    assert sync_due(cfg, now_ms=ABANDONED_AFTER_MS + 2) == 0
    assert "disk trouble" in usage_log_path(cfg.root).read_text("utf-8")
    assert read_state(cfg.root, TRACE) == before
    assert sync_due(cfg, now_ms=ABANDONED_AFTER_MS + 3) == 0
    assert not session_dir(cfg.root, AGENT, "conv-1").exists()


def _forbid_reading_spans(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        raise AssertionError("the spans were read again")

    monkeypatch.setattr("thirdeye.platforms.otlp.spanlog.read_spans", fail)


def test_written_trace_is_not_read_again_once_quiet_for_an_hour(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=0)
    assert sync_due(cfg, now_ms=10) > 0
    before = _events(cfg, AGENT, "conv-1")
    assert sync_due(cfg, now_ms=ABANDONED_AFTER_MS) == 0
    assert _events(cfg, AGENT, "conv-1") == before
    state = read_state(cfg.root, TRACE)
    assert (state.closed, state.written_turn_ids, state.last_written_ms) == (False, [TURN_ID], 10)

    with monkeypatch.context() as patch:
        _forbid_reading_spans(patch)
        assert sync_trace(cfg, TRACE, now_ms=ABANDONED_AFTER_MS + 1) == 0
        assert sync_trace(cfg, TRACE, now_ms=5 * ABANDONED_AFTER_MS) == 0

    late = make_span("GET /late", trace=TRACE, span="8" * 16, parent=TURN_ID)
    append_spans(cfg.root, [late], received_ms=6 * ABANDONED_AFTER_MS)
    assert sync_trace(cfg, TRACE, now_ms=6 * ABANDONED_AFTER_MS + 1) == 1


WRAPPER_ID = "e" * 16
SECOND_ID = "6" * 16


def _wrapper(**attrs: str) -> ReceivedSpan:
    return make_span(
        "session", trace=TRACE, span=WRAPPER_ID, start_ms=500, end_ms=30_000, attrs=attrs
    )


def _wrapped_turn(span: str, *, end_ms: int) -> list[ReceivedSpan]:
    """A turn with one model call, inside a span that ends much later."""
    turn = _agent_span(span=span, end_ms=end_ms, parent=WRAPPER_ID)
    call = make_span(
        "chat model-x",
        trace=TRACE,
        span=span[:8] + "c" * 8,
        parent=span,
        start_ms=end_ms - 900,
        end_ms=end_ms - 100,
        attrs={
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": "model-x",
            "gen_ai.usage.input_tokens": 10,
            "gen_ai.usage.output_tokens": 5,
        },
    )
    return [call, turn]


def _turn_ids(exported: list[tuple[Any, ...]]) -> list[str]:
    return [call[5]["turn_id"] for call in exported]


def _ends(config: Config, sid: str) -> list[str]:
    events = _events(config, AGENT, sid)
    return [event["data"]["turn_id"] for event in events if event["t"] == "assistant_message"]


def test_trace_continues_after_an_hour_of_quiet(
    tmp_path: Path, exported: list[tuple[Any, ...]]
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, _wrapped_turn(TURN_ID, end_ms=9_000), received_ms=0)
    assert sync_due(cfg, now_ms=60 * MINUTE_MS - 1) == 0
    assert sync_due(cfg, now_ms=61 * MINUTE_MS) == 3
    state = read_state(cfg.root, TRACE)
    assert (state.closed, state.abandoned_entries) == (False, None)
    assert _turn_ids(exported) == [TURN_ID]

    append_spans(
        cfg.root,
        [*_wrapped_turn(SECOND_ID, end_ms=20_000), _wrapper()],
        received_ms=62 * MINUTE_MS,
    )
    assert sync_due(cfg, now_ms=62 * MINUTE_MS + 1) == 3
    assert sync_due(cfg, now_ms=200 * MINUTE_MS) == 0
    assert _ends(cfg, "conv-1") == [TURN_ID, SECOND_ID]
    assert _turn_ids(exported) == [TURN_ID, SECOND_ID]
    assert len(list(iter_calls(session_dir(cfg.root, AGENT, "conv-1")))) == 2


def test_each_quiet_hour_writes_the_turns_that_wait(
    tmp_path: Path, exported: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, _wrapped_turn(TURN_ID, end_ms=9_000), received_ms=0)
    sync_due(cfg, now_ms=61 * MINUTE_MS)
    append_spans(cfg.root, _wrapped_turn(SECOND_ID, end_ms=20_000), received_ms=62 * MINUTE_MS)
    # The wrapper is still missing, so the second turn waits as the first did.
    assert sync_due(cfg, now_ms=63 * MINUTE_MS) == 0
    assert sync_due(cfg, now_ms=122 * MINUTE_MS) == 3
    assert _turn_ids(exported) == [TURN_ID, SECOND_ID]
    _forbid_reading_spans(monkeypatch)
    assert sync_trace(cfg, TRACE, now_ms=123 * MINUTE_MS) == 0


@pytest.mark.parametrize("recorded", [True, False])
def test_released_turn_is_not_repeated_inside_an_agent_that_arrives_later(
    tmp_path: Path,
    exported: list[tuple[Any, ...]],
    monkeypatch: pytest.MonkeyPatch,
    recorded: bool,
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, _wrapped_turn(TURN_ID, end_ms=9_000), received_ms=0)
    if recorded:
        sync_trace(cfg, TRACE, now_ms=61 * MINUTE_MS)
    else:
        _fail_once(monkeypatch, sync, "_record")
        with pytest.raises(OSError):
            sync_trace(cfg, TRACE, now_ms=61 * MINUTE_MS)
    outer = {"gen_ai.operation.name": "invoke_agent", "gen_ai.conversation.id": "outer"}
    append_spans(cfg.root, [_wrapper(**outer)], received_ms=62 * MINUTE_MS)
    assert sync_trace(cfg, TRACE, now_ms=62 * MINUTE_MS + 1) > 0
    assert _turn_ids(exported) == [TURN_ID, WRAPPER_ID]
    assert _ends(cfg, "conv-1") == [TURN_ID]
    assert _types(cfg, AGENT, "outer") == ["user_message", "assistant_message"]


def test_release_cut_short_is_finished_by_the_next_pass(
    tmp_path: Path, exported: list[tuple[Any, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, _wrapped_turn(TURN_ID, end_ms=9_000), received_ms=0)
    _fail_once(monkeypatch, sync, "store_session")
    with pytest.raises(OSError):
        sync_trace(cfg, TRACE, now_ms=61 * MINUTE_MS)
    append_spans(cfg.root, _wrapped_turn(SECOND_ID, end_ms=20_000), received_ms=62 * MINUTE_MS)
    assert sync_trace(cfg, TRACE, now_ms=62 * MINUTE_MS + 1) == 3
    assert _turn_ids(exported) == [TURN_ID]


def test_unfinished_turn_after_a_released_one_is_interrupted_and_closes(
    tmp_path: Path, exported: list[tuple[Any, ...]]
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, _wrapped_turn(TURN_ID, end_ms=9_000), received_ms=0)
    sync_due(cfg, now_ms=61 * MINUTE_MS)
    call, turn = _wrapped_turn(SECOND_ID, end_ms=20_000)
    append_spans(cfg.root, [call], received_ms=62 * MINUTE_MS)
    assert sync_due(cfg, now_ms=122 * MINUTE_MS) > 0
    assert read_state(cfg.root, TRACE).closed
    append_spans(cfg.root, [turn, _wrapper()], received_ms=123 * MINUTE_MS)
    assert sync_due(cfg, now_ms=124 * MINUTE_MS) == 0
    assert _turn_ids(exported) == [TURN_ID, f"abandoned:{TRACE}"]


def test_job_written_without_a_missing_agent_keeps_its_spans(
    tmp_path: Path, exported: list[tuple[Any, ...]]
) -> None:
    cfg = _config(tmp_path, logfire=True)
    call, turn = _wrapped_turn(TURN_ID, end_ms=9_000)
    append_spans(cfg.root, [call, _wrapper()], received_ms=0)
    assert sync_due(cfg, now_ms=61 * MINUTE_MS) > 0
    append_spans(cfg.root, [turn], received_ms=62 * MINUTE_MS)
    sync_due(cfg, now_ms=62 * MINUTE_MS + 1)
    # The model call is not stored a second time under the agent's conversation.
    assert not session_dir(cfg.root, AGENT, "conv-1").exists()
    assert len(list(iter_calls(session_dir(cfg.root, AGENT, TRACE)))) == 1
    assert _turn_ids(exported) == [WRAPPER_ID]


def test_waiting_turn_outlives_the_log_retention(tmp_path: Path) -> None:
    cfg, week = _config(tmp_path), LOG_RETENTION_MS
    append_spans(cfg.root, _wrapped_turn(TURN_ID, end_ms=9_000), received_ms=0)
    written = 61 * MINUTE_MS
    sync_due(cfg, now_ms=written)
    second = _wrapped_turn(SECOND_ID, end_ms=20_000)
    append_spans(cfg.root, second, received_ms=written + week - MINUTE_MS)
    assert sync_due(cfg, now_ms=written + week + MINUTE_MS) == 0
    assert sync_due(cfg, now_ms=written + week + 61 * MINUTE_MS) == 3
    assert _ends(cfg, "conv-1") == [TURN_ID, SECOND_ID]


def test_second_trace_joins_the_session(tmp_path: Path) -> None:
    cfg, other = _config(tmp_path), "b" * 32
    append_spans(cfg.root, genai_trace(), received_ms=1)
    append_spans(cfg.root, [_agent_span(trace=other, span="6" * 16, end_ms=20_000)], received_ms=1)
    assert sync_due(cfg, now_ms=10) > 0
    assert _types(cfg, AGENT, "conv-1").count("user_message") == 2
    assert _extra(cfg, AGENT, "conv-1")["trace_ids"] == [TRACE, other]


def test_builtin_named_agent_does_not_touch_adapter_dir(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, [_agent_span(service="claude")], received_ms=1)
    sync_trace(cfg, TRACE, now_ms=10)
    assert session_dir(cfg.root, "claude-otlp", "conv-1").is_dir()
    assert not (cfg.root / "traces" / "claude").exists()


def test_span_received_while_storing_is_not_forgotten(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    store = sync.store_session
    late = make_span("GET /late", trace=TRACE, span="8" * 16, parent=TURN_ID, start_ms=8_500)

    def store_during_append(*args: Any, **kwargs: Any) -> Any:
        # Would never return if the trace were locked while its sessions are stored.
        append_spans(cfg.root, [late], received_ms=7)
        return store(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sync, "store_session", store_during_append)
        assert sync_trace(cfg, TRACE, now_ms=10) == 6
    state = read_state(cfg.root, TRACE)
    assert (state.last_received_ms, state.last_written_ms) == (7, 10)
    assert state.written_turn_ids == [TURN_ID]
    assert sync_trace(cfg, TRACE, now_ms=11) == 1
    assert _events(cfg, AGENT, "conv-1")[-1]["data"]["name"] == "GET /late"


def test_ended_turn_is_exported(tmp_path: Path, exported: list[tuple[Any, ...]]) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, genai_trace(now=True), received_ms=now_ms())
    sync_trace(cfg, TRACE)
    ((_, sd, session_id, platform, _, turn),) = exported
    assert (sd, session_id, platform) == (
        session_dir(cfg.root, AGENT, "conv-1"),
        "conv-1",
        AGENT,
    )
    assert (turn["turn_id"], turn["output_message"]) == (TURN_ID, "fixed")


def test_turn_first_written_an_hour_after_it_ended_is_exported(
    tmp_path: Path, exported: list[tuple[Any, ...]]
) -> None:
    cfg, now = _config(tmp_path, logfire=True), now_ms()
    append_spans(cfg.root, [_agent_span(end_ms=now - 60 * MINUTE_MS)], received_ms=now)
    assert sync_trace(cfg, TRACE, now_ms=now) > 0
    assert len(exported) == 1


def test_turn_is_exported_only_once(tmp_path: Path, exported: list[tuple[Any, ...]]) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    sync_trace(cfg, TRACE, now_ms=10)
    late = make_span("GET /late", trace=TRACE, span="8" * 16, parent=TURN_ID)
    append_spans(cfg.root, [late], received_ms=11)
    assert sync_trace(cfg, TRACE, now_ms=20) == 1
    assert sync_trace(cfg, TRACE, now_ms=30) == 0
    assert len(exported) == 1


@pytest.mark.parametrize(("mode", "count"), [("none", 0), ("recent", 1), ("all", 1)])
def test_export_modes(
    tmp_path: Path, exported: list[tuple[Any, ...]], mode: ExportMode, count: int
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    assert sync_due(cfg, now_ms=10, export=mode) > 0
    assert len(exported) == count


def test_nothing_is_exported_without_a_destination(
    tmp_path: Path, exported: list[tuple[Any, ...]]
) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=10) > 0
    assert exported == []


def test_export_failure_does_not_escape(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("no worker")

    monkeypatch.setattr("thirdeye.otel_export.export_turn", fail)
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    assert sync_trace(cfg, TRACE, now_ms=10) == 6
    (entry,) = map(json.loads, usage_log_path(cfg.root).read_text("utf-8").splitlines())
    assert (entry["platform"], entry["session_id"], entry["message"]) == (
        AGENT,
        "conv-1",
        "no worker",
    )


def test_one_failing_trace_does_not_hold_up_the_rest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg, other = _config(tmp_path), "b" * 32
    append_spans(cfg.root, genai_trace(), received_ms=1)
    append_spans(cfg.root, [_agent_span(trace=other, conversation="conv-2")], received_ms=1)
    store = sync.store_session

    def fail_first(config: Config, platform: str, session: Any, **kwargs: Any) -> Any:
        if session.id == "conv-1":
            raise OSError("disk trouble")
        return store(config, platform, session, **kwargs)

    monkeypatch.setattr(sync, "store_session", fail_first)
    assert sync_due(cfg, now_ms=10) > 0
    assert session_dir(cfg.root, AGENT, "conv-2").is_dir()
    assert read_state(cfg.root, TRACE).written_turn_ids == []
    assert "disk trouble" in usage_log_path(cfg.root).read_text("utf-8")


def _fail_once(monkeypatch: pytest.MonkeyPatch, target: Any, name: str) -> None:
    real, failures = getattr(target, name), [OSError("disk trouble")]

    def run(*args: Any, **kwargs: Any) -> Any:
        if failures:
            raise failures.pop()
        return real(*args, **kwargs)

    monkeypatch.setattr(target, name, run)


@pytest.mark.parametrize("earlier_batch", [False, True])
def test_unrecorded_receive_time_is_not_abandonment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, earlier_batch: bool
) -> None:
    cfg, now = _config(tmp_path), 10 * ABANDONED_AFTER_MS
    first, *rest = _children()
    if earlier_batch:
        append_spans(cfg.root, [first], received_ms=1)
    _fail_once(monkeypatch, spanlog, "write_state")
    with pytest.raises(OSError):
        append_spans(cfg.root, [first, *rest], received_ms=now)
    assert sync_trace(cfg, TRACE, now_ms=now + 10) == 0
    assert not read_state(cfg.root, TRACE).closed
    append_spans(cfg.root, _turn_span(), received_ms=now + 20)
    assert sync_trace(cfg, TRACE, now_ms=now + 30) == 6


@pytest.mark.parametrize("stored", [True, False])
def test_interrupted_close_does_not_store_the_turn_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stored: bool
) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, _children(), received_ms=0)
    _fail_once(monkeypatch, sync, "_record" if stored else "store_session")
    with pytest.raises(OSError):
        sync_trace(cfg, TRACE, now_ms=ABANDONED_AFTER_MS)
    assert not read_state(cfg.root, TRACE).closed
    append_spans(cfg.root, _turn_span(), received_ms=ABANDONED_AFTER_MS)
    added = sync_trace(cfg, TRACE, now_ms=ABANDONED_AFTER_MS + 1)
    assert (added == 0) is stored
    assert _types(cfg, AGENT, TRACE).count("assistant_message") == 1
    assert not session_dir(cfg.root, AGENT, "conv-1").exists()
    state = read_state(cfg.root, TRACE)
    assert (state.closed, state.last_written_ms) == (True, ABANDONED_AFTER_MS + 1)


@pytest.mark.parametrize("now", [10, ABANDONED_AFTER_MS])
def test_failed_session_does_not_lose_the_others(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported: list[tuple[Any, ...]],
    now: int,
) -> None:
    cfg = _config(tmp_path, logfire=True)
    second = _agent_span(span="6" * 16, end_ms=20_000, conversation="conv-2")
    append_spans(cfg.root, [_agent_span(), second], received_ms=0)
    store, failures = sync.store_session, [OSError("disk trouble")]

    def fail_second_once(config: Config, platform: str, session: Any, **kwargs: Any) -> Any:
        if session.id == "conv-2" and failures:
            raise failures.pop()
        return store(config, platform, session, **kwargs)

    monkeypatch.setattr(sync, "store_session", fail_second_once)
    with pytest.raises(OSError, match="disk trouble"):
        sync_trace(cfg, TRACE, now_ms=now)
    assert [call[2] for call in exported] == ["conv-1"]
    state = read_state(cfg.root, TRACE)
    assert (state.written_turn_ids, state.closed) == ([TURN_ID], False)

    assert sync_trace(cfg, TRACE, now_ms=now + 1) > 0
    assert [call[2] for call in exported] == ["conv-1", "conv-2"]
    state = read_state(cfg.root, TRACE)
    assert (state.written_turn_ids, state.closed) == ([TURN_ID, "6" * 16], False)


def test_unrecorded_turn_is_still_exported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exported: list[tuple[Any, ...]]
) -> None:
    cfg = _config(tmp_path, logfire=True)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    _fail_once(monkeypatch, sync, "_record")
    with pytest.raises(OSError):
        sync_trace(cfg, TRACE, now_ms=10)
    assert len(exported) == 1
    assert sync_trace(cfg, TRACE, now_ms=20) == 0
    assert len(exported) == 1
    assert read_state(cfg.root, TRACE).written_turn_ids == [TURN_ID]


def test_sweep_failure_is_logged(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    _fail_once(monkeypatch, spanlog, "sweep")
    assert sync_due(cfg, now_ms=10) == 6
    assert "disk trouble" in usage_log_path(cfg.root).read_text("utf-8")


def test_unknown_trace_writes_nothing(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    assert sync_trace(cfg, TRACE, now_ms=ABANDONED_AFTER_MS) == 0
    assert not (received_trace_dir(cfg.root, TRACE) / "state.json").exists()


def test_sync_due_sweeps_old_logs(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    append_spans(cfg.root, genai_trace(), received_ms=1)
    sync_due(cfg, now_ms=10)
    sync_due(cfg, now_ms=10 + LOG_RETENTION_MS)
    assert received_trace_dir(cfg.root, TRACE).exists()
    sync_due(cfg, now_ms=11 + LOG_RETENTION_MS)
    assert not received_trace_dir(cfg.root, TRACE).exists()
    assert session_dir(cfg.root, AGENT, "conv-1").is_dir()
