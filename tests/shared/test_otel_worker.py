from __future__ import annotations

import json
import os
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from thirdeye import otel_export, otel_worker
from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import otel_jobs_dir
from thirdeye.span_ids import interaction_span_id, trace_id_for_session, turn_span_id

pytest.importorskip("logfire")

from logfire.testing import TestExporter  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (  # noqa: E402
    InMemorySpanExporter,
)


@pytest.fixture(autouse=True)
def _reset_state():
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None
    yield
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def enabled(home: Path) -> None:
    Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="fake-token"))


def _turn(**overrides: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = dict(
        turn_id="turn_1",
        start_ts="2026-01-01T00:00:00.000Z",
        end_ts="2026-01-01T00:00:05.000Z",
        input_message="hi",
        output_message="hello",
        status="completed",
        llm_calls=[],
        permission_requests=[],
        subagents=[],
        attributes={},
    )
    defaults.update(overrides)
    return defaults


def _error_log_entries(home: Path) -> list[dict]:
    log = home / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line]


def _write_job(home: Path, **fields) -> Path:
    job_path = home / "job.json"
    payload = {
        "kind": "turn",
        "session_dir": str(home / "traces" / "claude" / "s1"),
        "session_id": "s1",
        "platform": "claude",
        "cwd": "/proj",
        "turn": _turn(),
        **fields,
    }
    job_path.write_text(json.dumps(payload))
    return job_path


class TestMainArgHandling:
    def test_no_args_does_nothing(self):
        otel_worker.main([])  # must not raise

    def test_missing_job_file_does_nothing(self, tmp_path: Path):
        otel_worker.main([str(tmp_path / "missing.json")])  # must not raise

    def test_malformed_json_is_ignored(self, tmp_path: Path):
        job_path = tmp_path / "job.json"
        job_path.write_text("not json")
        otel_worker.main([str(job_path)])  # must not raise

    def test_job_file_deleted_after_processing(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        # `enabled` means _export_turn_inner reaches a real logfire.configure()
        # call; stub it so this test doesn't make a real network request against
        # a fake token (that also spawns a background thread whose eventual
        # warning would leak into whatever test happens to run when it fires).
        import logfire

        monkeypatch.setattr(logfire, "configure", lambda **kwargs: object())
        job_path = _write_job(home)
        otel_worker.main([str(job_path)])
        assert not job_path.exists()

    def test_job_file_deleted_even_on_malformed_content(self, tmp_path: Path):
        job_path = tmp_path / "job.json"
        job_path.write_text("not json")
        otel_worker.main([str(job_path)])
        assert not job_path.exists()

    def test_unknown_kind_does_nothing(self, home: Path, enabled: None):
        job_path = _write_job(home, kind="something_else")
        otel_worker.main([str(job_path)])  # must not raise

    def test_malformed_spans_job_is_ignored_and_deleted(self, home: Path, enabled: None):
        job_path = _write_job(home, kind="spans", turn=None)
        otel_worker.main([str(job_path)])  # missing batch fields must not raise
        assert not job_path.exists()


class TestSpanBatchDispatch:
    def test_spans_job_is_routed_with_deserialized_envelope(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        calls = []
        spans = [
            {
                "name": "chat claude-sonnet-5",
                "span_id": "22",
                "parent_span_id": "11",
                "start_ts": "2026-01-01T00:00:01.000Z",
                "end_ts": "2026-01-01T00:00:02.000Z",
                "attributes": {},
            }
        ]
        monkeypatch.setattr(
            otel_export,
            "_export_spans_batch",
            lambda **kwargs: calls.append(kwargs),
        )
        job_path = _write_job(
            home,
            kind="spans",
            trace_id="340282366920938463463374607431768211455",
            spans=spans,
        )

        otel_worker.main([str(job_path)])

        assert calls == [
            {
                "config": Config.load(),
                "session_dir_": home / "traces" / "claude" / "s1",
                "session_id": "s1",
                "platform": "claude",
                "cwd": "/proj",
                "trace_id": "340282366920938463463374607431768211455",
                "spans": spans,
            }
        ]
        assert not job_path.exists()

    def test_unknown_kind_calls_neither_export_handler(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        calls = []
        monkeypatch.setattr(
            otel_export, "_export_turn_inner", lambda **kwargs: calls.append("turn")
        )
        monkeypatch.setattr(
            otel_export, "_export_spans_batch", lambda **kwargs: calls.append("spans")
        )
        job_path = _write_job(home, kind="future-kind")

        otel_worker.main([str(job_path)])

        assert calls == []
        assert not job_path.exists()


class TestMainExportsThroughToLogfire:
    def test_reads_job_and_exports_the_turn(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        job_path = _write_job(home)
        otel_worker.main([str(job_path)])

        spans = exporter.exported_spans_as_dict()
        # root (session) span plus the turn span.
        assert len(spans) == 2
        turn_span = spans[-1]
        assert turn_span["name"] == "invoke_agent"
        assert turn_span["attributes"]["gen_ai.conversation.id"] == "s1"

    def test_disabled_config_never_reaches_logfire(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        # No `enabled` fixture here: config on disk has logfire off, so
        # _get_instance's own guard must short-circuit before any real
        # configure() call.
        import logfire

        calls = []
        monkeypatch.setattr(logfire, "configure", lambda **kwargs: calls.append(1) or object())

        job_path = _write_job(home)
        otel_worker.main([str(job_path)])

        assert calls == []


class TestWorkerFailureLogging:
    """`otel_worker` must never raise, by design -- see the module docstring.
    But swallowing a failure with zero record of it is exactly what made
    subagent A's missing tool span undiagnosable: a dropped export and a
    never-attempted one look identical. These confirm a failure inside the
    detached worker leaves a breadcrumb instead of vanishing silently.
    """

    def test_turn_export_failure_is_logged_and_does_not_raise(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(**kwargs):
            raise RuntimeError("logfire flush failed")

        monkeypatch.setattr(otel_export, "_export_turn_inner", _boom)
        job_path = _write_job(home)

        otel_worker.main([str(job_path)])  # must not raise

        entries = _error_log_entries(home)
        matches = [e for e in entries if e["phase"] == "otel_worker_export_failed"]
        assert len(matches) == 1
        assert matches[0]["session_id"] == "s1"
        assert matches[0]["platform"] == "claude"
        assert matches[0]["error_class"] == "RuntimeError"
        assert "kind=turn" in matches[0]["message"]
        assert "logfire flush failed" in matches[0]["traceback"]

    def test_spans_export_failure_is_logged_and_does_not_raise(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(**kwargs):
            raise ConnectionError("network unreachable")

        monkeypatch.setattr(otel_export, "_export_spans_batch", _boom)
        job_path = _write_job(
            home,
            kind="spans",
            trace_id="1",
            spans=[],
        )

        otel_worker.main([str(job_path)])  # must not raise

        entries = _error_log_entries(home)
        matches = [e for e in entries if e["phase"] == "otel_worker_export_failed"]
        assert len(matches) == 1
        assert matches[0]["error_class"] == "ConnectionError"
        assert "kind=spans" in matches[0]["message"]

    def test_subagent_turn_export_failure_is_logged_and_does_not_raise(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(**kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(otel_export, "_export_subagent_turn_inner", _boom)
        job_path = _write_job(
            home,
            kind="subagent_turn",
            trace_id="1",
            parent_span_id="2",
        )

        otel_worker.main([str(job_path)])  # must not raise

        entries = _error_log_entries(home)
        matches = [e for e in entries if e["phase"] == "otel_worker_export_failed"]
        assert len(matches) == 1
        assert "kind=subagent_turn" in matches[0]["message"]

    def test_successful_export_logs_nothing(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(otel_export, "_export_turn_inner", lambda **kwargs: None)
        job_path = _write_job(home)

        otel_worker.main([str(job_path)])

        entries = _error_log_entries(home)
        assert [e for e in entries if e["phase"] == "otel_worker_export_failed"] == []

    def test_malformed_job_file_is_logged(self, home: Path):
        job_path = home / "job.json"
        job_path.write_text("not json")

        otel_worker.main([str(job_path)])  # must not raise

        entries = _error_log_entries(home)
        matches = [e for e in entries if e["phase"] == "otel_worker_export_failed"]
        assert len(matches) == 1
        assert "kind=job_read" in matches[0]["message"]


class TestDuplicateChildDeliveryFirstWins:
    """Script 6: two workers pick up the same completed Cursor subagent stop.
    Raw duplicate capture upstream is allowed, but only one
    `subagent:<turn_id>` worker claim may ever reach "sent", and the span tree
    is emitted once with deterministic ids -- no assertion depends on which
    aligned thread wins.
    """

    def test_duplicate_child_delivery_is_first_wins_at_worker(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import threading

        import logfire

        from thirdeye.paths import session_dir
        from thirdeye.platforms.cursor import hook
        from thirdeye.platforms.cursor.subagents import cursor_subagent_generation_id
        from thirdeye.reader import SessionReader
        from thirdeye.span_ids import (
            chat_span_id,
            tool_span_id,
            turn_span_id,
        )
        from thirdeye.store import Store

        otel_export._state["id_generator"] = None
        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        sid = "s1"
        store = Store(Config.load())
        store.append_event(
            session_id=sid,
            platform="cursor",
            cwd="/proj",
            t="user_message",
            data={"generation_id": "parent-gen", "prompt": "dispatch"},
        )
        store.append_event(
            session_id=sid,
            platform="cursor",
            cwd="/proj",
            t="tool_call",
            data={
                "generation_id": "parent-gen",
                "tool_name": "Task",
                "tool_call_id": "call-A",
            },
        )
        start_seq = store.append_event(
            session_id=sid,
            platform="cursor",
            cwd="/proj",
            t="subagent_start",
            data={
                "generation_id": "parent-gen",
                "subagent_id": "child-A",
                "tool_call_id": "call-A",
                "task": "do the thing",
            },
        )
        child_generation = cursor_subagent_generation_id("call-A")
        store.append_event(
            session_id=sid,
            platform="cursor",
            cwd="/proj",
            t="tool_call",
            data={
                "generation_id": child_generation,
                "tool_name": "search_web",
                "tool_use_id": "child-tool",
            },
        )
        store.append_event(
            session_id=sid,
            platform="cursor",
            cwd="/proj",
            t="tool_result",
            data={
                "generation_id": child_generation,
                "tool_name": "search_web",
                "tool_use_id": "child-tool",
                "tool_output": "done",
            },
        )

        jobs: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", jobs.append)
        stop_payload = {
            "conversation_id": sid,
            "cwd": "/proj",
            "subagent_id": "child-A",
            "status": "completed",
        }

        barrier = threading.Barrier(2)
        errors: list[BaseException] = []

        def deliver() -> None:
            try:
                barrier.wait(timeout=5)
                hook._subagent_stop(dict(stop_payload))
            except BaseException as exc:  # noqa: BLE001 -- surfaced via assert below
                errors.append(exc)

        threads = [threading.Thread(target=deliver) for _ in range(2)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        assert errors == []

        sd = session_dir(home, "cursor", sid)
        captured_stops = [
            event for event in SessionReader(sd).iter_events() if event["t"] == "subagent_message"
        ]
        assert len(captured_stops) == 2
        assert len({event["seq"] for event in captured_stops}) == 2
        assert all(event["data"]["subagent_id"] == "child-A" for event in captured_stops)
        loaded = [json.loads(path.read_text()) for path in jobs]
        task_jobs = [job for job in loaded if job["kind"] == "spans"]
        subagent_jobs = [job for job in loaded if job["kind"] == "subagent_turn"]
        assert len(task_jobs) == len(subagent_jobs) == 1
        [task_span] = task_jobs[0]["spans"]
        assert int(task_span["span_id"]) == tool_span_id("cursor", sid, "call-A")

        job = subagent_jobs[0]
        assert job["turn"]["turn_id"] == str(start_seq)
        assert job["turn"]["turn_span_id"] == str(turn_span_id("cursor", sid, start_seq))
        assert job["turn"]["llm_calls"][0]["call_id"] == child_generation
        assert [tool["tool_call_id"] for tool in job["turn"]["llm_calls"][0]["tool_calls"]] == [
            "child-tool"
        ]
        assert int(job["parent_span_id"]) == tool_span_id("cursor", sid, "call-A")

        kwargs: dict[str, Any] = dict(
            config=Config.load(),
            session_dir_=sd,
            session_id=sid,
            platform="cursor",
            cwd="/proj",
            trace_id=job["trace_id"],
            parent_span_id=job["parent_span_id"],
            turn=job["turn"],
        )
        barrier = threading.Barrier(2)
        errors = []

        def deliver_worker() -> None:
            try:
                barrier.wait(timeout=5)
                otel_export._export_subagent_turn_inner(**kwargs)
            except BaseException as exc:  # noqa: BLE001 -- surfaced via assert below
                errors.append(exc)

        worker_threads = [threading.Thread(target=deliver_worker) for _ in range(2)]
        for thread in worker_threads:
            thread.start()
        for thread in worker_threads:
            thread.join(timeout=5)
            assert not thread.is_alive()
        assert errors == []

        claim = otel_export._turn_claim_path(sd, f"subagent:{start_seq}")
        assert claim.read_text() == "sent"

        spans = exporter.exported_spans_as_dict()
        turn_spans = [s for s in spans if s["name"] == "invoke_agent"]
        chat_spans = [s for s in spans if s["name"] == "chat" or s["name"].startswith("chat ")]
        tool_spans = [s for s in spans if s["name"].startswith("tool:")]
        assert len(turn_spans) == 1
        assert len(chat_spans) == 1
        assert len(tool_spans) == 1

        assert turn_spans[0]["context"]["span_id"] == turn_span_id("cursor", sid, start_seq)
        assert chat_spans[0]["context"]["span_id"] == chat_span_id("cursor", sid, child_generation)
        assert tool_spans[0]["context"]["span_id"] == tool_span_id("cursor", sid, "child-tool")
        assert turn_spans[0]["parent"]["span_id"] == tool_span_id("cursor", sid, "call-A")
        assert chat_spans[0]["parent"]["span_id"] == turn_spans[0]["context"]["span_id"]
        assert tool_spans[0]["parent"]["span_id"] == chat_spans[0]["context"]["span_id"]


class TestInteractionSpanWorkerRoundTrip:
    """Interaction spans cross the detached worker boundary as JSON job files.
    Nested payloads must survive serialization and decode back into structured
    Logfire attributes on the far side.
    """

    def test_spans_job_round_trips_nested_interaction_payload(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        otel_export._state["id_generator"] = None
        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        session_id = "cursor-worker-session"
        trace_id = trace_id_for_session("cursor", session_id)
        span_id = interaction_span_id("cursor", session_id, "assistant-1")
        parent_span_id = turn_span_id("cursor", session_id, 1)
        nested_payload = {"text": "done", "parts": [{"type": "text", "content": "done"}]}
        spans = [
            {
                "name": "interaction: assistant_message",
                "span_id": str(span_id),
                "parent_span_id": str(parent_span_id),
                "start_ts": "2026-01-01T00:00:01.000Z",
                "end_ts": "2026-01-01T00:00:02.000Z",
                "turn_seq": 1,
                "turn_span_id": str(parent_span_id),
                "attributes": {
                    "thirdeye.interaction.kind": "assistant_message",
                    "thirdeye.interaction.payload": nested_payload,
                },
            }
        ]
        job_path = home / "interaction-spans-job.json"
        job_path.write_text(
            json.dumps(
                {
                    "kind": "spans",
                    "session_dir": str(home / "traces" / "cursor" / session_id),
                    "session_id": session_id,
                    "platform": "cursor",
                    "cwd": "/proj",
                    "trace_id": str(trace_id),
                    "spans": spans,
                }
            )
        )

        otel_worker.main([str(job_path)])

        assert not job_path.exists()
        [span] = exporter.exported_spans_as_dict()
        assert span["name"] == "interaction: assistant_message"
        assert span["context"]["span_id"] == span_id
        assert span["parent"]["span_id"] == parent_span_id
        assert span["attributes"]["gen_ai.conversation.id"] == session_id
        assert span["attributes"]["thirdeye.turn.id"] == "1"
        assert json.loads(span["attributes"]["thirdeye.interaction.payload"]) == nested_payload

    def test_turn_job_round_trips_interaction_recovery_records(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        otel_export._state["id_generator"] = None
        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        session_id = "cursor-turn-recovery"
        turn_id = turn_span_id("cursor", session_id, 1)
        user_id = interaction_span_id("cursor", session_id, "user-1")
        payload = {"prompt": "ship it", "flags": {"urgent": True}}
        turn = _turn(
            turn_span_id=str(turn_id),
            interactions=[
                {
                    "interaction_id": "user-1",
                    "kind": "user_message",
                    "span_id": str(user_id),
                    "parent_span_id": str(turn_id),
                    "start_ts": "2026-01-01T00:00:01.000Z",
                    "end_ts": "2026-01-01T00:00:01.000Z",
                    "attributes": {
                        "thirdeye.interaction.kind": "user_message",
                        "thirdeye.interaction.payload": payload,
                    },
                }
            ],
        )
        job_path = home / "interaction-turn-job.json"
        job_path.write_text(
            json.dumps(
                {
                    "kind": "turn",
                    "session_dir": str(home / "traces" / "cursor" / session_id),
                    "session_id": session_id,
                    "platform": "cursor",
                    "cwd": "/proj",
                    "turn": turn,
                }
            )
        )

        otel_worker.main([str(job_path)])

        assert not job_path.exists()
        spans = exporter.exported_spans_as_dict()
        user_span = next(span for span in spans if span["context"]["span_id"] == user_id)
        turn_span = next(span for span in spans if span["name"] == "invoke_agent")
        assert user_span["name"] == "interaction: user_message"
        assert user_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert json.loads(user_span["attributes"]["thirdeye.interaction.payload"]) == payload


class TestWorkerDrain:
    def test_drain_processes_remaining_jobs_oldest_first_and_skips_claims_and_tmps(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        from thirdeye.paths import otel_jobs_dir

        otel_export._state["id_generator"] = None
        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        jobs_dir = otel_jobs_dir(home)
        jobs_dir.mkdir(parents=True, exist_ok=True)

        # Track span export order by wrapping _export_spans_batch.
        seen_batches: list[str] = []
        real_batch = otel_export._export_spans_batch

        def _spy_batch(**kwargs):
            seen_batches.append(kwargs["spans"][0]["tool_call_id"])
            return real_batch(**kwargs)

        monkeypatch.setattr(otel_export, "_export_spans_batch", _spy_batch)

        def _make_spans_job(name: str, tool_id: str, span_id: int, mtime: float) -> Path:
            path = jobs_dir / name
            path.write_text(
                json.dumps(
                    {
                        "kind": "spans",
                        "session_dir": str(home / "traces" / "cursor" / "s1"),
                        "session_id": "s1",
                        "platform": "cursor",
                        "cwd": "/proj",
                        "trace_id": str(trace_id_for_session("cursor", "s1")),
                        "spans": [
                            {
                                "name": "tool: shell",
                                "tool_name": "shell",
                                "tool_call_id": tool_id,
                                "span_id": str(span_id),
                                "parent_span_id": str(turn_span_id("cursor", "s1", 0)),
                                "start_ts": "2026-01-01T00:00:01.000Z",
                                "end_ts": "2026-01-01T00:00:02.000Z",
                                "attributes": {"command": "ls"},
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            os.utime(path, (mtime, mtime))
            return path

        newer_job = _make_spans_job("01BBB.json", "tool-newer", 2002, 200.0)
        older_job = _make_spans_job("01ZZZ.json", "tool-older", 2001, 100.0)

        # Auxiliary claim/tmp files must be ignored.
        claim_file = jobs_dir / "accounting-ignored.json.claim"
        claim_file.write_text("99999999", encoding="utf-8")
        tmp_file = jobs_dir / ".01AAA.json.123.tmp"
        tmp_file.write_text("{", encoding="utf-8")

        # An accounting job with a fresh claim must also be skipped, while a queued one drains.
        claimed_acct = jobs_dir / "accounting-fresh.json"
        claimed_acct.write_text(
            json.dumps(
                {
                    "job_id": "acct-fresh",
                    "kind": "session_accounting",
                    "session_dir": str(home / "traces" / "cursor" / "s1"),
                    "session_id": "s1",
                    "platform": "cursor",
                    "cwd": "/proj",
                    "accounting_id": "acct-fresh",
                    "destination": "session-accounting-span",
                    "usage": {"input_tokens": 10},
                    "attribution_status": "pending",
                    "state": "queued",
                    "attempt": 0,
                }
            ),
            encoding="utf-8",
        )
        claimed_acct_lock = otel_worker._job_claim_path(claimed_acct)
        claimed_acct_lock.write_text("99999999", encoding="utf-8")

        queued_acct = jobs_dir / "accounting-queued.json"
        queued_acct.write_text(
            json.dumps(
                {
                    "job_id": "acct-queued",
                    "kind": "session_accounting",
                    "session_dir": str(home / "traces" / "cursor" / "s1"),
                    "session_id": "s1",
                    "platform": "cursor",
                    "cwd": "/proj",
                    "accounting_id": "acct-queued",
                    "destination": "session-accounting-span",
                    "usage": {"input_tokens": 20},
                    "attribution_status": "pending",
                    "state": "queued",
                    "attempt": 0,
                }
            ),
            encoding="utf-8",
        )
        os.utime(queued_acct, (150.0, 150.0))
        os.utime(claimed_acct, (300.0, 300.0))

        primary_job = jobs_dir / "01CCC.json"
        primary_job.write_text(
            json.dumps(
                {
                    "kind": "turn",
                    "session_dir": str(home / "traces" / "cursor" / "s1"),
                    "session_id": "s1",
                    "platform": "cursor",
                    "cwd": "/proj",
                    "turn": _turn(),
                }
            ),
            encoding="utf-8",
        )

        otel_worker.main([str(primary_job), "--drain"])

        assert not primary_job.exists()
        assert not older_job.exists()
        assert not newer_job.exists()
        assert not queued_acct.exists()
        assert claimed_acct.exists()
        assert claim_file.exists()
        assert tmp_file.exists()
        assert seen_batches == ["tool-older", "tool-newer"]

    def test_drain_fails_open_when_a_job_is_corrupt_or_disappears(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        from thirdeye.paths import otel_jobs_dir

        otel_export._state["id_generator"] = None
        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        jobs_dir = otel_jobs_dir(home)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        bad_job = jobs_dir / "01AAA.json"
        bad_job.write_text("not-json", encoding="utf-8")
        os.utime(bad_job, (100.0, 100.0))

        vanished_job = jobs_dir / "01BBB.json"
        vanished_job.write_text('{"kind": "turn"}', encoding="utf-8")
        os.utime(vanished_job, (150.0, 150.0))

        good_job = jobs_dir / "01CCC.json"
        good_job.write_text(
            json.dumps(
                {
                    "kind": "turn",
                    "session_dir": str(home / "traces" / "claude" / "s1"),
                    "session_id": "s1",
                    "platform": "claude",
                    "cwd": "/proj",
                    "turn": _turn(),
                }
            ),
            encoding="utf-8",
        )
        os.utime(good_job, (200.0, 200.0))

        original_process = otel_worker._process_job

        def _vanishing_process(path: Path, *, ignore_missing: bool = False):
            if path.name == "01BBB.json":
                path.unlink(missing_ok=True)
            return original_process(path, ignore_missing=ignore_missing)

        monkeypatch.setattr(otel_worker, "_process_job", _vanishing_process)

        otel_worker.main(["--drain"])

        assert not bad_job.exists()
        assert not vanished_job.exists()
        assert not good_job.exists()
        assert any(span["name"] == "invoke_agent" for span in exporter.exported_spans_as_dict())

    def test_drain_isolates_platforms_and_leaves_foreign_jobs_for_own_worker(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        from thirdeye.paths import otel_jobs_dir

        otel_export._state["id_generator"] = None
        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        jobs_dir = otel_jobs_dir(home)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        cursor_primary = jobs_dir / "01A.json"
        cursor_queued = jobs_dir / "01B.json"
        copilot_queued = jobs_dir / "01C.json"
        for path, platform, turn_id in [
            (cursor_primary, "cursor", "t1"),
            (cursor_queued, "cursor", "t2"),
            (copilot_queued, "copilot", "t3"),
        ]:
            path.write_text(
                json.dumps(
                    {
                        "kind": "turn",
                        "session_dir": str(home / "traces" / platform / "s1"),
                        "session_id": "s1",
                        "platform": platform,
                        "cwd": "/proj",
                        "turn": _turn(turn_id=turn_id),
                    }
                ),
                encoding="utf-8",
            )

        otel_worker.main([str(cursor_primary), "--drain"])

        assert not cursor_primary.exists()
        assert not cursor_queued.exists()
        assert copilot_queued.exists()

        otel_worker.main([str(copilot_queued), "--drain"])
        assert not copilot_queued.exists()

    def test_drain_waits_for_live_sibling_claim_and_ignores_dead_or_self_claims(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        import threading
        import time

        from thirdeye.paths import otel_jobs_dir

        jobs_dir = otel_jobs_dir(home)
        jobs_dir.mkdir(parents=True, exist_ok=True)

        # Dead PID and self PID claims must not delay return.
        (jobs_dir / "dead.json.claim").write_text(
            json.dumps({"pid": 99999999, "ts": time.time()}), encoding="utf-8"
        )
        (jobs_dir / "self.json.claim").write_text(
            json.dumps({"pid": os.getpid(), "ts": time.time()}), encoding="utf-8"
        )

        sibling_pid = 888888
        live_claim = jobs_dir / "sibling.json.claim"
        live_claim.write_text(json.dumps({"pid": sibling_pid, "ts": time.time()}), encoding="utf-8")

        alive = True
        monkeypatch.setattr(
            otel_worker.proc,
            "pid_alive",
            lambda pid: alive if pid == sibling_pid else False,
        )

        def _release_later() -> None:
            nonlocal alive
            time.sleep(0.12)
            alive = False
            live_claim.unlink(missing_ok=True)

        t = threading.Thread(target=_release_later)
        t.start()
        try:
            start = time.monotonic()
            otel_worker._drain_jobs(home, wait_active_s=2.0)
            elapsed = time.monotonic() - start
        finally:
            t.join(timeout=2)

        assert elapsed >= 0.08
        assert elapsed < 1.5
        assert not live_claim.exists()


class TestJobPermissionsAndEphemeralClaims:
    def test_permission_error_on_read_preserves_job_file(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        job_path = _write_job(home)
        monkeypatch.setattr(
            otel_worker.fsops,
            "read_text",
            lambda *_a, **_kw: (_ for _ in ()).throw(PermissionError("locked")),
        )

        otel_worker._process_job(job_path)

        assert job_path.exists()
        entries = _error_log_entries(home)
        assert any(e["error_class"] == "PermissionError" for e in entries)

    def test_ephemeral_claim_held_through_export_and_released_on_error(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        job_path = _write_job(home)
        claim_path = otel_worker._job_claim_path(job_path)
        claim_seen_during_export: list[bool] = []
        job_exists_during_export: list[bool] = []

        def _export(**_kwargs):
            claim_seen_during_export.append(claim_path.exists())
            job_exists_during_export.append(job_path.exists())
            raise RuntimeError("flush failed")

        monkeypatch.setattr(otel_export, "_export_turn_inner", _export)

        otel_worker.main([str(job_path)])

        assert claim_seen_during_export == [True]
        assert job_exists_during_export == [False]
        assert not claim_path.exists()

    def test_lost_unlink_race_skips_export_and_releases_claim(
        self, home: Path, enabled: None, monkeypatch: pytest.MonkeyPatch
    ):
        job_path = _write_job(home)
        claim_path = otel_worker._job_claim_path(job_path)
        exported: list[str] = []
        monkeypatch.setattr(otel_export, "_export_turn_inner", lambda **kw: exported.append("x"))
        monkeypatch.setattr(
            otel_worker.fsops,
            "unlink",
            lambda path, *, missing_ok=False: (
                (_ for _ in ()).throw(FileNotFoundError("gone"))
                if path == job_path and not missing_ok
                else Path(path).unlink(missing_ok=missing_ok)
            ),
        )

        otel_worker._process_job(job_path)

        assert exported == []
        assert not claim_path.exists()

    def test_acquire_ephemeral_claim_checks_pid_liveness_and_avoids_deleting_new_sibling(
        self, home: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import time

        job_path = _write_job(home)
        claim_path = otel_worker._job_claim_path(job_path)

        # Live PID claim is respected.
        claim_path.write_text(json.dumps({"pid": 777777, "ts": time.time()}), encoding="utf-8")
        monkeypatch.setattr(otel_worker.proc, "pid_alive", lambda pid: pid == 777777)
        assert otel_worker._acquire_ephemeral_claim(job_path) is False
        assert claim_path.exists()

        # Dead PID claim is reclaimed even with fresh mtime.
        monkeypatch.setattr(otel_worker.proc, "pid_alive", lambda _pid: False)
        assert otel_worker._acquire_ephemeral_claim(job_path) is True
        written = json.loads(claim_path.read_text(encoding="utf-8"))
        assert written["pid"] == os.getpid()
        otel_worker._release_job_claim(job_path)

        # If a sibling replaces the stale claim mid-check, we do not unlink the sibling's claim.
        claim_path.write_text(json.dumps({"pid": 666666, "ts": 1.0}), encoding="utf-8")
        real_stat = Path.stat
        calls = 0

        def _replaced_mid_check(self: Path, *args, **kwargs):
            nonlocal calls
            res = real_stat(self, *args, **kwargs)
            if self == claim_path:
                calls += 1
                if calls == 2:
                    claim_path.write_text(
                        json.dumps({"pid": os.getpid() + 1, "ts": time.time()}), encoding="utf-8"
                    )
                    os.utime(claim_path, (time.time() + 10, time.time() + 10))
                    return real_stat(self, *args, **kwargs)
            return res

        monkeypatch.setattr(Path, "stat", _replaced_mid_check)
        assert otel_worker._acquire_ephemeral_claim(job_path) is False
        assert claim_path.exists()
        assert json.loads(claim_path.read_text(encoding="utf-8"))["pid"] == os.getpid() + 1


@pytest.fixture
def project_endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, list[str]]]:
    """A project's own OTLP endpoint, and the paths it receives requests on."""
    received: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            received.append(self.path)
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args: Any) -> None:
            pass

    monkeypatch.setenv("NO_PROXY", "*")
    server = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    thread.join()
    server.server_close()


class TestProjectTelemetry:
    @pytest.mark.parametrize(
        ("variable", "path"),
        [
            ("OTEL_EXPORTER_OTLP_ENDPOINT", ""),
            ("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "/v1/traces"),
        ],
    )
    def test_sessions_are_not_copied_to_the_projects_endpoint(
        self,
        home: Path,
        enabled: None,
        project_endpoint: tuple[str, list[str]],
        monkeypatch: pytest.MonkeyPatch,
        variable: str,
        path: str,
    ):
        import logfire

        exporter = InMemorySpanExporter()
        configure = logfire.configure

        def _offline(**options: Any) -> Any:
            options.update(token=None, send_to_logfire=False, local=True)
            processors = [SimpleSpanProcessor(exporter)]
            return configure(**options, additional_span_processors=processors)

        monkeypatch.setattr(logfire, "configure", _offline)
        otel_export._state["id_generator"] = None
        url, received = project_endpoint
        monkeypatch.setenv(variable, url + path)

        otel_worker.main([str(_write_job(home))])

        names = [span.name for span in exporter.get_finished_spans()]
        assert names == ["session", "invoke_agent"]
        assert received == []

    def test_copilot_transport_ignores_the_projects_endpoint_too(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from thirdeye.platforms.copilot import export_transport

        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
        seen: list[str | None] = []
        monkeypatch.setattr(
            export_transport,
            "run",
            lambda _path: seen.append(os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT")),
        )
        export_transport.main(["job.json"])
        assert seen == [None]


class TestDrainQueued:
    def test_skips_the_child_when_nothing_is_queued(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setattr(
            otel_worker.proc, "spawn_and_wait", lambda *a, **kw: pytest.fail("spawned")
        )

        assert otel_worker.drain_queued(tmp_path, timeout_s=1.0) is True

    @pytest.mark.parametrize("name", ["job.json", "job.json.claim"])
    def test_drains_in_a_bounded_child(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
    ):
        jobs = otel_jobs_dir(tmp_path)
        jobs.mkdir(parents=True)
        (jobs / name).write_text("{}", encoding="utf-8")
        calls = []
        monkeypatch.setattr(
            otel_worker.proc,
            "spawn_and_wait",
            lambda argv, **kw: calls.append((argv, kw["timeout_s"])) or False,
        )

        assert otel_worker.drain_queued(tmp_path, timeout_s=1.5) is False
        assert calls == [([sys.executable, "-m", "thirdeye.otel_worker", "--drain"], 1.5)]
