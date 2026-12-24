from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import otel_jobs_dir, session_dir
from thirdeye.platforms.claude import hooks, live_spans
from thirdeye.reader import SessionReader
from thirdeye.span_ids import chat_span_id, tool_span_id, trace_id_for_session
from thirdeye.store import Store


@pytest.fixture
def config(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Config:
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    configured = Config(root=tmp_path).write_logfire_settings(
        LogfireSettings(enabled=True, token="test-token")
    )
    monkeypatch.setattr("thirdeye.otel_export.subprocess.Popen", lambda *args, **kwargs: None)
    return configured


def _stdin(monkeypatch: pytest.MonkeyPatch, payload: dict) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))


def _start_turn(
    monkeypatch: pytest.MonkeyPatch,
    config: Config,
    transcript: Path,
    *,
    session_id: str = "live-session",
) -> Path:
    transcript.write_text("", encoding="utf-8", newline="\n")
    _stdin(
        monkeypatch,
        {
            "session_id": session_id,
            "cwd": "/project",
            "prompt": "inspect the project",
            "transcript_path": str(transcript),
        },
    )
    hooks.user_prompt_submit()
    return session_dir(config.root, "claude", session_id)


def _assistant_frame(call_id: str, timestamp: str, *tool_ids: str) -> dict:
    return {
        "type": "assistant",
        "timestamp": timestamp,
        "message": {
            "id": call_id,
            "model": "claude-sonnet-5",
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "content": [
                {
                    "type": "tool_use",
                    "id": tool_id,
                    "name": "Read",
                    "input": {"file_path": f"{tool_id}.py"},
                }
                for tool_id in tool_ids
            ],
        },
    }


def _user_tool_results(timestamp: str, *tool_ids: str) -> dict:
    return {
        "type": "user",
        "timestamp": timestamp,
        "message": {
            "content": [
                {"type": "tool_result", "tool_use_id": tool_id, "content": "done"}
                for tool_id in tool_ids
            ]
        },
    }


def _append_frames(transcript: Path, *frames: dict) -> None:
    with transcript.open("a", encoding="utf-8") as file:
        for frame in frames:
            file.write(json.dumps(frame) + "\n")


def _append_tool_pair(config: Config, session_id: str, tool_use_id: str) -> tuple[str, str]:
    store = Store(config)
    call_seq = store.append_event(
        session_id=session_id,
        platform="claude",
        cwd="/project",
        t="tool_call",
        data={
            "tool_name": "Read",
            "tool_use_id": tool_use_id,
            "tool_input": {"file_path": f"{tool_use_id}.py"},
        },
    )
    result_seq = store.append_event(
        session_id=session_id,
        platform="claude",
        cwd="/project",
        t="tool_result",
        data={"tool_use_id": tool_use_id, "tool_response": "done"},
    )
    reader = Store(config).reader(session_id)
    return reader.get_event(call_seq)["ts"], reader.get_event(result_seq)["ts"]


def _jobs(config: Config) -> list[dict]:
    jobs_dir = otel_jobs_dir(config.root)
    if not jobs_dir.exists():
        return []
    return [json.loads(path.read_text()) for path in sorted(jobs_dir.glob("*.json"))]


def _error_log_entries(config: Config) -> list[dict]:
    log = config.root / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line]


class TestLiveSpanJob:
    def test_tool_parents_to_chat_and_uses_event_timing(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "parent-and-timing"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-request", "2026-08-22T10:00:01.000Z", "tool-1"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-1"),
        )
        event_start, event_end = _append_tool_pair(config, session_id, "tool-1")

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-1")

        job = _jobs(config)[0]
        chat, tool = job["spans"]
        assert job["trace_id"] == str(trace_id_for_session("claude", session_id))
        assert chat["span_id"] == str(chat_span_id("claude", session_id, "msg-request"))
        assert tool["span_id"] == str(tool_span_id("claude", session_id, "tool-1"))
        assert tool["parent_span_id"] == chat["span_id"]
        assert (tool["start_ts"], tool["end_ts"]) == (event_start, event_end)
        assert (tool["start_ts"], tool["end_ts"]) != (
            "2026-08-22T10:00:01.000Z",
            "2026-08-22T10:00:02.000Z",
        )

    def test_tool_hook_in_cloud_spawns_the_detached_worker(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "cloud-tool"
        transcript = tmp_path / "transcript.jsonl"
        _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-request", "2026-08-22T10:00:01.000Z", "tool-1"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-1"),
        )
        Store(config).append_event(
            session_id=session_id,
            platform="claude",
            cwd="/project",
            t="tool_call",
            data={"tool_name": "Read", "tool_use_id": "tool-1", "tool_input": {}},
        )
        monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
        waited: list[list[str]] = []
        detached: list[list[str]] = []
        monkeypatch.setattr(
            "thirdeye._compat.proc.spawn_and_wait",
            lambda argv, **kw: waited.append(argv) or True,
        )
        monkeypatch.setattr(
            "thirdeye._compat.proc.spawn_detached", lambda argv, **kw: detached.append(argv)
        )
        _stdin(
            monkeypatch,
            {
                "session_id": session_id,
                "cwd": "/project",
                "tool_name": "Read",
                "tool_use_id": "tool-1",
                "tool_response": "done",
            },
        )

        hooks.post_tool_use()

        assert waited == []
        assert len(detached) == 1
        assert detached[0][1:3] == ["-m", "thirdeye.otel_worker"]
        assert "--drain" not in detached[0]

    def test_failed_tool_span_carries_the_failure_message(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "failed-tool"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-request", "2026-08-22T10:00:01.000Z", "tool-1"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-1"),
        )
        store = Store(config)
        store.append_event(
            session_id=session_id,
            platform="claude",
            cwd="/project",
            t="tool_call",
            data={"tool_name": "Read", "tool_use_id": "tool-1", "tool_input": {}},
        )
        store.append_event(
            session_id=session_id,
            platform="claude",
            cwd="/project",
            t="tool_result",
            data={
                "hook_event_name": "PostToolUseFailure",
                "tool_use_id": "tool-1",
                "error": "File does not exist.",
            },
        )

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-1")

        _chat, tool = _jobs(config)[0]["spans"]
        assert tool["error"] == "File does not exist."

    def test_each_chat_is_emitted_once_across_two_growing_transcript_hooks(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "incremental"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)

        for index in (1, 2):
            _append_frames(
                transcript,
                _assistant_frame(
                    f"msg-{index}", f"2026-08-22T10:00:0{index}.000Z", f"tool-{index}"
                ),
                _user_tool_results(f"2026-08-22T10:00:1{index}.000Z", f"tool-{index}"),
            )
            _append_tool_pair(config, session_id, f"tool-{index}")
            live_spans.emit_live_spans(
                config, session_dir_, session_id, "/project", f"tool-{index}"
            )

        jobs = _jobs(config)
        chat_ids = [
            span["span_id"]
            for job in jobs
            for span in job["spans"]
            if span["name"].startswith("chat")
        ]
        assert sorted(chat_ids) == sorted(
            [
                str(chat_span_id("claude", session_id, "msg-1")),
                str(chat_span_id("claude", session_id, "msg-2")),
            ]
        )
        marker = hooks._read_open_turn(session_dir_)
        assert marker is not None
        assert marker["transcript_offset"] == transcript.stat().st_size

    def test_sibling_tool_in_same_group_is_swept_eagerly(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        """A parallel tool-dispatch message can fragment across multiple
        transcript lines sharing one call_id, and each tool's own
        PostToolUse fires independently. Whichever hook call is the one
        that commits that call_id as a fresh chat span is this group's
        only chance to also resolve any sibling tool_use_id it can find a
        local pair for -- the transcript cursor never revisits bytes once
        advanced past them, so tool-2's own (separate, later) hook call is
        not guaranteed to still see this group as fresh.
        """
        session_id = "prior-parent"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-parallel", "2026-08-22T10:00:01.000Z", "tool-1", "tool-2"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-1", "tool-2"),
        )
        _append_tool_pair(config, session_id, "tool-1")
        _append_tool_pair(config, session_id, "tool-2")

        # Only tool-1's own hook ever runs live for tool-2 to depend on.
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-1")

        jobs = _jobs(config)
        assert len(jobs) == 1
        span_names = sorted(span["name"] for span in jobs[0]["spans"])
        assert span_names == ["chat claude-sonnet-5", "tool: Read", "tool: Read"]
        by_id = {span["span_id"]: span for span in jobs[0]["spans"]}
        tool_1_span = by_id[str(tool_span_id("claude", session_id, "tool-1"))]
        tool_2_span = by_id[str(tool_span_id("claude", session_id, "tool-2"))]
        assert tool_1_span["parent_span_id"] == str(
            chat_span_id("claude", session_id, "msg-parallel")
        )
        assert tool_2_span["parent_span_id"] == str(
            chat_span_id("claude", session_id, "msg-parallel")
        )

        marker = hooks._read_open_turn(session_dir_)
        assert marker is not None
        assert set(marker["committed_tool_use_ids"]) == {"tool-1", "tool-2"}

        # tool-2's own later hook call now has nothing new to do.
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-2")
        assert len(_jobs(config)) == 1

    def test_tool_span_not_reexported_when_hook_fires_twice_for_same_tool_use_id(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "double-post-tool-use"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-dup", "2026-08-22T10:00:01.000Z", "tool-dup"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-dup"),
        )
        _append_tool_pair(config, session_id, "tool-dup")

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-dup")
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-dup")

        tool_ids = [
            span["span_id"]
            for job in _jobs(config)
            for span in job["spans"]
            if span["name"] == "tool: Read"
        ]
        assert tool_ids == [str(tool_span_id("claude", session_id, "tool-dup"))]

    def test_failed_job_write_does_not_advance_cursor(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "failed-export"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        before = hooks._read_open_turn(session_dir_)
        assert before is not None
        _append_frames(
            transcript,
            _assistant_frame("msg-fail", "2026-08-22T10:00:01.000Z", "tool-fail"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-fail"),
        )
        _append_tool_pair(config, session_id, "tool-fail")
        monkeypatch.setattr(live_spans, "export_spans", lambda *args, **kwargs: False)

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-fail")

        after = hooks._read_open_turn(session_dir_)
        assert after is not None
        assert after["transcript_offset"] == before["transcript_offset"]
        assert after["last_frame_ts"] == before["last_frame_ts"]
        skips = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_skipped"]
        assert any("reason=export_spans_failed" in e["message"] for e in skips)

    def test_raising_job_write_does_not_advance_cursor(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config: Config,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        session_id = "raising-export-cursor"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        before = hooks._read_open_turn(session_dir_)
        assert before is not None
        _append_frames(
            transcript,
            _assistant_frame("msg-raise", "2026-08-22T10:00:01.000Z", "tool-raise"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-raise"),
        )
        _append_tool_pair(config, session_id, "tool-raise")
        monkeypatch.setattr(
            live_spans,
            "export_spans",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("job write failed")),
        )

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-raise")

        after = hooks._read_open_turn(session_dir_)
        captured = capsys.readouterr()
        assert after is not None
        assert after["transcript_offset"] == before["transcript_offset"]
        assert after["last_frame_ts"] == before["last_frame_ts"]
        assert captured.out == ""
        assert captured.err == ""
        failures = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_failed"]
        assert len(failures) == 1
        assert failures[0]["error_class"] == "OSError"
        assert failures[0]["session_id"] == session_id
        assert "tool-raise" in failures[0]["message"]

    def test_lock_failure_does_not_raise_or_write_output(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config: Config,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        def raise_lock_error(*args, **kwargs):
            raise OSError("lock unavailable")

        monkeypatch.setattr(live_spans, "_locked_open_turn", raise_lock_error)

        live_spans.emit_live_spans(config, tmp_path, "lock-failure", "/project", "tool-1")

        captured = capsys.readouterr()
        assert captured.out == ""
        assert captured.err == ""
        failures = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_failed"]
        assert len(failures) == 1
        assert failures[0]["error_class"] == "OSError"
        assert failures[0]["session_id"] == "lock-failure"

    def test_timeout_error_from_bounded_lock_retry_is_logged(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config: Config,
        tmp_path: Path,
    ) -> None:
        """The specific exception a contended claude-open-turn.lock now
        raises (bounded LOCK_NB retry giving up) instead of blocking
        forever -- confirms this exact failure mode is now diagnosable
        instead of indistinguishable from silence.
        """

        def raise_timeout(*args, **kwargs):
            raise TimeoutError("timed out after 0.3s waiting for claude-open-turn.lock")

        monkeypatch.setattr(live_spans, "_locked_open_turn", raise_timeout)

        live_spans.emit_live_spans(config, tmp_path, "timeout-session", "/project", "tool-1")

        failures = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_failed"]
        assert len(failures) == 1
        assert failures[0]["error_class"] == "TimeoutError"
        assert failures[0]["session_id"] == "timeout-session"

    def test_stale_turn_rejection_is_quiet_and_preserves_marker(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "stale"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        before = hooks._read_open_turn(session_dir_)
        assert before is not None
        _append_frames(
            transcript,
            _assistant_frame("msg-stale", "2026-08-22T10:00:01.000Z", "tool-stale"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-stale"),
        )
        _append_tool_pair(config, session_id, "tool-stale")
        monkeypatch.setattr(live_spans, "_advance_turn_cursor", lambda *args, **kwargs: False)

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-stale")

        assert hooks._read_open_turn(session_dir_) == before
        assert len(_jobs(config)) == 1

    def test_stop_does_not_reexport_a_call_already_committed_live(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        """The trailing fragment of a `message.id` split across a `user` frame
        can arrive after the last PostToolUse, leaving Stop to parse it. Its
        chat span was already exported live, so Stop must not export it again.
        """
        session_id = "stop-committed"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-split", "2026-08-22T10:00:01.000Z", "tool-a"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-a"),
        )
        _append_tool_pair(config, session_id, "tool-a")
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-a")

        # Same message.id reopening after the user frame, with no further
        # PostToolUse to consume it.
        _append_frames(
            transcript,
            {
                "type": "assistant",
                "timestamp": "2026-08-22T10:00:03.000Z",
                "message": {
                    "id": "msg-split",
                    "model": "claude-sonnet-5",
                    "usage": {"input_tokens": 10, "output_tokens": 5},
                    "content": [{"type": "text", "text": "done"}],
                },
            },
        )
        _stdin(
            monkeypatch,
            {
                "session_id": session_id,
                "cwd": "/project",
                "transcript_path": str(transcript),
                "last_assistant_message": "done",
            },
        )

        hooks.stop()

        turn_job = next(job for job in _jobs(config) if job["kind"] == "turn")
        assert [call["call_id"] for call in turn_job["turn"]["llm_calls"]] == []

    def test_stop_exports_only_remaining_final_call_and_completes_turn(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "stop-completion"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-tool", "2026-08-22T10:00:01.000Z", "tool-1"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-1"),
        )
        _append_tool_pair(config, session_id, "tool-1")
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-1")
        _append_frames(
            transcript,
            {
                "type": "assistant",
                "timestamp": "2026-08-22T10:00:03.000Z",
                "message": {
                    "id": "msg-final",
                    "model": "claude-sonnet-5",
                    "usage": {"input_tokens": 3, "output_tokens": 2},
                    "content": [{"type": "text", "text": "complete"}],
                },
            },
        )
        _stdin(
            monkeypatch,
            {
                "session_id": session_id,
                "cwd": "/project",
                "transcript_path": str(transcript),
                "last_assistant_message": "complete",
            },
        )

        hooks.stop()

        jobs = _jobs(config)
        turn_job = next(job for job in jobs if job["kind"] == "turn")
        assert [call["call_id"] for call in turn_job["turn"]["llm_calls"]] == ["msg-final"]
        assert turn_job["turn"]["status"] == "completed"
        assert hooks._read_open_turn(session_dir_) is None
        assert [event["t"] for event in SessionReader(session_dir_).iter_events()][-1] == (
            "assistant_message"
        )

    def test_message_split_by_tool_result_emits_one_chat_span(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        """Claude writes a parallel tool batch as separate assistant frames and
        interleaves each tool_result between them, so one `message.id` arrives
        either side of a `user` frame. Both fragments describe the same LLM
        call, so only one chat span may be emitted for it."""
        session_id = "split-group"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)

        _append_frames(
            transcript,
            _assistant_frame("msg-split", "2026-08-22T10:00:01.000Z", "tool-a"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-a"),
        )
        _append_tool_pair(config, session_id, "tool-a")
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-a")

        _append_frames(
            transcript,
            _assistant_frame("msg-split", "2026-08-22T10:00:03.000Z", "tool-b"),
            _user_tool_results("2026-08-22T10:00:04.000Z", "tool-b"),
        )
        _append_tool_pair(config, session_id, "tool-b")
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-b")

        chat_ids = [
            span["span_id"]
            for job in _jobs(config)
            for span in job["spans"]
            if span["name"].startswith("chat")
        ]
        assert chat_ids == [str(chat_span_id("claude", session_id, "msg-split"))]

    def test_live_spans_carry_session_and_turn_identity(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        """A live span's `agent-turn` parent does not exist until Stop, so the
        span must name its session and turn itself to be attributable."""
        session_id = "identity"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-ident", "2026-08-22T10:00:01.000Z", "tool-ident"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-ident"),
        )
        _append_tool_pair(config, session_id, "tool-ident")

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-ident")

        marker = hooks._read_open_turn(session_dir_)
        assert marker is not None
        job = _jobs(config)[0]
        assert [span["name"] for span in job["spans"]] == ["chat claude-sonnet-5", "tool: Read"]
        for span in job["spans"]:
            assert span["turn_seq"] == marker["turn_seq"]
            assert span["turn_span_id"] == marker["turn_span_id"]


class TestEmitLiveSpansSkipBreadcrumbs:
    """Every early return in `_emit_live_spans` assumes Stop-time
    reconstruction recovers the span later. Confirmed in practice (twice,
    against a live install) that assumption doesn't always hold -- a span
    that's actually lost looked identical to one correctly deferred, with
    nothing recorded at the skip site to tell them apart. These pin down
    exactly which reason gets logged for each path.
    """

    def test_no_open_turn_marker_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "no-marker"
        session_dir_ = session_dir(config.root, "claude", session_id)

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-1")

        skips = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_skipped"]
        assert any(
            "reason=no_open_turn_marker" in e["message"] and e["session_id"] == session_id
            for e in skips
        )
        assert _jobs(config) == []

    def test_requesting_call_id_not_found_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "no-requester"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        # No assistant frame anywhere mentions this tool_use_id, and no
        # local tool_call/tool_result pair exists for it either.

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "unclaimed-tool")

        skips = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_skipped"]
        assert any("reason=requesting_call_id_not_found" in e["message"] for e in skips)
        assert _jobs(config) == []

    def test_tool_call_not_paired_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "no-pair"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        # The transcript proves a requesting call exists for this
        # tool_use_id, but PreToolUse/PostToolUse never recorded the
        # matching tool_call/tool_result events locally.
        _append_frames(
            transcript,
            _assistant_frame("msg-orphan", "2026-08-22T10:00:01.000Z", "tool-orphan"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-orphan"),
        )

        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-orphan")

        skips = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_skipped"]
        assert any("reason=tool_call_not_paired" in e["message"] for e in skips)
        assert _jobs(config) == []

    def test_no_new_spans_already_committed_is_logged(
        self, monkeypatch: pytest.MonkeyPatch, config: Config, tmp_path: Path
    ) -> None:
        session_id = "already-committed"
        transcript = tmp_path / "transcript.jsonl"
        session_dir_ = _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-dup", "2026-08-22T10:00:01.000Z", "tool-dup"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-dup"),
        )
        _append_tool_pair(config, session_id, "tool-dup")
        # First call commits both the chat and tool spans.
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-dup")

        # Second call for the same tool_use_id has nothing fresh to export.
        live_spans.emit_live_spans(config, session_dir_, session_id, "/project", "tool-dup")

        skips = [e for e in _error_log_entries(config) if e["phase"] == "emit_live_spans_skipped"]
        assert any("reason=no_new_spans_already_committed" in e["message"] for e in skips)
        assert len(_jobs(config)) == 1


class TestPostToolUseIsolation:
    def test_disabled_export_still_records_result_silently(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        _stdin(
            monkeypatch,
            {
                "session_id": "disabled",
                "cwd": "/project",
                "tool_use_id": "tool-disabled",
                "tool_response": "done",
            },
        )

        hooks.post_tool_use()

        events = list(Store(Config.load()).reader("disabled").iter_events())
        captured = capsys.readouterr()
        assert events[-1]["t"] == "tool_result"
        assert captured.out == ""
        assert captured.err == ""

    def test_raising_export_still_records_result_silently(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config: Config,
        tmp_path: Path,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        session_id = "raising-export"
        transcript = tmp_path / "transcript.jsonl"
        _start_turn(monkeypatch, config, transcript, session_id=session_id)
        _append_frames(
            transcript,
            _assistant_frame("msg-raise", "2026-08-22T10:00:01.000Z", "tool-raise"),
            _user_tool_results("2026-08-22T10:00:02.000Z", "tool-raise"),
        )
        store = Store(config)
        store.append_event(
            session_id=session_id,
            platform="claude",
            cwd="/project",
            t="tool_call",
            data={
                "tool_name": "Read",
                "tool_use_id": "tool-raise",
                "tool_input": {"file_path": "raise.py"},
            },
        )
        monkeypatch.setattr(
            live_spans,
            "export_spans",
            lambda *args, **kwargs: (_ for _ in ()).throw(OSError("job write failed")),
        )
        _stdin(
            monkeypatch,
            {
                "session_id": session_id,
                "cwd": "/project",
                "tool_use_id": "tool-raise",
                "tool_response": "done",
            },
        )

        hooks.post_tool_use()

        events = list(Store(config).reader(session_id).iter_events())
        captured = capsys.readouterr()
        assert events[-1]["t"] == "tool_result"
        assert captured.out == ""
        assert captured.err == ""
