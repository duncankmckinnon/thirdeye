from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from thirdeye import otel_export
from thirdeye._compat.locking import LockMode, LockTimeout, locked_fd
from thirdeye.config import Config
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, session_dir, tags_path
from thirdeye.platforms.claude import hooks
from thirdeye.platforms.claude.constants import HOOK_EVENTS
from thirdeye.platforms.codex import interrupt_marker
from thirdeye.platforms.provenance import foreign_payload_reason
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.store import Store
from thirdeye.tags import TagStore
from thirdeye.usage.store import UsageStore


@pytest.fixture
def env(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    # Running the suite under a harness that exports WB_*/THIRDEYE_CAPTURE_ENV
    # would otherwise leak ambient env auto-tags into tag-store assertions.
    # Tests that exercise env capture set the variable themselves.
    monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
    return tmp_path


def _stdin(monkeypatch, payload: dict) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))


def test_hook_accepts_utf8_stdin_payload(monkeypatch, env: Path) -> None:
    payload = {"session_id": "utf8-session", "cwd": "/p", "source": "🤖 日本語 café"}
    stdin = io.TextIOWrapper(
        io.BytesIO(json.dumps(payload, ensure_ascii=False).encode("utf-8")), encoding="ascii"
    )
    monkeypatch.setattr("sys.stdin", stdin)

    hooks.session_start()

    events = list(Store(Config.load()).reader("utf8-session").iter_events())
    assert events[0]["data"]["source"] == payload["source"]


# -- _read_stdin ---------------------------------------------------------------


class TestReadStdin:
    def test_valid_json(self, monkeypatch):
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        result = hooks._read_stdin()
        assert result == {"session_id": "abc", "cwd": "/p"}

    def test_empty_stdin_returns_empty_dict(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", io.StringIO(""))
        assert hooks._read_stdin() == {}

    def test_invalid_json_returns_empty_dict(self, monkeypatch):
        monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
        assert hooks._read_stdin() == {}

    def test_io_error_returns_empty_dict(self, monkeypatch):
        class BrokenStdin:
            def read(self):
                raise OSError("broken pipe")

        monkeypatch.setattr("sys.stdin", BrokenStdin())
        assert hooks._read_stdin() == {}

    def test_nested_payload(self, monkeypatch):
        payload = {"session_id": "s", "nested": {"a": [1, 2, 3]}}
        _stdin(monkeypatch, payload)
        assert hooks._read_stdin() == payload


# -- _strip_payload ------------------------------------------------------------


class TestStripPayload:
    def test_removes_routing_keys(self):
        result = hooks._strip_payload({"session_id": "abc", "cwd": "/p", "prompt": "hi"})
        assert "session_id" not in result
        assert "cwd" not in result
        assert result == {"prompt": "hi"}

    def test_removes_transcript_paths(self):
        payload = {
            "session_id": "abc",
            "transcript_path": "/long/path/to/transcript.jsonl",
            "agent_transcript_path": "/long/path/to/agent.jsonl",
            "prompt": "hi",
        }
        assert hooks._strip_payload(payload) == {"prompt": "hi"}

    def test_preserves_other_keys(self):
        payload = {"session_id": "abc", "tool_name": "Read", "tool_input": {"x": 1}}
        result = hooks._strip_payload(payload)
        assert result == {"tool_name": "Read", "tool_input": {"x": 1}}

    def test_empty_dict(self):
        assert hooks._strip_payload({}) == {}

    def test_only_strip_keys(self):
        payload = {
            "session_id": "abc",
            "cwd": "/p",
            "transcript_path": "/x",
            "agent_transcript_path": "/y",
        }
        assert hooks._strip_payload(payload) == {}


# -- _emit ---------------------------------------------------------------------


class TestEmit:
    def test_returns_seq_on_success(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        payload = hooks._read_stdin()
        seq = hooks._emit("test_event", payload)
        assert isinstance(seq, int)
        assert seq >= 0

    def test_returns_none_without_session_id(self, monkeypatch, env: Path):
        assert hooks._emit("test_event", {"cwd": "/p"}) is None

    def test_returns_none_with_empty_session_id(self, monkeypatch, env: Path):
        assert hooks._emit("test_event", {"session_id": "", "cwd": "/p"}) is None

    def test_returns_none_with_none_session_id(self, monkeypatch, env: Path):
        assert hooks._emit("test_event", {"session_id": None, "cwd": "/p"}) is None

    def test_stores_event_with_correct_type(self, monkeypatch, env: Path):
        hooks._emit("my_type", {"session_id": "s1", "cwd": "/p", "key": "val"})
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert len(events) == 1
        assert events[0]["t"] == "my_type"

    def test_strips_routing_keys_from_data(self, monkeypatch, env: Path):
        hooks._emit("x", {"session_id": "s1", "cwd": "/p", "extra": 42})
        events = list(Store(Config.load()).reader("s1").iter_events())
        data = events[0].get("data", {})
        assert "session_id" not in data
        assert "cwd" not in data
        assert data["extra"] == 42

    def test_strips_transcript_paths_from_data(self, monkeypatch, env: Path):
        hooks._emit(
            "x",
            {
                "session_id": "s1",
                "cwd": "/p",
                "transcript_path": "/long/path.jsonl",
                "agent_transcript_path": "/long/agent.jsonl",
                "prompt": "hi",
            },
        )
        events = list(Store(Config.load()).reader("s1").iter_events())
        data = events[0].get("data", {})
        assert "transcript_path" not in data
        assert "agent_transcript_path" not in data
        assert data == {"prompt": "hi"}

    def test_uses_cwd_from_payload(self, monkeypatch, env: Path):
        hooks._emit("x", {"session_id": "s1", "cwd": "/my/project"})
        m = next(Store(Config.load()).list_sessions())
        assert m.cwd == "/my/project"

    def test_falls_back_to_os_cwd_when_no_cwd(self, monkeypatch, env: Path):
        monkeypatch.chdir(env)
        hooks._emit("x", {"session_id": "s1"})
        m = next(Store(Config.load()).list_sessions())
        assert m.cwd == str(env)


# -- session_start -------------------------------------------------------------


class TestSessionStart:
    def test_creates_session(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc-123", "cwd": "/proj/x", "source": "cli"})
        hooks.session_start()
        store = Store(Config.load())
        metas = list(store.list_sessions())
        assert len(metas) == 1
        m = metas[0]
        assert m.session_id == "abc-123"
        assert m.platform == "claude"
        assert m.cwd == "/proj/x"
        assert m.event_count == 1
        assert m.status == "open"

    def test_event_type_is_session_start(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[0]["t"] == "session_start"

    def test_stores_payload_fields_in_data(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "source": "cli"})
        hooks.session_start()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[0]["data"]["source"] == "cli"


# -- session_start env capture -> auto tags -----------------------------------


class TestSessionStartEnvTags:
    def _tags_lines(self, env: Path, sid: str) -> list[dict]:
        path = tags_path(session_dir(env, "claude", sid))
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    def test_no_patterns_set_writes_no_tags(self, monkeypatch, env: Path):
        monkeypatch.setenv("WB_PLAN", "p")
        monkeypatch.setenv("WB_STEP", "test#1")
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        assert not tags_path(session_dir(env, "claude", "s1")).exists()

    def test_matching_env_vars_become_auto_tags(self, monkeypatch, env: Path):
        monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "WB_*")
        monkeypatch.setenv("WB_PLAN", "p")
        monkeypatch.setenv("WB_STEP", "test#1")
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()

        events = list(Store(Config.load()).reader("s1").iter_events())
        start_seq = events[0]["seq"]

        lines = self._tags_lines(env, "s1")
        tags = {line["tag"] for line in lines}
        assert "plan-p" in tags
        assert "step-test#1" in tags
        for line in lines:
            assert line["op"] == "add"
            assert line["source"] == "auto"
            assert line["seq"] == start_seq

    def test_invalid_tag_value_is_skipped(self, monkeypatch, env: Path):
        monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "WB_*")
        monkeypatch.setenv("WB_PLAN", "p")
        monkeypatch.setenv("WB_X", "===")
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()

        lines = self._tags_lines(env, "s1")
        tags = {line["tag"] for line in lines}
        assert "plan-p" in tags
        assert not any(t.startswith("x-") for t in tags)

    def test_missing_session_id_writes_no_tags(self, monkeypatch, env: Path):
        monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "WB_*")
        monkeypatch.setenv("WB_PLAN", "p")
        _stdin(monkeypatch, {"cwd": "/p"})
        hooks.session_start()
        assert list(Store(Config.load()).list_sessions()) == []


# -- user_prompt_submit --------------------------------------------------------


class TestUserPromptSubmit:
    def test_appends_user_message(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc-123", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "abc-123", "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()
        store = Store(Config.load())
        events = list(store.reader("abc-123").iter_events())
        assert events[0]["t"] == "session_start"
        assert events[1]["t"] == "user_message"
        assert events[1]["data"]["prompt"] == "hello"
        assert "session_id" not in events[1].get("data", {})


# -- user_prompt_submit hashtag extraction -------------------------------------


class TestUserPromptHashtagExtract:
    def _tags_lines(self, env: Path, sid: str) -> list[dict]:
        path = tags_path(session_dir(env, "claude", sid))
        if not path.exists():
            return []
        out: list[dict] = []
        for line in path.read_text().splitlines():
            if line:
                out.append(json.loads(line))
        return out

    def test_extracts_hashtags_into_tag_store(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "let's #fix the #login-bug today",
            },
        )
        hooks.user_prompt_submit()

        store = Store(Config.load())
        events = list(store.reader("s1").iter_events())
        assert events[1]["t"] == "user_message"
        user_seq = events[1]["seq"]

        lines = self._tags_lines(env, "s1")
        assert len(lines) == 2
        tags = {line["tag"] for line in lines}
        assert tags == {"fix", "login-bug"}
        for line in lines:
            assert line["op"] == "add"
            assert line["source"] == "auto"
            assert line["seq"] == user_seq

        m = store.get_meta("s1")
        assert m.tag_count == 1

    def test_no_hashtags_does_not_create_tags_file(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "prompt": "just a plain prompt"})
        hooks.user_prompt_submit()
        path = tags_path(session_dir(env, "claude", "s1"))
        assert not path.exists() or path.read_text() == ""
        m = Store(Config.load()).get_meta("s1")
        assert m.tag_count == 0

    def test_missing_prompt_field_no_crash(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.user_prompt_submit()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "user_message"
        assert self._tags_lines(env, "s1") == []

    def test_null_prompt_no_crash(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "prompt": None})
        hooks.user_prompt_submit()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "user_message"
        assert self._tags_lines(env, "s1") == []

    def test_malformed_stdin_silent_noop(self, monkeypatch, env: Path):
        monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
        hooks.user_prompt_submit()
        assert list(Store(Config.load()).list_sessions()) == []


# -- user_prompt_submit open-turn marker offset --------------------------------


class TestOpenTurnCursor:
    def test_user_prompt_writes_platform_scoped_turn_span_id(self, monkeypatch, env: Path):
        sid = "marker-round-trip"
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()

        sd = session_dir(env, "claude", sid)
        marker = hooks._read_open_turn(sd)
        assert marker is not None
        event = SessionReader(sd).get_event(marker["turn_seq"])

        assert marker["turn_span_id"] == str(turn_span_id("claude", sid, marker["turn_seq"]))
        assert marker["last_frame_ts"] == event["ts"]
        assert marker["start_ts"] == event["ts"]

    def test_advance_updates_cursor_fields(self, monkeypatch, env: Path):
        sid = "advance"
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()
        sd = session_dir(env, "claude", sid)
        original = hooks._read_open_turn(sd)
        assert original is not None

        advanced = hooks._advance_turn_cursor(
            sd,
            expected_turn_seq=original["turn_seq"],
            offset=9182,
            last_frame_ts="2026-08-22T12:34:56.789Z",
        )

        marker = hooks._read_open_turn(sd)
        assert advanced is True
        assert marker is not None
        assert marker["transcript_offset"] == 9182
        assert marker["last_frame_ts"] == "2026-08-22T12:34:56.789Z"
        assert marker["turn_span_id"] == original["turn_span_id"]

    def test_advance_rejects_stale_turn_without_mutating_marker(self, monkeypatch, env: Path):
        sid = "stale-writer"
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()
        sd = session_dir(env, "claude", sid)
        before = hooks._read_open_turn(sd)
        assert before is not None

        advanced = hooks._advance_turn_cursor(
            sd,
            expected_turn_seq=before["turn_seq"] - 1,
            offset=999999,
            last_frame_ts="2099-01-01T00:00:00Z",
        )

        assert advanced is False
        assert hooks._read_open_turn(sd) == before

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("turn_seq", -1),
            ("turn_span_id", "0"),
            ("turn_span_id", str(2**64)),
            ("transcript_offset", -1),
            ("last_frame_ts", 123),
        ],
    )
    def test_reader_rejects_semantically_invalid_marker(
        self, monkeypatch, env: Path, field: str, value: object
    ):
        sid = "invalid-marker"
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()
        sd = session_dir(env, "claude", sid)
        marker = json.loads(hooks._open_turn_path(sd).read_text())
        marker[field] = value
        hooks._open_turn_path(sd).write_text(json.dumps(marker))

        assert hooks._read_open_turn(sd) is None

    def test_compare_and_delete_preserves_newer_marker(self, monkeypatch, env: Path):
        sid = "compare-delete"
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()
        sd = session_dir(env, "claude", sid)
        marker = hooks._read_open_turn(sd)
        assert marker is not None
        stale_seq = marker["turn_seq"]
        marker["turn_seq"] += 1
        marker["turn_span_id"] = str(turn_span_id("claude", sid, marker["turn_seq"]))
        hooks._write_open_turn(sd, marker)

        assert hooks._delete_open_turn(sd, expected_turn_seq=stale_seq) is False
        assert hooks._read_open_turn(sd) == marker

    def test_delete_rejects_marker_that_fails_shared_validation(self, monkeypatch, env: Path):
        sid = "invalid-delete"
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()
        sd = session_dir(env, "claude", sid)
        marker_path = hooks._open_turn_path(sd)
        marker = json.loads(marker_path.read_text())
        marker["last_frame_ts"] = 123
        marker_path.write_text(json.dumps(marker))

        assert hooks._delete_open_turn(sd, expected_turn_seq=marker["turn_seq"]) is False
        assert marker_path.exists()


def _hold_lock_in_subprocess(lock_path: Path) -> subprocess.Popen[str]:
    """Hold an exclusive compatibility lock from a separate hook process."""
    source_root = Path(__file__).parents[3] / "src"
    environment = os.environ | {"PYTHONPATH": str(source_root)}
    process = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys",
                    "from pathlib import Path",
                    "from thirdeye._compat.locking import LockMode, locked",
                    "with locked(Path(sys.argv[1]), LockMode.EXCLUSIVE):",
                    "    print('locked', flush=True)",
                    "    sys.stdin.readline()",
                ]
            ),
            str(lock_path),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=environment,
    )
    assert process.stdout is not None
    assert process.stdout.readline().strip() == "locked"
    return process


def _stop_lock_holder(process: subprocess.Popen[str]) -> None:
    assert process.stdin is not None
    process.stdin.close()
    process.wait(timeout=5)


class TestLockedOpenTurnBoundedRetry:
    """A background subagent's dispatching PostToolUse and its own
    SubagentStart can fire concurrently, both wanting this lock. Blocking
    indefinitely risks the harness's hook timeout killing the process with
    zero signal; every caller already tolerates a raised error (see
    TestHookInvocationBreadcrumbs and the `except OSError`/`except Exception`
    around every call site) and falls back to Stop-time reconstruction, so
    the lock must give up after a bounded wait instead of blocking forever.
    """

    def test_reentrant_acquire_does_not_deadlock(self, tmp_path: Path):
        depths = []
        with hooks._locked_open_turn(tmp_path, LockMode.EXCLUSIVE):
            depths.append(1)
            with hooks._locked_open_turn(tmp_path, LockMode.EXCLUSIVE):
                depths.append(2)
            with hooks._locked_open_turn(tmp_path, LockMode.EXCLUSIVE):
                depths.append(3)
        assert depths == [1, 2, 3]

    def test_shared_to_exclusive_upgrade_raises(self, tmp_path: Path):
        with hooks._locked_open_turn(tmp_path, LockMode.SHARED):
            with pytest.raises(RuntimeError, match="cannot upgrade a shared open-turn lock"):
                with hooks._locked_open_turn(tmp_path, LockMode.EXCLUSIVE):
                    pass

    def test_bounded_acquire_raises_when_subprocess_holds_lock(self, tmp_path: Path):
        lock_path = hooks._open_turn_lock_path(tmp_path)
        holder = _hold_lock_in_subprocess(lock_path)
        try:
            start = time.monotonic()
            with pytest.raises(LockTimeout):
                with hooks._locked_open_turn(tmp_path, LockMode.EXCLUSIVE):
                    pass
            elapsed = time.monotonic() - start
            assert 0.25 <= elapsed < 1.0
        finally:
            _stop_lock_holder(holder)

    def test_hook_survives_lock_timeout(self, monkeypatch, env: Path):
        sid = "lock-timeout"
        session = session_dir(env, "claude", sid)

        @contextlib.contextmanager
        def timing_out_lock(path: Path, mode: LockMode, *, timeout: float | None = None):
            assert path == hooks._open_turn_lock_path(session)
            assert timeout == 0.3
            raise LockTimeout("lock held by another hook process")
            yield

        monkeypatch.setattr(hooks, "locked", timing_out_lock)
        _stdin(monkeypatch, {"session_id": sid, "cwd": "/p", "prompt": "hello"})
        hooks.user_prompt_submit()

        assert list(Store(Config.load()).reader(sid).iter_events())[0]["t"] == "user_message"
        assert not hooks._open_turn_path(session).exists()

    def test_interrupt_marker_round_trips_under_lock(self, monkeypatch, tmp_path: Path):
        calls: list[tuple[int, LockMode, float | None]] = []

        @contextlib.contextmanager
        def tracking_locked_fd(fd: int, mode: LockMode, *, timeout: float | None = None):
            calls.append((fd, mode, timeout))
            with locked_fd(fd, mode, timeout=timeout):
                yield

        monkeypatch.setattr(interrupt_marker, "locked_fd", tracking_locked_fd)
        expected = {"turn_id": "turn-1", "input_message": "hello"}
        with interrupt_marker._locked_marker(tmp_path) as fd:
            interrupt_marker._write_locked(fd, expected)
        with interrupt_marker._locked_marker(tmp_path) as fd:
            os.lseek(fd, 0, os.SEEK_SET)
            assert json.loads(os.read(fd, 1 << 20)) == expected

        assert [mode for _, mode, _ in calls] == [LockMode.EXCLUSIVE, LockMode.EXCLUSIVE]
        assert [timeout for _, _, timeout in calls] == [0.3, 0.3]


class TestUserPromptSubmitTranscriptOffset:
    """The marker's starting `transcript_offset` is measured fresh from the
    transcript file, not inherited from the usage bookmark.

    The usage bookmark only advances at `Stop`, so an interrupted turn left it
    pointing at the *previous* turn's start — and the next turn's marker
    inherited that staleness, making `build_turn` re-parse and re-emit the
    previous turn's chat calls as duplicates.
    """

    def _marker(self, env: Path, sid: str) -> dict:
        return json.loads((session_dir(env, "claude", sid) / "claude-open-turn.json").read_text())

    def _append_frames(self, transcript: Path, n: int) -> None:
        with transcript.open("a", encoding="utf-8") as f:
            for i in range(n):
                f.write(json.dumps({"type": "assistant", "message": {"id": f"msg_{i}"}}) + "\n")

    def test_interrupted_turn_does_not_replay_previous_frames(
        self, monkeypatch, env: Path, tmp_path: Path
    ):
        transcript = tmp_path / "transcript.jsonl"
        transcript.write_text("")

        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()

        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "turn one",
                "transcript_path": str(transcript),
            },
        )
        hooks.user_prompt_submit()
        assert self._marker(env, "s1")["transcript_offset"] == 0

        # Turn 1 produces frames, then is interrupted — `stop()` never runs, so
        # the usage bookmark never advances.
        self._append_frames(transcript, 3)
        size_after_turn_1 = transcript.stat().st_size

        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "turn two",
                "transcript_path": str(transcript),
            },
        )
        hooks.user_prompt_submit()

        assert self._marker(env, "s1")["transcript_offset"] == size_after_turn_1

    def test_completed_turn_starts_next_marker_after_its_frames(
        self, monkeypatch, env: Path, tmp_path: Path
    ):
        transcript = tmp_path / "transcript.jsonl"
        transcript.write_text("")

        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()

        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "turn one",
                "transcript_path": str(transcript),
            },
        )
        hooks.user_prompt_submit()

        self._append_frames(transcript, 2)
        size_after_turn_1 = transcript.stat().st_size

        _stdin(
            monkeypatch,
            {"session_id": "s1", "cwd": "/p", "transcript_path": str(transcript)},
        )
        hooks.stop()

        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "turn two",
                "transcript_path": str(transcript),
            },
        )
        hooks.user_prompt_submit()

        assert self._marker(env, "s1")["transcript_offset"] == size_after_turn_1

    def test_missing_transcript_path_yields_zero(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "prompt": "hi"})
        hooks.user_prompt_submit()
        assert self._marker(env, "s1")["transcript_offset"] == 0

    def test_nonexistent_transcript_yields_zero(self, monkeypatch, env: Path, tmp_path: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "hi",
                "transcript_path": str(tmp_path / "does-not-exist.jsonl"),
            },
        )
        hooks.user_prompt_submit()
        assert self._marker(env, "s1")["transcript_offset"] == 0

    def test_directory_as_transcript_path_yields_zero(self, monkeypatch, env: Path, tmp_path: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {"session_id": "s1", "cwd": "/p", "prompt": "hi", "transcript_path": str(tmp_path)},
        )
        hooks.user_prompt_submit()
        assert self._marker(env, "s1")["transcript_offset"] == 0

    def test_usage_bookmark_is_left_untouched(self, monkeypatch, env: Path, tmp_path: Path):
        transcript = tmp_path / "transcript.jsonl"
        self._append_frames(transcript, 4)

        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()

        usage = UsageStore(session_dir(env, "claude", "s1"))
        usage.write_state(transcript_offset=17, last_seq=3)

        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "prompt": "hi",
                "transcript_path": str(transcript),
            },
        )
        hooks.user_prompt_submit()

        assert usage.read_state() == {"transcript_offset": 17, "last_seq": 3}
        assert self._marker(env, "s1")["transcript_offset"] == transcript.stat().st_size


# -- pre_tool_use --------------------------------------------------------------


class TestPreToolUse:
    def test_appends_tool_call(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {
                "session_id": "abc",
                "cwd": "/p",
                "tool_name": "Read",
                "tool_use_id": "tu_1",
                "tool_input": {"file_path": "x.py"},
            },
        )
        hooks.pre_tool_use()
        events = list(Store(Config.load()).reader("abc").iter_events())
        assert events[1]["t"] == "tool_call"
        assert events[1]["data"]["tool_name"] == "Read"
        assert events[1]["data"]["tool_use_id"] == "tu_1"
        assert events[1]["data"]["tool_input"] == {"file_path": "x.py"}


# -- post_tool_use -------------------------------------------------------------


class TestPostToolUse:
    def test_appends_tool_result(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {
                "session_id": "abc",
                "cwd": "/p",
                "tool_name": "Read",
                "tool_use_id": "tu_1",
                "tool_response": "<file contents>",
            },
        )
        hooks.post_tool_use()
        events = list(Store(Config.load()).reader("abc").iter_events())
        assert events[1]["t"] == "tool_result"
        assert events[1]["data"]["tool_response"] == "<file contents>"


# -- stop ----------------------------------------------------------------------


class TestStop:
    def test_appends_assistant_message(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "response": "done"})
        hooks.stop()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "assistant_message"
        assert events[1]["data"]["response"] == "done"

    def test_assistant_message_carries_no_usage_attributes(self, monkeypatch, env: Path):
        """Usage now rides on each LLM call's own span, not merged onto
        assistant_message's attributes — a span can't be amended once built,
        so there's no way to attach a turn-wide total to assistant_message
        without either delaying its export (which this codebase deliberately
        never does — see otel_export.py's module docstring) or losing
        per-call granularity, which the reasoning/content capture depends on.
        """
        transcript = Path(__file__).parent / "fixtures" / "transcript.jsonl"
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {"session_id": "s1", "cwd": "/p", "transcript_path": str(transcript)},
        )
        hooks.stop()

        events = list(Store(Config.load()).reader("s1").iter_events())
        assistant_message = next(e for e in events if e["t"] == "assistant_message")
        assert not any(k.startswith("gen_ai.") for k in assistant_message["data"])


# -- subagent_stop -------------------------------------------------------------


class TestSubagentStop:
    def test_appends_subagent_message(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "agent": "explore"})
        hooks.subagent_stop()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "subagent_message"
        assert events[1]["data"]["agent"] == "explore"


# -- hook invocation breadcrumbs ------------------------------------------------


def _error_log_entries(home: Path) -> list[dict]:
    log = home / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line]


# -- foreign payload provenance ------------------------------------------------


_FOREIGN_CURSOR_HOOKS = [
    ("pre_tool_use", "beforeShellExecution"),
    ("user_prompt_submit", "beforeSubmitPrompt"),
    ("stop", "stop"),
    ("subagent_stop", "subagentStop"),
    ("stop_failure", "afterAgentResponse"),
]


@pytest.mark.parametrize("handler_name,hook_event_name", _FOREIGN_CURSOR_HOOKS)
def test_foreign_cursor_payload_writes_no_claude_event(
    monkeypatch,
    env: Path,
    handler_name: str,
    hook_event_name: str,
):
    sid = f"foreign-{handler_name}"
    _stdin(monkeypatch, {"session_id": sid, "cwd": "/claude/project"})
    hooks.session_start()
    before = list(Store(Config.load()).reader(f"claude:{sid}").iter_events())

    _stdin(
        monkeypatch,
        {
            "session_id": sid,
            "cwd": "/cursor/project",
            "hook_event_name": hook_event_name,
            "cursor_version": "1.7.0",
            "prompt": "must not be stored",
            "response": "must not be stored",
            "error": "must not be stored",
        },
    )
    getattr(hooks, handler_name)()

    after = list(Store(Config.load()).reader(f"claude:{sid}").iter_events())
    assert after == before


def test_foreign_payload_does_not_change_open_turn_marker(monkeypatch, env: Path):
    sid = "foreign-marker"
    _stdin(
        monkeypatch,
        {
            "session_id": sid,
            "cwd": "/claude/project",
            "hook_event_name": "UserPromptSubmit",
            "prompt": "genuine Claude turn",
        },
    )
    hooks.user_prompt_submit()
    marker_path = hooks._open_turn_path(session_dir(env, "claude", sid))
    marker_before = marker_path.read_bytes()

    _stdin(
        monkeypatch,
        {
            "session_id": sid,
            "cwd": "/cursor/project",
            "hook_event_name": "stop",
            "cursor_version": "1.7.0",
            "response": "foreign completion",
        },
    )
    hooks.stop()

    assert marker_path.exists(), "foreign Stop must not close the genuine Claude turn"
    assert marker_path.read_bytes() == marker_before
    events = list(Store(Config.load()).reader(f"claude:{sid}").iter_events())
    assert [event["t"] for event in events] == ["user_message"]


# post_tool_use is the only handler with two guards -- its own and the one
# inside _emit -- so it is the only one that could ever double-log. pre_tool_use
# covers the ordinary single-guard shape.
@pytest.mark.parametrize("handler_name", ["pre_tool_use", "post_tool_use"])
def test_foreign_payload_logs_one_warning_with_reason_and_session(
    monkeypatch,
    env: Path,
    handler_name: str,
):
    payload = {
        "session_id": "foreign-warning-session",
        "cwd": "/cursor/project",
        "hook_event_name": "beforeShellExecution",
        "tool_use_id": "foreign-tool-use",
    }
    expected_reason = foreign_payload_reason(payload, expected="claude")
    assert expected_reason is not None
    _stdin(monkeypatch, payload)

    getattr(hooks, handler_name)()

    entries = _error_log_entries(env)
    assert len(entries) == 1
    assert entries[0]["level"] == "warn"
    assert entries[0]["phase"] == "foreign_payload"
    assert entries[0]["platform"] == "claude"
    assert entries[0]["session_id"] == "foreign-warning-session"
    assert expected_reason in entries[0]["message"]


def test_native_cursor_payload_shape_is_rejected_with_correlatable_session(
    monkeypatch,
    env: Path,
):
    # The shape Cursor actually sends: conversation_id rather than session_id,
    # camelCase event key, and a cursor_version marker. The breadcrumb has to
    # name the offending conversation or an operator cannot correlate it.
    _stdin(
        monkeypatch,
        {
            "conversation_id": "cursor-conversation-1",
            "hookEventName": "beforeShellExecution",
            "cursor_version": "1.7.0",
            "workspace_roots": ["/cursor/project"],
            "command": "rm -rf /",
        },
    )

    hooks.pre_tool_use()

    assert list(Store(Config.load()).list_sessions()) == []
    entries = _error_log_entries(env)
    assert len(entries) == 1
    assert entries[0]["phase"] == "foreign_payload"
    assert entries[0]["session_id"] == "cursor-conversation-1"


def test_native_cursor_camel_case_session_key_is_correlatable(monkeypatch, env: Path):
    _stdin(
        monkeypatch,
        {
            "conversationId": "cursor-conversation-2",
            "hookEventName": "afterShellExecution",
            "composer_mode": "agent",
        },
    )

    hooks.post_tool_use()

    entries = _error_log_entries(env)
    assert [entry["phase"] for entry in entries] == ["foreign_payload"]
    assert entries[0]["session_id"] == "cursor-conversation-2"


def test_foreign_payload_emits_no_hook_invoked_info_breadcrumb(monkeypatch, env: Path):
    _stdin(
        monkeypatch,
        {
            "session_id": "foreign-no-info",
            "cwd": "/cursor/project",
            "composer_mode": "agent",
        },
    )

    hooks.pre_tool_use()

    entries = _error_log_entries(env)
    assert [entry["phase"] for entry in entries] == ["foreign_payload"]
    assert entries[0]["level"] == "warn"


def test_genuine_claude_payload_records_unchanged(monkeypatch, env: Path):
    payload = {
        "session_id": "genuine-claude",
        "cwd": "/claude/project",
        "hook_event_name": "PreToolUse",
        "tool_name": "Read",
        "tool_use_id": "tool-1",
        "tool_input": {"file_path": "README.md"},
    }
    _stdin(monkeypatch, payload)

    hooks.pre_tool_use()

    events = list(Store(Config.load()).reader("claude:genuine-claude").iter_events())
    assert len(events) == 1
    assert events[0]["t"] == "tool_call"
    assert events[0]["data"] == {
        key: value for key, value in payload.items() if key not in {"session_id", "cwd"}
    }
    # An accepted payload keeps its hook_invoked breadcrumb, and gets no
    # foreign_payload entry.
    entries = _error_log_entries(env)
    assert [entry["phase"] for entry in entries] == ["hook_invoked"]
    assert entries[0]["level"] == "info"
    assert entries[0]["session_id"] == "genuine-claude"
    assert "tool-1" in entries[0]["message"]


def test_missing_hook_event_name_fails_open_and_records(monkeypatch, env: Path):
    _stdin(
        monkeypatch,
        {
            "session_id": "missing-event-name",
            "cwd": "/claude/project",
            "tool_name": "Read",
            "tool_use_id": "tool-without-event-name",
        },
    )

    hooks.pre_tool_use()

    events = list(Store(Config.load()).reader("claude:missing-event-name").iter_events())
    assert len(events) == 1
    assert events[0]["t"] == "tool_call"
    assert events[0]["data"]["tool_use_id"] == "tool-without-event-name"
    assert not any(entry["phase"] == "foreign_payload" for entry in _error_log_entries(env))


def test_rejection_writes_nothing_to_stdout_or_stderr(monkeypatch, env: Path, capsys):
    _stdin(
        monkeypatch,
        {
            "session_id": "foreign-silent",
            "cwd": "/cursor/project",
            "hook_event_name": "beforeSubmitPrompt",
        },
    )

    hooks.user_prompt_submit()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


@pytest.mark.parametrize(
    "handler_name",
    [
        "pre_tool_use",
        "post_tool_use",
        "user_prompt_submit",
        "stop",
        "subagent_stop",
        "stop_failure",
    ],
)
@pytest.mark.parametrize("decoded_payload", [[], "not-an-object", 1, True, None])
def test_non_object_json_payload_fails_open_without_side_effects(
    monkeypatch,
    env: Path,
    handler_name: str,
    decoded_payload: object,
):
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(decoded_payload)))

    getattr(hooks, handler_name)()

    assert list(Store(Config.load()).list_sessions()) == []
    # A non-object payload is handled exactly like an empty one: handlers that
    # always breadcrumb still log their info-level "hook_invoked" entry, but
    # nothing is stored and nothing is rejected as a foreign payload.
    entries = _error_log_entries(env)
    assert {entry["phase"] for entry in entries} <= {"hook_invoked"}
    assert all(entry["level"] == "info" for entry in entries)


def test_foreign_payload_skips_lifecycle_and_export_side_effects(monkeypatch, env: Path):
    def unexpected(*args, **kwargs):
        pytest.fail("foreign payload reached a Claude lifecycle or export side effect")

    from thirdeye import otel_export
    from thirdeye.platforms.claude import live_spans, usage

    monkeypatch.setattr(hooks, "capture_env", unexpected)
    monkeypatch.setattr(hooks, "_close_stale_turn_if_open", unexpected)
    monkeypatch.setattr(Store, "close_session", unexpected)
    monkeypatch.setattr(usage, "capture_usage_claude", unexpected)
    monkeypatch.setattr(live_spans, "emit_live_spans", unexpected)
    monkeypatch.setattr(otel_export, "export_turn", unexpected)
    monkeypatch.setattr(otel_export, "export_subagent_turn", unexpected)

    handlers = (
        hooks.session_start,
        hooks.post_tool_use,
        hooks.stop,
        hooks.subagent_stop,
        hooks.stop_failure,
        hooks.session_end,
    )
    for handler in handlers:
        _stdin(
            monkeypatch,
            {
                "session_id": f"foreign-side-effect-{handler.__name__}",
                "cwd": "/cursor/project",
                "hook_event_name": "stop",
                "cursor_version": "1.7.0",
                "tool_use_id": "foreign-tool",
            },
        )
        handler()


def test_foreign_payload_warning_write_failure_is_silent(monkeypatch, tmp_path: Path, capsys):
    # A regular file cannot contain the logs/ directory. This exercises the
    # logger's real filesystem fallback instead of replacing it with a mock
    # that raises before its stderr behavior can run.
    blocked_home = tmp_path / "not-a-directory"
    blocked_home.write_text("occupied")
    monkeypatch.setenv("THIRDEYE_HOME", str(blocked_home))
    _stdin(
        monkeypatch,
        {
            "session_id": "foreign-warning-failure",
            "cwd": "/cursor/project",
            "hook_event_name": "beforeShellExecution",
        },
    )

    hooks.pre_tool_use()

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_excessively_nested_json_fails_open(monkeypatch, env: Path):
    # CPython's JSON decoder raises RecursionError before it can classify this
    # as ordinary invalid JSON. Hook input must still never escape to the host.
    monkeypatch.setattr("sys.stdin", io.StringIO("[" * 10_000))

    hooks.pre_tool_use()

    assert list(Store(Config.load()).list_sessions()) == []


def test_provenance_classifier_failure_fails_open_and_records(monkeypatch, env: Path):
    def broken_classifier(payload, expected):
        raise ValueError("unexpected payload shape")

    monkeypatch.setattr(hooks, "foreign_payload_reason", broken_classifier)
    _stdin(
        monkeypatch,
        {
            "session_id": "classifier-failure",
            "cwd": "/claude/project",
            "hook_event_name": "PreToolUse",
            "tool_name": "Read",
        },
    )

    hooks.pre_tool_use()

    events = list(Store(Config.load()).reader("claude:classifier-failure").iter_events())
    assert [event["t"] for event in events] == ["tool_call"]


class TestHookInvocationBreadcrumbs:
    def test_post_tool_use_logs_breadcrumb_even_without_session_id(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"cwd": "/p", "tool_use_id": "tu_missing_session"})

        hooks.post_tool_use()

        entries = _error_log_entries(env)
        assert any(
            e["phase"] == "hook_invoked" and "tu_missing_session" in e["message"] for e in entries
        )

    def test_subagent_start_logs_breadcrumb_with_agent_id(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "agent_id": "agent-123"})

        hooks.subagent_start()

        entries = _error_log_entries(env)
        assert any(
            e["phase"] == "hook_invoked" and e["session_id"] == "s1" and "agent-123" in e["message"]
            for e in entries
        )

    def test_subagent_stop_logs_breadcrumb_even_without_session_id(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"cwd": "/p", "agent_id": "agent-456"})

        hooks.subagent_stop()

        entries = _error_log_entries(env)
        assert any(e["phase"] == "hook_invoked" and "agent-456" in e["message"] for e in entries)


# -- stop_failure --------------------------------------------------------------


class TestStopFailure:
    def test_appends_error(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "error": "timeout"})
        hooks.stop_failure()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "error"
        assert events[1]["data"]["error"] == "timeout"


# -- notification --------------------------------------------------------------


class TestNotification:
    def test_appends_notification(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "message": "task done"})
        hooks.notification()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "notification"
        assert events[1]["data"]["message"] == "task done"


# -- permission_request --------------------------------------------------------


class TestPermissionRequest:
    def test_appends_permission_request(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "tool_name": "Bash",
                "command": "rm -rf /",
            },
        )
        hooks.permission_request()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[1]["t"] == "permission_request"
        assert events[1]["data"]["tool_name"] == "Bash"


# -- new hook events (Claude Code 2.1.195) -------------------------------------


# (handler, mapped event type)
_NEW_HANDLERS = [
    ("post_tool_use_failure", "tool_result"),
    ("subagent_start", "subagent_start"),
    ("user_prompt_expansion", "user_prompt_expansion"),
    ("pre_compact", "compact_start"),
    ("post_compact", "compact_end"),
    ("permission_denied", "permission_denied"),
]


class TestNewHooks:
    @pytest.mark.parametrize("handler_name,event_type", _NEW_HANDLERS)
    def test_appends_one_event_of_mapped_type(
        self, monkeypatch, env: Path, handler_name: str, event_type: str
    ):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "extra": 42})
        getattr(hooks, handler_name)()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert len(events) == 1
        assert events[0]["t"] == event_type
        assert events[0]["data"]["extra"] == 42

    @pytest.mark.parametrize("handler_name,event_type", _NEW_HANDLERS)
    def test_strips_routing_keys(self, monkeypatch, env: Path, handler_name: str, event_type: str):
        _stdin(
            monkeypatch,
            {
                "session_id": "s1",
                "cwd": "/p",
                "transcript_path": "/long/path.jsonl",
                "agent_transcript_path": "/long/agent.jsonl",
                "kept": "yes",
            },
        )
        getattr(hooks, handler_name)()
        data = list(Store(Config.load()).reader("s1").iter_events())[0].get("data", {})
        assert "session_id" not in data
        assert "cwd" not in data
        assert "transcript_path" not in data
        assert "agent_transcript_path" not in data
        assert data == {"kept": "yes"}

    @pytest.mark.parametrize("handler_name,event_type", _NEW_HANDLERS)
    def test_missing_session_id_is_noop(
        self, monkeypatch, env: Path, handler_name: str, event_type: str
    ):
        _stdin(monkeypatch, {"cwd": "/p"})
        getattr(hooks, handler_name)()
        assert list(Store(Config.load()).list_sessions()) == []

    def test_pre_compact_preserves_trigger(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p", "trigger": "auto"})
        hooks.pre_compact()
        data = list(Store(Config.load()).reader("s1").iter_events())[0].get("data", {})
        assert data["trigger"] == "auto"


# -- session_end ---------------------------------------------------------------


class TestSessionEnd:
    def test_closes_session(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        hooks.session_end()
        store = Store(Config.load())
        m = next(store.list_sessions())
        assert m.status == "closed"
        assert m.ended_at is not None
        events = list(store.reader("abc").iter_events())
        assert events[-1]["t"] == "session_end"

    def test_appends_event_before_closing(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "abc", "cwd": "/p"})
        hooks.session_end()
        store = Store(Config.load())
        m = next(store.list_sessions())
        assert m.event_count == 2

    def test_session_end_no_session_id_is_noop(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"cwd": "/p"})
        hooks.session_end()
        assert list(Store(Config.load()).list_sessions()) == []


# -- silent noop edge cases ----------------------------------------------------


class TestSilentNoop:
    def test_missing_session_id_is_silent_noop(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"cwd": "/p"})
        hooks.user_prompt_submit()
        assert list(Store(Config.load()).list_sessions()) == []

    def test_invalid_json_is_silent_noop(self, monkeypatch, env: Path):
        monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
        hooks.session_start()
        assert list(Store(Config.load()).list_sessions()) == []

    def test_empty_stdin_is_silent_noop(self, monkeypatch, env: Path):
        monkeypatch.setattr("sys.stdin", io.StringIO(""))
        hooks.session_start()
        assert list(Store(Config.load()).list_sessions()) == []

    def test_broken_stdin_is_silent_noop(self, monkeypatch, env: Path):
        class BrokenStdin:
            def read(self):
                raise OSError("broken pipe")

        monkeypatch.setattr("sys.stdin", BrokenStdin())
        hooks.pre_tool_use()
        assert list(Store(Config.load()).list_sessions()) == []

    def test_empty_session_id_is_noop(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "", "cwd": "/p"})
        hooks.stop()
        assert list(Store(Config.load()).list_sessions()) == []

    def test_null_session_id_is_noop(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": None, "cwd": "/p"})
        hooks.notification()
        assert list(Store(Config.load()).list_sessions()) == []


# -- no stdout output ----------------------------------------------------------


class TestNoStdout:
    def test_hooks_do_not_print_to_stdout(self, monkeypatch, env: Path, capsys):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_noop_hooks_do_not_print_to_stdout(self, monkeypatch, env: Path, capsys):
        _stdin(monkeypatch, {"cwd": "/p"})
        hooks.user_prompt_submit()
        captured = capsys.readouterr()
        assert captured.out == ""

    def test_session_end_does_not_print_to_stdout(self, monkeypatch, env: Path, capsys):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_end()
        captured = capsys.readouterr()
        assert captured.out == ""


# -- all event types route correctly -------------------------------------------


class TestAllEventTypesRoute:
    def test_all_event_types_route_correctly(self, monkeypatch, env: Path):
        expected = [
            (hooks.session_start, "session_start"),
            (hooks.user_prompt_submit, "user_message"),
            (hooks.pre_tool_use, "tool_call"),
            (hooks.post_tool_use, "tool_result"),
            (hooks.stop, "assistant_message"),
            (hooks.subagent_stop, "subagent_message"),
            (hooks.stop_failure, "error"),
            (hooks.notification, "notification"),
            (hooks.permission_request, "permission_request"),
            (hooks.session_end, "session_end"),
        ]
        for fn, t in expected:
            _stdin(monkeypatch, {"session_id": "s", "cwd": "/p"})
            fn()
        events = list(Store(Config.load()).reader("s").iter_events())
        assert [e["t"] for e in events] == [t for _, t in expected]


# -- platform constant ---------------------------------------------------------


class TestPlatformConstant:
    def test_platform_is_claude(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/p"})
        hooks.session_start()
        m = next(Store(Config.load()).list_sessions())
        assert m.platform == "claude"

    def test_platform_constant_value(self):
        assert hooks._PLATFORM == "claude"


# -- multiple sessions ---------------------------------------------------------


class TestMultipleSessions:
    def test_different_sessions_are_independent(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/a"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s2", "cwd": "/b"})
        hooks.session_start()
        store = Store(Config.load())
        metas = sorted(store.list_sessions(), key=lambda m: m.session_id)
        assert len(metas) == 2
        assert metas[0].session_id == "s1"
        assert metas[0].cwd == "/a"
        assert metas[1].session_id == "s2"
        assert metas[1].cwd == "/b"

    def test_closing_one_session_does_not_affect_other(self, monkeypatch, env: Path):
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/a"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s2", "cwd": "/b"})
        hooks.session_start()
        _stdin(monkeypatch, {"session_id": "s1", "cwd": "/a"})
        hooks.session_end()
        store = Store(Config.load())
        metas = {m.session_id: m for m in store.list_sessions()}
        assert metas["s1"].status == "closed"
        assert metas["s2"].status == "open"


# -- complex payload preservation ----------------------------------------------


class TestPayloadPreservation:
    def test_nested_dict_preserved(self, monkeypatch, env: Path):
        payload = {
            "session_id": "s1",
            "cwd": "/p",
            "tool_input": {"nested": {"deep": True, "list": [1, 2, 3]}},
        }
        _stdin(monkeypatch, payload)
        hooks.pre_tool_use()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[0]["data"]["tool_input"] == {"nested": {"deep": True, "list": [1, 2, 3]}}

    def test_large_payload(self, monkeypatch, env: Path):
        big_data = {"session_id": "s1", "cwd": "/p", "content": "x" * 10000}
        _stdin(monkeypatch, big_data)
        hooks.stop()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert len(events[0]["data"]["content"]) == 10000

    def test_payload_with_special_chars(self, monkeypatch, env: Path):
        payload = {
            "session_id": "s1",
            "cwd": "/p",
            "text": "line1\nline2\ttab\r\nwindows",
        }
        _stdin(monkeypatch, payload)
        hooks.user_prompt_submit()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[0]["data"]["text"] == "line1\nline2\ttab\r\nwindows"

    def test_unicode_payload(self, monkeypatch, env: Path):
        payload = {"session_id": "s1", "cwd": "/p", "text": "hello world"}
        _stdin(monkeypatch, payload)
        hooks.notification()
        events = list(Store(Config.load()).reader("s1").iter_events())
        assert events[0]["data"]["text"] == "hello world"


# -- cloud sessions and the project-hook guard ----------------------------------


@pytest.mark.parametrize("script", sorted(HOOK_EVENTS.values()))
def test_project_hook_skipped_when_user_hooks_installed(
    monkeypatch, env: Path, script: str
) -> None:
    monkeypatch.setenv("THIRDEYE_CLAUDE_PROJECT", "1")
    asked: list[str] = []
    monkeypatch.setattr(hooks, "should_stand_down", lambda name: asked.append(name) or True)
    _stdin(monkeypatch, {"session_id": "skipped", "cwd": "/p", "prompt": "hi"})
    hook = getattr(hooks, script.removeprefix("thirdeye-claude-").replace("-", "_"))

    hook()

    assert asked == [script]
    assert not session_dir(env, "claude", "skipped").exists()
    assert sys.stdin.read() == ""  # payload was drained


def test_partial_user_install_skips_only_its_own_hooks(
    monkeypatch, env: Path, tmp_path: Path
) -> None:
    settings = tmp_path / "user-settings.json"
    monkeypatch.setattr("thirdeye.platforms.claude.install.SETTINGS_FILE", settings)
    installed = {"Stop", "SessionStart"}
    settings.write_text(
        json.dumps(
            {
                "hooks": {
                    event: [
                        {"hooks": [{"type": "command", "command": f"/bin/{HOOK_EVENTS[event]}"}]}
                    ]
                    for event in installed
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("THIRDEYE_CLAUDE_PROJECT", "1")

    for event, script in HOOK_EVENTS.items():
        _stdin(monkeypatch, {"session_id": event, "cwd": "/p"})
        getattr(hooks, script.removeprefix("thirdeye-claude-").replace("-", "_"))()

    ran = {event for event in HOOK_EVENTS if session_dir(env, "claude", event).exists()}
    assert ran == set(HOOK_EVENTS) - installed


def test_project_hook_runs_when_guard_check_raises(monkeypatch, env: Path) -> None:
    def broken(script: str) -> bool:
        raise RuntimeError("boom")

    monkeypatch.setattr(hooks, "should_stand_down", broken)
    _stdin(monkeypatch, {"session_id": "guard-error", "cwd": "/p"})

    hooks.session_start()

    events = list(Store(Config.load()).reader("guard-error").iter_events())
    assert [e["t"] for e in events] == ["session_start"]


def test_cloud_session_start_tags_and_records_remote(monkeypatch, env: Path) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    monkeypatch.setenv("CLAUDE_CODE_REMOTE_SESSION_ID", "cse_abc")
    _stdin(monkeypatch, {"session_id": "cloud-session", "cwd": "/p"})

    hooks.session_start()

    sd = session_dir(env, "claude", "cloud-session")
    assert "cloud" in TagStore(sd).unique_tags()
    extra = read_meta(meta_path(sd)).extra
    assert extra["remote_session_id"] == "cse_abc"
    assert extra["remote_url"] == "https://claude.ai/code/session_abc"


def test_local_session_start_has_no_cloud_tag_or_remote(monkeypatch, env: Path) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE_SESSION_ID", "cse_abc")
    _stdin(monkeypatch, {"session_id": "local-session", "cwd": "/p"})

    hooks.session_start()

    sd = session_dir(env, "claude", "local-session")
    assert "cloud" not in TagStore(sd).unique_tags()
    assert read_meta(meta_path(sd)).extra == {}


# -- cloud shipping ------------------------------------------------------------


_SHIPPING_HOOKS = ["stop", "subagent_stop", "stop_failure", "session_end"]


def _record_shipping(monkeypatch) -> list[tuple]:
    calls: list[tuple] = []
    monkeypatch.setattr(
        "thirdeye.otel_worker.drain_queued",
        lambda root, *, timeout_s: calls.append(("drain", root, timeout_s)),
    )
    monkeypatch.setattr(
        "thirdeye.platforms.claude.cloud_ship.ship_raw",
        lambda config, sd, sid, *, budget_s=None: calls.append(("ship", sd, sid, budget_s)),
    )
    return calls


@pytest.mark.parametrize("name", ["stop", "subagent_stop", "stop_failure"])
def test_turn_end_hooks_drain_then_ship_in_cloud(monkeypatch, env: Path, name: str) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    calls = _record_shipping(monkeypatch)
    _stdin(monkeypatch, {"session_id": "ship-me", "cwd": "/p"})

    getattr(hooks, name)()

    assert calls == [
        ("drain", env, 3.0),
        ("ship", session_dir(env, "claude", "ship-me"), "ship-me", None),
    ]


@pytest.mark.parametrize("name", _SHIPPING_HOOKS)
def test_turn_end_hooks_do_not_ship_locally(monkeypatch, env: Path, name: str) -> None:
    calls = _record_shipping(monkeypatch)
    _stdin(monkeypatch, {"session_id": "local", "cwd": "/p"})

    getattr(hooks, name)()

    assert calls == []


@pytest.mark.parametrize(("sync_timeout_ms", "budget"), [(None, 1.0), ("500", 0.5)])
def test_session_end_ships_briefly_without_draining(
    monkeypatch, env: Path, sync_timeout_ms: str | None, budget: float
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    if sync_timeout_ms is not None:
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", sync_timeout_ms)
    calls = _record_shipping(monkeypatch)
    _stdin(monkeypatch, {"session_id": "ending", "cwd": "/p"})

    hooks.session_end()

    assert calls == [("ship", session_dir(env, "claude", "ending"), "ending", budget)]


def _logged(env: Path, phase: str) -> list[dict]:
    log = env / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    entries = [json.loads(line) for line in log.read_text().splitlines() if line]
    return [entry for entry in entries if entry["phase"] == phase]


def _boom(*args, **kwargs):
    raise RuntimeError("boom")


@pytest.mark.parametrize(
    ("drain", "error_class"), [(lambda *a, **kw: False, ""), (_boom, "RuntimeError")]
)
def test_failed_drain_is_logged_and_shipping_still_runs(
    monkeypatch, env: Path, capsys, drain, error_class: str
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    calls = _record_shipping(monkeypatch)
    monkeypatch.setattr("thirdeye.otel_worker.drain_queued", drain)
    _stdin(monkeypatch, {"session_id": "s", "cwd": "/p"})

    hooks.stop()

    assert [call[0] for call in calls] == ["ship"]
    (entry,) = _logged(env, "claude_cloud_drain")
    assert (entry["level"], entry["session_id"], entry["error_class"]) == ("warn", "s", error_class)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("failure", ["import", "ship"])
def test_shipping_failure_is_logged_and_the_hook_returns(
    monkeypatch, env: Path, capsys, failure: str
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    _record_shipping(monkeypatch)
    if failure == "import":
        monkeypatch.delattr("thirdeye.platforms.claude.cloud_ship")
        monkeypatch.setitem(sys.modules, "thirdeye.platforms.claude.cloud_ship", None)
    else:
        monkeypatch.setattr("thirdeye.platforms.claude.cloud_ship.ship_raw", _boom)
    _stdin(monkeypatch, {"session_id": "s", "cwd": "/p"})

    hooks.stop()

    (entry,) = _logged(env, "claude_cloud_ship")
    assert entry["error_class"] == (
        "ModuleNotFoundError" if failure == "import" else "RuntimeError"
    )
    assert capsys.readouterr().out == ""


def test_sync_mode_implied_in_cloud(monkeypatch) -> None:
    monkeypatch.delenv("THIRDEYE_OTEL_SYNC", raising=False)
    assert otel_export._sync_mode_enabled() is False
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    assert otel_export._sync_mode_enabled() is True


def test_user_hook_in_a_cloud_vm_stands_down_for_the_repository_hooks(
    monkeypatch, env: Path, tmp_path: Path
) -> None:
    """A VM set up by the environment script, running a repository that has its own hooks."""
    from thirdeye.platforms.claude.project_install import install_project_hooks

    repo = tmp_path / "repo"
    install_project_hooks(repo)
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(repo))

    _stdin(monkeypatch, {"session_id": "both", "cwd": str(repo), "prompt": "hi"})
    hooks.user_prompt_submit()
    assert not session_dir(env, "claude", "both").exists()

    # The repository's hook, as its shim runs it, records the event.
    monkeypatch.setenv("THIRDEYE_CLAUDE_PROJECT", "1")
    _stdin(monkeypatch, {"session_id": "both", "cwd": str(repo), "prompt": "hi"})
    hooks.user_prompt_submit()
    assert len(list(Store(Config.load()).reader("both").iter_events())) == 1


def test_user_hook_in_a_cloud_vm_records_when_the_repository_has_no_hooks(
    monkeypatch, env: Path, tmp_path: Path
) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path))

    _stdin(monkeypatch, {"session_id": "vm-only", "cwd": str(tmp_path), "prompt": "hi"})
    hooks.user_prompt_submit()

    assert len(list(Store(Config.load()).reader("vm-only").iter_events())) == 1
