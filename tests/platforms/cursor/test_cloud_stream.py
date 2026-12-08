"""Hermetic tests for Cursor Cloud SSE stream projection and resume."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest

from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import session_dir
from thirdeye.platforms.cursor.cloud.client import CursorCloudClient, SSEEvent
from thirdeye.platforms.cursor.cloud.config import CursorCloudConfig
from thirdeye.platforms.cursor.cloud.state import read_cloud_state, update_cloud_state
from thirdeye.platforms.cursor.cloud.stream import (
    RunSyncOutcome,
    _extract_tool_error,
    _unwrap_interaction,
    extract_cloud_metadata,
    finalize_and_export_turn,
    stream_run_to_store,
)
from thirdeye.reader import SessionReader
from thirdeye.tags import TagStore


class _FakeStreamResponse:
    def __init__(self, body: str) -> None:
        self._buf = io.BytesIO(body.encode("utf-8"))
        self.status = 200
        self.headers: dict[str, str] = {}

    def readline(self, limit: int = -1) -> bytes:
        return self._buf.readline(limit)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def close(self) -> None:
        pass


def _sse_payload(events: list[tuple[str | None, str, dict[str, Any]]]) -> str:
    chunks: list[str] = []
    for eid, ev, data in events:
        if eid is not None:
            chunks.append(f"id: {eid}")
        chunks.append(f"event: {ev}")
        chunks.append(f"data: {json.dumps(data)}")
        chunks.append("")
    return "\n".join(chunks) + "\n"


def test_stream_coalesces_deltas_handles_tools_tags_and_exports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sse_body = _sse_payload(
        [
            ("1", "thinking", {"delta": "Let me ", "model": "grok-code-fast"}),
            ("2", "thinking", {"delta": "check files."}),
            ("3", "assistant", {"delta": "Running "}),
            ("4", "assistant", {"delta": "checks now."}),
            (
                "5",
                "interaction_update",
                {
                    "subtype": "tool-call-started",
                    "tool_call_id": "tc_1",
                    "tool_name": "shell",
                    "command": "pytest -q",
                },
            ),
            (
                "6",
                "interaction_update",
                {
                    "subtype": "tool-call-completed",
                    "tool_call_id": "tc_1",
                    "tool_name": "shell",
                    "status": "error",
                    "error": "1 test failed",
                    "exit_code": 1,
                },
            ),
            ("7", "assistant", {"delta": "Found one "}),
            ("8", "assistant", {"delta": "failure."}),
            (
                "9",
                "run_status",
                {
                    "status": "COMPLETED",
                    "input_tokens": 120,
                    "output_tokens": 45,
                    "durationMs": 950,
                },
            ),
        ]
    )

    def _transport(req: Any, timeout: float) -> _FakeStreamResponse:
        return _FakeStreamResponse(sse_body)

    live_calls: list[int] = []
    exported_turns: list[dict[str, Any]] = []
    completed_callbacks: list[tuple[str, str, RunSyncOutcome]] = []

    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.emit_live_interactions",
        lambda config, sd, sid, cwd, gen_id, through_seq: live_calls.append(through_seq),
    )
    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.export_turn",
        lambda config, sd, sid, platform, cwd, turn: exported_turns.append(turn),
    )

    cfg = Config(
        root=tmp_path,
        logfire=LogfireSettings(enabled=True, token="lf-test-token"),
    )
    client = CursorCloudClient(
        CursorCloudConfig(api_key="cur_key", api_base="https://api.example.test"),
        transport=_transport,
    )
    agent_meta = {
        "id": "bc_stream_1",
        "source": {"repository": "https://github.com/acme/demo"},
        "target": {
            "branchName": "feat/cloud-trace",
            "prUrl": "https://github.com/acme/demo/pull/42",
        },
    }
    run_meta = {
        "id": "run_100",
        "status": "RUNNING",
        "prompt": "Fix failing test #urgent #ci",
    }

    outcome = stream_run_to_store(
        cfg,
        client,
        "bc_stream_1",
        "run_100",
        agent_meta=agent_meta,
        run_meta=run_meta,
        export=True,
        on_run_completed=lambda aid, rid, out: completed_callbacks.append((aid, rid, out)),
    )

    assert outcome.finalized is True
    assert outcome.status == "COMPLETED"
    assert outcome.last_event_id == "9"
    assert outcome.exported is True
    assert len(completed_callbacks) == 1
    assert completed_callbacks[0][0] == "bc_stream_1"
    assert completed_callbacks[0][1] == "run_100"

    sd = session_dir(tmp_path, "cursor", "bc_stream_1")
    events = list(SessionReader(sd).iter_events())
    types = [ev["t"] for ev in events]
    assert types == [
        "user_message",
        "assistant_thought",
        "assistant_message",
        "tool_call",
        "tool_result",
        "assistant_message",
        "turn_stop",
    ]
    assert all(ev["data"]["generation_id"] == "run_100" for ev in events)
    assert all(ev["data"]["cursor_hosting"] == "cloud" for ev in events)
    assert events[1]["data"]["text"] == "Let me check files."
    assert events[2]["data"]["text"] == "Running checks now."
    assert events[4]["data"]["is_error"] is True
    assert events[4]["data"]["error"] == "1 test failed"
    assert events[5]["data"]["text"] == "Found one failure."

    # Live interactions emitted for thought, message, tool_result, and second message.
    assert len(live_calls) == 4

    # Tags: "cloud" + extracted hashtags.
    tags = TagStore(sd).unique_tags()
    assert {"cloud", "urgent", "ci"}.issubset(tags)

    # Built and exported turn carries cloud hosting + PR/branch/repo attributes.
    assert len(exported_turns) == 1
    turn = exported_turns[0]
    attrs = turn["attributes"]
    assert attrs["thirdeye.cursor.hosting"] == "cloud"
    assert attrs["cursor.cloud.agent_id"] == "bc_stream_1"
    assert attrs["cursor.cloud.run_id"] == "run_100"
    assert attrs["cursor.cloud.pr_url"] == "https://github.com/acme/demo/pull/42"
    assert attrs["cursor.cloud.branch"] == "feat/cloud-trace"
    assert attrs["cursor.cloud.repo_url"] == "https://github.com/acme/demo"
    assert turn["llm_calls"][0]["tool_calls"][0]["error"] == "1 test failed"

    state = read_cloud_state(tmp_path, "bc_stream_1")
    assert state["runs"]["run_100"]["finalized"] is True
    assert state["runs"]["run_100"]["seen_tool_call_ids"] == ["tc_1"]


def test_stream_resume_sends_last_event_id_and_skips_duplicates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_last_ids: list[str | None] = []
    batches = [
        [
            SSEEvent(id="1", event="assistant", data={"delta": "part 1 "}),
            SSEEvent(
                id="2",
                event="tool_call",
                data={"tool_call_id": "tc_resume", "tool_name": "read_file", "file_path": "a.py"},
            ),
        ],
        [
            # Even if server replays tc_resume call/result, state deduplicates.
            SSEEvent(
                id="2",
                event="tool_call",
                data={"tool_call_id": "tc_resume", "tool_name": "read_file", "file_path": "a.py"},
            ),
            SSEEvent(
                id="3",
                event="tool_result",
                data={"tool_call_id": "tc_resume", "tool_name": "read_file", "output": "ok"},
            ),
            SSEEvent(id="4", event="assistant", data={"delta": "done."}),
            SSEEvent(id="5", event="done", data={"status": "COMPLETED"}),
        ],
    ]

    class _FakeStreamingClient:
        def stream_run(self, agent_id: str, run_id: str, *, last_event_id: str | None = None):
            seen_last_ids.append(last_event_id)
            yield from batches.pop(0)

    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.export_turn",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not export")),
    )
    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.emit_live_interactions",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("should not emit live")),
    )

    cfg = Config(root=tmp_path)
    run_meta = {"id": "run_r1", "status": "RUNNING", "prompt": "Inspect a.py"}

    first = stream_run_to_store(
        cfg,
        _FakeStreamingClient(),  # type: ignore[arg-type]
        "bc_resume",
        "run_r1",
        run_meta=run_meta,
        export=False,
    )
    assert first.finalized is False
    assert first.last_event_id == "2"

    second = stream_run_to_store(
        cfg,
        _FakeStreamingClient(),  # type: ignore[arg-type]
        "bc_resume",
        "run_r1",
        run_meta=run_meta,
        export=False,
    )
    assert second.finalized is True
    assert second.last_event_id == "5"
    assert seen_last_ids == [None, "2"]

    sd = session_dir(tmp_path, "cursor", "bc_resume")
    events = list(SessionReader(sd).iter_events())
    # Exactly one user_message and one tool_call for tc_resume.
    assert sum(1 for ev in events if ev["t"] == "user_message") == 1
    assert sum(1 for ev in events if ev["t"] == "tool_call") == 1
    assert sum(1 for ev in events if ev["t"] == "tool_result") == 1
    assert sum(1 for ev in events if ev["t"] == "turn_stop") == 1

    # Calling again on an already-finalized run is a no-op.
    third = stream_run_to_store(
        cfg,
        _FakeStreamingClient(),  # type: ignore[arg-type]
        "bc_resume",
        "run_r1",
        run_meta=run_meta,
        export=False,
    )
    assert third.events_written == 0
    assert third.finalized is True


def test_extract_cloud_metadata_run_precedence_and_cwd_fallback(tmp_path: Path) -> None:
    agent_meta = {
        "prompt": "Agent prompt",
        "result": "Agent result",
        "model": "agent-model",
        "durationMs": 5000,
        "usage": {"inputTokens": 100, "outputTokens": 20},
        "source": {"repository": "https://github.com/acme/repo"},
    }
    run_meta = {
        "prompt": "Run prompt",
        "result": "Run result",
        "model": "run-model",
        "durationMs": 1200,
        "usage": {"inputTokens": 50, "outputTokens": 15},
    }
    meta = extract_cloud_metadata(run_meta, agent_meta)
    assert meta["prompt"] == "Run prompt"
    assert meta["result"] == "Run result"
    assert meta["model"] == "run-model"
    assert meta["duration_ms"] == 1200
    assert meta["usage"] == {"input_tokens": 50, "output_tokens": 15}
    # cwd must be None when omitted so persisted repo_url is not shadowed by os.getcwd().
    assert meta["cwd"] is None

    # Persisted repo_url in cloud state should become outcome.cwd when run/agent omit cwd & repo_url.
    def _seed(state: dict[str, Any]) -> None:
        state["repo_url"] = "https://github.com/acme/persisted"

    update_cloud_state(tmp_path, "bc_cwd", _seed)

    class _DoneClient:
        def stream_run(self, agent_id: str, run_id: str, *, last_event_id: str | None = None):
            yield SSEEvent(id="1", event="done", data={"status": "COMPLETED"})

    out = stream_run_to_store(
        Config(root=tmp_path),
        _DoneClient(),  # type: ignore[arg-type]
        "bc_cwd",
        "run_cwd",
        run_meta={"id": "run_cwd", "prompt": "Hi"},
        export=False,
    )
    assert out.cwd == "https://github.com/acme/persisted"


def test_sse_result_framing_tool_call_subtypes_and_tool_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.emit_live_interactions",
        lambda *args, **kwargs: None,
    )

    # _unwrap_interaction: tool_call + subtype & nested non-terminal tool_call.status
    assert _unwrap_interaction("tool_call", {"type": "tool_call", "subtype": "started"})[0] == (
        "tool-call-started"
    )
    assert _unwrap_interaction("tool_call", {"type": "tool_call", "subtype": "completed"})[0] == (
        "tool-call-completed"
    )
    assert _unwrap_interaction("tool_call", {"type": "tool_call", "subtype": "failed"})[0] == (
        "tool-call-failed"
    )
    assert (
        _unwrap_interaction(
            "interaction_update",
            {"tool_call": {"tool_call_id": "tc_r", "status": "running"}},
        )[0]
        == "tool-call-started"
    )
    assert (
        _unwrap_interaction(
            "interaction_update",
            {"tool_call": {"tool_call_id": "tc_r", "status": "completed"}},
        )[0]
        == "tool-call-completed"
    )

    # _extract_tool_error: {"error": None, "message": "Done"} is NOT an error; dict error is.
    assert _extract_tool_error({"error": None, "message": "Done"}, "tool-call-completed") == (
        False,
        "",
    )
    assert _extract_tool_error(
        {"error": {"message": "command timed out"}}, "tool-call-completed"
    ) == (True, "command timed out")
    assert _extract_tool_error({"error": {"detail": "bad arg"}}, "tool-call-completed") == (
        True,
        "bad arg",
    )

    # SSE `result` event without `status`, using `subtype` / `is_error`, skipping duplicate final_text
    class _ResultClient:
        def __init__(self, events: list[SSEEvent]) -> None:
            self._events = events

        def stream_run(self, agent_id: str, run_id: str, *, last_event_id: str | None = None):
            yield from self._events

    cfg = Config(root=tmp_path)
    out_ok = stream_run_to_store(
        cfg,
        _ResultClient(
            [
                SSEEvent(id="1", event="assistant", data={"delta": "Exact final answer"}),
                SSEEvent(
                    id="2",
                    event="result",
                    data={
                        "type": "result",
                        "subtype": "success",
                        "is_error": False,
                        "result": "Exact final answer",
                    },
                ),
            ]
        ),  # type: ignore[arg-type]
        "bc_res_ok",
        "run_res_ok",
        run_meta={"id": "run_res_ok", "prompt": "Go"},
        export=False,
    )
    assert out_ok.finalized is True
    assert out_ok.status == "COMPLETED"
    sd_ok = session_dir(tmp_path, "cursor", "bc_res_ok")
    asst_msgs = [ev for ev in SessionReader(sd_ok).iter_events() if ev["t"] == "assistant_message"]
    assert len(asst_msgs) == 1

    out_err = stream_run_to_store(
        cfg,
        _ResultClient(
            [
                SSEEvent(
                    id="1",
                    event="result",
                    data={"subtype": "error", "isError": True, "result": "Failed badly"},
                )
            ]
        ),  # type: ignore[arg-type]
        "bc_res_err",
        "run_res_err",
        run_meta={"id": "run_res_err", "prompt": "Go"},
        export=False,
    )
    assert out_err.finalized is True
    assert out_err.status == "FAILED"


def test_reconnect_skips_replayed_id_and_crash_recovery_avoids_duplicate_turn_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.emit_live_interactions",
        lambda *args, **kwargs: None,
    )

    batches = [
        [
            SSEEvent(id="1", event="assistant", data={"delta": "Part A"}),
        ],
        [
            # Replayed id="1" on reconnect must be skipped even for assistant deltas.
            SSEEvent(id="1", event="assistant", data={"delta": "Part A"}),
            SSEEvent(id="2", event="assistant", data={"delta": " Part B"}),
            SSEEvent(id="3", event="done", data={"status": "COMPLETED"}),
        ],
    ]

    class _ReplayClient:
        def stream_run(self, agent_id: str, run_id: str, *, last_event_id: str | None = None):
            yield from batches.pop(0)

    cfg = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="lf-tok"))
    first = stream_run_to_store(
        cfg,
        _ReplayClient(),  # type: ignore[arg-type]
        "bc_crash",
        "run_crash",
        run_meta={"id": "run_crash", "prompt": "Test"},
        export=False,
    )
    assert first.finalized is False
    assert read_cloud_state(tmp_path, "bc_crash")["runs"]["run_crash"]["assistant_message_emitted"]

    # Simulate crash inside export_turn after turn_stop has been appended & persisted.
    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.export_turn",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom during export")),
    )
    with pytest.raises(RuntimeError, match="boom during export"):
        stream_run_to_store(
            cfg,
            _ReplayClient(),  # type: ignore[arg-type]
            "bc_crash",
            "run_crash",
            run_meta={"id": "run_crash", "prompt": "Test"},
            export=True,
        )

    crashed_state = read_cloud_state(tmp_path, "bc_crash")["runs"]["run_crash"]
    assert crashed_state["finalized"] is False
    assert crashed_state["turn_stop_seq"] is not None

    # Recovery run succeeds without duplicating turn_stop or assistant_message.
    monkeypatch.setattr(
        "thirdeye.platforms.cursor.cloud.stream.export_turn",
        lambda *args, **kwargs: None,
    )

    class _EmptyDoneClient:
        def stream_run(self, agent_id: str, run_id: str, *, last_event_id: str | None = None):
            yield SSEEvent(id="4", event="done", data={"status": "COMPLETED"})

    recovered = stream_run_to_store(
        cfg,
        _EmptyDoneClient(),  # type: ignore[arg-type]
        "bc_crash",
        "run_crash",
        run_meta={"id": "run_crash", "prompt": "Test"},
        export=True,
    )
    assert recovered.finalized is True
    assert recovered.exported is True
    sd = session_dir(tmp_path, "cursor", "bc_crash")
    events = list(SessionReader(sd).iter_events())
    assert [ev["t"] for ev in events] == [
        "user_message",
        "assistant_message",
        "assistant_message",
        "turn_stop",
    ]
    assert [ev["data"]["text"] for ev in events if ev["t"] == "assistant_message"] == [
        "Part A",
        " Part B",
    ]

    # finalize_and_export_turn returns False when logfire is disabled/no token even if export=True.
    disabled_cfg = Config(root=tmp_path, logfire=LogfireSettings(enabled=False, token=None))
    assert (
        finalize_and_export_turn(
            disabled_cfg,
            sd=sd,
            agent_id="bc_crash",
            run_id="run_crash",
            cwd="/tmp",
            stop_seq=recovered.turn_stop_seq or 1,
            raw_status="COMPLETED",
            repo_url=None,
            branch_name=None,
            pr_url=None,
            export=True,
        )
        is False
    )
