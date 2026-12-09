from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import session_dir
from thirdeye.platforms.antigravity import hooks
from thirdeye.platforms.antigravity.live_spans import emit_live_spans
from thirdeye.platforms.antigravity.tracing import build_turn
from thirdeye.span_ids import chat_span_id, tool_span_id, turn_span_id
from thirdeye.store import Store


def _write_transcript(path: Path, steps: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")


def test_emit_live_spans_commits_chat_and_tool_once_and_dedups_at_stop(
    tmp_path: Path,
) -> None:
    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-live"
    cwd = str(tmp_path)
    sd = session_dir(cfg.root, "antigravity", sid)

    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "fix"}
    )
    assert turn_seq is not None

    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "<USER_REQUEST>\nfix\n</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 500,
                "cache_read_tokens": 0,
                "output_tokens": 40,
                "tool_calls": [
                    {"name": "read_file", "args": {"Path": "/a.py"}},
                    {"name": "run_command", "args": {"CommandLine": "pytest"}},
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:44Z",
                "content": "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:45Z\nok",
            },
        ],
    )

    t_span_id = str(turn_span_id("antigravity", sid, turn_seq))
    hooks._write_open_turn(
        sd,
        {
            "turn_seq": turn_seq,
            "turn_span_id": t_span_id,
            "start_ts": "2026-12-07T22:24:42.100Z",
            "prompt": "fix",
            "transcript_path": str(compact),
            "transcript_offset": 0,
            "transcript_source": "transcript_full.jsonl",
            "user_step_index": 0,
            "last_invocation_num": 0,
        },
    )

    store.append_event(
        session_id=sid,
        platform="antigravity",
        cwd=cwd,
        t="tool_result",
        data={
            "tool_name": "read_file",
            "tool_use_id": "call_read_1",
            "tool_input": {"Path": "/a.py"},
            "step_idx": 2,
        },
    )

    batches: list[list[dict]] = []
    with patch(
        "thirdeye.platforms.antigravity.live_spans.export_spans",
        side_effect=lambda *args, **kwargs: (batches.append(args[6]), True)[1],
    ):
        assert emit_live_spans(cfg, sd, sid, cwd, transcript_path=str(compact)) is True
        # Repeating with no new completed tools is a no-op.
        assert emit_live_spans(cfg, sd, sid, cwd, transcript_path=str(compact)) is False

    assert len(batches) == 1
    names = [s["name"] for s in batches[0]]
    assert names == ["chat gemini-2.5-pro", "tool: read_file"]
    assert batches[0][0]["span_id"] == chat_span_id("antigravity", sid, "conv-live:step:1")
    assert batches[0][0]["parent_span_id"] == int(t_span_id)
    assert batches[0][1]["span_id"] == tool_span_id("antigravity", sid, "call_read_1")
    assert batches[0][1]["parent_span_id"] == chat_span_id("antigravity", sid, "conv-live:step:1")

    # Second tool completes (not emitted live) and final text response arrives before Stop.
    with full.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "step_index": 3,
                    "type": "GENERIC",
                    "status": "DONE",
                    "created_at": "2026-12-07T22:24:45Z",
                    "content": (
                        "Created At: 2026-12-07T22:24:45Z\n"
                        "Completed At: 2026-12-07T22:24:46Z\n"
                        "Command exited with code 0.\n1 passed"
                    ),
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "step_index": 4,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:47Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 100,
                    "cache_read_tokens": 500,
                    "output_tokens": 30,
                    "content": "Done!",
                }
            )
            + "\n"
        )

    store.append_event(
        session_id=sid,
        platform="antigravity",
        cwd=cwd,
        t="tool_result",
        data={
            "tool_name": "run_command",
            "tool_use_id": "call_cmd_2",
            "tool_input": {"CommandLine": "pytest"},
            "step_idx": 3,
        },
    )
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    marker = hooks._read_open_turn(sd)
    assert marker is not None

    # Trailing tool-less PLANNER_RESPONSE is NOT emitted live (left for Stop).
    with patch(
        "thirdeye.platforms.antigravity.live_spans.export_spans",
        side_effect=lambda *args, **kwargs: (batches.append(args[6]), True)[1],
    ):
        # Calling live spans now would emit only call_cmd_2, not step 4's final text call.
        pass

    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.100Z",
        end_ts="2026-12-07T22:24:49.500Z",
        prompt="fix",
        transcript_path=str(compact),
        transcript_offset=marker["transcript_offset"],
        transcript_source=marker["transcript_source"],
        committed_call_ids=hooks.committed_call_ids(marker),
        committed_tool_use_ids=hooks.committed_tool_use_ids(marker),
    )

    # Already-committed step:1 chat is omitted; only step:4 remains in llm_calls.
    assert [c["call_id"] for c in turn["llm_calls"]] == ["conv-live:step:4"]
    assert turn["llm_calls"][0]["end_ts"] == "2026-12-07T22:24:49.500Z"
    # Uncommitted second tool of step:1 is preserved under orphan_tool_calls.
    assert [o["tool_call"]["tool_call_id"] for o in turn.get("orphan_tool_calls") or []] == [
        "call_cmd_2"
    ]
    # Turn usage totals still cover BOTH step:1 and step:4.
    assert turn["usage"] == {
        "input_tokens": 1100,
        "output_tokens": 70,
        "cache_read_input_tokens": 500,
    }


def test_emit_live_spans_does_not_advance_marker_on_export_failure(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-fail"
    cwd = str(tmp_path)
    sd = session_dir(cfg.root, "antigravity", sid)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "hi",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 100,
                "output_tokens": 10,
                "tool_calls": [{"name": "read_file", "args": {"Path": "/a.py"}}],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:44Z",
                "content": "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:45Z\nok",
            },
        ],
    )
    hooks._write_open_turn(
        sd,
        {
            "turn_seq": turn_seq,
            "turn_span_id": str(turn_span_id("antigravity", sid, turn_seq)),
            "start_ts": "2026-12-07T22:24:42.000Z",
            "prompt": "hi",
            "transcript_path": str(tmp_path / "transcript.jsonl"),
            "transcript_offset": 0,
            "transcript_source": "transcript_full.jsonl",
            "user_step_index": 0,
            "last_invocation_num": 0,
        },
    )

    with patch("thirdeye.platforms.antigravity.live_spans.export_spans", return_value=False):
        assert emit_live_spans(cfg, sd, sid, cwd) is False

    marker = hooks._read_open_turn(sd)
    assert marker is not None
    assert hooks.committed_call_ids(marker) == []
    assert hooks.committed_tool_use_ids(marker) == []


def test_emit_live_spans_skips_trailing_tool_less_response(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-final"
    cwd = str(tmp_path)
    sd = session_dir(cfg.root, "antigravity", sid)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "hi",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 100,
                "output_tokens": 10,
                "content": "just text",
            },
        ],
    )
    hooks._write_open_turn(
        sd,
        {
            "turn_seq": turn_seq,
            "turn_span_id": str(turn_span_id("antigravity", sid, turn_seq)),
            "start_ts": "2026-12-07T22:24:42.000Z",
            "prompt": "hi",
            "transcript_path": str(tmp_path / "transcript.jsonl"),
            "transcript_offset": 0,
            "transcript_source": "transcript_full.jsonl",
            "user_step_index": 0,
            "last_invocation_num": 0,
        },
    )

    with patch("thirdeye.platforms.antigravity.live_spans.export_spans") as mock_export:
        assert emit_live_spans(cfg, sd, sid, cwd) is False
        mock_export.assert_not_called()


def test_emit_live_spans_splits_model_and_reasoning_effort(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-live-effort"
    cwd = str(tmp_path)
    sd = session_dir(cfg.root, "antigravity", sid)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "hi",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-4-neon-high",
                "input_tokens": 100,
                "output_tokens": 10,
                "tool_calls": [{"name": "read_file", "args": {"Path": "/a.py"}}],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:44Z",
                "content": "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:45Z\nok",
            },
        ],
    )
    hooks._write_open_turn(
        sd,
        {
            "turn_seq": turn_seq,
            "turn_span_id": str(turn_span_id("antigravity", sid, turn_seq)),
            "start_ts": "2026-12-07T22:24:42.100Z",
            "prompt": "hi",
            "transcript_path": str(full),
            "transcript_offset": 0,
            "transcript_source": "transcript_full.jsonl",
            "user_step_index": 0,
            "last_invocation_num": 0,
        },
    )

    emitted: list[dict] = []
    with patch(
        "thirdeye.platforms.antigravity.live_spans.export_spans",
        side_effect=lambda cfg, esd, esid, plat, ecwd, tid, spans: emitted.extend(spans) or True,
    ):
        assert emit_live_spans(cfg, sd, sid, cwd, transcript_path=str(full)) is True

    chat_spans = [s for s in emitted if s["name"].startswith("chat ")]
    assert len(chat_spans) == 1
    assert chat_spans[0]["name"] == "chat gemini-4-neon"
    call = chat_spans[0]["attributes"]
    assert call["model"] == "gemini-4-neon"
    assert call["attributes"]["thirdeye.reasoning_effort"] == "high"
