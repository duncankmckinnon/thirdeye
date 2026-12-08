from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from thirdeye import otel_export
from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import session_dir
from thirdeye.platforms.grok.hooks import _write_open_turn
from thirdeye.platforms.grok.live_spans import emit_live_spans
from thirdeye.platforms.grok.tracing import (
    _MAX_SUBAGENT_DEPTH,
    build_turn,
    extract_turn_details,
    stop_to_status,
)
from thirdeye.platforms.grok.transcript import read_update_lines
from thirdeye.span_ids import chat_span_id, turn_span_id
from thirdeye.store import Store


def _write_updates(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")


def test_stop_to_status_mapping() -> None:
    assert stop_to_status("Stop", {"reason": "end_turn"}) == "completed"
    assert stop_to_status("StopFailure", {"error": "rate_limit"}) == "errored"
    assert stop_to_status("StopCancelled", {"reason": "user_interrupt"}) == "interrupted"
    assert stop_to_status("Stop", {}, {"errorKind": "api_error"}) == "errored"
    assert stop_to_status("Stop", {}, {"stopReason": "max_turns"}) == "interrupted"


def test_build_turn_correlates_updates_tools_subagents_and_cost(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "thirdeye")
    sid = "grok-trace-1"
    cwd = str(tmp_path / "repo")
    store = Store(cfg)

    with store.open_session(sid, platform="grok", cwd=cwd) as w:
        turn_seq = w.append("user_message", {"prompt": "inspect code"})
        w.append(
            "tool_result",
            {
                "tool_name": "bash",
                "tool_use_id": "tc-1",
                "tool_input": {"command": "ls"},
                "tool_response": "file.py",
                "duration_ms": 250,
                "is_backgrounded": True,
            },
        )
        w.append(
            "permission_denied",
            {"tool_name": "rm", "tool_use_id": "tc-2", "tool_input": {"path": "/"}},
        )
        stop_seq = w.append("assistant_message", {"response": "Found file.py"})

    sess_dir = tmp_path / "grok_sessions" / "_repo" / sid
    tx = sess_dir / "updates.jsonl"
    child_tx = tmp_path / "grok_sessions" / "_repo" / "child-1" / "updates.jsonl"
    _write_updates(
        child_tx,
        [
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "scan"},
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "child result"},
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "cp-1",
                    "usage": {
                        "inputTokens": 200,
                        "outputTokens": 50,
                        "costUsdTicks": 10_000_000,
                        "modelUsage": {
                            "grok-4.7": {
                                "inputTokens": 200,
                                "outputTokens": 50,
                                "costUsdTicks": 10_000_000,
                            }
                        },
                    },
                },
            },
        ],
    )
    _write_updates(
        tx,
        [
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "inspect code"},
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "agent_thought_chunk", "content": "Listing directory."},
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "bash",
                    "status": "in_progress",
                    "rawInput": {"command": "ls"},
                },
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-1",
                    "status": "completed",
                    "rawOutput": "file.py",
                },
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "subagent_spawned",
                    "agentId": "sub-1",
                    "sessionId": "child-1",
                    "label": "explorer",
                },
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "Found file.py"},
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:05Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-1",
                    "stopReason": "end_turn",
                    "elapsedMs": 4000,
                    "usage": {
                        "inputTokens": 1000,
                        "outputTokens": 200,
                        "cachedReadTokens": 600,
                        "reasoningTokens": 40,
                        "costUsdTicks": 50_000_000,
                        "usageIsIncomplete": False,
                        "costIsPartial": False,
                        "modelUsage": {
                            "grok-4.7": {
                                "inputTokens": 1000,
                                "outputTokens": 200,
                                "cachedReadTokens": 600,
                                "reasoningTokens": 40,
                                "costUsdTicks": 50_000_000,
                            }
                        },
                    },
                },
            },
        ],
    )

    sd = session_dir(cfg.root, "grok", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-08T00:00:01.000Z",
        end_ts="2026-12-08T00:00:05.000Z",
        prompt="inspect code",
        transcript_path=str(tx),
        model_id="grok-4.7",
    )

    assert len(turn["llm_calls"]) == 2
    first_call, second_call = turn["llm_calls"]
    assert first_call["usage"] == {}
    assert first_call["tool_calls"][0]["attributes"]["grok.tool.backgrounded"] is True
    assert first_call["tool_calls"][0]["attributes"]["thirdeye.tool.duration_ms"] == 250

    assert second_call["usage"] == {
        "input_tokens": 1000,
        "output_tokens": 200,
        "cache_read_input_tokens": 600,
        "reasoning_output_tokens": 40,
    }
    assert second_call["attributes"]["operation.cost"] == pytest.approx(0.005)
    assert second_call["attributes"]["thirdeye.cost_usd"] == pytest.approx(0.005)
    assert turn["attributes"]["thirdeye.cost_usd"] == pytest.approx(0.005)

    assert len(turn["permission_requests"]) == 1
    assert len(turn["subagents"]) == 1
    assert turn["subagents"][0]["output_message"] == "child result"
    assert turn["subagents"][0]["attributes"]["thirdeye.subagent.type"] == "explorer"


def test_build_turn_ignores_untrusted_cost_and_handles_live_committed_fallback(
    tmp_path: Path,
) -> None:
    cfg = Config(root=tmp_path / "thirdeye")
    sid = "grok-partial"
    store = Store(cfg)
    with store.open_session(sid, platform="grok", cwd="/proj") as w:
        turn_seq = w.append("user_message", {"prompt": "hi"})
        stop_seq = w.append("assistant_message", {"response": "partial"})

    tx = tmp_path / "updates.jsonl"
    _write_updates(
        tx,
        [
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "partial"},
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-1",
                    "usage": {
                        "inputTokens": 400,
                        "outputTokens": 50,
                        "costUsdTicks": 99_000_000,
                        "usageIsIncomplete": False,
                        "costIsPartial": True,
                    },
                },
            },
        ],
    )

    sd = session_dir(cfg.root, "grok", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-08T00:00:01.000Z",
        end_ts="2026-12-08T00:00:02.000Z",
        prompt="hi",
        transcript_path=str(tx),
        model_id="grok-4.7",
        committed_call_ids=[f"{sid}:turn:{turn_seq}:call:0"],
    )
    assert turn["llm_calls"] == []
    assert len(turn["accounting_calls"]) == 1
    assert "operation.cost" not in turn["accounting_calls"][0]["attributes"]
    assert "thirdeye.cost_usd" not in turn["attributes"]


def test_otel_export_uses_grok_build_agent_name_and_preserves_cost() -> None:
    call = {
        "call_id": "c1",
        "provider": "xai",
        "model": "grok-4.7",
        "start_ts": "2026-12-08T00:00:01.000Z",
        "end_ts": "2026-12-08T00:00:02.000Z",
        "input_messages": [{"role": "user", "parts": [{"type": "text", "content": "hi"}]}],
        "output_messages": [{"role": "assistant", "parts": [{"type": "text", "content": "ok"}]}],
        "usage": {"input_tokens": 100, "output_tokens": 20},
        "tool_calls": [],
        "attributes": {"operation.cost": 0.005, "thirdeye.cost_usd": 0.005},
    }
    attrs = otel_export._chat_attributes(call, session_id="s1", platform="grok", cwd="/proj")
    assert attrs["gen_ai.agent.name"] == "grok-build"
    assert attrs["gen_ai.provider.name"] == "xai"
    assert attrs["operation.cost"] == pytest.approx(0.005)
    assert attrs["thirdeye.cost_usd"] == pytest.approx(0.005)

    turn_ident = otel_export._identity_attributes(
        session_id="s1", platform="grok", cwd="/proj", model="grok-4.7"
    )
    assert turn_ident["gen_ai.agent.name"] == "grok-build[grok-4.7]"
    assert turn_ident["gen_ai.provider.name"] == "xai"


def test_multiturn_call_ids_and_chat_span_ids_distinct_and_match_live_spans(
    tmp_path: Path,
) -> None:
    cfg = Config(root=tmp_path / "thirdeye", logfire=LogfireSettings(enabled=True, token="tok"))
    sid = "grok-multiturn"
    cwd = str(tmp_path / "repo")
    store = Store(cfg)
    sd = session_dir(cfg.root, "grok", sid)
    tx = tmp_path / "updates.jsonl"

    # Turn 1
    with store.open_session(sid, platform="grok", cwd=cwd) as w:
        t1_seq = w.append("user_message", {"prompt": "first"})
        w.append("tool_result", {"tool_name": "bash", "tool_use_id": "tc-1", "tool_response": "1"})

    _write_updates(
        tx,
        [
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "first"},
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "bash",
                    "status": "completed",
                    "rawOutput": "1",
                },
            },
        ],
    )
    _write_open_turn(
        sd,
        {
            "turn_seq": t1_seq,
            "turn_span_id": str(turn_span_id("grok", sid, t1_seq)),
            "start_ts": "2026-12-08T00:00:01.000Z",
            "prompt": "first",
            "prompt_id": "p-1",
            "model_id": "grok-4.7",
            "transcript_path": str(tx),
            "transcript_offset": 0,
        },
    )
    t1_live_spans: list[dict] = []
    with patch(
        "thirdeye.platforms.grok.live_spans.export_spans",
        side_effect=lambda c, sdir, s, p, d, tid, spans: t1_live_spans.extend(spans) or True,
    ):
        assert emit_live_spans(cfg, sd, sid, cwd, transcript_path=str(tx)) is True

    with tx.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": sid,
                    "timestamp": "2026-12-08T00:00:03Z",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": "r1"},
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "sessionId": sid,
                    "timestamp": "2026-12-08T00:00:04Z",
                    "update": {"sessionUpdate": "turn_completed", "promptId": "p-1"},
                }
            )
            + "\n"
        )
    with store.open_session(sid, platform="grok", cwd=cwd) as w:
        t1_stop = w.append("assistant_message", {"response": "r1"})

    t1_turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=t1_seq,
        stop_seq=t1_stop,
        start_ts="2026-12-08T00:00:01.000Z",
        end_ts="2026-12-08T00:00:04.000Z",
        prompt="first",
        transcript_path=str(tx),
        transcript_offset=0,
        prompt_id="p-1",
        model_id="grok-4.7",
    )

    # Turn 2
    t2_offset = tx.stat().st_size
    with store.open_session(sid, platform="grok", cwd=cwd) as w:
        t2_seq = w.append("user_message", {"prompt": "second"})
        w.append("tool_result", {"tool_name": "bash", "tool_use_id": "tc-2", "tool_response": "2"})

    with tx.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": sid,
                    "timestamp": "2026-12-08T00:00:10Z",
                    "update": {"sessionUpdate": "user_message_chunk", "content": "second"},
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "sessionId": sid,
                    "timestamp": "2026-12-08T00:00:11Z",
                    "update": {
                        "sessionUpdate": "tool_call",
                        "toolCallId": "tc-2",
                        "title": "bash",
                        "status": "completed",
                        "rawOutput": "2",
                    },
                }
            )
            + "\n"
        )

    _write_open_turn(
        sd,
        {
            "turn_seq": t2_seq,
            "turn_span_id": str(turn_span_id("grok", sid, t2_seq)),
            "start_ts": "2026-12-08T00:00:10.000Z",
            "prompt": "second",
            "prompt_id": "p-2",
            "model_id": "grok-4.7",
            "transcript_path": str(tx),
            "transcript_offset": t2_offset,
        },
    )
    t2_live_spans: list[dict] = []
    with patch(
        "thirdeye.platforms.grok.live_spans.export_spans",
        side_effect=lambda c, sdir, s, p, d, tid, spans: t2_live_spans.extend(spans) or True,
    ):
        assert emit_live_spans(cfg, sd, sid, cwd, transcript_path=str(tx)) is True

    with tx.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": sid,
                    "timestamp": "2026-12-08T00:00:12Z",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": "r2"},
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "sessionId": sid,
                    "timestamp": "2026-12-08T00:00:13Z",
                    "update": {"sessionUpdate": "turn_completed", "promptId": "p-2"},
                }
            )
            + "\n"
        )
    with store.open_session(sid, platform="grok", cwd=cwd) as w:
        t2_stop = w.append("assistant_message", {"response": "r2"})

    t2_turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=t2_seq,
        stop_seq=t2_stop,
        start_ts="2026-12-08T00:00:10.000Z",
        end_ts="2026-12-08T00:00:13.000Z",
        prompt="second",
        transcript_path=str(tx),
        transcript_offset=t2_offset,
        prompt_id="p-2",
        model_id="grok-4.7",
    )

    t1_live_chat = next(s for s in t1_live_spans if s["name"].startswith("chat"))
    t2_live_chat = next(s for s in t2_live_spans if s["name"].startswith("chat"))

    assert t1_live_chat["attributes"]["call_id"] == t1_turn["llm_calls"][0]["call_id"]
    assert t1_live_chat["span_id"] == chat_span_id("grok", sid, t1_turn["llm_calls"][0]["call_id"])
    assert t2_live_chat["attributes"]["call_id"] == t2_turn["llm_calls"][0]["call_id"]
    assert t2_live_chat["span_id"] == chat_span_id("grok", sid, t2_turn["llm_calls"][0]["call_id"])

    t1_call_ids = {c["call_id"] for c in t1_turn["llm_calls"]}
    t2_call_ids = {c["call_id"] for c in t2_turn["llm_calls"]}
    assert t1_call_ids.isdisjoint(t2_call_ids)
    t1_span_ids = {chat_span_id("grok", sid, cid) for cid in t1_call_ids}
    t2_span_ids = {chat_span_id("grok", sid, cid) for cid in t2_call_ids}
    assert t1_span_ids.isdisjoint(t2_span_ids)


def test_extract_turn_details_flushes_step_on_consecutive_terminal_tool_calls(
    tmp_path: Path,
) -> None:
    tx = tmp_path / "updates.jsonl"
    _write_updates(
        tx,
        [
            {
                "sessionId": "s-seq",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "run two tools"},
            },
            {
                "sessionId": "s-seq",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "bash",
                    "status": "in_progress",
                },
            },
            {
                "sessionId": "s-seq",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-1",
                    "status": "completed",
                    "rawOutput": "out1",
                },
            },
            {
                "sessionId": "s-seq",
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-2",
                    "title": "read_file",
                    "status": "in_progress",
                },
            },
            {
                "sessionId": "s-seq",
                "timestamp": "2026-12-08T00:00:05Z",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-2",
                    "status": "completed",
                    "rawOutput": "out2",
                },
            },
            {
                "sessionId": "s-seq",
                "timestamp": "2026-12-08T00:00:06Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "done"},
            },
        ],
    )
    records, _ = read_update_lines(tx, 0)
    calls, _, _, _, _ = extract_turn_details(
        records,
        session_id="s-seq",
        model_id="grok-4.7",
        tool_events=[],
        turn_scope=1,
    )
    assert len(calls) == 3
    assert [tc["tool_call_id"] for tc in calls[0]["tool_calls"]] == ["tc-1"]
    assert [tc["tool_call_id"] for tc in calls[1]["tool_calls"]] == ["tc-2"]
    assert calls[1]["input_messages"] == [
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "tc-1", "response": "out1"}],
        }
    ]
    assert calls[2]["tool_calls"] == []
    assert calls[2]["input_messages"] == [
        {
            "role": "tool",
            "parts": [{"type": "tool_call_response", "id": "tc-2", "response": "out2"}],
        }
    ]

    # Parallel tool calls initiated before any terminal completion remain in one step.
    tx_par = tmp_path / "parallel.jsonl"
    _write_updates(
        tx_par,
        [
            {
                "sessionId": "s-par",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-a",
                    "title": "read_file",
                    "status": "in_progress",
                },
            },
            {
                "sessionId": "s-par",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-b",
                    "title": "read_file",
                    "status": "in_progress",
                },
            },
            {
                "sessionId": "s-par",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-a",
                    "status": "completed",
                },
            },
            {
                "sessionId": "s-par",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-b",
                    "status": "completed",
                },
            },
        ],
    )
    par_records, _ = read_update_lines(tx_par, 0)
    par_calls, _, _, _, _ = extract_turn_details(
        par_records,
        session_id="s-par",
        model_id="grok-4.7",
        tool_events=[],
        turn_scope=1,
    )
    assert len(par_calls) == 1
    assert [tc["tool_call_id"] for tc in par_calls[0]["tool_calls"]] == ["tc-a", "tc-b"]


def test_emit_live_spans_skips_in_progress_and_pending_tools(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "thirdeye", logfire=LogfireSettings(enabled=True, token="tok"))
    sid = "grok-live-gate"
    cwd = str(tmp_path / "repo")
    store = Store(cfg)
    sd = session_dir(cfg.root, "grok", sid)
    tx = tmp_path / "updates.jsonl"

    with store.open_session(sid, platform="grok", cwd=cwd) as w:
        t_seq = w.append("user_message", {"prompt": "check"})
        w.append(
            "tool_result", {"tool_name": "bash", "tool_use_id": "tc-done", "tool_response": "ok"}
        )

    _write_updates(
        tx,
        [
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-done",
                    "title": "bash",
                    "status": "completed",
                    "rawOutput": "ok",
                },
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-prog",
                    "title": "bash",
                    "status": "in_progress",
                    "rawOutput": "partial streaming output",
                },
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-pend",
                    "title": "bash",
                    "status": "pending",
                },
            },
        ],
    )
    _write_open_turn(
        sd,
        {
            "turn_seq": t_seq,
            "turn_span_id": str(turn_span_id("grok", sid, t_seq)),
            "start_ts": "2026-12-08T00:00:01.000Z",
            "prompt": "check",
            "model_id": "grok-4.7",
            "transcript_path": str(tx),
            "transcript_offset": 0,
        },
    )

    emitted: list[dict] = []
    with patch(
        "thirdeye.platforms.grok.live_spans.export_spans",
        side_effect=lambda c, sdir, s, p, d, tid, spans: emitted.extend(spans) or True,
    ):
        assert emit_live_spans(cfg, sd, sid, cwd, transcript_path=str(tx)) is True

    tool_ids = [s["tool_call_id"] for s in emitted if "tool_call_id" in s]
    assert tool_ids == ["tc-done"]
    marker_after = json.loads((sd / "grok-open-turn.json").read_text(encoding="utf-8"))
    assert marker_after["committed_tool_use_ids"] == ["tc-done"]

    # Trailing step with ONLY an in_progress tool (not in recorded_tool_ids) emits nothing.
    tx2 = tmp_path / "updates_only_in_progress.jsonl"
    _write_updates(
        tx2,
        [
            {
                "sessionId": "grok-only-prog",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-only-prog",
                    "title": "bash",
                    "status": "in_progress",
                    "rawOutput": "streaming",
                },
            }
        ],
    )
    sd2 = session_dir(cfg.root, "grok", "grok-only-prog")
    with store.open_session("grok-only-prog", platform="grok", cwd=cwd) as w:
        seq2 = w.append("user_message", {"prompt": "run"})
    _write_open_turn(
        sd2,
        {
            "turn_seq": seq2,
            "turn_span_id": str(turn_span_id("grok", "grok-only-prog", seq2)),
            "start_ts": "2026-12-08T00:00:01.000Z",
            "prompt": "run",
            "model_id": "grok-4.7",
            "transcript_path": str(tx2),
            "transcript_offset": 0,
        },
    )
    with patch("thirdeye.platforms.grok.live_spans.export_spans") as mock_exp:
        assert emit_live_spans(cfg, sd2, "grok-only-prog", cwd, transcript_path=str(tx2)) is False
        mock_exp.assert_not_called()


def test_subagent_multiturn_transcript_real_duration_and_meta_dedup(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "thirdeye")
    sid = "grok-parent-dedup"
    store = Store(cfg)
    with store.open_session(sid, platform="grok", cwd="/proj") as w:
        turn_seq = w.append("user_message", {"prompt": "delegate"})
        w.append("subagent_start", {"subagent_id": "sub-1", "subagent_type": "researcher"})
        w.append(
            "subagent_stop",
            {
                "subagent_id": "sub-1",
                "subagent_type": "researcher",
                "last_assistant_message": "hook final",
            },
        )
        stop_seq = w.append("assistant_message", {"response": "parent done"})

    sess_dir = tmp_path / "sessions" / "_proj" / sid
    tx = sess_dir / "updates.jsonl"
    child_tx = tmp_path / "sessions" / "_proj" / "child-1" / "updates.jsonl"
    meta_file = sess_dir / "subagents" / "sub-1" / "meta.json"
    meta_file.parent.mkdir(parents=True)
    meta_file.write_text(json.dumps({"sessionId": "child-1"}), encoding="utf-8")

    # Multi-turn child transcript.
    _write_updates(
        child_tx,
        [
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "child turn 1"},
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "step 1"},
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "cp-1",
                    "usage": {"inputTokens": 100, "outputTokens": 20},
                },
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:05Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "child turn 2"},
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:07Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "step 2"},
            },
            {
                "sessionId": "child-1",
                "timestamp": "2026-12-08T00:00:08Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "cp-2",
                    "usage": {"inputTokens": 150, "outputTokens": 30},
                },
            },
        ],
    )
    _write_updates(
        tx,
        [
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "delegate"},
            },
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "subagent_spawned",
                    "sessionId": "child-1",
                    "label": "researcher",
                },
            },
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:10Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "parent done"},
            },
        ],
    )

    sd = session_dir(cfg.root, "grok", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-08T00:00:01.000Z",
        end_ts="2026-12-08T00:00:10.000Z",
        prompt="delegate",
        transcript_path=str(tx),
        model_id="grok-4.7",
    )

    assert len(turn["subagents"]) == 1
    sub = turn["subagents"][0]
    assert sub["attributes"]["thirdeye.subagent.id"] == "sub-1"
    assert sub["attributes"]["grok.subagent.session_id"] == "child-1"
    assert len(sub["llm_calls"]) == 2
    assert sub["llm_calls"][1]["input_messages"] == [
        {"role": "user", "parts": [{"type": "text", "content": "child turn 2"}]}
    ]
    assert sub["usage"] == {"input_tokens": 250, "output_tokens": 50}


def test_subagent_uses_transcript_timestamps_for_real_duration(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "thirdeye")
    sid = "grok-sub-dur"
    store = Store(cfg)
    with store.open_session(sid, platform="grok", cwd="/proj") as w:
        turn_seq = w.append("user_message", {"prompt": "delegate"})
        stop_seq = w.append("assistant_message", {"response": "done"})

    sess_dir = tmp_path / "sessions" / "_proj" / sid
    tx = sess_dir / "updates.jsonl"
    child_tx = tmp_path / "sessions" / "_proj" / "child-dur" / "updates.jsonl"
    _write_updates(
        child_tx,
        [
            {
                "sessionId": "child-dur",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "work"},
            },
            {
                "sessionId": "child-dur",
                "timestamp": "2026-12-08T00:00:08Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "finished"},
            },
        ],
    )
    _write_updates(
        tx,
        [
            {
                "sessionId": sid,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "delegate"},
            },
            {
                "sessionId": sid,
                "update": {
                    "sessionUpdate": "subagent_spawned",
                    "sessionId": "child-dur",
                    "label": "worker",
                },
            },
        ],
    )
    sd = session_dir(cfg.root, "grok", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-08T00:00:01.000Z",
        end_ts="2026-12-08T00:00:10.000Z",
        prompt="delegate",
        transcript_path=str(tx),
        model_id="grok-4.7",
    )
    assert len(turn["subagents"]) == 1
    assert turn["subagents"][0]["start_ts"] == "2026-12-08T00:00:02.000Z"
    assert turn["subagents"][0]["end_ts"] == "2026-12-08T00:00:08.000Z"


def test_nested_subagents_recursive_up_to_max_depth(tmp_path: Path) -> None:
    cfg = Config(root=tmp_path / "thirdeye")
    sid = "grok-nested-root"
    store = Store(cfg)
    with store.open_session(sid, platform="grok", cwd="/proj") as w:
        turn_seq = w.append("user_message", {"prompt": "go deep"})
        stop_seq = w.append("assistant_message", {"response": "done"})

    sess_root = tmp_path / "sessions" / "_proj"
    # Build chain: root -> d0 -> d1 -> d2 -> d3 -> d4
    chain = [sid, "sub-d0", "sub-d1", "sub-d2", "sub-d3", "sub-d4"]
    for idx, cur_id in enumerate(chain):
        tx_path = sess_root / cur_id / "updates.jsonl"
        lines: list[dict] = [
            {
                "sessionId": cur_id,
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": f"task {idx}"},
            }
        ]
        if idx + 1 < len(chain):
            lines.append(
                {
                    "sessionId": cur_id,
                    "timestamp": "2026-12-08T00:00:02Z",
                    "update": {
                        "sessionUpdate": "subagent_spawned",
                        "sessionId": chain[idx + 1],
                        "label": f"worker-{idx}",
                    },
                }
            )
        lines.append(
            {
                "sessionId": cur_id,
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": f"done {idx}"},
            }
        )
        _write_updates(tx_path, lines)

    sd = session_dir(cfg.root, "grok", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-08T00:00:01.000Z",
        end_ts="2026-12-08T00:00:05.000Z",
        prompt="go deep",
        transcript_path=str(sess_root / sid / "updates.jsonl"),
        model_id="grok-4.7",
    )

    cur = turn
    depth_count = 0
    while cur["subagents"]:
        assert len(cur["subagents"]) == 1
        cur = cur["subagents"][0]
        depth_count += 1
    assert depth_count == _MAX_SUBAGENT_DEPTH


def test_cost_attributes_prices_when_operation_cost_is_none() -> None:
    attrs = otel_export._cost_attributes(
        {
            "operation.cost": None,
            "gen_ai.response.model": "claude-sonnet-4-5",
            "gen_ai.provider.name": "anthropic",
            "gen_ai.usage.input_tokens": 1000,
            "gen_ai.usage.output_tokens": 200,
        }
    )
    assert isinstance(attrs.get("operation.cost"), float)
    assert attrs["operation.cost"] > 0
