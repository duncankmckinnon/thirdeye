"""Hermetic tests for hook-only Copilot turn reconstruction and VS Code hook compatibility."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

from thirdeye.platforms.copilot import hooks as hooks_mod
from thirdeye.platforms.copilot.hook_payload import parse_hook
from thirdeye.platforms.copilot.hook_turns import build_hook_only_turns
from thirdeye.platforms.copilot.turns import build_turns
from thirdeye.platforms.copilot.types import SourceRecord


def _hook_rec(
    event: str,
    payload: dict[str, Any],
    *,
    ts: str,
    obs_id: str,
) -> SourceRecord:
    return parse_hook(event, payload, {}, observed_at=ts, observation_id=obs_id)


def test_hook_only_turn_reconstruction_complete_cycle() -> None:
    sid = "11111111-1111-1111-1111-111111111111"
    records = [
        _hook_rec(
            "sessionStart",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:00.000Z", "model": "claude-sonnet-4"},
            ts="2026-09-10T12:00:00.000Z",
            obs_id="obs-1",
        ),
        _hook_rec(
            "userPromptSubmitted",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:01.000Z", "prompt": "Fix the bug"},
            ts="2026-09-10T12:00:01.000Z",
            obs_id="obs-2",
        ),
        _hook_rec(
            "preToolUse",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:02.000Z",
                "toolName": "read_file",
                "toolCallId": "tc-1",
            },
            ts="2026-09-10T12:00:02.000Z",
            obs_id="obs-3",
        ),
        _hook_rec(
            "postToolUse",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:03.000Z",
                "toolName": "read_file",
                "toolCallId": "tc-1",
                "resultType": "success",
            },
            ts="2026-09-10T12:00:03.000Z",
            obs_id="obs-4",
        ),
        _hook_rec(
            "postToolUseFailure",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:04.000Z",
                "toolName": "run_command",
                "reason": "exit code 1",
            },
            ts="2026-09-10T12:00:04.000Z",
            obs_id="obs-5",
        ),
        _hook_rec(
            "preCompact",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:05.000Z"},
            ts="2026-09-10T12:00:05.000Z",
            obs_id="obs-6",
        ),
        _hook_rec(
            "subagentStart",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:06.000Z",
                "agentId": "sub-1",
                "agentName": "explore",
                "prompt": "Find tests",
            },
            ts="2026-09-10T12:00:06.000Z",
            obs_id="obs-7",
        ),
        _hook_rec(
            "subagentStop",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:07.000Z",
                "agentId": "sub-1",
                "response": "Found 3 tests",
            },
            ts="2026-09-10T12:00:07.000Z",
            obs_id="obs-8",
        ),
        _hook_rec(
            "agentStop",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:08.000Z",
                "last_assistant_message": "Fixed it",
            },
            ts="2026-09-10T12:00:08.000Z",
            obs_id="obs-9",
        ),
    ]

    turns, candidates, pending, _diags, state = build_turns(records)
    assert candidates == []
    assert pending == []
    assert state["open_interactions"] == {}
    assert len(turns) == 1

    turn = turns[0]
    assert turn["input_message"] == "Fix the bug"
    assert turn["output_message"] == "Fixed it"
    assert turn["status"] == "completed"
    assert turn["attributes"]["copilot.source"] == "hook_only"
    assert turn["attributes"]["copilot.compacted"] is True
    assert turn["attributes"]["copilot.compaction_count"] == 1
    assert len(turn["llm_calls"]) == 1
    assert turn["llm_calls"][0]["model"] == "claude-sonnet-4"
    assert turn["llm_calls"][0]["usage"] == {}
    tool_calls = turn["llm_calls"][0]["tool_calls"]
    assert [tc["name"] for tc in tool_calls] == ["read_file", "run_command"]
    assert "error" not in tool_calls[0]
    assert tool_calls[1]["error"] == "exit code 1"
    assert len(turn["subagents"]) == 1
    assert turn["subagents"][0]["output_message"] == "Found 3 tests"


def test_lone_child_or_unclosed_prompt_does_not_emit_turn() -> None:
    sid = "22222222-2222-2222-2222-222222222222"
    lone_child = [
        _hook_rec(
            "subagentStart",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:00.000Z", "agentId": "sub-x"},
            ts="2026-09-10T12:00:00.000Z",
            obs_id="obs-c1",
        )
    ]
    turns, _, pending, _, _ = build_hook_only_turns(lone_child)
    assert turns == []
    assert len(pending) == 1

    unclosed = [
        _hook_rec(
            "userPromptSubmitted",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:00.000Z", "prompt": "Pending?"},
            ts="2026-09-10T12:00:00.000Z",
            obs_id="obs-p1",
        )
    ]
    turns2, _, pending2, _, state2 = build_hook_only_turns(unclosed)
    assert turns2 == []
    assert pending2[0]["kind"] == "open_interaction"
    assert "hook-turn-1" in state2["open_hook_turns"]


def test_vscode_snake_case_payload_via_hooks_main(tmp_path: Path, monkeypatch) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        hooks_mod,
        "record_hook",
        lambda _cfg, _paths, event, payload, _ctx: captured.append((event, payload)),
    )
    monkeypatch.setattr(
        hooks_mod, "resolve_sources", lambda: {"home": str(tmp_path), "source_key": "k"}
    )
    monkeypatch.setattr(hooks_mod, "_tag_observation", lambda *a, **kw: None)
    monkeypatch.setattr(hooks_mod, "_schedule", lambda *a, **kw: None)

    stdin_payload = {
        "session_id": "vscode-session-123",
        "ts": "2026-09-10T12:34:56.789Z",
        "hook_event_name": "PostToolUseFailure",
        "tool_name": "bash",
        "error": "boom",
    }
    monkeypatch.setattr(sys, "argv", ["thirdeye-copilot-hook"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(stdin_payload)))
    hooks_mod.main()

    assert len(captured) == 1
    ev, pl = captured[0]
    assert ev == "PostToolUseFailure"
    record = parse_hook(ev, pl, {}, observed_at="2026-09-10T12:34:57.000Z", observation_id="obs-s")
    assert record["native_session_id"] == "vscode-session-123"
    assert record["payload"]["event"] == "postToolUseFailure"
    assert record["ts"] == "2026-09-10T12:34:56.789Z"


def test_transcript_records_take_precedence_over_hook_records() -> None:
    sid = "33333333-3333-3333-3333-333333333333"
    hook_prompt = _hook_rec(
        "userPromptSubmitted",
        {"sessionId": sid, "timestamp": "2026-09-10T12:00:01.000Z", "prompt": "Hook prompt"},
        ts="2026-09-10T12:00:01.000Z",
        obs_id="obs-h1",
    )
    hook_stop = _hook_rec(
        "agentStop",
        {"sessionId": sid, "timestamp": "2026-09-10T12:00:05.000Z", "response": "Hook answer"},
        ts="2026-09-10T12:00:05.000Z",
        obs_id="obs-h2",
    )
    transcript_user: SourceRecord = {
        "source_id": "abc/events.jsonl:1",
        "source_kind": "transcript",
        "native_session_id": sid,
        "ts": "2026-09-10T12:00:01.000Z",
        "observed_at": "2026-09-10T12:00:01.000Z",
        "payload": {
            "schema_version": 1,
            "type": "user.message",
            "data": {"interactionId": "ix-1", "content": "Transcript prompt"},
        },
        "locator": {"file": "events.jsonl", "byte_offset": 0, "byte_length": 10},
    }
    turns, _, _, _, state = build_turns([hook_prompt, transcript_user, hook_stop])
    assert "open_hook_turns" not in state
    assert all(turn["attributes"].get("copilot.source") != "hook_only" for turn in turns)


def test_fifo_tool_matching_id_isolation_and_child_agent_stop() -> None:
    sid = "44444444-4444-4444-4444-444444444444"
    records = [
        _hook_rec(
            "userPromptSubmitted",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:00.000Z", "prompt": "Go"},
            ts="2026-09-10T12:00:00.000Z",
            obs_id="o1",
        ),
        # Overlapping same-named unnamed tools -> FIFO match
        _hook_rec(
            "preToolUse",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:01.000Z", "toolName": "bash"},
            ts="2026-09-10T12:00:01.000Z",
            obs_id="o2",
        ),
        _hook_rec(
            "preToolUse",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:02.000Z",
                "toolName": "bash",
                "toolCallId": "explicit-1",
            },
            ts="2026-09-10T12:00:02.000Z",
            obs_id="o3",
        ),
        # Unmatched explicit ID must not steal 'explicit-1' or unnamed 'bash'
        _hook_rec(
            "postToolUse",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:03.000Z",
                "toolName": "bash",
                "toolCallId": "post-only-id",
            },
            ts="2026-09-10T12:00:03.000Z",
            obs_id="o4",
        ),
        # Child agentStop must not close main turn
        _hook_rec(
            "subagentStart",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:03.500Z", "agentId": "child-9"},
            ts="2026-09-10T12:00:03.500Z",
            obs_id="o4b",
        ),
        _hook_rec(
            "agentStop",
            {
                "sessionId": sid,
                "timestamp": "2026-09-10T12:00:04.000Z",
                "agentId": "child-9",
                "response": "sub done",
            },
            ts="2026-09-10T12:00:04.000Z",
            obs_id="o5",
        ),
        # Main unnamed post pairs with first unnamed pre (12:00:01)
        _hook_rec(
            "postToolUse",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:05.000Z", "toolName": "bash"},
            ts="2026-09-10T12:00:05.000Z",
            obs_id="o6",
        ),
        _hook_rec(
            "agentStop",
            {"sessionId": sid, "timestamp": "2026-09-10T12:00:06.000Z", "response": "main done"},
            ts="2026-09-10T12:00:06.000Z",
            obs_id="o7",
        ),
    ]
    turns, _, _, _, _ = build_hook_only_turns(records)
    assert len(turns) == 1
    assert turns[0]["output_message"] == "main done"
    assert len(turns[0]["subagents"]) == 1
    assert turns[0]["subagents"][0]["output_message"] == "sub done"

    tools = turns[0]["llm_calls"][0]["tool_calls"]
    by_id = {tc["tool_call_id"]: tc for tc in tools}
    assert by_id["post-only-id"]["start_ts"] == "2026-09-10T12:00:03.000Z"
    assert any(
        tc["start_ts"] == "2026-09-10T12:00:01.000Z" and tc["end_ts"] == "2026-09-10T12:00:05.000Z"
        for tc in tools
    )
    assert by_id["explicit-1"]["attributes"]["copilot.incomplete_tool"] is True


def test_hook_only_reconcile_and_projection_hydration_e2e(tmp_path: Path) -> None:
    from thirdeye.config import Config
    from thirdeye.paths import session_dir
    from thirdeye.platforms.copilot.capture import record_hook
    from thirdeye.platforms.copilot.identity import resolve_sources, stored_session_id
    from thirdeye.platforms.copilot.projection_store import read_projection_document

    copilot_home = tmp_path / "copilot_home"
    copilot_home.mkdir()
    config = Config.load()
    paths = resolve_sources(copilot_home)
    sid = "55555555-5555-5555-5555-555555555555"

    record_hook(
        config,
        paths,
        "userPromptSubmitted",
        {"sessionId": sid, "timestamp": 1789060100000, "cwd": str(tmp_path), "prompt": "Hi"},
        {},
    )
    record_hook(
        config,
        paths,
        "agentStop",
        {"sessionId": sid, "timestamp": 1789060105000, "cwd": str(tmp_path), "response": "Hello"},
        {},
    )

    from thirdeye.platforms.copilot.runtime import reconcile_session

    counts = reconcile_session(config, paths, sid, export=True, include_history=True)
    assert counts["turns"] == 1
    doc = read_projection_document(
        session_dir(config.root, "copilot", stored_session_id(paths, sid))
    )
    turn_entries = list(doc["indexes"]["turns"].values())
    assert len(turn_entries) == 1
    assert len(turn_entries[0]["source_ids"]) == 2
