from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from thirdeye.config import Config, LogfireSettings
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, session_dir, usage_log_path
from thirdeye.platforms.grok import hooks
from thirdeye.platforms.provenance import foreign_payload_reason
from thirdeye.reader import SessionReader
from thirdeye.tags import TagStore
from thirdeye.usage.read import iter_calls


def _run_hook(monkeypatch: pytest.MonkeyPatch, payload: dict | str) -> str:
    raw = payload if isinstance(payload, str) else json.dumps(payload)
    stdin = io.TextIOWrapper(io.BytesIO(raw.encode("utf-8")), encoding="utf-8")
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.__stdout__", stdout)
    hooks.main()
    return stdout.getvalue()


def _write_updates(path: Path, lines: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")


def test_main_produces_zero_stdout_even_on_invalid_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _run_hook(monkeypatch, "not-json") == ""
    assert _run_hook(monkeypatch, "") == ""
    assert _run_hook(monkeypatch, "[]") == ""
    assert (
        _run_hook(
            monkeypatch,
            {
                "hookEventName": "session_start",
                "hook_event_name": "SessionStart",
                "sessionId": "grok-quiet",
                "cwd": str(tmp_path),
            },
        )
        == ""
    )


def test_hook_event_name_supports_pascal_snake_and_env_var(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. snake_case via hookEventName
    assert (
        _run_hook(
            monkeypatch,
            {"hookEventName": "session_start", "sessionId": "s-names", "cwd": str(tmp_path)},
        )
        == ""
    )
    # 2. PascalCase via hook_event_name
    assert (
        _run_hook(
            monkeypatch,
            {"hook_event_name": "PreCompact", "sessionId": "s-names", "cwd": str(tmp_path)},
        )
        == ""
    )
    # 3. GROK_HOOK_EVENT env var
    monkeypatch.setenv("GROK_HOOK_EVENT", "PostCompact")
    assert (
        _run_hook(
            monkeypatch,
            {"sessionId": "s-names", "cwd": str(tmp_path)},
        )
        == ""
    )

    sd = session_dir(Config.load().root, "grok", "s-names")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == ["session_start", "compact_start", "compact_end"]


def test_session_start_captures_env_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "MY_GROK_ENV")
    monkeypatch.setenv("MY_GROK_ENV", "prod")

    out = _run_hook(
        monkeypatch,
        {
            "hookEventName": "session_start",
            "hook_event_name": "SessionStart",
            "sessionId": "grok-env",
            "cwd": str(tmp_path),
            "modelId": "grok-4.7",
        },
    )
    assert out == ""

    cfg = Config.load()
    sd = session_dir(cfg.root, "grok", "grok-env")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == ["session_start"]
    tags = [tag for seq_tags in TagStore(sd).all_tags().values() for tag in seq_tags]
    assert "my_grok_env-prod" in tags
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.tag_count == 1


def test_full_turn_lifecycle_live_spans_and_stop_export(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grok_home = tmp_path / ".grok"
    monkeypatch.setenv("GROK_HOME", str(grok_home))
    Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="pylf_v1_us_test"))

    sess_dir = grok_home / "sessions" / "_proj" / "grok-life"
    tx = sess_dir / "updates.jsonl"
    sess_dir.mkdir(parents=True)
    (sess_dir / "summary.json").write_text(
        json.dumps(
            {"info": {"id": "grok-life", "cwd": str(tmp_path)}, "current_model_id": "grok-4.7"}
        ),
        encoding="utf-8",
    )
    _write_updates(
        tx,
        [
            {
                "sessionId": "grok-life",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "Fix bug #urgent"},
            }
        ],
    )

    common = {
        "sessionId": "grok-life",
        "cwd": str(tmp_path),
        "workspaceRoot": str(tmp_path),
        "transcriptPath": str(tx),
    }

    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hookEventName": "session_start",
                "hook_event_name": "SessionStart",
                "modelId": "grok-4.7",
            },
        )
        == ""
    )
    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hookEventName": "user_prompt_submit",
                "hook_event_name": "UserPromptSubmit",
                "prompt": "Fix bug #urgent",
                "promptId": "p-1",
            },
        )
        == ""
    )

    _write_updates(
        tx,
        [
            {
                "sessionId": "grok-life",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "Fix bug #urgent"},
            },
            {
                "sessionId": "grok-life",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "agent_thought_chunk",
                    "content": "Checking test file.",
                },
            },
            {
                "sessionId": "grok-life",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "tc-1",
                    "title": "bash",
                    "status": "in_progress",
                    "rawInput": {"command": "pytest"},
                },
            },
            {
                "sessionId": "grok-life",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "tool_call_update",
                    "toolCallId": "tc-1",
                    "status": "completed",
                    "rawOutput": "1 passed",
                },
            },
        ],
    )

    live_batches: list[list[dict]] = []
    with patch(
        "thirdeye.platforms.grok.live_spans.export_spans",
        side_effect=lambda cfg, sd, sid, plat, cwd, trace_id, spans: (
            live_batches.append(spans) or True
        ),
    ):
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hookEventName": "post_tool_use",
                    "hook_event_name": "PostToolUse",
                    "toolName": "bash",
                    "toolUseId": "tc-1",
                    "toolInput": {"command": "pytest"},
                    "toolResult": "1 passed",
                    "durationMs": 500,
                    "isBackgrounded": False,
                },
            )
            == ""
        )

    assert len(live_batches) == 1
    assert [s["name"] for s in live_batches[0]] == ["chat grok-4.7", "tool: bash"]

    # Append final response + turn_completed.
    with tx.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "sessionId": "grok-life",
                    "timestamp": "2026-12-08T00:00:04Z",
                    "update": {"sessionUpdate": "agent_message_chunk", "content": "All green."},
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "sessionId": "grok-life",
                    "timestamp": "2026-12-08T00:00:05Z",
                    "update": {
                        "sessionUpdate": "turn_completed",
                        "promptId": "p-1",
                        "stopReason": "end_turn",
                        "elapsedMs": 4000,
                        "usage": {
                            "inputTokens": 1200,
                            "outputTokens": 300,
                            "totalTokens": 1500,
                            "cachedReadTokens": 900,
                            "cacheCreationTokens": 100,
                            "reasoningTokens": 80,
                            "modelCalls": 2,
                            "costUsdTicks": 50_000_000,
                            "usageIsIncomplete": False,
                            "costIsPartial": False,
                            "modelUsage": {
                                "grok-4.7": {
                                    "inputTokens": 1200,
                                    "outputTokens": 300,
                                    "cachedReadTokens": 900,
                                    "cacheCreationTokens": 100,
                                    "reasoningTokens": 80,
                                    "costUsdTicks": 50_000_000,
                                }
                            },
                        },
                    },
                }
            )
            + "\n"
        )

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hookEventName": "stop",
                    "hook_event_name": "Stop",
                    "reason": "end_turn",
                    "stopHookActive": False,
                    "lastAssistantMessage": "All green.",
                },
            )
            == ""
        )
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hookEventName": "session_end",
                    "hook_event_name": "SessionEnd",
                    "reason": "exit",
                    "turnCount": 1,
                    "toolCallCount": 1,
                },
            )
            == ""
        )

    cfg = Config.load()
    sd = session_dir(cfg.root, "grok", "grok-life")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == [
        "session_start",
        "user_message",
        "tool_result",
        "assistant_message",
        "session_end",
    ]
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.status == "closed"

    tags = [tag for seq_tags in TagStore(sd).all_tags().values() for tag in seq_tags]
    assert "urgent" in tags

    rows = list(iter_calls(sd))
    assert len(rows) == 1
    assert rows[0].input_tokens == 1200

    assert len(exported) == 1
    turn = exported[0]
    assert turn["status"] == "completed"
    assert turn["input_message"] == "Fix bug #urgent"
    assert turn["output_message"] == "All green."
    # First chat + tool were already emitted live; Stop emits only the final chat call with usage+cost.
    assert len(turn["llm_calls"]) == 1
    final_call = turn["llm_calls"][0]
    assert final_call["attributes"]["operation.cost"] == pytest.approx(0.005)
    assert final_call["attributes"]["thirdeye.cost_usd"] == pytest.approx(0.005)
    assert turn["usage"] == {
        "input_tokens": 1200,
        "output_tokens": 300,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 100,
        "reasoning_output_tokens": 80,
    }


def test_subagent_stop_deduplicates_gate_and_observe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common = {"sessionId": "grok-sub-dedup", "cwd": str(tmp_path)}
    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hook_event_name": "UserPromptSubmit",
                "prompt": "delegate task",
                "promptId": "p-1",
            },
        )
        == ""
    )
    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hook_event_name": "SubagentStart",
                "subagentId": "sub-1",
                "subagentType": "researcher",
                "description": "Search repo",
            },
        )
        == ""
    )
    # Gate fires first, then observe fires for the same subagentId.
    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hook_event_name": "SubagentStop",
                "phase": "gate",
                "subagentId": "sub-1",
                "subagentType": "researcher",
                "stopHookActive": True,
                "lastAssistantMessage": "Draft summary",
            },
        )
        == ""
    )
    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hook_event_name": "SubagentStop",
                "phase": "observe",
                "subagentId": "sub-1",
                "subagentType": "researcher",
                "stopHookActive": False,
                "lastAssistantMessage": "Final summary",
            },
        )
        == ""
    )
    # Duplicate observe for same subagentId is also ignored.
    assert (
        _run_hook(
            monkeypatch,
            {
                **common,
                "hook_event_name": "SubagentStop",
                "phase": "observe",
                "subagentId": "sub-1",
                "subagentType": "researcher",
                "lastAssistantMessage": "Duplicate",
            },
        )
        == ""
    )

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {**common, "hook_event_name": "Stop", "lastAssistantMessage": "Done"},
        )

    sd = session_dir(Config.load().root, "grok", "grok-sub-dedup")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == [
        "user_message",
        "subagent_start",
        "subagent_stop",
        "assistant_message",
    ]
    assert events[2]["data"]["last_assistant_message"] == "Final summary"
    assert len(exported[0]["subagents"]) == 1
    assert exported[0]["subagents"][0]["output_message"] == "Final summary"


def test_session_end_skips_closing_main_session_when_subagent_type_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert (
        _run_hook(
            monkeypatch,
            {"hook_event_name": "SessionStart", "sessionId": "grok-main", "cwd": str(tmp_path)},
        )
        == ""
    )
    assert (
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "SessionEnd",
                "sessionId": "grok-main",
                "cwd": str(tmp_path),
                "subagentType": "researcher",
                "reason": "subagent_done",
            },
        )
        == ""
    )

    sd = session_dir(Config.load().root, "grok", "grok-main")
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.status == "open"
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == ["session_start"]


def test_stop_failure_stop_cancelled_and_permission_denied(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "UserPromptSubmit",
                "sessionId": "grok-err",
                "cwd": str(tmp_path),
                "prompt": "p1",
            },
        )
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "PostToolUseFailure",
                "sessionId": "grok-err",
                "cwd": str(tmp_path),
                "toolName": "bash",
                "toolUseId": "t-fail",
                "toolInput": {"command": "false"},
                "error": "exit status 1",
                "durationMs": 50,
                "isInterrupt": False,
            },
        )
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "PermissionDenied",
                "sessionId": "grok-err",
                "cwd": str(tmp_path),
                "toolName": "write_file",
                "toolUseId": "t-perm",
                "toolInput": {"path": "/etc/passwd"},
            },
        )
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "StopFailure",
                "sessionId": "grok-err",
                "cwd": str(tmp_path),
                "error": "rate_limit",
                "errorDetails": "429 too many requests",
                "lastAssistantMessage": "Rate limited.",
            },
        )

        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "UserPromptSubmit",
                "sessionId": "grok-cancel",
                "cwd": str(tmp_path),
                "prompt": "p2",
            },
        )
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "StopCancelled",
                "sessionId": "grok-cancel",
                "cwd": str(tmp_path),
                "reason": "user_interrupt",
                "cancelledBy": "user",
                "reasonDetails": "Ctrl+C",
            },
        )

    assert len(exported) == 2
    err_turn, cancel_turn = exported
    assert err_turn["status"] == "errored"
    assert err_turn["attributes"]["grok.error"] == "rate_limit"
    assert len(err_turn["permission_requests"]) == 1
    assert err_turn["permission_requests"][0]["tool_name"] == "write_file"
    assert err_turn["llm_calls"][0]["tool_calls"][0]["error"] == "exit status 1"

    assert cancel_turn["status"] == "interrupted"
    assert cancel_turn["attributes"]["grok.cancel_reason"] == "user_interrupt"
    assert cancel_turn["attributes"]["grok.cancelled_by"] == "user"


def test_new_user_prompt_closes_abandoned_turn_as_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "UserPromptSubmit",
                "sessionId": "grok-int",
                "cwd": str(tmp_path),
                "prompt": "turn 1",
            },
        )
        _run_hook(
            monkeypatch,
            {
                "hook_event_name": "UserPromptSubmit",
                "sessionId": "grok-int",
                "cwd": str(tmp_path),
                "prompt": "turn 2",
            },
        )

    assert len(exported) == 1
    assert exported[0]["status"] == "interrupted"
    assert exported[0]["input_message"] == "turn 1"


def test_foreign_cursor_payload_rejected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    out = _run_hook(
        monkeypatch,
        {
            "hook_event_name": "beforeSubmitPrompt",
            "cursor_version": "1.0.0",
            "sessionId": "grok-foreign",
            "cwd": str(tmp_path),
        },
    )
    assert out == ""
    cfg = Config.load()
    assert not session_dir(cfg.root, "grok", "grok-foreign").exists()
    errlog = usage_log_path(cfg.root)
    assert errlog.is_file()
    assert "foreign_payload" in errlog.read_text(encoding="utf-8")


def test_shared_session_subagent_tool_result_isolated_from_parent_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent_tx = tmp_path / "parent-updates.jsonl"
    child_tx = tmp_path / "child-updates.jsonl"
    _write_updates(
        parent_tx,
        [
            {
                "sessionId": "grok-shared-sub",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "delegate work"},
            },
            {
                "sessionId": "grok-shared-sub",
                "timestamp": "2026-12-08T00:00:05Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "All set."},
            },
        ],
    )
    _write_updates(
        child_tx,
        [
            {
                "sessionId": "grok-shared-sub",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "sub-tc-1",
                    "title": "read_file",
                    "status": "completed",
                },
            }
        ],
    )
    common = {
        "sessionId": "grok-shared-sub",
        "cwd": str(tmp_path),
        "transcriptPath": str(parent_tx),
    }
    _run_hook(monkeypatch, {**common, "hook_event_name": "SessionStart"})
    _run_hook(
        monkeypatch,
        {**common, "hook_event_name": "UserPromptSubmit", "prompt": "delegate work"},
    )
    _run_hook(
        monkeypatch,
        {
            **common,
            "hook_event_name": "UserPromptSubmit",
            "subagentType": "researcher",
            "prompt": "inspect sub",
            "transcriptPath": str(child_tx),
        },
    )

    with patch("thirdeye.platforms.grok.live_spans.emit_live_spans") as mock_live:
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hook_event_name": "PostToolUse",
                    "subagentType": "researcher",
                    "subagentId": "sub-1",
                    "toolName": "read_file",
                    "toolUseId": "sub-tc-1",
                    "toolInput": {"path": "README.md"},
                    "toolResult": "hi",
                    "transcriptPath": str(child_tx),
                    "extraMeta": "kept",
                },
            )
            == ""
        )
        mock_live.assert_not_called()

    _run_hook(
        monkeypatch,
        {
            **common,
            "hook_event_name": "Stop",
            "subagentType": "researcher",
            "lastAssistantMessage": "sub done",
        },
    )
    _run_hook(
        monkeypatch,
        {
            **common,
            "hook_event_name": "SubagentStop",
            "phase": "observe",
            "subagentId": "sub-1",
            "subagentType": "researcher",
            "lastAssistantMessage": "sub done",
        },
    )
    _run_hook(
        monkeypatch,
        {
            **common,
            "hook_event_name": "SessionEnd",
            "subagentType": "researcher",
        },
    )

    cfg = Config.load()
    sd = session_dir(cfg.root, "grok", "grok-shared-sub")
    assert (sd / "grok-open-turn.json").is_file()
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.status == "open"

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda c, sdir, s, p, d, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {**common, "hook_event_name": "Stop", "lastAssistantMessage": "All set."},
        )

    assert not (sd / "grok-open-turn.json").exists()
    events = list(SessionReader(sd).iter_events())
    sub_tool_ev = next(e for e in events if e["t"] == "subagent_tool_result")
    assert sub_tool_ev["data"]["extraMeta"] == "kept"
    assert sub_tool_ev["data"]["tool_use_id"] == "sub-tc-1"

    assert len(exported) == 1
    parent_turn = exported[0]
    parent_tool_ids = [
        tc["tool_call_id"]
        for call in parent_turn["llm_calls"]
        for tc in (call.get("tool_calls") or [])
    ]
    assert "sub-tc-1" not in parent_tool_ids
    assert len(parent_turn["subagents"]) == 1
    assert parent_turn["subagents"][0]["output_message"] == "sub done"


def test_separate_child_session_runs_cleanly_without_orphaned_markers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx = tmp_path / "child-sep.jsonl"
    _write_updates(
        tx,
        [
            {
                "sessionId": "child-sep",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "find x"},
            },
            {
                "sessionId": "child-sep",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "c-tc-1",
                    "title": "rg",
                    "status": "completed",
                    "rawOutput": "x=1",
                },
            },
            {
                "sessionId": "child-sep",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "found x"},
            },
            {
                "sessionId": "child-sep",
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {"sessionUpdate": "turn_completed", "promptId": "cp-1"},
            },
        ],
    )
    common = {
        "sessionId": "child-sep",
        "cwd": str(tmp_path),
        "subagentType": "researcher",
        "transcriptPath": str(tx),
    }

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda c, sdir, s, p, d, turn: exported.append(turn),
    ):
        assert _run_hook(monkeypatch, {**common, "hook_event_name": "SessionStart"}) == ""
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hook_event_name": "UserPromptSubmit",
                    "prompt": "find x",
                    "promptId": "cp-1",
                },
            )
            == ""
        )
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hook_event_name": "PostToolUse",
                    "toolName": "rg",
                    "toolUseId": "c-tc-1",
                    "toolResult": "x=1",
                },
            )
            == ""
        )
        assert (
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hook_event_name": "Stop",
                    "lastAssistantMessage": "found x",
                },
            )
            == ""
        )
        assert _run_hook(monkeypatch, {**common, "hook_event_name": "SessionEnd"}) == ""

    sd = session_dir(Config.load().root, "grok", "child-sep")
    assert not (sd / "grok-open-turn.json").exists()
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.status == "closed"
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == [
        "session_start",
        "user_message",
        "tool_result",
        "assistant_message",
        "session_end",
    ]
    assert len(exported) == 1
    assert exported[0]["status"] == "completed"
    assert exported[0]["attributes"]["thirdeye.subagent.type"] == "researcher"


def test_stop_pops_fresh_committed_ids_under_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common = {"sessionId": "grok-race", "cwd": str(tmp_path)}
    _run_hook(
        monkeypatch,
        {**common, "hook_event_name": "UserPromptSubmit", "prompt": "race"},
    )
    sd = session_dir(Config.load().root, "grok", "grok-race")

    # Simulate a concurrent PostToolUse committing spans after Stop reads initial marker.
    def _simulate_concurrent_post_tool_use(**kwargs):
        marker = hooks._read_open_turn(sd)
        assert marker is not None
        hooks._record_committed_spans_unlocked(
            sd,
            marker,
            newly_committed_call_ids=["grok-race:turn:0:call:0"],
            newly_committed_tool_use_ids=["tc-concurrent"],
        )
        return 0

    captured_kwargs: dict = {}
    from thirdeye.platforms.grok.tracing import build_turn as real_build_turn

    def _spy_build_turn(**kwargs):
        captured_kwargs.update(kwargs)
        return real_build_turn(**kwargs)

    with (
        patch(
            "thirdeye.platforms.grok.usage.capture_usage_grok",
            side_effect=_simulate_concurrent_post_tool_use,
        ),
        patch("thirdeye.platforms.grok.tracing.build_turn", side_effect=_spy_build_turn),
        patch("thirdeye.otel_export.export_turn"),
    ):
        assert (
            _run_hook(
                monkeypatch,
                {**common, "hook_event_name": "Stop", "lastAssistantMessage": "done"},
            )
            == ""
        )

    assert captured_kwargs["committed_call_ids"] == ["grok-race:turn:0:call:0"]
    assert captured_kwargs["committed_tool_use_ids"] == ["tc-concurrent"]
    assert not (sd / "grok-open-turn.json").exists()


def test_stop_cleans_up_open_turn_marker_on_build_turn_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    common = {"sessionId": "grok-stop-err", "cwd": str(tmp_path)}
    _run_hook(
        monkeypatch,
        {**common, "hook_event_name": "UserPromptSubmit", "prompt": "boom"},
    )
    sd = session_dir(Config.load().root, "grok", "grok-stop-err")
    assert (sd / "grok-open-turn.json").is_file()

    with patch("thirdeye.platforms.grok.tracing.build_turn", side_effect=RuntimeError("boom")):
        out = _run_hook(
            monkeypatch,
            {**common, "hook_event_name": "Stop", "lastAssistantMessage": "done"},
        )
    assert out == ""
    assert not (sd / "grok-open-turn.json").exists()
    errlog = usage_log_path(Config.load().root)
    assert errlog.is_file()
    assert "export_turn" in errlog.read_text(encoding="utf-8")


def test_all_lowercase_event_aliases_accepted_and_dispatched_without_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROK_HOOK_EVENT", raising=False)
    lowercase_events = [ev for ev in hooks._EVENT_NAME_ALIASES if ev.islower()]
    assert lowercase_events

    with (
        patch("thirdeye.otel_export.export_turn"),
        patch("thirdeye.platforms.grok.live_spans.emit_live_spans"),
    ):
        for ev in lowercase_events:
            assert foreign_payload_reason({"hook_event_name": ev}, "grok", env={}) is None
            sid = f"grok-snake-{ev}"
            hooks.dispatch(
                {
                    "hook_event_name": ev,
                    "sessionId": sid,
                    "cwd": str(tmp_path),
                }
            )
            sd = session_dir(Config.load().root, "grok", sid)
            assert list(SessionReader(sd).iter_events()), f"{ev} did not dispatch"

    errlog = usage_log_path(Config.load().root)
    if errlog.is_file():
        assert "foreign_payload" not in errlog.read_text(encoding="utf-8")
