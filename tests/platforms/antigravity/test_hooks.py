from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from thirdeye.config import Config
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, session_dir, usage_log_path
from thirdeye.platforms.antigravity import hooks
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


def _write_transcript(path: Path, steps: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")


def test_main_always_outputs_empty_json_even_on_invalid_input(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert json.loads(_run_hook(monkeypatch, "not-json")) == {}
    assert json.loads(_run_hook(monkeypatch, "")) == {}
    assert json.loads(_run_hook(monkeypatch, "[]")) == {}


def test_session_start_captures_env_tags(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "MY_ENV_TAG")
    monkeypatch.setenv("MY_ENV_TAG", "staging")

    out = _run_hook(
        monkeypatch,
        {
            "hookEventName": "SessionStart",
            "conversationId": "conv-env",
            "cwd": str(tmp_path),
            "modelName": "auto",
        },
    )
    assert json.loads(out) == {}

    cfg = Config.load()
    sd = session_dir(cfg.root, "antigravity", "conv-env")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == ["session_start"]
    tags = [tag for seq_tags in TagStore(sd).all_tags().values() for tag in seq_tags]
    assert "my_env_tag-staging" in tags
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.tag_count == 1


def test_full_turn_lifecycle_deduplicates_pre_invocation_and_exports_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "<USER_REQUEST>\nFix the test #bugfix\n</USER_REQUEST>",
            }
        ],
    )

    common = {
        "conversationId": "conv-life",
        "cwd": str(tmp_path),
        "workspacePaths": [str(tmp_path)],
        "transcriptPath": str(compact),
        "modelName": "auto",
        "lastUserInput": "Fix the test #bugfix",
    }

    assert json.loads(_run_hook(monkeypatch, {**common, "hookEventName": "SessionStart"})) == {}
    assert (
        json.loads(
            _run_hook(
                monkeypatch,
                {**common, "hookEventName": "PreInvocation", "invocationNum": 0},
            )
        )
        == {}
    )

    # Tool completes, followed by second PreInvocation within the same turn.
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "source": "USER_EXPLICIT",
                "type": "USER_INPUT",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "<USER_REQUEST>\nFix the test #bugfix\n</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 1000,
                "cache_read_tokens": 0,
                "output_tokens": 50,
                "thinking": "Running pytest.",
                "tool_calls": [{"name": "run_command", "args": {"CommandLine": "pytest"}}],
            },
            {
                "step_index": 2,
                "source": "MODEL",
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:44Z",
                "content": (
                    "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:45Z\n1 passed"
                ),
            },
        ],
    )
    assert (
        json.loads(
            _run_hook(
                monkeypatch,
                {
                    **common,
                    "hookEventName": "PostToolUse",
                    "stepIdx": 2,
                    "toolCall": {
                        "id": "toolu_01",
                        "name": "run_command",
                        "args": {"CommandLine": "pytest"},
                    },
                },
            )
        )
        == {}
    )
    assert (
        json.loads(
            _run_hook(
                monkeypatch,
                {**common, "hookEventName": "PostInvocation", "invocationNum": 1},
            )
        )
        == {}
    )
    # Second PreInvocation in the same turn must not emit a duplicate user_message.
    assert (
        json.loads(
            _run_hook(
                monkeypatch,
                {**common, "hookEventName": "PreInvocation", "invocationNum": 1},
            )
        )
        == {}
    )

    # Final assistant reply before Stop.
    with full.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "step_index": 3,
                    "source": "MODEL",
                    "type": "PLANNER_RESPONSE",
                    "status": "DONE",
                    "created_at": "2026-12-07T22:24:46Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 200,
                    "cache_read_tokens": 1000,
                    "output_tokens": 40,
                    "content": "All tests pass now.",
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
            json.loads(
                _run_hook(
                    monkeypatch,
                    {
                        **common,
                        "hookEventName": "Stop",
                        "executionNum": 1,
                        "terminationReason": "NO_TOOL_CALL",
                        "fullyIdle": True,
                        "continuationActive": False,
                    },
                )
            )
            == {}
        )

    cfg = Config.load()
    sd = session_dir(cfg.root, "antigravity", "conv-life")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == [
        "session_start",
        "user_message",
        "tool_result",
        "assistant_message",
    ]
    assert events[-1]["data"]["response"] == "All tests pass now."
    all_tags = [tag for seq_tags in TagStore(sd).all_tags().values() for tag in seq_tags]
    assert "bugfix" in all_tags

    usage_rows = list(iter_calls(sd))
    assert len(usage_rows) == 2
    assert sum(r.input_tokens for r in usage_rows) == 1000 + 1200

    assert len(exported) == 1
    turn = exported[0]
    assert turn["status"] == "completed"
    assert turn["input_message"] == "Fix the test #bugfix"
    assert turn["output_message"] == "All tests pass now."
    assert len(turn["llm_calls"]) == 2
    assert turn["llm_calls"][0]["tool_calls"][0]["tool_call_id"] == "toolu_01"
    assert turn["usage"] == {
        "input_tokens": 2200,
        "output_tokens": 90,
        "cache_read_input_tokens": 1000,
    }


def test_new_user_turn_closes_abandoned_turn_as_interrupted(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "turn 1",
            },
        ],
    )
    common = {
        "conversationId": "conv-int",
        "cwd": str(tmp_path),
        "transcriptPath": str(compact),
    }
    _run_hook(
        monkeypatch,
        {**common, "hookEventName": "PreInvocation", "invocationNum": 0, "lastUserInput": "turn 1"},
    )

    # Second prompt arrives without Stop on the first turn.
    with full.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "step_index": 1,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:25:00Z",
                    "content": "turn 2",
                }
            )
            + "\n"
        )

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {
                **common,
                "hookEventName": "PreInvocation",
                "invocationNum": 0,
                "lastUserInput": "turn 2",
            },
        )

    assert len(exported) == 1
    assert exported[0]["status"] == "interrupted"
    assert exported[0]["input_message"] == "turn 1"


def test_foreign_cursor_payload_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = _run_hook(
        monkeypatch,
        {
            "hook_event_name": "beforeSubmitPrompt",
            "cursor_version": "1.0.0",
            "conversationId": "conv-foreign",
            "cwd": str(tmp_path),
        },
    )
    assert json.loads(out) == {}
    cfg = Config.load()
    sd = session_dir(cfg.root, "antigravity", "conv-foreign")
    assert not sd.exists()
    errlog = usage_log_path(cfg.root)
    assert errlog.is_file()
    assert "foreign_payload" in errlog.read_text(encoding="utf-8")


def test_checkpoint_step_emits_deduplicated_compact_end_event(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "summarize",
            }
        ],
    )
    common = {
        "conversationId": "conv-compact-ev",
        "cwd": str(tmp_path),
        "transcriptPath": str(compact),
        "lastUserInput": "summarize",
    }
    _run_hook(monkeypatch, {**common, "hookEventName": "PreInvocation", "invocationNum": 0})

    with full.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "step_index": 1,
                    "type": "CHECKPOINT",
                    "source": "SYSTEM",
                    "status": "DONE",
                    "created_at": "2026-12-07T22:24:43Z",
                    "content": "Context compacted",
                }
            )
            + "\n"
        )
        fh.write(
            json.dumps(
                {
                    "step_index": 2,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:44Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 300,
                    "output_tokens": 20,
                    "content": "Compacted summary.",
                }
            )
            + "\n"
        )

    _run_hook(monkeypatch, {**common, "hookEventName": "PostInvocation", "invocationNum": 0})
    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {**common, "hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL"},
        )

    cfg = Config.load()
    sd = session_dir(cfg.root, "antigravity", "conv-compact-ev")
    events = list(SessionReader(sd).iter_events())
    assert [e["t"] for e in events] == ["user_message", "compact_end", "assistant_message"]
    assert events[1]["data"]["step_idx"] == 1
    assert exported[0]["attributes"]["antigravity.compacted"] is True
    assert exported[0]["attributes"]["antigravity.compaction_count"] == 1


def test_stop_splits_model_name_and_transcript_reasoning_effort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tx_empty = tmp_path / "empty_transcript_full.jsonl"
    _write_transcript(tx_empty, [])
    exported_hook_only: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported_hook_only.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {
                "hookEventName": "Stop",
                "conversationId": "conv-hook-effort-1",
                "cwd": str(tmp_path),
                "transcriptPath": str(tx_empty),
                "modelName": "gemini-4-neon-high",
                "terminationReason": "NO_TOOL_CALL",
            },
        )
    assert len(exported_hook_only) == 1
    assert exported_hook_only[0]["attributes"]["model"] == "gemini-4-neon"
    assert exported_hook_only[0]["attributes"]["thirdeye.reasoning_effort"] == "high"

    tx_with_calls = tmp_path / "calls_transcript_full.jsonl"
    _write_transcript(
        tx_with_calls,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "<USER_REQUEST>\nhi\n</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-4-hydrogen-xhigh",
                "input_tokens": 100,
                "output_tokens": 10,
                "content": "ok",
            },
        ],
    )
    exported_calls: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported_calls.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {
                "hookEventName": "Stop",
                "conversationId": "conv-hook-effort-2",
                "cwd": str(tmp_path),
                "transcriptPath": str(tx_with_calls),
                "modelName": "auto",
                "terminationReason": "NO_TOOL_CALL",
            },
        )
    assert len(exported_calls) == 1
    assert exported_calls[0]["attributes"]["model"] == "auto"
    assert exported_calls[0]["attributes"]["thirdeye.reasoning_effort"] == "xhigh"
    assert exported_calls[0]["llm_calls"][0]["model"] == "gemini-4-hydrogen"
    assert exported_calls[0]["llm_calls"][0]["attributes"]["thirdeye.reasoning_effort"] == "xhigh"


def test_system_message_turn_exports_message_as_turn_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A subagent's turn starts from a SYSTEM_MESSAGE step: no typed prompt, no USER_INPUT."""
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    common = {
        "conversationId": "conv-system-turn",
        "cwd": str(tmp_path),
        "transcriptPath": str(compact),
        "modelName": "gemini-2.5-pro",
        "lastUserInput": "",
        "rootConversationId": "conv-root",
    }

    # Antigravity writes the triggering step only after PreInvocation returns.
    _run_hook(monkeypatch, {**common, "hookEventName": "PreInvocation", "invocationNum": 0})
    _write_transcript(
        full,
        [
            {
                "step_index": 0,
                "source": "SYSTEM",
                "type": "SYSTEM_MESSAGE",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:42Z",
                "content": (
                    "The following is a <SYSTEM_MESSAGE> not actually sent by the user. "
                    "It is provided by the system as important information to pay "
                    "attention to.\n\n<SYSTEM_MESSAGE>\n"
                    "[Message] sender=conv-root content=Verify the build\n"
                    "</SYSTEM_MESSAGE>"
                ),
            },
            {
                "step_index": 1,
                "source": "MODEL",
                "type": "PLANNER_RESPONSE",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 100,
                "output_tokens": 10,
                "content": "Build verified.",
            },
        ],
    )

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        _run_hook(
            monkeypatch,
            {**common, "hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL"},
        )

    assert len(exported) == 1
    turn = exported[0]
    assert turn["input_message"] == "[Message] sender=conv-root content=Verify the build"
    assert turn["output_message"] == "Build verified."
    # The chat span keeps what the model was actually sent, wrapper included.
    sent = turn["llm_calls"][0]["input_messages"][0]["parts"][0]["content"]
    assert sent.startswith("The following is a <SYSTEM_MESSAGE>")


def test_system_message_turn_after_typed_turn_exports_only_its_own_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A message from another agent starts a turn of its own, after a typed one has ended."""
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    common = {
        "conversationId": "conv-mixed",
        "cwd": str(tmp_path),
        "transcriptPath": str(compact),
        "modelName": "gemini-2.5-pro",
        # Antigravity keeps reporting the last typed prompt on later turns.
        "lastUserInput": "Start the workers",
    }

    def planner(step_index: int, content: str, output_tokens: int) -> dict:
        return {
            "step_index": step_index,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-07T22:24:43Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 100,
            "output_tokens": output_tokens,
            "content": content,
        }

    def append(step: dict) -> None:
        with full.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(step) + "\n")

    exported: list[dict] = []
    with patch(
        "thirdeye.otel_export.export_turn",
        side_effect=lambda cfg, sd, sid, plat, cwd, turn: exported.append(turn),
    ):
        append(
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "<USER_REQUEST>\nStart the workers\n</USER_REQUEST>",
            }
        )
        _run_hook(monkeypatch, {**common, "hookEventName": "PreInvocation", "invocationNum": 0})
        append(planner(1, "Workers started.", 10))
        _run_hook(
            monkeypatch, {**common, "hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL"}
        )

        _run_hook(monkeypatch, {**common, "hookEventName": "PreInvocation", "invocationNum": 0})
        append(
            {
                "step_index": 2,
                "type": "SYSTEM_MESSAGE",
                "created_at": "2026-12-07T22:30:00Z",
                "content": "<SYSTEM_MESSAGE>\n[Message] sender=worker content=Done\n</SYSTEM_MESSAGE>",
            }
        )
        append(planner(3, "The worker finished.", 7))
        _run_hook(
            monkeypatch, {**common, "hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL"}
        )

    assert [t["input_message"] for t in exported] == [
        "Start the workers",
        "[Message] sender=worker content=Done",
    ]
    second = exported[1]
    assert second["output_message"] == "The worker finished."
    assert [c["call_id"] for c in second["llm_calls"]] == ["conv-mixed:step:3"]
    assert second["usage"] == {"input_tokens": 100, "output_tokens": 7}
