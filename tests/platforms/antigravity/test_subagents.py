from __future__ import annotations

import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.antigravity import hooks
from thirdeye.platforms.antigravity.subagents import (
    extract_child_conversation_ids,
    read_parent_link,
    sibling_transcript_path,
)
from thirdeye.platforms.antigravity.tracing import build_turn
from thirdeye.store import Store

_PARENT_ID = "11111111-1111-1111-1111-111111111111"
_CHILD_ID = "22222222-2222-2222-2222-222222222222"


def _run_hook(monkeypatch: pytest.MonkeyPatch, payload: dict) -> dict:
    stdin = io.TextIOWrapper(io.BytesIO(json.dumps(payload).encode("utf-8")), encoding="utf-8")
    stdout = io.StringIO()
    monkeypatch.setattr("sys.stdin", stdin)
    monkeypatch.setattr("sys.stdout", stdout)
    monkeypatch.setattr("sys.__stdout__", stdout)
    hooks.main()
    return json.loads(stdout.getvalue())


def _write_transcript(path: Path, steps: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")


def test_extract_child_conversation_ids_and_sibling_path(tmp_path: Path) -> None:
    body = (
        f"Subagent launched with conversationId: {_CHILD_ID} (parent {_PARENT_ID}, dup {_CHILD_ID})"
    )
    assert extract_child_conversation_ids(body, exclude_session_id=_PARENT_ID) == [_CHILD_ID]

    parent_tx = tmp_path / "brain" / _PARENT_ID / ".system_generated" / "logs" / "transcript.jsonl"
    child_full = (
        tmp_path / "brain" / _CHILD_ID / ".system_generated" / "logs" / "transcript_full.jsonl"
    )
    _write_transcript(parent_tx, [])
    _write_transcript(child_full, [])

    assert sibling_transcript_path(str(parent_tx), _CHILD_ID) == child_full
    assert sibling_transcript_path(str(parent_tx), "../escape") is None


def test_hook_driven_subagent_routes_export_to_parent_tool_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    brain = tmp_path / "brain"
    parent_compact = brain / _PARENT_ID / ".system_generated" / "logs" / "transcript.jsonl"
    parent_full = brain / _PARENT_ID / ".system_generated" / "logs" / "transcript_full.jsonl"
    child_compact = brain / _CHILD_ID / ".system_generated" / "logs" / "transcript.jsonl"
    child_full = brain / _CHILD_ID / ".system_generated" / "logs" / "transcript_full.jsonl"

    _write_transcript(
        parent_full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "<USER_REQUEST>\ndelegate research\n</USER_REQUEST>",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 200,
                "output_tokens": 30,
                "tool_calls": [
                    {
                        "name": "invoke_subagent",
                        "args": {
                            "TypeName": "research",
                            "Role": "Codebase Researcher",
                            "Prompt": "Survey adapters",
                        },
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:44Z",
                "content": (
                    "Created At: 2026-12-07T22:24:44Z\n"
                    "Completed At: 2026-12-07T22:24:44Z\n"
                    f"Started subagent conversationId={_CHILD_ID}"
                ),
            },
        ],
    )

    parent_common = {
        "conversationId": _PARENT_ID,
        "cwd": str(tmp_path),
        "transcriptPath": str(parent_compact),
        "lastUserInput": "delegate research",
    }
    _run_hook(monkeypatch, {**parent_common, "hookEventName": "PreInvocation", "invocationNum": 0})
    _run_hook(
        monkeypatch,
        {
            **parent_common,
            "hookEventName": "PostToolUse",
            "stepIdx": 2,
            "toolCall": {
                "id": "call_sub_1",
                "name": "invoke_subagent",
                "args": {
                    "TypeName": "research",
                    "Role": "Codebase Researcher",
                    "Prompt": "Survey adapters",
                },
            },
        },
    )

    cfg = Config.load()
    child_sd = session_dir(cfg.root, "antigravity", _CHILD_ID)
    link = read_parent_link(child_sd)
    assert link == {
        "parent_session_id": _PARENT_ID,
        "parent_tool_call_id": "call_sub_1",
        "subagent_role": "Codebase Researcher",
        "subagent_type": "research",
    }

    # Child conversation executes and stops asynchronously.
    child_steps = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-07T22:24:45Z",
            "content": "Survey adapters",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-07T22:24:46Z",
            "model": "gemini-2.5-flash",
            "input_tokens": 150,
            "output_tokens": 60,
            "content": "Found 4 adapters.",
        },
    ]
    child_common = {
        "conversationId": _CHILD_ID,
        "cwd": str(tmp_path),
        "transcriptPath": str(child_compact),
        "lastUserInput": "Survey adapters",
    }
    # PreInvocation runs before the model is called, so its response is not written yet.
    _write_transcript(child_full, child_steps[:1])
    _run_hook(monkeypatch, {**child_common, "hookEventName": "PreInvocation", "invocationNum": 0})
    _write_transcript(child_full, child_steps)

    exported_sub: list[tuple] = []
    with patch(
        "thirdeye.otel_export.export_subagent_turn",
        side_effect=lambda *args, **kwargs: exported_sub.append((args, kwargs)),
    ):
        _run_hook(
            monkeypatch,
            {**child_common, "hookEventName": "Stop", "terminationReason": "NO_TOOL_CALL"},
        )

    assert len(exported_sub) == 1
    args, kwargs = exported_sub[0]
    # args = (config, parent_sd, parent_sid, platform, cwd, sub_turn)
    assert args[2] == _PARENT_ID
    assert kwargs["tool_use_id"] == "call_sub_1"
    sub_turn = args[5]
    assert sub_turn["output_message"] == "Found 4 adapters."
    assert sub_turn["attributes"]["thirdeye.subagent.id"] == _CHILD_ID
    assert sub_turn["attributes"]["thirdeye.subagent.type"] == "research"
    assert sub_turn["attributes"]["thirdeye.subagent.role"] == "Codebase Researcher"


def test_fallback_subagent_reconstructs_unhooked_sibling_transcript(tmp_path: Path) -> None:
    cfg = Config.load()
    store = Store(cfg)
    cwd = str(tmp_path)
    brain = tmp_path / "brain"
    parent_compact = brain / _PARENT_ID / ".system_generated" / "logs" / "transcript.jsonl"
    parent_full = brain / _PARENT_ID / ".system_generated" / "logs" / "transcript_full.jsonl"
    child_full = brain / _CHILD_ID / ".system_generated" / "logs" / "transcript_full.jsonl"

    _write_transcript(
        parent_full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:42Z",
                "content": "research",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-2.5-pro",
                "input_tokens": 200,
                "output_tokens": 30,
                "tool_calls": [
                    {
                        "name": "invoke_subagent",
                        "args": {"TypeName": "research", "Role": "Explorer", "Prompt": "check"},
                    }
                ],
            },
            {
                "step_index": 2,
                "type": "GENERIC",
                "status": "DONE",
                "created_at": "2026-12-07T22:24:44Z",
                "content": (
                    "Created At: 2026-12-07T22:24:44Z\n"
                    "Completed At: 2026-12-07T22:24:44Z\n"
                    f"conversationId={_CHILD_ID}"
                ),
            },
        ],
    )
    _write_transcript(
        child_full,
        [
            {
                "step_index": 0,
                "type": "USER_INPUT",
                "created_at": "2026-12-07T22:24:45Z",
                "content": "check",
            },
            {
                "step_index": 1,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:46Z",
                "model": "gemini-2.5-flash",
                "input_tokens": 80,
                "cache_read_tokens": 20,
                "output_tokens": 15,
                "content": "child result",
            },
        ],
    )

    turn_seq = store.append_event(
        session_id=_PARENT_ID, platform="antigravity", cwd=cwd, t="user_message", data={}
    )
    stop_seq = store.append_event(
        session_id=_PARENT_ID, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert turn_seq is not None and stop_seq is not None

    parent_sd = session_dir(cfg.root, "antigravity", _PARENT_ID)
    turn = build_turn(
        session_dir_=parent_sd,
        session_id=_PARENT_ID,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:48.000Z",
        prompt="research",
        transcript_path=str(parent_compact),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
        thirdeye_home=cfg.root,
    )

    assert len(turn["subagents"]) == 1
    sub = turn["subagents"][0]
    assert sub["input_message"] == "check"
    assert sub["output_message"] == "child result"
    assert sub["usage"] == {
        "input_tokens": 100,
        "output_tokens": 15,
        "cache_read_input_tokens": 20,
    }
    assert sub["attributes"]["thirdeye.subagent.id"] == _CHILD_ID
    assert sub["attributes"]["thirdeye.subagent.type"] == "research"
    assert sub["attributes"]["thirdeye.subagent.role"] == "Explorer"
