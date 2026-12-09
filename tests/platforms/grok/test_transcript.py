from __future__ import annotations

import json
from pathlib import Path

import pytest

from thirdeye.platforms.grok.transcript import (
    extract_chunk_text,
    find_subagent_transcript,
    is_safe_id,
    latest_assistant_text_since,
    latest_turn_start_offset,
    read_subagent_meta,
    read_summary,
    read_update_lines,
    resolve_transcript_path,
    slice_turn_updates,
)


def _write_updates(path: Path, lines: list[dict | str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = [line if isinstance(line, str) else json.dumps(line) for line in lines]
    path.write_text("\n".join(encoded) + "\n", encoding="utf-8")


def test_resolve_transcript_path_explicit_dir_and_grok_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    grok_home = tmp_path / ".grok"
    monkeypatch.setenv("GROK_HOME", str(grok_home))

    sess_dir = grok_home / "sessions" / "_proj_repo" / "sess-1"
    updates = sess_dir / "updates.jsonl"
    _write_updates(
        updates,
        [
            {
                "sessionId": "sess-1",
                "update": {"sessionUpdate": "user_message_chunk", "content": "hi"},
            }
        ],
    )

    assert resolve_transcript_path(str(updates)) == updates
    assert resolve_transcript_path(str(sess_dir)) == updates
    assert resolve_transcript_path(None, session_id="sess-1") == updates
    assert resolve_transcript_path(None, session_id="../escape") is None


def test_read_summary_and_subagent_meta(tmp_path: Path) -> None:
    sess_dir = tmp_path / "sess-1"
    updates = sess_dir / "updates.jsonl"
    updates.parent.mkdir(parents=True)
    updates.write_text("", encoding="utf-8")
    (sess_dir / "summary.json").write_text(
        json.dumps(
            {
                "info": {"id": "sess-1", "cwd": "/proj"},
                "current_model_id": "grok-4.7",
                "generated_title": "Fix tests",
                "parent_session_id": None,
            }
        ),
        encoding="utf-8",
    )
    meta_path = sess_dir / "subagents" / "sub-1" / "meta.json"
    meta_path.parent.mkdir(parents=True)
    meta_path.write_text(
        json.dumps({"sessionId": "child-1", "agentType": "researcher"}),
        encoding="utf-8",
    )

    summary = read_summary(updates)
    assert summary["current_model_id"] == "grok-4.7"
    assert summary["info"]["id"] == "sess-1"

    meta = read_subagent_meta(sess_dir, "sub-1")
    assert meta["sessionId"] == "child-1"
    assert read_subagent_meta(sess_dir, "../bad") == {}


def test_find_subagent_transcript_via_meta_and_sibling(tmp_path: Path) -> None:
    cwd_dir = tmp_path / "sessions" / "_proj"
    parent_dir = cwd_dir / "parent-1"
    parent_tx = parent_dir / "updates.jsonl"
    parent_tx.parent.mkdir(parents=True)
    parent_tx.write_text("", encoding="utf-8")

    child_tx = cwd_dir / "child-1" / "updates.jsonl"
    _write_updates(
        child_tx,
        [
            {
                "sessionId": "child-1",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "done"},
            }
        ],
    )
    meta_path = parent_dir / "subagents" / "sub-1" / "meta.json"
    meta_path.parent.mkdir(parents=True)
    meta_path.write_text(json.dumps({"sessionId": "child-1"}), encoding="utf-8")

    assert find_subagent_transcript(parent_tx, subagent_id="sub-1") == child_tx
    assert find_subagent_transcript(parent_tx, child_session_id="child-1") == child_tx


def test_read_update_lines_and_slice_turns(tmp_path: Path) -> None:
    updates = tmp_path / "updates.jsonl"
    _write_updates(
        updates,
        [
            "not-valid-json",
            {
                "sessionId": "s1",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {
                    "sessionUpdate": "user_message_chunk",
                    "content": {"type": "text", "text": "turn 1"},
                },
            },
            {
                "sessionId": "s1",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "Hello "}},
            },
            {
                "sessionId": "s1",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "world!"},
            },
            {
                "sessionId": "s1",
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-1",
                    "stopReason": "end_turn",
                },
            },
            {
                "sessionId": "s1",
                "timestamp": "2026-12-08T00:00:10Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "turn 2"},
            },
            {
                "sessionId": "s1",
                "timestamp": "2026-12-08T00:00:11Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "Second answer"},
            },
        ],
    )

    all_recs, end_off = read_update_lines(updates, 0)
    assert len(all_recs) == 6
    assert end_off == updates.stat().st_size

    start_turn2 = latest_turn_start_offset(str(updates))
    turn2_recs = slice_turn_updates(str(updates), offset=start_turn2, prompt_id="p-2")
    assert [r.update["sessionUpdate"] for r in turn2_recs] == [
        "user_message_chunk",
        "agent_message_chunk",
    ]
    assert latest_assistant_text_since(str(updates), offset=0, prompt_id="p-1") == "Hello world!"
    assert (
        latest_assistant_text_since(str(updates), offset=start_turn2, prompt_id="p-2")
        == "Second answer"
    )


def test_extract_chunk_text_variants() -> None:
    assert extract_chunk_text("plain") == "plain"
    assert extract_chunk_text({"type": "text", "text": "block"}) == "block"
    assert extract_chunk_text([{"text": "a"}, {"content": "b"}, "c"]) == "abc"
    assert extract_chunk_text(None) == ""


def test_is_safe_id_rejects_traversal_and_drive_prefixes() -> None:
    assert is_safe_id("sess-1") is True
    assert is_safe_id("") is False
    assert is_safe_id(".") is False
    assert is_safe_id("..") is False
    assert is_safe_id("a/b") is False
    assert is_safe_id("a\\b") is False
    assert is_safe_id("C:foo") is False
    assert is_safe_id("C:\\foo") is False
    assert is_safe_id("foo:bar") is False


@pytest.mark.parametrize("sep", ["\n", "\r\n"])
def test_read_update_lines_stops_before_incomplete_trailing_line(tmp_path: Path, sep: str) -> None:
    updates = tmp_path / "updates.jsonl"
    line1 = json.dumps(
        {
            "sessionId": "s1",
            "timestamp": "2026-12-08T00:00:01Z",
            "update": {"sessionUpdate": "user_message_chunk", "content": "first"},
        }
    )
    line2 = json.dumps(
        {
            "sessionId": "s1",
            "timestamp": "2026-12-08T00:00:02Z",
            "update": {"sessionUpdate": "agent_message_chunk", "content": "second"},
        }
    )
    partial = line2[:20]
    updates.write_bytes((line1 + sep + partial).encode("utf-8"))

    recs1, off1 = read_update_lines(updates, 0)
    assert len(recs1) == 1
    assert recs1[0].update["content"] == "first"
    assert off1 == len((line1 + sep).encode("utf-8"))

    # Finish writing line2 with newline and resume from off1.
    updates.write_bytes((line1 + sep + line2 + sep).encode("utf-8"))
    recs2, off2 = read_update_lines(updates, off1)
    assert len(recs2) == 1
    assert recs2[0].update["content"] == "second"
    assert off2 == updates.stat().st_size


def test_latest_turn_start_offset_advances_past_interrupted_turn(tmp_path: Path) -> None:
    updates = tmp_path / "updates.jsonl"
    _write_updates(
        updates,
        [
            {
                "sessionId": "s-int",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "abandoned"},
            },
            {
                "sessionId": "s-int",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {"sessionUpdate": "agent_thought_chunk", "content": "stale thought"},
            },
            {
                "sessionId": "s-int",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "tool_call",
                    "toolCallId": "stale-tc",
                    "title": "bash",
                    "status": "in_progress",
                },
            },
            {
                "sessionId": "s-int",
                "timestamp": "2026-12-08T00:00:10Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "fresh turn"},
            },
        ],
    )
    all_recs, _ = read_update_lines(updates, 0)
    off = latest_turn_start_offset(str(updates))
    assert off == all_recs[3].offset
    sliced = slice_turn_updates(str(updates), offset=off, prompt_id="p-new")
    assert [r.update["content"] for r in sliced] == ["fresh turn"]


def test_slice_turn_updates_resets_on_mismatched_prompt_id(tmp_path: Path) -> None:
    updates = tmp_path / "updates.jsonl"
    _write_updates(
        updates,
        [
            {
                "sessionId": "s-pm",
                "timestamp": "2026-12-08T00:00:01Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "turn 1"},
            },
            {
                "sessionId": "s-pm",
                "timestamp": "2026-12-08T00:00:02Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "ans 1"},
            },
            {
                "sessionId": "s-pm",
                "timestamp": "2026-12-08T00:00:03Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-1",
                    "stopReason": "end_turn",
                },
            },
            {
                "sessionId": "s-pm",
                "timestamp": "2026-12-08T00:00:04Z",
                "update": {"sessionUpdate": "user_message_chunk", "content": "turn 2"},
            },
            {
                "sessionId": "s-pm",
                "timestamp": "2026-12-08T00:00:05Z",
                "update": {"sessionUpdate": "agent_message_chunk", "content": "ans 2"},
            },
            {
                "sessionId": "s-pm",
                "timestamp": "2026-12-08T00:00:06Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-2",
                    "stopReason": "end_turn",
                },
            },
        ],
    )
    recs = slice_turn_updates(str(updates), offset=0, prompt_id="p-2")
    assert [r.update["sessionUpdate"] for r in recs] == [
        "user_message_chunk",
        "agent_message_chunk",
        "turn_completed",
    ]
    assert recs[0].update["content"] == "turn 2"
    assert recs[2].update["promptId"] == "p-2"
