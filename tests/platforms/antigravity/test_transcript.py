from __future__ import annotations

import json
from pathlib import Path

from thirdeye.platforms.antigravity.transcript import (
    decode_tool_args,
    extract_user_request,
    latest_user_input_step,
    normalize_iso_ms,
    parse_generic_step_content,
    read_transcript_steps,
    resolve_transcript_path,
)


def test_resolve_transcript_path_prefers_full_sibling(tmp_path: Path) -> None:
    compact = tmp_path / "transcript.jsonl"
    full = tmp_path / "transcript_full.jsonl"
    compact.write_text("{}\n", encoding="utf-8")

    path, is_full = resolve_transcript_path(str(compact))
    assert path == compact
    assert is_full is False

    full.write_text("{}\n", encoding="utf-8")
    path, is_full = resolve_transcript_path(str(compact))
    assert path == full
    assert is_full is True

    assert resolve_transcript_path(str(tmp_path / "missing.jsonl")) == (None, False)
    assert resolve_transcript_path(None) == (None, False)


def test_normalize_iso_ms_handles_z_offsets_and_invalid() -> None:
    assert normalize_iso_ms("2026-12-07T22:24:42Z") == "2026-12-07T22:24:42.000Z"
    assert normalize_iso_ms("2026-12-07T14:24:49-08:00") == "2026-12-07T22:24:49.000Z"
    assert normalize_iso_ms("2026-12-07T22:24:42.123456+00:00") == "2026-12-07T22:24:42.123Z"
    assert normalize_iso_ms("not-a-date") == ""
    assert normalize_iso_ms(None) == ""


def test_extract_user_request_strips_xml_wrappers() -> None:
    wrapped = (
        "<USER_REQUEST>\nAdd Antigravity support\n</USER_REQUEST>\n"
        "<ADDITIONAL_METADATA>\nThe current local time is: 2026-12-07\n</ADDITIONAL_METADATA>"
    )
    assert extract_user_request(wrapped) == "Add Antigravity support"
    assert extract_user_request("plain prompt") == "plain prompt"
    assert extract_user_request(None) == ""


def test_parse_generic_step_content_extracts_timestamps_and_body() -> None:
    raw = (
        "Created At: 2026-12-07T14:24:49-08:00\n"
        "Completed At: 2026-12-07T14:24:51-08:00\n"
        "Created At: 2026-12-07T14:24:49-08:00\n"
        "Completed At: 2026-12-07T14:24:51-08:00\n"
        "Command exited with code 0.\nhello world"
    )
    start_ts, end_ts, body = parse_generic_step_content(raw)
    assert start_ts == "2026-12-07T22:24:49.000Z"
    assert end_ts == "2026-12-07T22:24:51.000Z"
    assert body == "Command exited with code 0.\nhello world"


def test_decode_tool_args_handles_compact_double_encoding() -> None:
    compact_args = {
        "CommandLine": '"pytest -q"',
        "WaitMsBeforeAsync": "5000",
        "RawText": "plain unquoted",
    }
    assert decode_tool_args(compact_args, is_full=False) == {
        "CommandLine": "pytest -q",
        "WaitMsBeforeAsync": 5000,
        "RawText": "plain unquoted",
    }
    full_args = {"CommandLine": "pytest -q", "WaitMsBeforeAsync": 5000}
    assert decode_tool_args(full_args, is_full=True) == full_args


def test_read_transcript_steps_incremental_and_latest_user_input(tmp_path: Path) -> None:
    tx = tmp_path / "transcript_full.jsonl"
    lines = [
        json.dumps({"step_index": 0, "type": "USER_INPUT", "content": "first"}),
        "corrupt json line",
        json.dumps({"step_index": 1, "type": "PLANNER_RESPONSE", "content": "hi"}),
    ]
    tx.write_text("\n".join(lines) + "\n", encoding="utf-8")

    steps, offset = read_transcript_steps(tx, 0)
    assert [s.data["step_index"] for s in steps] == [0, 1]

    with tx.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"step_index": 2, "type": "USER_INPUT", "content": "second"}) + "\n")

    more, _ = read_transcript_steps(tx, offset)
    assert [s.data["step_index"] for s in more] == [2]

    idx, user_offset, src = latest_user_input_step(str(tmp_path / "transcript.jsonl"))
    assert idx == 2
    assert user_offset == offset
    assert src == "transcript_full.jsonl"
