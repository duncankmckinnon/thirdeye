from __future__ import annotations

import json
from pathlib import Path

from thirdeye.paths import session_dir, usage_log_path
from thirdeye.platforms.antigravity.usage import capture_usage_antigravity
from thirdeye.usage.read import iter_calls


def test_capture_usage_converts_cache_exclusive_input_to_inclusive(tmp_path: Path) -> None:
    home = tmp_path / "thirdeye"
    tx = tmp_path / "transcript_full.jsonl"
    compact = tmp_path / "transcript.jsonl"
    frames = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-07T22:24:42Z",
            "content": "hi",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-07T22:24:42Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 16575,
            "cache_read_tokens": 0,
            "output_tokens": 868,
        },
        {
            "step_index": 6,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-07T22:24:51Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 7005,
            "cache_read_tokens": 16576,
            "output_tokens": 746,
        },
    ]
    tx.write_text("\n".join(json.dumps(f) for f in frames) + "\n", encoding="utf-8")

    written = capture_usage_antigravity(
        thirdeye_home=home,
        session_id="conv-1",
        transcript_path=str(compact),
        triggering_seq=3,
    )
    assert written == 2

    sd = session_dir(home, "antigravity", "conv-1")
    rows = list(iter_calls(sd))
    assert len(rows) == 2

    first, second = rows
    assert first.platform == "antigravity"
    assert first.provider_name == "google"
    assert first.response_model == "gemini-2.5-pro"
    assert first.call_id == "conv-1:step:1"
    assert first.input_tokens == 16575
    assert first.cache_read_input_tokens == 0
    assert first.output_tokens == 868

    # Cache-inclusive input = 7005 + 16576 = 23581
    assert second.call_id == "conv-1:step:6"
    assert second.input_tokens == 23581
    assert second.cache_read_input_tokens == 16576
    assert second.output_tokens == 746
    assert second.ts == "2026-12-07T22:24:51.000Z"

    # Re-running with no new lines appends nothing.
    assert (
        capture_usage_antigravity(
            thirdeye_home=home,
            session_id="conv-1",
            transcript_path=str(compact),
            triggering_seq=4,
        )
        == 0
    )

    # Appending one more PLANNER_RESPONSE tails only the new step.
    with tx.open("a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "step_index": 14,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:59Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 14896,
                    "cache_read_tokens": 23582,
                    "output_tokens": 1007,
                }
            )
            + "\n"
        )
    assert (
        capture_usage_antigravity(
            thirdeye_home=home,
            session_id="conv-1",
            transcript_path=str(compact),
            triggering_seq=5,
        )
        == 1
    )
    rows_after = list(iter_calls(sd))
    assert len(rows_after) == 3
    assert rows_after[2].input_tokens == 14896 + 23582


def test_capture_usage_missing_transcript_fails_open(tmp_path: Path) -> None:
    home = tmp_path / "thirdeye"
    written = capture_usage_antigravity(
        thirdeye_home=home,
        session_id="conv-missing",
        transcript_path=str(tmp_path / "nope.jsonl"),
        triggering_seq=1,
    )
    assert written == 0
    errlog = usage_log_path(home)
    assert errlog.is_file()
    assert "open_source" in errlog.read_text(encoding="utf-8")


def test_capture_usage_strips_reasoning_effort_from_response_model(tmp_path: Path) -> None:
    home = tmp_path / "thirdeye"
    tx = tmp_path / "transcript_full.jsonl"
    tx.write_text(
        json.dumps(
            {
                "step_index": 2,
                "type": "PLANNER_RESPONSE",
                "created_at": "2026-12-07T22:24:43Z",
                "model": "gemini-4-neon-xhigh",
                "input_tokens": 500,
                "cache_read_tokens": 1500,
                "output_tokens": 100,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    written = capture_usage_antigravity(
        thirdeye_home=home,
        session_id="conv-effort-usage",
        transcript_path=str(tx),
        triggering_seq=1,
    )
    assert written == 1
    rows = list(iter_calls(session_dir(home, "antigravity", "conv-effort-usage")))
    assert len(rows) == 1
    assert rows[0].response_model == "gemini-4-neon"
