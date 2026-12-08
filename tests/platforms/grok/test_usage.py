from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from thirdeye.config import Config
from thirdeye.paths import session_dir, usage_log_path
from thirdeye.platforms.grok.transcript import normalize_iso_ms
from thirdeye.platforms.grok.usage import (
    capture_usage_grok,
    infer_provider_name,
    ticks_to_usd,
)
from thirdeye.store import Store
from thirdeye.usage.aggregate import aggregate_by_day
from thirdeye.usage.read import iter_calls


def test_infer_provider_name() -> None:
    assert infer_provider_name("grok-4.7") == "xai"
    assert infer_provider_name("claude-sonnet-4-5") == "anthropic"
    assert infer_provider_name("gemini-2.5-pro") == "google"
    assert infer_provider_name("gpt-4o") == "openai"
    assert infer_provider_name("o3-mini") == "openai"
    assert infer_provider_name("o4-mini") == "openai"
    assert infer_provider_name("o1") == "openai"
    assert infer_provider_name("grok-3-mini") == "xai"


def test_ticks_to_usd() -> None:
    assert ticks_to_usd(50_000_000) == 0.005
    assert ticks_to_usd(0) == 0.0
    assert ticks_to_usd(-1) is None
    assert ticks_to_usd(None) is None


def test_capture_usage_preserves_cache_inclusive_tokens_and_emits_per_model(
    tmp_path: Path,
) -> None:
    home = tmp_path / "thirdeye"
    tx = tmp_path / "updates.jsonl"
    lines = [
        {
            "sessionId": "grok-1",
            "timestamp": "2026-12-08T00:00:05Z",
            "update": {
                "sessionUpdate": "turn_completed",
                "promptId": "p-1",
                "stopReason": "end_turn",
                "usage": {
                    "inputTokens": 1500,
                    "outputTokens": 400,
                    "totalTokens": 1900,
                    "cachedReadTokens": 900,
                    "cacheCreationTokens": 100,
                    "reasoningTokens": 80,
                    "modelCalls": 3,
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
                            "costUsdTicks": 40_000_000,
                        },
                        "claude-haiku-4": {
                            "inputTokens": 300,
                            "outputTokens": 100,
                            "costUsdTicks": 10_000_000,
                        },
                    },
                },
            },
        }
    ]
    tx.write_text("\n".join(json.dumps(line) for line in lines) + "\n", encoding="utf-8")

    written = capture_usage_grok(
        thirdeye_home=home,
        session_id="grok-1",
        transcript_path=str(tx),
        triggering_seq=3,
    )
    assert written == 2

    sd = session_dir(home, "grok", "grok-1")
    rows = list(iter_calls(sd))
    assert len(rows) == 2

    grok_row, claude_row = rows
    assert grok_row.platform == "grok"
    assert grok_row.provider_name == "xai"
    assert grok_row.response_model == "grok-4.7"
    assert grok_row.call_id == "grok-1:prompt:p-1:grok-4.7"
    # inputTokens is ALREADY cache-inclusive; must NOT add cachedRead/cacheCreation again.
    assert grok_row.input_tokens == 1200
    assert grok_row.output_tokens == 300
    assert grok_row.cache_read_input_tokens == 900
    assert grok_row.cache_creation_input_tokens == 100
    assert grok_row.reasoning_output_tokens == 80
    assert grok_row.ts == "2026-12-08T00:00:05.000Z"

    assert claude_row.provider_name == "anthropic"
    assert claude_row.response_model == "claude-haiku-4"
    assert claude_row.input_tokens == 300
    assert claude_row.output_tokens == 100
    assert claude_row.cache_read_input_tokens is None

    # Re-running without new lines appends nothing.
    assert (
        capture_usage_grok(
            thirdeye_home=home,
            session_id="grok-1",
            transcript_path=str(tx),
            triggering_seq=4,
        )
        == 0
    )


def test_capture_usage_falls_back_to_summary_current_model_id(tmp_path: Path) -> None:
    home = tmp_path / "thirdeye"
    sess_dir = tmp_path / "sess-fallback"
    sess_dir.mkdir()
    (sess_dir / "summary.json").write_text(
        json.dumps({"current_model_id": "gemini-2.5-pro"}),
        encoding="utf-8",
    )
    tx = sess_dir / "updates.jsonl"
    tx.write_text(
        json.dumps(
            {
                "sessionId": "grok-fb",
                "timestamp": "2026-12-08T00:00:05Z",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-9",
                    "usage": {
                        "inputTokens": 500,
                        "outputTokens": 120,
                        "cachedReadTokens": 200,
                    },
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    written = capture_usage_grok(
        thirdeye_home=home,
        session_id="grok-fb",
        transcript_path=str(tx),
        triggering_seq=2,
    )
    assert written == 1
    rows = list(iter_calls(session_dir(home, "grok", "grok-fb")))
    assert len(rows) == 1
    assert rows[0].response_model == "gemini-2.5-pro"
    assert rows[0].provider_name == "google"
    assert rows[0].input_tokens == 500
    assert rows[0].cache_read_input_tokens == 200


def test_capture_usage_missing_transcript_fails_open(tmp_path: Path) -> None:
    home = tmp_path / "thirdeye"
    written = capture_usage_grok(
        thirdeye_home=home,
        session_id="grok-missing",
        transcript_path=str(tmp_path / "nope.jsonl"),
        triggering_seq=1,
    )
    assert written == 0
    errlog = usage_log_path(home)
    assert errlog.is_file()
    assert "open_source" in errlog.read_text(encoding="utf-8")


def test_capture_usage_without_timestamp_uses_fallbacks_and_aggregates_cleanly(
    tmp_path: Path,
) -> None:
    home = tmp_path / "thirdeye"
    cfg = Config(root=home)
    store = Store(cfg)

    # 1. Explicit fallback_ts when turn_completed omits timestamp.
    with store.open_session("grok-no-ts-1", platform="grok", cwd="/proj") as w:
        seq1 = w.append("assistant_message", {"response": "ok"})
    tx1 = tmp_path / "s1" / "updates.jsonl"
    tx1.parent.mkdir(parents=True)
    tx1.write_text(
        json.dumps(
            {
                "sessionId": "grok-no-ts-1",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-1",
                    "usage": {"inputTokens": 111, "outputTokens": 22},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        capture_usage_grok(
            thirdeye_home=home,
            session_id="grok-no-ts-1",
            transcript_path=str(tx1),
            triggering_seq=seq1,
            fallback_model="grok-4.7",
            fallback_ts="2026-12-08T01:02:03Z",
        )
        == 1
    )
    rows1 = list(iter_calls(session_dir(home, "grok", "grok-no-ts-1")))
    assert rows1[0].ts == "2026-12-08T01:02:03.000Z"

    # 2. Fallback to summary.json timestamp when fallback_ts is None.
    with store.open_session("grok-no-ts-2", platform="grok", cwd="/proj") as w:
        seq2 = w.append("assistant_message", {"response": "ok"})
    s2_dir = tmp_path / "s2"
    s2_dir.mkdir(parents=True)
    (s2_dir / "summary.json").write_text(
        json.dumps(
            {
                "current_model_id": "grok-4.7",
                "info": {"id": "grok-no-ts-2", "updatedAt": "2026-12-08T02:03:04Z"},
            }
        ),
        encoding="utf-8",
    )
    tx2 = s2_dir / "updates.jsonl"
    tx2.write_text(
        json.dumps(
            {
                "sessionId": "grok-no-ts-2",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-2",
                    "usage": {"inputTokens": 222, "outputTokens": 33},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        capture_usage_grok(
            thirdeye_home=home,
            session_id="grok-no-ts-2",
            transcript_path=str(tx2),
            triggering_seq=seq2,
        )
        == 1
    )
    rows2 = list(iter_calls(session_dir(home, "grok", "grok-no-ts-2")))
    assert rows2[0].ts == "2026-12-08T02:03:04.000Z"

    # 3. Fallback to utc_iso_ms() when neither transcript nor summary.json has a timestamp.
    with store.open_session("grok-no-ts-3", platform="grok", cwd="/proj") as w:
        seq3 = w.append("assistant_message", {"response": "ok"})
    tx3 = tmp_path / "s3" / "updates.jsonl"
    tx3.parent.mkdir(parents=True)
    tx3.write_text(
        json.dumps(
            {
                "sessionId": "grok-no-ts-3",
                "update": {
                    "sessionUpdate": "turn_completed",
                    "promptId": "p-3",
                    "usage": {"inputTokens": 333, "outputTokens": 44},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert (
        capture_usage_grok(
            thirdeye_home=home,
            session_id="grok-no-ts-3",
            transcript_path=str(tx3),
            triggering_seq=seq3,
            fallback_model="grok-4.7",
        )
        == 1
    )
    rows3 = list(iter_calls(session_dir(home, "grok", "grok-no-ts-3")))
    assert rows3[0].ts
    assert normalize_iso_ms(rows3[0].ts) == rows3[0].ts
    assert datetime.fromisoformat(rows3[0].ts.replace("Z", "+00:00")).tzinfo == UTC

    report = aggregate_by_day(cfg, platform="grok")
    assert report.totals.input_tokens == 666
    assert report.totals.output_tokens == 99

    pytest.importorskip("starlette")
    pytest.importorskip("httpx")
    from starlette.testclient import TestClient

    from thirdeye.web.app import create_app

    (home / "traces").mkdir(exist_ok=True)
    (home / "evals" / "defs").mkdir(parents=True, exist_ok=True)
    client = TestClient(create_app(cfg))
    resp = client.get("/usage", params={"platform": "grok"})
    assert resp.status_code == 200
