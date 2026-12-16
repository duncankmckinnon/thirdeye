from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from thirdeye.config import Config, LogfireSettings
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.pi.sync import sync_file
from thirdeye.platforms.snapshot import now_ms
from thirdeye.reader import SessionReader
from thirdeye.usage.read import iter_calls

from .conftest import FakeSession, usage


def _config(tmp_path: Path, *, logfire: bool = False) -> Config:
    return Config(
        root=tmp_path / "store",
        logfire=LogfireSettings(enabled=logfire, token="test" if logfire else None),
    )


def _events(config: Config, sid: str = "s1") -> list[dict[str, Any]]:
    return list(SessionReader(session_dir(config.root, "pi", sid)).iter_events())


def _types(config: Config, sid: str = "s1") -> list[str]:
    return [event["t"] for event in _events(config, sid)]


def _turn(s: FakeSession, at: int) -> None:
    s.user("u1", "fix the build #ci", at)
    s.assistant("a1", at + 10, "looking", tools=("t1",), thinkingLevel="high")
    s.result("r1", "t1", at + 20, usage=usage(0.5))
    s.assistant("a2", at + 30, "fixed")


def test_live_session_is_captured_step_by_step(tmp_path: Path, new_session) -> None:
    config, at = _config(tmp_path), now_ms()
    s = new_session(at=at)
    s.user("u1", "go", at)
    s.assistant("a1", at + 10, tools=("t1",))
    assert sync_file(config, s.path) == 2
    s.result("r1", "t1", at + 20)
    s.assistant("a2", at + 30, "done")
    sync_file(config, s.path)
    assert _types(config) == ["user_message", "assistant_step", "tool_result", "assistant_step"]
    assert sync_file(config, s.path, idle_at_ms=at + 40) == 1
    end = _events(config)[-1]
    assert (end["t"], end["data"]["response"], end["data"]["status"]) == (
        "assistant_message",
        "done",
        "completed",
    )
    assert sync_file(config, s.path, idle_at_ms=at + 50) == 0


def test_idle_signal_does_not_close_work_that_started_after_it(tmp_path: Path, new_session) -> None:
    config, at = _config(tmp_path), now_ms()
    s = new_session(at=at)
    s.user("u1", "go", at + 100)
    sync_file(config, s.path, idle_at_ms=at)
    assert _types(config) == ["user_message"]


def test_import_keeps_times_tags_title_and_usage(tmp_path: Path, new_session) -> None:
    config = _config(tmp_path)
    s = new_session()
    _turn(s, 2_000)
    s.entry("n1", "session_info", 2_100, name="Build fix")
    s.entry("w1", "usage", 2_200, kind="cache_warm", provider="p", model="m", usage=usage())
    sync_file(config, s.path, export="none")
    sd = session_dir(config.root, "pi", "s1")
    meta = read_meta(meta_path(sd))
    assert meta is not None
    assert (meta.started_at, meta.tag_count) == ("1970-01-01T00:00:01.000Z", 1)
    assert (meta.cwd, meta.extra["title"]) == ("/repo", "Build fix")
    assert _types(config)[-2:] == ["assistant_message", "usage"]
    step = _events(config)[1]["data"]
    assert (step["thinking_level"], step["cost_usd"], step["turn_id"]) == ("high", 0.01, "u1")
    rows = [(row.call_id, row.response_model, row.input_tokens) for row in iter_calls(sd)]
    assert rows == [
        ("a1", "claude-test", 100),
        ("t1:nested", "unknown", 100),
        ("a2", "claude-test", 100),
        ("w1", "m", 100),
    ]


def test_notes_are_stored_where_they_happened(tmp_path: Path, new_session) -> None:
    config = _config(tmp_path)
    s = new_session()
    s.user("u1", "one", 2_000)
    s.assistant("a1", 2_100, "1")
    s.message("x1", "bashExecution", 2_200, command="ls", output="", exitCode=0)
    s.user("u2", "two", 2_300)
    s.assistant("a2", 2_400, "2")
    sync_file(config, s.path, export="none")
    turn = ["user_message", "assistant_step", "assistant_message"]
    assert _types(config) == [*turn, "user_bash", *turn]


def test_fork_does_not_repeat_usage(tmp_path: Path, new_session) -> None:
    config = _config(tmp_path)
    original = new_session("orig")
    _turn(original, 2_000)
    fork = new_session("fork", at=9_000, parentSession=str(original.path))
    _turn(fork, 2_000)
    assert sync_file(config, fork.path) == 0
    fork.user("u2", "differently", 9_100)
    fork.assistant("a3", 9_200, "ok")
    sync_file(config, fork.path)
    sd = session_dir(config.root, "pi", "fork")
    assert [row.call_id for row in iter_calls(sd)] == ["a3"]
    meta = read_meta(meta_path(sd))
    assert meta is not None and meta.extra["forked_from"] == "orig"


def test_only_recent_turns_are_exported(
    tmp_path: Path, new_session, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[Any] = []
    monkeypatch.setattr(
        "thirdeye.otel_export.export_turn", lambda *args, **kwargs: sent.append(args[-1])
    )
    config, at = _config(tmp_path, logfire=True), now_ms()
    s = new_session()
    s.user("u0", "old", 2_000)
    s.assistant("a0", 2_100, "old")
    _turn(s, at)
    sync_file(config, s.path, idle_at_ms=at + 100)
    (turn,) = sent
    assert (turn["turn_id"], turn["status"], turn["output_message"]) == ("u1", "completed", "fixed")
    assert turn["attributes"]["thirdeye.cost_usd"] == pytest.approx(0.52)
    call = turn["llm_calls"][0]
    assert call["attributes"]["operation.cost"] == 0.01
    assert call["attributes"]["pi.thinking_level"] == "high"
    tool = call["tool_calls"][0]["attributes"]
    assert (tool["gen_ai.tool.name"], tool["pi.tool.cost_usd"]) == ("bash", 0.5)
