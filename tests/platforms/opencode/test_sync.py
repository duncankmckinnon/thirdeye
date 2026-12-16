from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from thirdeye.config import Config, LogfireSettings
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.opencode import sync as sync_module
from thirdeye.platforms.opencode.database import OpenCodeDatabase
from thirdeye.platforms.opencode.sync import now_ms, sync_session
from thirdeye.reader import SessionReader
from thirdeye.store import Store
from thirdeye.turns import session_turns
from thirdeye.usage.read import iter_calls

from .conftest import FakeDatabase, v1_tool, v2_tool


def _config(tmp_path: Path, *, logfire: bool = False) -> Config:
    return Config(
        root=tmp_path / "store",
        logfire=LogfireSettings(enabled=logfire, token="test" if logfire else None),
    )


def _events(config: Config, sid: str = "ses_a") -> list[dict[str, Any]]:
    return list(SessionReader(session_dir(config.root, "opencode", sid)).iter_events())


def _v1_turn(db: FakeDatabase, *, at: int, sid: str = "ses_a") -> None:
    db.v1_user(sid, "msg_1", "fix the build #ci", at=at)
    db.v1_assistant(
        sid,
        "msg_2",
        parent="msg_1",
        at=at + 10,
        done=at + 40,
        text="looking",
        finish="tool-calls",
        tools=[v1_tool("call_1", time={"start": at + 20, "end": at + 30})],
    )
    db.v1_assistant(sid, "msg_3", parent="msg_1", at=at + 50, done=at + 60, text="fixed")


def test_live_v1_session_is_captured_step_by_step(tmp_path: Path, fake_db: FakeDatabase) -> None:
    config, at = _config(tmp_path), now_ms()
    database = OpenCodeDatabase(fake_db.path)
    fake_db.session("ses_a", at=at)
    fake_db.v1_user("ses_a", "msg_1", "fix the build #ci", at=at)
    fake_db.v1_assistant("ses_a", "msg_2", parent="msg_1", at=at, done=None, finish=None)
    sync_session(config, database, "ses_a")
    assert [event["t"] for event in _events(config)] == ["user_message"]

    fake_db.run("DELETE FROM message")
    fake_db.run("DELETE FROM part")
    _v1_turn(fake_db, at=at)
    sync_session(config, database, "ses_a")
    assert [event["t"] for event in _events(config)] == [
        "user_message",
        "assistant_step",
        "tool_result",
        "assistant_step",
    ]

    outcome = sync_session(config, database, "ses_a", idle_at_ms=at + 100, close_idle=True)
    assert outcome.events == 1
    end = _events(config)[-1]
    assert end["t"] == "assistant_message"
    assert (end["data"]["response"], end["data"]["status"]) == ("fixed", "completed")


def test_repeated_syncs_add_nothing(tmp_path: Path, fake_db: FakeDatabase) -> None:
    config = _config(tmp_path)
    fake_db.session("ses_a", at=1_000)
    _v1_turn(fake_db, at=1_000)
    database = OpenCodeDatabase(fake_db.path)
    assert sync_session(config, database, "ses_a").events == 5
    assert sync_session(config, database, "ses_a").events == 0
    assert len(list(iter_calls(session_dir(config.root, "opencode", "ses_a")))) == 2


def test_import_keeps_original_times_tags_and_usage(tmp_path: Path, fake_db: FakeDatabase) -> None:
    config = _config(tmp_path)
    fake_db.session("ses_a", at=1_000)
    _v1_turn(fake_db, at=1_000)
    sync_session(config, OpenCodeDatabase(fake_db.path), "ses_a")

    sd = session_dir(config.root, "opencode", "ses_a")
    meta = read_meta(meta_path(sd))
    assert meta is not None
    assert meta.started_at == "1970-01-01T00:00:01.000Z"
    assert meta.last_ts == "1970-01-01T00:00:01.060Z"
    assert (meta.cwd, meta.tag_count, meta.extra["title"]) == ("/repo", 1, "title ses_a")
    rows = list(iter_calls(sd))
    assert [(row.call_id, row.input_tokens, row.output_tokens) for row in rows] == [
        ("msg_2", 100, 20),
        ("msg_3", 100, 20),
    ]
    (turn,) = session_turns(meta, Store(config))
    assert turn["turn_id"] == "msg_1"


def test_upgrading_to_v2_does_not_duplicate_captured_work(
    tmp_path: Path, fake_v2_db: FakeDatabase
) -> None:
    config, db = _config(tmp_path), fake_v2_db
    db.session("ses_a", at=1_000)
    _v1_turn(db, at=1_000)
    database = OpenCodeDatabase(db.path)
    sync_session(config, database, "ses_a")
    before = len(_events(config))

    db.session("ses_a", at=1_000, v2=True)
    db.v2_row("ses_a", "msg_1", "user", seq=0, at=1_000, text="fix the build #ci")
    db.v2_assistant(
        "ses_a",
        "msg_2",
        seq=1,
        at=1_010,
        done=1_040,
        content=[{"type": "text", "text": "looking"}, v2_tool("call_1")],
        finish="tool-calls",
        inline=True,
    )
    db.v2_assistant(
        "ses_a",
        "msg_3",
        seq=2,
        at=1_050,
        done=1_060,
        content=[{"type": "text", "text": "fixed"}],
        inline=True,
    )
    assert sync_session(config, database, "ses_a").events == 0
    assert len(_events(config)) == before


def test_idle_signal_does_not_close_a_turn_started_after_it(
    tmp_path: Path, fake_db: FakeDatabase
) -> None:
    config, at = _config(tmp_path), now_ms()
    fake_db.session("ses_a", at=at)
    fake_db.v1_user("ses_a", "msg_1", "next prompt", at=at)
    sync_session(
        config, OpenCodeDatabase(fake_db.path), "ses_a", idle_at_ms=at - 1, close_idle=True
    )
    assert [event["t"] for event in _events(config)] == ["user_message"]


def test_v2_waits_for_the_idle_row_instead_of_guessing(
    tmp_path: Path, fake_v2_db: FakeDatabase
) -> None:
    config, db, at = _config(tmp_path), fake_v2_db, now_ms()
    db.session("ses_a", at=at, v2=True)
    db.v2_row("ses_a", "msg_1", "user", seq=1, at=at, text="hi")
    db.v2_assistant("ses_a", "msg_2", seq=2, at=at, done=at + 1, content=[])
    database = OpenCodeDatabase(db.path)
    assert sync_session(config, database, "ses_a", idle_at_ms=at + 5).pending is True
    db.v2_row("ses_a", "msg_3", "idle", seq=3, at=at + 2, outcome="succeeded")
    assert sync_session(config, database, "ses_a", idle_at_ms=at + 5).pending is False
    assert _events(config)[-1]["data"]["status"] == "completed"


def test_interrupted_turn_records_its_unfinished_tool(
    tmp_path: Path, fake_db: FakeDatabase
) -> None:
    config, at = _config(tmp_path), now_ms()
    fake_db.session("ses_a", at=at)
    fake_db.v1_user("ses_a", "msg_1", "go", at=at)
    fake_db.v1_assistant(
        "ses_a",
        "msg_2",
        parent="msg_1",
        at=at,
        done=None,
        finish=None,
        tools=[v1_tool("call_1", status="running", output=None, time={"start": at})],
    )
    sync_session(
        config, OpenCodeDatabase(fake_db.path), "ses_a", idle_at_ms=at + 5, close_idle=True
    )
    tool, end = _events(config)[-2:]
    assert tool["data"]["error"] == "interrupted before the tool finished"
    assert end["data"]["status"] == "interrupted"


@pytest.mark.parametrize("sid", ["../escape", "", "a/b", ".hidden", "x" * 200])
def test_unsafe_session_ids_are_refused(tmp_path: Path, fake_db: FakeDatabase, sid: str) -> None:
    config = _config(tmp_path)
    fake_db.session(sid, at=1_000)
    assert sync_session(config, OpenCodeDatabase(fake_db.path), sid).found is False
    assert not config.root.exists()


def _capture_exports(monkeypatch: pytest.MonkeyPatch) -> tuple[list[Any], list[Any]]:
    turns: list[Any] = []
    subagents: list[Any] = []
    monkeypatch.setattr(
        "thirdeye.otel_export.export_turn", lambda *args, **kwargs: turns.append(args)
    )
    monkeypatch.setattr(
        "thirdeye.otel_export.export_subagent_turn",
        lambda *args, **kwargs: subagents.append((args, kwargs)),
    )
    return turns, subagents


def test_only_recent_turns_are_exported_live(
    tmp_path: Path, fake_db: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns, _ = _capture_exports(monkeypatch)
    config, at = _config(tmp_path, logfire=True), now_ms()
    fake_db.session("ses_a", at=1_000, updated=at)
    fake_db.v1_user("ses_a", "msg_0u", "long ago", at=1_000)
    fake_db.v1_assistant("ses_a", "msg_0v", parent="msg_0u", at=1_100, done=1_200, text="old")
    _v1_turn(fake_db, at=at)
    sync_session(
        config,
        OpenCodeDatabase(fake_db.path),
        "ses_a",
        idle_at_ms=at + 100,
        close_idle=True,
    )
    assert [args[5]["turn_id"] for args in turns] == ["msg_1"]
    turn = turns[0][5]
    assert (turn["input_message"], turn["output_message"]) == ("fix the build #ci", "fixed")
    assert turn["usage"]["input_tokens"] == 200
    assert turn["attributes"]["thirdeye.cost_usd"] == 0.5
    first, second = turn["llm_calls"]
    assert first["attributes"]["operation.cost"] == 0.25
    assert first["tool_calls"][0]["attributes"]["gen_ai.tool.call.result"] == "README.md"
    assert second["input_messages"][0]["parts"][0]["response"] == "README.md"


def test_importing_history_does_not_export_unless_asked(
    tmp_path: Path, fake_db: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns, _ = _capture_exports(monkeypatch)
    fake_db.session("ses_a", at=1_000)
    _v1_turn(fake_db, at=1_000)
    database = OpenCodeDatabase(fake_db.path)
    sync_session(_config(tmp_path, logfire=True), database, "ses_a", export="none")
    assert turns == []
    other = _config(tmp_path / "other", logfire=True)
    sync_session(other, database, "ses_a", export="all")
    assert len(turns) == 1


def test_subagent_is_its_own_session_exported_under_the_launching_tool(
    tmp_path: Path, fake_v2_db: FakeDatabase, monkeypatch: pytest.MonkeyPatch
) -> None:
    turns, subagents = _capture_exports(monkeypatch)
    config, db, at = _config(tmp_path, logfire=True), fake_v2_db, now_ms()
    # root launches child, child launches grandchild
    for sid, parent, launches in (
        ("ses_root", None, "ses_child"),
        ("ses_child", "ses_root", "ses_grand"),
        ("ses_grand", "ses_child", None),
    ):
        db.session(sid, at=at, v2=True, parent=parent)
        db.v2_row(sid, f"msg_{sid}_1", "user", seq=1, at=at, text="go")
        tool = v2_tool(f"call_{sid}", "subagent", metadata={"sessionID": launches})
        db.v2_assistant(
            sid, f"msg_{sid}_2", seq=2, at=at, done=at + 1, content=[tool] if launches else []
        )
        db.v2_row(sid, f"msg_{sid}_3", "idle", seq=3, at=at + 2, outcome="succeeded")

    database = OpenCodeDatabase(db.path)
    for sid in ("ses_grand", "ses_child", "ses_root"):
        sync_session(config, database, sid)

    assert [args[2] for args in turns] == ["ses_root"]
    attached = {
        args[5]["attributes"]["opencode.session.id"]: (args[2], kwargs["tool_use_id"])
        for args, kwargs in subagents
    }
    assert attached["ses_child"] == ("ses_root", "call_ses_root")
    assert attached["ses_grand"] == ("ses_root", "call_ses_child")
    meta = read_meta(meta_path(session_dir(config.root, "opencode", "ses_child")))
    assert meta is not None and meta.extra["parent_session_id"] == "ses_root"


def test_abandoned_turn_is_closed_on_import(tmp_path: Path, fake_db: FakeDatabase) -> None:
    config = _config(tmp_path)
    fake_db.session("ses_a", at=1_000)
    fake_db.v1_user("ses_a", "msg_1", "never answered", at=1_000)
    sync_session(config, OpenCodeDatabase(fake_db.path), "ses_a")
    assert _events(config)[-1]["data"]["status"] == "interrupted"
    assert sync_module._ABANDONED_AFTER_MS == 3_600_000


@pytest.mark.parametrize(
    ("finish", "age_ms", "closed"),
    [("stop", 120_000, True), ("stop", 1_000, False), ("tool-calls", 120_000, False)],
)
def test_import_closes_a_recently_answered_v1_turn(
    tmp_path: Path, fake_db: FakeDatabase, finish: str, age_ms: int, closed: bool
) -> None:
    """V1 records no idle, so a settled final answer has to be enough."""
    config, at = _config(tmp_path), now_ms() - age_ms
    fake_db.session("ses_a", at=at)
    fake_db.v1_user("ses_a", "msg_1", "hi", at=at)
    fake_db.v1_assistant(
        "ses_a", "msg_2", parent="msg_1", at=at, done=at + 1, text="hello", finish=finish
    )
    sync_session(config, OpenCodeDatabase(fake_db.path), "ses_a")
    assert (_events(config)[-1]["t"] == "assistant_message") is closed
