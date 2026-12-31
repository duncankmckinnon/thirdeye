from __future__ import annotations

from pathlib import Path
from typing import Any

from thirdeye.config import Config
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.snapshot import (
    ExtraEvent,
    ModelCall,
    Prompt,
    Session,
    Turn,
    build_turn,
)
from thirdeye.platforms.snapshot_store import store_session
from thirdeye.reader import SessionReader


def _config(tmp_path: Path) -> Config:
    return Config(root=tmp_path / "store")


def _closed_turn(
    *,
    prompt_at: int,
    call_at: int,
    call_end: int,
    name: str = "1",
    status: str | None = "completed",
) -> Turn:
    call = ModelCall(
        id=f"c{name}",
        provider="p",
        model="m",
        agent="",
        start_ms=call_at,
        end_ms=call_end,
        finish="stop",
        text="done",
    )
    return Turn(
        id=f"u{name}",
        start_ms=prompt_at,
        prompts=[Prompt(id=f"u{name}", text="go", ts_ms=prompt_at)],
        calls=[call],
        status=status,
        end_ms=call_end if status else None,
    )


def _span(ts_ms: int = 300) -> ExtraEvent:
    return ExtraEvent(id="s1", type="span", ts_ms=ts_ms, data={"name": "GET /x"})


def _session(*turns: Turn) -> Session:
    return Session(
        id="s1",
        parent_id=None,
        cwd="/repo",
        title="",
        version="",
        created_ms=0,
        updated_ms=max(turn.last_activity_ms for turn in turns),
        turns=list(turns),
    )


def _events(tmp_path: Path) -> list[dict[str, Any]]:
    return list(SessionReader(session_dir(_config(tmp_path).root, "demo", "s1")).iter_events())


def _types(tmp_path: Path) -> list[str]:
    return [event["t"] for event in _events(tmp_path)]


def _meta_extra(tmp_path: Path) -> dict[str, Any]:
    meta = read_meta(meta_path(session_dir(_config(tmp_path).root, "demo", "s1")))
    assert meta is not None
    return meta.extra


def test_extra_event_is_stored_in_time_order(tmp_path: Path) -> None:
    turn = _closed_turn(prompt_at=100, call_at=200, call_end=400)
    turn.extras.append(_span())
    store_session(_config(tmp_path), "demo", _session(turn), extra={})
    assert _types(tmp_path) == ["user_message", "assistant_step", "span", "assistant_message"]
    assert _events(tmp_path)[2]["data"] == {
        "name": "GET /x",
        "turn_id": "u1",
        "source_id": "extra:s1",
    }


def test_extra_event_is_not_repeated(tmp_path: Path) -> None:
    turn = _closed_turn(prompt_at=100, call_at=200, call_end=400)
    turn.extras.append(_span())
    session = _session(turn)
    assert store_session(_config(tmp_path), "demo", session, extra={})[0] == 4
    assert store_session(_config(tmp_path), "demo", session, extra={})[0] == 0
    assert _types(tmp_path).count("span") == 1


def test_extras_wait_for_the_turn_to_close(tmp_path: Path) -> None:
    turn = _closed_turn(prompt_at=100, call_at=200, call_end=400, status=None)
    turn.extras.append(_span())
    store_session(_config(tmp_path), "demo", _session(turn), extra={})
    assert _types(tmp_path) == ["user_message", "assistant_step"]
    turn.close()
    store_session(_config(tmp_path), "demo", _session(turn), extra={})
    assert _types(tmp_path) == ["user_message", "assistant_step", "span", "assistant_message"]


def test_list_meta_is_merged_for_existing_session(tmp_path: Path) -> None:
    config = _config(tmp_path)
    turn1 = _closed_turn(prompt_at=100, call_at=200, call_end=400)
    turn2 = _closed_turn(prompt_at=500, call_at=600, call_end=700, name="2")
    store_session(config, "demo", _session(turn1), extra={"trace_ids": ["t1"], "service": "a"})
    store_session(
        config,
        "demo",
        _session(turn1, turn2),
        extra={"trace_ids": ["t2", "t1", "t2"], "service": "b", "hosts": ["h"]},
    )
    assert _meta_extra(tmp_path) == {"trace_ids": ["t1", "t2"], "service": "a", "hosts": ["h"]}


def test_build_turn_ignores_extras() -> None:
    plain = _closed_turn(prompt_at=100, call_at=200, call_end=400)
    with_extra = _closed_turn(prompt_at=100, call_at=200, call_end=400)
    with_extra.extras.append(_span(ts_ms=900))
    built = [
        build_turn("demo", _session(turn), turn, trace_session_id="s1")
        for turn in (plain, with_extra)
    ]
    assert built[0] == built[1]
