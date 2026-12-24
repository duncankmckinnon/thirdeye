from __future__ import annotations

import io
import json
import subprocess
import sys
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from thirdeye._compat.locking import LockMode, LockTimeout, locked
from thirdeye.config import Config, LogfireSettings
from thirdeye.meta import read_meta
from thirdeye.paths import meta_path, otel_jobs_dir, session_dir, sessions_root
from thirdeye.platforms.claude import cloud_sync, hooks
from thirdeye.platforms.claude.cloud_records import (
    CHUNK_CHARS,
    Fetched,
    RawRecord,
    split_record,
)
from thirdeye.platforms.claude.cloud_sync import LEDGER_NAME, read_sync_state, sync_once
from thirdeye.reader import SessionReader
from thirdeye.store import Store
from thirdeye.tags import TagStore
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow

NOW = datetime(2026, 12, 23, 12, 0, tzinfo=UTC)
RECEIVED = NOW - timedelta(minutes=1)
TS = [f"2026-12-23T11:00:0{i}.000Z" for i in range(6)]
TYPES = ["session_start", "user_message", "assistant_message"]


class FakeTransport:
    def __init__(self) -> None:
        self.fetched: list[Fetched] = []
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None

    def add(self, *groups: Iterable[RawRecord], at: datetime = RECEIVED) -> None:
        self.fetched += [Fetched(record, at) for group in groups for record in group]

    def fetch(
        self, *, after: datetime, owner: str | None = None, limit: int = 10_000
    ) -> list[Fetched]:
        self.calls.append({"after": after, "owner": owner})
        if self.error is not None:
            raise self.error
        return [f for f in self.fetched if f.received_at >= after]


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(root=tmp_path / "home")


@pytest.fixture
def fake() -> FakeTransport:
    return FakeTransport()


def rec(
    kind: str, seq: int, payload: Any, source: str = "A", sid: str = "s1", **kw: str
) -> list[RawRecord]:
    return split_record(kind=kind, session_id=sid, source=source, seq=seq, payload=payload, **kw)


def ev(seq: int, t: str = "tool_call", data: Any = None, **kw: str) -> list[RawRecord]:
    return rec("event", seq, {"n": seq} if data is None else data, t=t, ts=TS[seq], **kw)


def usage(seq: int, **kw: str) -> list[RawRecord]:
    row = UsageRow(
        session_id="s1",
        seq=2,
        call_id=f"msg_{seq}",
        ts=TS[seq],
        platform="claude",
        provider_name="anthropic",
        response_model="claude",
        input_tokens=10,
        output_tokens=seq,
    )
    return rec("usage", seq, row.to_dict(), **kw)


def meta(cwd: str = "/repo", tags: Iterable[str] = (), **extra: str) -> list[RawRecord]:
    return rec("meta", 0, {"cwd": cwd, "tags": list(tags), "extra": extra})


def sdir(config: Config, sid: str = "s1") -> Path:
    return session_dir(config.root, "claude", sid)


def stored(config: Config, sid: str = "s1") -> list[dict[str, Any]]:
    return list(SessionReader(sdir(config, sid)).iter_events())


def events(config: Config, sid: str = "s1") -> list[tuple[str, Any]]:
    return [(e["t"], e["data"]) for e in stored(config, sid)]


def markers(config: Config) -> list[Any]:
    return [data for t, data in events(config) if t == "cloud_gap"]


def errors(config: Config) -> list[dict[str, Any]]:
    log = config.root / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def ledger(config: Config) -> dict[str, Any]:
    return json.loads((sdir(config) / LEDGER_NAME).read_text(encoding="utf-8"))


def test_replays_events_in_order_with_timestamps(config: Config, fake: FakeTransport) -> None:
    fake.add(*(ev(seq, TYPES[seq]) for seq in (2, 0, 1)))

    result = sync_once(config, fake, now=NOW)

    assert [t for t, _ in events(config)] == TYPES
    assert [e["ts"] for e in stored(config)] == TS[:3]
    assert (result.sessions, result.events) == (1, 3)
    assert "cloud" in TagStore(sdir(config)).unique_tags()
    created = read_meta(meta_path(sdir(config)))
    assert created is not None
    assert (created.event_count, created.started_at, created.cwd) == (3, TS[0], ".")


def test_duplicate_records_applied_once(config: Config, fake: FakeTransport) -> None:
    for at in (RECEIVED, RECEIVED + timedelta(seconds=5)):
        fake.add(ev(0), ev(1), ev(2), at=at)

    sync_once(config, fake, now=NOW)
    again = sync_once(config, fake, now=NOW)

    assert len(events(config)) == 3
    assert again == cloud_sync.SyncResult()


def test_second_source_restarting_at_zero_is_appended(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0, data="a0"), ev(1, data="a1"))
    fake.add(ev(0, data="b0", source="B"), ev(1, data="b1", source="B"))

    sync_once(config, fake, now=NOW)

    assert [data for _, data in events(config)] == ["a0", "a1", "b0", "b1"]


def test_replay_into_session_with_local_events(config: Config, fake: FakeTransport) -> None:
    for index in range(2):
        Store(config).append_event(
            session_id="s1", platform="claude", cwd="/local", t="user_message", data=f"l{index}"
        )
    fake.add(ev(0, data="a0"), ev(1, data="a1"), meta(cwd="/vm"))

    sync_once(config, fake, now=NOW)

    assert [e["seq"] for e in stored(config)] == [0, 1, 2, 3]
    assert [data for _, data in events(config)] == ["l0", "l1", "a0", "a1"]
    local = read_meta(meta_path(sdir(config)))
    assert local is not None and local.cwd == "/local"


def test_incomplete_chunks_hold_back_event(config: Config, fake: FakeTransport) -> None:
    chunks = ev(1, data="x" * (2 * CHUNK_CHARS + 1))
    assert len(chunks) == 3
    fake.add(ev(0), [chunks[0], chunks[2]], ev(2))

    sync_once(config, fake, now=NOW)
    assert len(events(config)) == 1

    fake.add([chunks[1]])
    sync_once(config, fake, now=NOW)
    assert len(events(config)) == 3
    assert events(config)[1][1] == "x" * (2 * CHUNK_CHARS + 1)
    assert ledger(config)["A"]["first_seen"] == {}


def test_gap_skipped_after_grace_with_marker(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0), ev(3))

    sync_once(config, fake, now=NOW)
    assert len(events(config)) == 1
    sync_once(config, fake, now=NOW + timedelta(seconds=599))
    assert len(events(config)) == 1
    result = sync_once(config, fake, now=NOW + timedelta(seconds=600))

    assert [t for t, _ in events(config)][1:] == ["cloud_gap", "tool_call"]
    assert events(config)[1][1] == {"source": "A", "kind": "event", "from_seq": 1, "to_seq": 2}
    assert result.gaps == 1
    assert ledger(config)["A"]["first_seen"] == {}


def test_each_gap_gets_its_own_marker(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(1), ev(3))
    # The second gap is only reached, and so only timed, once the first is skipped.
    for seconds in (0, 600, 1200):
        sync_once(config, fake, now=NOW + timedelta(seconds=seconds))

    assert [t for t, _ in events(config)] == ["cloud_gap", "tool_call", "cloud_gap", "tool_call"]
    assert [(m["from_seq"], m["to_seq"]) for m in markers(config)] == [(0, 0), (2, 2)]


def test_usage_gap_is_marked_and_skipped(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0), usage(1))
    sync_once(config, fake, now=NOW)
    assert list(UsageStore(sdir(config)).iter_rows()) == []

    result = sync_once(config, fake, now=NOW + timedelta(seconds=600))

    assert markers(config) == [{"source": "A", "kind": "usage", "from_seq": 0, "to_seq": 0}]
    assert (result.usage_rows, result.gaps) == (1, 1)


def test_held_back_event_stays_in_the_fetch_window(config: Config, fake: FakeTransport) -> None:
    """Newer traffic must not carry the watermark past records still waiting."""
    fake.add(ev(0), ev(2))
    sync_once(config, fake, now=NOW)
    later = NOW + timedelta(seconds=500)
    fake.add(ev(0, sid="s2"), at=later)
    sync_once(config, fake, now=later)
    assert datetime.fromisoformat(read_sync_state(config)["watermark"]) == RECEIVED

    sync_once(config, fake, now=NOW + timedelta(seconds=600))

    assert [t for t, _ in events(config)] == ["tool_call", "cloud_gap", "tool_call"]
    assert datetime.fromisoformat(read_sync_state(config)["watermark"]) == later


def test_event_that_never_completes_stops_holding_the_watermark(
    config: Config, fake: FakeTransport
) -> None:
    chunks = ev(1, data="x" * (CHUNK_CHARS + 1))
    fake.add(ev(0), chunks[:1])
    sync_once(config, fake, now=NOW)
    later = NOW + timedelta(seconds=600)
    fake.add(ev(0, sid="s2"), at=later)

    sync_once(config, fake, now=later)
    assert datetime.fromisoformat(read_sync_state(config)["watermark"]) == later
    assert len(events(config)) == 1

    # The sender sends the whole event again once it can.
    fake.add(chunks, at=later)
    sync_once(config, fake, now=later)
    assert len(events(config)) == 2


def test_usage_rows_replayed_once(config: Config, fake: FakeTransport) -> None:
    fake.add(usage(0), usage(1))

    result = sync_once(config, fake, now=NOW)
    sync_once(config, fake, now=NOW)

    rows = list(UsageStore(sdir(config)).iter_rows())
    assert [row.call_id for row in rows] == ["msg_0", "msg_1"]
    assert (result.sessions, result.usage_rows) == (1, 2)


def test_malformed_usage_row_is_logged_and_passed_over(config: Config, fake: FakeTransport) -> None:
    fake.add(rec("usage", 0, {"nonsense": 1}), usage(1))

    assert sync_once(config, fake, now=NOW).usage_rows == 1

    assert [row.call_id for row in UsageStore(sdir(config)).iter_rows()] == ["msg_1"]
    assert [e["phase"] for e in errors(config)] == ["claude_cloud_sync"]


def test_meta_applies_cwd_extra_and_tags(config: Config, fake: FakeTransport) -> None:
    fake.add(meta(tags=["env-x"], remote_session_id="cse_abc"), ev(0))

    sync_once(config, fake, now=NOW)

    applied = read_meta(meta_path(sdir(config)))
    assert applied is not None
    assert applied.cwd == "/repo"
    assert applied.extra == {"remote_session_id": "cse_abc"}
    assert TagStore(sdir(config)).unique_tags() == {"cloud", "env-x"}
    assert applied.tag_count == 1


def test_late_meta_completes_a_replayed_session(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0))
    sync_once(config, fake, now=NOW)
    fake.add(meta(remote_session_id="cse_abc"))
    sync_once(config, fake, now=NOW)

    applied = read_meta(meta_path(sdir(config)))
    assert applied is not None
    assert (applied.cwd, applied.extra) == ("/repo", {"remote_session_id": "cse_abc"})


def test_latest_complete_meta_wins_and_applies_once(config: Config, fake: FakeTransport) -> None:
    fake.add(meta(tags=["old"]), at=RECEIVED)
    fake.add(meta(tags=["old", "new"]), at=RECEIVED + timedelta(seconds=1))
    partial = meta(cwd="/" + "x" * CHUNK_CHARS)
    fake.add(partial[:1], at=RECEIVED + timedelta(seconds=2))

    sync_once(config, fake, now=NOW)
    tags = TagStore(sdir(config))
    assert tags.unique_tags() == {"cloud", "old", "new"}

    tags.remove(0, "old")
    before = tags.path.read_bytes()
    sync_once(config, fake, now=NOW)
    assert tags.path.read_bytes() == before


def test_meta_keeps_existing_extra_and_skips_invalid_tags(
    config: Config, fake: FakeTransport
) -> None:
    Store(config).append_event(
        session_id="s1", platform="claude", cwd="/local", t="x", data=1, extra={"title": "mine"}
    )
    fake.add(meta(tags=["env:x", "good"], title="theirs", remote_url="u"))

    sync_once(config, fake, now=NOW)

    merged = read_meta(meta_path(sdir(config)))
    assert merged is not None
    assert merged.extra == {"title": "mine", "remote_url": "u"}
    assert TagStore(sdir(config)).unique_tags() == {"cloud", "good"}


def test_ended_session_is_closed_and_stays_closed(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0, "session_start"), ev(1, "session_end"))
    for _ in range(2):
        sync_once(config, fake, now=NOW)
        ended = read_meta(meta_path(sdir(config)))
        assert ended is not None
        assert (ended.status, ended.ended_at) == ("closed", TS[1])


def test_owner_is_passed_to_transport(config: Config, fake: FakeTransport) -> None:
    sync_once(config, fake, owner="dm", now=NOW)
    assert fake.calls[-1]["owner"] == "dm"


def test_watermark_advances_and_overlaps(config: Config, fake: FakeTransport) -> None:
    assert read_sync_state(config) == {"watermark": None, "last_run": None, "last_error": None}
    fake.add(ev(0), at=RECEIVED - timedelta(seconds=30))
    fake.add(ev(1), at=RECEIVED)

    sync_once(config, fake, now=NOW)
    assert fake.calls[-1]["after"] == NOW - timedelta(days=7)
    state = read_sync_state(config)
    assert datetime.fromisoformat(state["watermark"]) == RECEIVED
    assert datetime.fromisoformat(state["last_run"]) == NOW

    fake.fetched.clear()
    sync_once(config, fake, now=NOW)
    assert fake.calls[-1]["after"] == RECEIVED - timedelta(seconds=300)
    assert read_sync_state(config)["watermark"] == state["watermark"]


def test_watermark_never_moves_back_or_past_now(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0), at=NOW + timedelta(hours=1))
    sync_once(config, fake, now=NOW)
    assert datetime.fromisoformat(read_sync_state(config)["watermark"]) == NOW

    fake.fetched.clear()
    fake.add(ev(1), at=NOW - timedelta(seconds=200))
    sync_once(config, fake, now=NOW)
    assert len(events(config)) == 2
    assert datetime.fromisoformat(read_sync_state(config)["watermark"]) == NOW


def test_fetch_failure_is_recorded_and_raised(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0))
    sync_once(config, fake, now=NOW)
    fake.error = RuntimeError("offline")

    with pytest.raises(RuntimeError, match="offline"):
        sync_once(config, fake, now=NOW)
    state = read_sync_state(config)
    assert "offline" in state["last_error"]
    assert datetime.fromisoformat(state["watermark"]) == RECEIVED

    fake.error = None
    sync_once(config, fake, now=NOW)
    assert read_sync_state(config)["last_error"] is None


def test_one_bad_session_does_not_block_others(config: Config, fake: FakeTransport) -> None:
    bad = RawRecord(
        kind="event", session_id="s1", source="A", seq=0, part=0, parts=1, body="{", t="x", ts=TS[0]
    )
    fake.add([bad], ev(0, sid="s2"))

    for _ in range(2):
        sync_once(config, fake, now=NOW)

    assert len(events(config, "s2")) == 1
    assert events(config) == []
    assert [(e["phase"], e["session_id"]) for e in errors(config)] == [("claude_cloud_sync", "s1")]


def test_failed_session_is_retried_without_loss(
    config: Config, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A write failing midway neither repeats what landed nor loses the rest."""
    fake.add(ev(0), ev(1), ev(2))
    later = NOW + timedelta(hours=1)
    fake.add(ev(0, sid="s2"), at=later)
    append = cloud_sync.SessionWriter.append

    def failing(self: Any, t: str, data: Any = None, **kw: Any) -> int:
        if data == {"n": 1}:
            raise OSError("disk full")
        return append(self, t, data, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(cloud_sync.SessionWriter, "append", failing)
        result = sync_once(config, fake, now=later)
    assert (result.sessions, result.events) == (2, 2)
    assert [e["message"] for e in errors(config)] == ["disk full"]

    sync_once(config, fake, now=later)
    assert [data for _, data in events(config)] == [{"n": 0}, {"n": 1}, {"n": 2}]


def test_interrupted_registration_is_completed(
    config: Config, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.add(ev(0), meta())

    def killed(*_: Any, **__: Any) -> Any:
        raise OSError("killed")

    with monkeypatch.context() as patch:
        patch.setattr(cloud_sync.Store, "open_session", killed)
        sync_once(config, fake, now=NOW)
    assert not meta_path(sdir(config)).exists()

    sync_once(config, fake, now=NOW)
    applied = read_meta(meta_path(sdir(config)))
    assert applied is not None
    assert (applied.cwd, applied.event_count) == ("/repo", 1)


def test_unreadable_ledger_is_not_treated_as_a_fresh_one(
    config: Config, fake: FakeTransport
) -> None:
    fake.add(ev(0))
    sync_once(config, fake, now=NOW)
    for text in ("{", "[]", '{"A": {"events": "1"}}'):
        (sdir(config) / LEDGER_NAME).write_text(text, encoding="utf-8")
        sync_once(config, fake, now=NOW)
    assert len(events(config)) == 1
    assert len(errors(config)) == 3


@pytest.mark.parametrize("bad", ["", "..", "../x", "a/b", "a\\b", "a:b", "a..b", "a\n", "a b", "."])
def test_unsafe_ids_are_skipped_and_logged_once(
    config: Config, fake: FakeTransport, bad: str
) -> None:
    fake.add(ev(0, sid=bad), ev(1, sid=bad), ev(0, source=bad), ev(0, sid="ok"))

    sync_once(config, fake, now=NOW)

    root = sessions_root(config.root)
    assert [p.name for p in root.iterdir()] == ["claude"]
    assert [p.name for p in (root / "claude").iterdir()] == ["ok"]
    (error,) = errors(config)
    assert error["phase"] == "claude_cloud_sync"
    assert "3 " in error["message"]


def test_concurrent_pass_is_refused(
    config: Config, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud_sync, "_LOCK_TIMEOUT_S", 0.01)
    with locked(config.root / cloud_sync._LOCK_NAME, LockMode.EXCLUSIVE):
        with pytest.raises(LockTimeout):
            sync_once(config, fake, now=NOW)
    assert fake.calls == []


def _exporting(config: Config) -> Config:
    return config.write_logfire_settings(LogfireSettings(enabled=True, token="test-token"))


def test_no_export_jobs_written(config: Config, fake: FakeTransport) -> None:
    fake.add(*(ev(seq, TYPES[seq]) for seq in range(3)))
    sync_once(_exporting(config), fake, now=NOW)

    assert len(events(config)) == 3
    jobs = otel_jobs_dir(config.root)
    assert not jobs.exists() or not any(jobs.glob("*"))


def test_module_does_not_load_the_exporter() -> None:
    code = (
        "import sys, thirdeye.platforms.claude.cloud_sync\n"
        "assert not {'thirdeye.otel_export', 'thirdeye.otel_worker'} & set(sys.modules)"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("replayed", [True, False])
def test_continuing_a_replayed_session_does_not_export_its_open_turn(
    config: Config, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch, replayed: bool
) -> None:
    """A new local prompt closes an unfinished earlier turn and exports it.

    The VM exports its own turns, so that must not apply to a replayed one.
    """
    _exporting(config)
    monkeypatch.setenv("THIRDEYE_HOME", str(config.root))
    exported: list[Any] = []
    monkeypatch.setattr(
        "thirdeye.otel_export.export_turn", lambda *args, **kw: exported.append(args)
    )
    if replayed:
        fake.add(ev(0, "user_message", {"prompt": "in the cloud"}))
        sync_once(config, fake, now=NOW)
    else:
        Store(config).append_event(
            session_id="s1", platform="claude", cwd="/r", t="user_message", data={"prompt": "here"}
        )

    payload = json.dumps({"session_id": "s1", "cwd": "/r", "prompt": "next"})
    monkeypatch.setattr("sys.stdin", io.StringIO(payload))
    hooks.user_prompt_submit()

    assert len(events(config)) == 2
    assert len(exported) == (0 if replayed else 1)
