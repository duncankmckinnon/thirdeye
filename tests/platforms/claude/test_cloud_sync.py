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
from thirdeye.platforms.claude import cloud_records, cloud_sync, hooks
from thirdeye.platforms.claude.cloud_records import (
    CHUNK_CHARS,
    Fetched,
    RawRecord,
    split_record,
)
from thirdeye.platforms.claude.cloud_sync import (
    LEDGER_NAME,
    read_default_owner,
    read_sync_state,
    sync_once,
    write_default_owner,
)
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
    """Reads up to ``before``, and refuses to return more than ``cap`` rows."""

    def __init__(self, cap: int = 1000) -> None:
        self.fetched: list[Fetched] = []
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.cap = cap

    def add(self, *groups: Iterable[RawRecord], at: datetime = RECEIVED) -> None:
        self.fetched += [Fetched(record, at) for group in groups for record in group]

    def fetch(
        self,
        *,
        after: datetime,
        before: datetime | None = None,
        owner: str | None = None,
        limit: int = 10_000,
    ) -> list[Fetched]:
        self.calls.append({"after": after, "before": before, "owner": owner})
        if self.error is not None:
            raise self.error
        rows = [
            f
            for f in self.fetched
            if self.in_range(f.received_at, after, before) and owner in (None, f.record.owner)
        ]
        if len(rows) > self.cap:
            raise RuntimeError(f"more than {self.cap} rows to fetch; narrow `after`")
        return rows

    def in_range(self, at: datetime, after: datetime, before: datetime | None) -> bool:
        return at >= after and (before is None or at < before)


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
    fake.add(ev(0, "session_end"), usage(1))
    sync_once(config, fake, now=NOW)
    assert list(UsageStore(sdir(config)).iter_rows()) == []

    result = sync_once(config, fake, now=NOW + timedelta(seconds=600))

    assert markers(config) == [{"source": "A", "kind": "usage", "from_seq": 0, "to_seq": 0}]
    assert (result.usage_rows, result.gaps) == (1, 1)
    ended = read_meta(meta_path(sdir(config)))
    assert ended is not None
    assert (ended.status, ended.ended_at, ended.event_count) == ("closed", TS[0], 2)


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


def test_only_a_new_start_reopens_an_ended_session(config: Config, fake: FakeTransport) -> None:
    def status() -> tuple[str, str | None]:
        current = read_meta(meta_path(sdir(config)))
        assert current is not None
        return current.status, current.ended_at

    fake.add(ev(0, "session_end"))
    sync_once(config, fake, now=NOW)
    fake.add(ev(1, "subagent_message"), usage(0))
    sync_once(config, fake, now=NOW)
    assert status() == ("closed", TS[0])
    fake.add(ev(2, "session_start"))
    sync_once(config, fake, now=NOW)
    assert status() == ("open", None)


def test_owner_is_passed_to_transport(config: Config, fake: FakeTransport) -> None:
    sync_once(config, fake, owner="dm", now=NOW)
    assert fake.calls[-1]["owner"] == "dm"


def test_watermark_advances_and_overlaps(config: Config, fake: FakeTransport) -> None:
    assert read_sync_state(config) == {"watermark": None, "last_run": None, "last_error": None}
    fake.add(ev(0), at=RECEIVED - timedelta(seconds=30))
    fake.add(ev(1), at=RECEIVED)

    sync_once(config, fake, now=NOW)
    assert fake.calls[0]["after"] == NOW - timedelta(days=7)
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
    assert len(errors(config)) == 1  # further ones within the hour are not logged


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


def watermark(config: Config, owner: str | None = None) -> datetime | None:
    value = read_sync_state(config, owner)["watermark"]
    return datetime.fromisoformat(value) if value else None


def break_session(config: Config, sid: str = "s1") -> Path:
    path = sdir(config, sid) / LEDGER_NAME
    path.parent.mkdir(parents=True)
    path.write_text("{", encoding="utf-8")
    return path


def test_failing_session_does_not_stall_the_others(config: Config) -> None:
    capped = FakeTransport(cap=3)
    break_session(config)
    capped.add(ev(0), at=NOW)
    for hour in range(8):
        at = NOW + timedelta(hours=hour)
        capped.add(ev(0, sid=f"healthy-{hour}"), at=at)
        for second in (0, 30, 60):
            sync_once(config, capped, now=at + timedelta(seconds=second))
        assert len(events(config, f"healthy-{hour}")) == 1
        # Held during the first hour only.
        assert watermark(config) == (NOW if hour == 0 else at)


def test_failure_is_logged_hourly_and_its_release_once(config: Config, fake: FakeTransport) -> None:
    break_session(config)
    for minute in range(0, 121, 5):
        now = NOW + timedelta(minutes=minute)
        # Sent again and again, so the session stays in view after its release.
        fake.add(ev(0), at=now)
        sync_once(config, fake, now=now)

    messages = [e["message"] for e in errors(config)]
    assert len([m for m in messages if m.startswith("released")]) == 1
    assert len(messages) == 4  # at 0, 60 and 120 minutes, and the release


def test_success_clears_a_failure(config: Config, fake: FakeTransport) -> None:
    broken = break_session(config)
    fake.add(ev(0), at=NOW)
    sync_once(config, fake, now=NOW)
    broken.unlink()
    sync_once(config, fake, now=NOW + timedelta(seconds=3599))
    assert len(events(config)) == 1

    # A new failure gets a full hold of its own.
    broken.write_text("{", encoding="utf-8")
    second = NOW + timedelta(seconds=3700)
    fake.add(ev(1), at=second)
    sync_once(config, fake, now=second)
    fake.add(ev(0, sid="s2"), at=second + timedelta(seconds=3000))
    sync_once(config, fake, now=second + timedelta(seconds=3000))
    assert watermark(config) is not None
    assert watermark(config) <= second


def test_failure_long_gone_is_forgotten(config: Config, fake: FakeTransport) -> None:
    break_session(config)
    fake.add(ev(0), at=NOW)
    sync_once(config, fake, now=NOW)
    fake.fetched.clear()
    sync_once(config, fake, now=NOW + timedelta(seconds=3600))
    state = json.loads((config.root / cloud_sync.SYNC_STATE_NAME).read_text(encoding="utf-8"))
    assert state["filters"][""]["failing"] == {}


def test_window_over_the_row_cap_is_halved(config: Config) -> None:
    windowed = FakeTransport(cap=2)
    start = NOW - timedelta(minutes=50)
    for seq in range(6):
        windowed.add(ev(seq), at=start + timedelta(minutes=8 * seq))

    result = sync_once(config, windowed, now=NOW, lookback=timedelta(hours=1))

    assert (result.sessions, result.events) == (1, 6)
    assert [data for _, data in events(config)] == [{"n": seq} for seq in range(6)]
    assert watermark(config) == start + timedelta(minutes=40)
    assert windowed.calls[-1]["before"] is None


def test_smallest_window_over_the_cap_raises_and_keeps_progress(config: Config) -> None:
    windowed = FakeTransport(cap=1)
    windowed.add(ev(0), at=NOW - timedelta(minutes=150))
    windowed.add(ev(1), ev(2), at=NOW - timedelta(minutes=30))

    with pytest.raises(RuntimeError, match="rows to fetch"):
        sync_once(config, windowed, now=NOW, lookback=timedelta(hours=3))

    assert len(events(config)) == 1
    assert watermark(config) == NOW - timedelta(hours=1)
    assert "rows to fetch" in read_sync_state(config)["last_error"]


def test_other_fetch_errors_are_not_retried(config: Config, fake: FakeTransport) -> None:
    fake.error = RuntimeError("no Logfire read token")
    with pytest.raises(RuntimeError, match="read token"):
        sync_once(config, fake, now=NOW)
    assert len(fake.calls) == 1


def test_row_cap_message_of_the_logfire_transport_is_recognised(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Client:
        def __init__(self, **_: Any) -> None: ...
        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_: object) -> None: ...
        def query_json_rows(self, *_: Any, **__: Any) -> dict[str, Any]:
            return {"rows": [{}]}

    monkeypatch.setattr(cloud_records, "LogfireQueryClient", Client)
    monkeypatch.setattr(cloud_records, "_MAX_FETCH_ROWS", 0)
    reading = Config(root=config.root, logfire=LogfireSettings(read_token="test-token"))
    with pytest.raises(RuntimeError) as raised:
        cloud_records.LogfireTransport(reading).fetch(after=NOW)
    assert cloud_sync._ROW_CAP_RE.match(str(raised.value))


@pytest.mark.parametrize("after_inclusive", [True, False])
@pytest.mark.parametrize("before_inclusive", [True, False])
def test_row_on_a_window_boundary_is_replayed_once(
    config: Config, after_inclusive: bool, before_inclusive: bool
) -> None:
    """Whichever bounds the backend includes."""

    class Edges(FakeTransport):
        def in_range(self, at: datetime, after: datetime, before: datetime | None) -> bool:
            return (at > after or (after_inclusive and at == after)) and (
                before is None or at < before or (before_inclusive and at == before)
            )

    # One row over the cap in all, so the span is read as two windows.
    transport = Edges(cap=4)
    boundary = NOW - timedelta(hours=1)
    transport.add(ev(0, sid="s2"), at=boundary - timedelta(minutes=30))
    transport.add(ev(0), at=boundary - timedelta(microseconds=1))
    transport.add(ev(1), usage(0), at=boundary)
    transport.add(ev(2), at=boundary + timedelta(microseconds=1))

    result = sync_once(config, transport, now=NOW, lookback=timedelta(hours=2))

    assert [call["before"] for call in transport.calls] == [None, boundary, None]
    assert (result.events, result.usage_rows, result.gaps) == (4, 1, 0)
    assert [data for _, data in events(config)] == [{"n": 0}, {"n": 1}, {"n": 2}]
    assert len(list(UsageStore(sdir(config)).iter_rows())) == 1


def test_idle_time_is_not_read_again(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0), at=NOW)
    sync_once(config, fake, now=NOW)
    later = NOW + timedelta(days=3)
    sync_once(config, fake, now=later)
    fake.calls.clear()
    sync_once(config, fake, now=later)
    (call,) = fake.calls
    assert call == {
        "after": later - timedelta(seconds=3600 + 300),
        "before": None,
        "owner": None,
    }


@pytest.mark.parametrize("lookback", [timedelta(minutes=5), timedelta(hours=1), timedelta(days=7)])
def test_a_pass_under_the_row_cap_is_one_open_ended_fetch(
    config: Config, fake: FakeTransport, lookback: timedelta
) -> None:
    fake.add(ev(0))
    sync_once(config, fake, now=NOW, lookback=lookback)
    assert fake.calls == [{"after": NOW - lookback, "before": None, "owner": None}]


def test_only_the_busy_part_of_a_span_is_read_in_small_windows(config: Config) -> None:
    """A burst long ago must not leave the rest to be read a minute at a time."""
    windowed = FakeTransport(cap=2)
    start = NOW - timedelta(days=7)
    for seq in range(6):
        windowed.add(ev(seq), at=start + timedelta(minutes=1 + seq))

    assert sync_once(config, windowed, now=NOW).events == 6
    assert len(windowed.calls) < 50


def test_delayed_record_after_quiet_time_is_found(config: Config, fake: FakeTransport) -> None:
    sync_once(config, fake, now=NOW)
    fake.add(ev(0), at=NOW - timedelta(minutes=50))
    sync_once(config, fake, now=NOW + timedelta(seconds=30))
    assert len(events(config)) == 1


def test_payload_split_across_windows_is_joined(config: Config) -> None:
    """A gap skipped in one window could be filled by a later one."""
    windowed = FakeTransport(cap=3)
    chunks = ev(1, data="x" * (CHUNK_CHARS + 1))
    boundary = NOW - timedelta(hours=1)
    windowed.add(ev(0), chunks[:1], at=boundary - timedelta(seconds=1))
    windowed.add(chunks[1:], ev(2), at=boundary)

    result = sync_once(config, windowed, now=NOW, lookback=timedelta(hours=2))

    assert [call["before"] for call in windowed.calls] == [None, boundary, None]
    assert (result.events, result.gaps) == (3, 0)
    assert watermark(config) == boundary


def test_after_is_bounded_by_lookback(config: Config, fake: FakeTransport) -> None:
    fake.add(ev(0), at=NOW)
    sync_once(config, fake, now=NOW)
    later = NOW + timedelta(days=30)
    fake.calls.clear()
    sync_once(config, fake, now=later)
    assert fake.calls[0]["after"] == later - timedelta(days=7)


def test_each_owner_filter_has_its_own_watermark(config: Config) -> None:
    transport = FakeTransport()
    transport.add(ev(0, sid="theirs", owner="al"), at=NOW - timedelta(hours=5))
    transport.add(ev(0, sid="mine", owner="dm"), at=NOW)

    sync_once(config, transport, owner="dm", now=NOW)
    assert watermark(config, "dm") == NOW
    assert watermark(config) is None
    assert not sdir(config, "theirs").exists()

    result = sync_once(config, transport, now=NOW)
    assert result.events == 1
    assert len(events(config, "theirs")) == 1
    assert len(events(config, "mine")) == 1


def test_single_watermark_state_file_is_honoured(config: Config, fake: FakeTransport) -> None:
    config.root.mkdir(parents=True)
    old = {"watermark": RECEIVED.isoformat(), "last_run": NOW.isoformat(), "last_error": None}
    (config.root / cloud_sync.SYNC_STATE_NAME).write_text(json.dumps(old), encoding="utf-8")

    assert read_sync_state(config) == old
    assert read_sync_state(config, "dm")["watermark"] is None
    sync_once(config, fake, now=NOW)
    assert fake.calls[-1]["after"] == RECEIVED - timedelta(seconds=300)


def test_since_rereads_without_duplicates_or_moving_back(
    config: Config, fake: FakeTransport
) -> None:
    fake.add(ev(0), at=NOW)
    sync_once(config, fake, now=NOW)
    missed = NOW - timedelta(days=20)
    fake.add(ev(0, sid="s2"), at=missed)

    fake.calls.clear()
    result = sync_once(config, fake, now=NOW, since=missed)

    assert fake.calls[0]["after"] == missed
    assert result.events == 1
    assert len(events(config)) == len(events(config, "s2")) == 1
    assert watermark(config) == NOW


def test_since_later_than_the_watermark_leaves_it(config: Config, fake: FakeTransport) -> None:
    """Moving it would skip what lies between the two."""
    fake.add(ev(0), at=NOW)
    sync_once(config, fake, now=NOW)
    later = NOW + timedelta(hours=5)
    fake.add(ev(1), at=NOW + timedelta(hours=1))
    fake.add(ev(0, sid="s2"), at=later)

    sync_once(config, fake, now=later, since=later - timedelta(hours=1))
    assert watermark(config) == NOW
    sync_once(config, fake, now=later)
    assert len(events(config)) == 2


# -- a store that also ships -----------------------------------------------------


def test_source_shipped_from_this_store_is_not_replayed(
    config: Config, fake: FakeTransport
) -> None:
    Store(config).append_event(
        session_id="s1", platform="claude", cwd="/local", t="user_message", data="here"
    )
    cursor = {"source": "A", "events_seq": 1, "usage_rows": 1, "meta_sent": True}
    (sdir(config) / "cloud_ship.json").write_text(json.dumps(cursor), encoding="utf-8")
    before = meta_path(sdir(config)).read_bytes()
    fake.add(meta(tags=["mine"]), ev(0), usage(0))

    assert sync_once(config, fake, now=NOW) == cloud_sync.SyncResult()
    assert events(config) == [("user_message", "here")]
    assert meta_path(sdir(config)).read_bytes() == before
    assert not (sdir(config) / LEDGER_NAME).exists()
    assert watermark(config) == RECEIVED  # nothing is waiting

    fake.add(ev(0, data="b0", source="B"))
    assert sync_once(config, fake, now=NOW).events == 1
    assert [data for _, data in events(config)] == ["here", "b0"]
    assert set(ledger(config)) == {"B"}


@pytest.mark.parametrize("text", ["{", "[]", '{"source": 1}'])
def test_unreadable_ship_cursor_does_not_stop_replay(
    config: Config, fake: FakeTransport, text: str
) -> None:
    sdir(config).mkdir(parents=True)
    (sdir(config) / "cloud_ship.json").write_text(text, encoding="utf-8")
    fake.add(ev(0))
    assert sync_once(config, fake, now=NOW).events == 1


# -- saved owner -----------------------------------------------------------------


def test_default_owner_round_trips_beside_the_watermarks(
    config: Config, fake: FakeTransport
) -> None:
    assert read_default_owner(config) is None
    fake.add(ev(0, owner="dm"))
    sync_once(config, fake, owner="dm", now=NOW)
    before = read_sync_state(config, "dm")

    write_default_owner(config, "dm")
    assert read_default_owner(config) == "dm"
    assert read_sync_state(config, "dm") == before

    sync_once(config, fake, now=NOW)  # a pass keeps it
    assert read_default_owner(config) == "dm"
    assert read_sync_state(config, "dm")["watermark"] == before["watermark"]

    write_default_owner(config, None)
    assert read_default_owner(config) is None
    assert read_sync_state(config, "dm")["watermark"] == before["watermark"]


def test_default_owner_is_written_under_the_sync_lock(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud_sync, "_LOCK_TIMEOUT_S", 0.01)
    with locked(config.root / cloud_sync._LOCK_NAME, LockMode.EXCLUSIVE):
        with pytest.raises(LockTimeout):
            write_default_owner(config, "dm")
    assert read_default_owner(config) is None


@pytest.mark.parametrize("value", [1, "", None, ["dm"]])
def test_malformed_default_owner_reads_as_none(config: Config, value: object) -> None:
    config.root.mkdir(parents=True)
    state = json.dumps({"filters": {}, "default_owner": value})
    (config.root / cloud_sync.SYNC_STATE_NAME).write_text(state, encoding="utf-8")
    assert read_default_owner(config) is None
