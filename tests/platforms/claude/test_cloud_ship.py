from __future__ import annotations

import contextlib
import json
from collections.abc import Sequence
from pathlib import Path

import pytest

from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import session_dir
from thirdeye.platforms.claude import cloud_ship
from thirdeye.platforms.claude.cloud_records import RawRecord, join_records
from thirdeye.platforms.claude.cloud_ship import read_cursor, ship_raw
from thirdeye.store import Store
from thirdeye.tags import TagStore
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow

_ENV = {"CLAUDE_CODE_REMOTE": "true"}
_SID = "cloud-session"


class FakeTransport:
    def __init__(self) -> None:
        self.sent: list[list[RawRecord]] = []
        self.fail = False

    def send(self, records: Sequence[RawRecord]) -> None:
        if self.fail:
            raise RuntimeError("offline")
        self.sent.append(list(records))


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(root=tmp_path).write_logfire_settings(
        LogfireSettings(enabled=True, token="test-token")
    )


@pytest.fixture
def fake() -> FakeTransport:
    return FakeTransport()


@pytest.fixture
def sd(config: Config) -> Path:
    return session_dir(config.root, "claude", _SID)


def _append(config: Config, count: int = 1) -> None:
    for index in range(count):
        Store(config).append_event(
            session_id=_SID,
            platform="claude",
            cwd="/project",
            t="user_message",
            data={"prompt": f"prompt {index}"},
            extra={"remote_session_id": "cse_1"},
        )


def _ship(config: Config, sd: Path, fake: FakeTransport, env: dict[str, str] = _ENV) -> int:
    return ship_raw(config, sd, _SID, transport=fake, env=env)


def _records(fake: FakeTransport) -> list[RawRecord]:
    return [record for batch in fake.sent for record in batch]


def _events(records: list[RawRecord]) -> list[RawRecord]:
    return [r for r in records if r.kind == "event"]


def _errors(config: Config) -> list[dict]:
    log = config.root / "logs" / "usage-errors.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line]


def test_ships_new_events_then_nothing(config: Config, sd: Path, fake: FakeTransport) -> None:
    _append(config, 3)

    assert _ship(config, sd, fake) == 4
    records = _records(fake)
    assert [r.kind for r in records] == ["meta", "event", "event", "event"]
    assert [r.seq for r in _events(records)] == [0, 1, 2]
    assert len({r.source for r in records}) == 1
    assert {r.session_id for r in records} == {_SID}

    assert _ship(config, sd, fake) == 0
    assert len(fake.sent) == 2

    _append(config)
    assert _ship(config, sd, fake) == 1
    (only,) = fake.sent[2]
    assert (only.kind, only.seq, only.source) == ("event", 3, records[0].source)


def test_event_and_meta_payloads(config: Config, sd: Path, fake: FakeTransport) -> None:
    _append(config, 1)
    tags = TagStore(sd)
    tags.add(0, "cloud")
    tags.add(0, "alpha")

    _ship(config, sd, fake)

    meta, event = _records(fake)
    assert (meta.seq, meta.t, meta.ts) == (0, "", "")
    assert join_records([meta]) == {
        "cwd": "/project",
        "tags": ["alpha", "cloud"],
        "extra": {"remote_session_id": "cse_1"},
    }
    stored = Store(config).reader(_SID).get_event(0)
    assert (event.t, event.ts) == (stored["t"], stored["ts"])
    assert join_records([event]) == stored["data"]


def test_consecutive_ships_are_contiguous(config: Config, sd: Path, fake: FakeTransport) -> None:
    _append(config, 2)
    _ship(config, sd, fake)
    _append(config)
    _ship(config, sd, fake)

    assert [r.seq for r in _events(_records(fake))] == [0, 1, 2]


def test_ships_usage_rows(config: Config, sd: Path, fake: FakeTransport) -> None:
    _append(config)
    rows = [
        UsageRow(
            session_id=_SID,
            seq=0,
            call_id=f"call-{index}",
            ts="2026-01-01T00:00:00Z",
            platform="claude",
            provider_name="anthropic",
            response_model="claude-sonnet-5",
            input_tokens=10,
            output_tokens=5,
        )
        for index in range(3)
    ]
    UsageStore(sd).append(rows[:2])

    _ship(config, sd, fake)

    usage = [r for r in _records(fake) if r.kind == "usage"]
    assert [r.seq for r in usage] == [0, 1]
    assert [join_records([r]) for r in usage] == [row.to_dict() for row in rows[:2]]

    UsageStore(sd).append(rows[2:])
    assert _ship(config, sd, fake) == 1
    assert (fake.sent[-1][0].kind, fake.sent[-1][0].seq) == ("usage", 2)


def test_failed_send_keeps_cursor(config: Config, sd: Path, fake: FakeTransport) -> None:
    _append(config, 3)
    fake.fail = True

    assert _ship(config, sd, fake) == 0
    assert _cursor_on_disk(sd) == (False, 0, 0)
    source = read_cursor(sd)["source"]
    assert [e["phase"] for e in _errors(config)] == ["claude_cloud_ship"]

    fake.fail = False
    assert _ship(config, sd, fake) == 4
    assert {r.source for r in _records(fake)} == {source}


def test_lost_response_does_not_start_a_second_source(config: Config, sd: Path) -> None:
    """The records arrived, but the VM was never told so."""

    class LostResponse(FakeTransport):
        def send(self, records: Sequence[RawRecord]) -> None:
            super().send(records)
            raise RuntimeError("timed out")

    _append(config, 2)
    transport = LostResponse()
    for _ in range(2):
        assert _ship(config, sd, transport) == 0

    assert len(transport.sent) == 2
    assert len({r.source for r in _records(transport)}) == 1


def test_nothing_is_sent_when_the_source_cannot_be_saved(
    config: Config, sd: Path, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*_args: object) -> None:
        raise OSError("disk full")

    _append(config)
    monkeypatch.setattr(cloud_ship, "_write_cursor", full)

    assert _ship(config, sd, fake) == 0
    assert fake.sent == []
    assert [e["message"] for e in _errors(config)] == ["disk full"]


def test_noop_outside_cloud_or_without_logfire(
    config: Config, sd: Path, fake: FakeTransport
) -> None:
    _append(config)

    assert _ship(config, sd, fake, env={}) == 0
    disabled = config.write_logfire_settings(LogfireSettings(enabled=False, token="test-token"))
    assert _ship(disabled, sd, fake) == 0
    tokenless = config.write_logfire_settings(LogfireSettings(enabled=True, token=None))
    assert _ship(tokenless, sd, fake) == 0

    assert fake.sent == []
    assert not (sd / "cloud_ship.json").exists()
    assert _errors(config) == []


def test_owner_env_is_stamped(config: Config, sd: Path, fake: FakeTransport) -> None:
    _append(config, 2)

    _ship(config, sd, fake, env={**_ENV, "THIRDEYE_CLOUD_OWNER": "dm"})

    assert {r.owner for r in _records(fake)} == {"dm"}


@pytest.mark.parametrize(
    "content",
    ["{", "[]", '{"source": "s", "events_seq": -1, "usage_rows": 0, "meta_sent": true}'],
)
def test_corrupt_cursor_starts_new_source(
    config: Config, sd: Path, fake: FakeTransport, content: str
) -> None:
    _append(config, 2)
    _ship(config, sd, fake)
    (sd / "cloud_ship.json").write_text(content, encoding="utf-8")

    assert _ship(config, sd, fake) == 3
    assert fake.sent[-1][0].source != fake.sent[0][0].source


def test_read_cursor_creates_nothing(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    cursor = read_cursor(missing)

    assert len(cursor.pop("source")) == 26
    assert cursor == {"events_seq": 0, "usage_rows": 0, "meta_sent": False}
    assert not missing.exists()


def test_held_lock_is_quiet(
    config: Config, sd: Path, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud_ship, "_LOCK_TIMEOUT_S", 0.05)
    _append(config)

    with locked(sd / "cloud_ship.lock", LockMode.EXCLUSIVE):
        assert _ship(config, sd, fake) == 0

    assert fake.sent == []
    assert _errors(config) == []


def test_unreadable_session_never_raises(
    config: Config, sd: Path, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    _append(config)

    def boom(_path: Path) -> None:
        raise ValueError("broken meta")

    monkeypatch.setattr(cloud_ship, "read_meta", boom)

    assert _ship(config, sd, fake) == 0
    assert [e["phase"] for e in _errors(config)] == ["claude_cloud_ship"]


def test_default_transport_uses_sync_timeout(
    config: Config, sd: Path, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    _append(config)
    seen: list[float] = []

    def build(_config: Config, *, timeout_s: float) -> FakeTransport:
        seen.append(timeout_s)
        return fake

    monkeypatch.setattr(cloud_ship, "LogfireTransport", build)
    monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "1500")

    assert ship_raw(config, sd, _SID, env=_ENV) == 2
    _append(config)
    assert ship_raw(config, sd, _SID, env=_ENV, budget_s=0.5) == 1
    assert seen == [1.5, 0.5]


# -- slicing -------------------------------------------------------------------


def _backlog(config: Config, payloads: list[dict]) -> None:
    with Store(config).open_session(_SID, platform="claude", cwd="/project") as writer:
        for data in payloads:
            writer.append("user_message", data)


def _cursor_on_disk(sd: Path) -> tuple[bool, int, int] | None:
    path = sd / "cloud_ship.json"
    if not path.exists():
        return None
    cursor = json.loads(path.read_text(encoding="utf-8"))
    return cursor["meta_sent"], cursor["events_seq"], cursor["usage_rows"]


class CursorWatchingTransport(FakeTransport):
    """Records the cursor as it stood when each slice was handed over."""

    def __init__(self, session_dir_: Path, *, fail_on: int | None = None) -> None:
        super().__init__()
        self.session_dir = session_dir_
        self.fail_on = fail_on
        self.seen: list[tuple[bool, int, int] | None] = []

    def send(self, records: Sequence[RawRecord]) -> None:
        self.seen.append(_cursor_on_disk(self.session_dir))
        if len(self.seen) == self.fail_on:
            raise RuntimeError("rejected")
        super().send(records)


def test_backlog_ships_in_slices_advancing_the_cursor(config: Config, sd: Path) -> None:
    _backlog(config, [{"n": n} for n in range(450)])
    transport = CursorWatchingTransport(sd)

    assert _ship(config, sd, transport) == 451

    assert [len(batch) for batch in transport.sent] == [1, 200, 200, 50]
    assert transport.sent[0][0].kind == "meta"
    assert [r.seq for batch in transport.sent[1:] for r in batch] == list(range(450))
    assert transport.seen == [(False, 0, 0), (True, 0, 0), (True, 200, 0), (True, 400, 0)]
    assert _cursor_on_disk(sd) == (True, 450, 0)


def test_failed_slice_keeps_earlier_progress_and_resumes(config: Config, sd: Path) -> None:
    _backlog(config, [{"n": n} for n in range(450)])
    transport = CursorWatchingTransport(sd, fail_on=3)

    assert _ship(config, sd, transport) == 201
    assert _cursor_on_disk(sd) == (True, 200, 0)
    assert [e["phase"] for e in _errors(config)] == ["claude_cloud_ship"]
    assert len(transport.seen) == 3

    resumed = FakeTransport()
    assert _ship(config, sd, resumed) == 250
    records = [r for batch in resumed.sent for r in batch]
    assert [r.seq for r in records] == list(range(200, 450))
    assert {r.source for r in records} == {transport.sent[0][0].source}


def test_used_up_budget_stops_quietly(
    config: Config, sd: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "2000")
    _backlog(config, [{"n": n} for n in range(450)])
    now = [100.0]

    class SlowTransport(FakeTransport):
        def send(self, records: Sequence[RawRecord]) -> None:
            super().send(records)
            now[0] += 1.0

    slow = SlowTransport()

    assert ship_raw(config, sd, _SID, transport=slow, env=_ENV, clock=lambda: now[0]) == 201
    assert _cursor_on_disk(sd) == (True, 200, 0)
    assert _errors(config) == []


def test_multi_chunk_event_is_never_split_across_slices(
    config: Config, sd: Path, fake: FakeTransport
) -> None:
    small = [{"n": n} for n in range(199)]
    big = {"text": "x" * 150_000}
    _backlog(config, [*small, big, {"n": "after"}])

    _ship(config, sd, fake)

    assert [len(batch) for batch in fake.sent] == [1, 199, 4]
    assert [(r.seq, r.part, r.parts) for r in fake.sent[2]] == [
        (199, 0, 3),
        (199, 1, 3),
        (199, 2, 3),
        (200, 0, 1),
    ]
    assert join_records(fake.sent[2][:3]) == big


def test_usage_rows_are_sliced_after_events(config: Config, sd: Path, fake: FakeTransport) -> None:
    _backlog(config, [{"n": 0}])
    UsageStore(sd).append(
        [
            UsageRow(
                session_id=_SID,
                seq=0,
                call_id=f"call-{index}",
                ts="2026-01-01T00:00:00Z",
                platform="claude",
                provider_name="anthropic",
                response_model="claude-sonnet-5",
                input_tokens=1,
                output_tokens=1,
            )
            for index in range(201)
        ]
    )

    assert _ship(config, sd, fake) == 203

    assert [{r.kind for r in batch} for batch in fake.sent] == [
        {"meta"},
        {"event"},
        {"usage"},
        {"usage"},
    ]
    assert [len(batch) for batch in fake.sent] == [1, 1, 200, 1]
    assert _cursor_on_disk(sd) == (True, 1, 201)


def test_unshippable_event_gets_a_placeholder(
    config: Config, sd: Path, fake: FakeTransport
) -> None:
    _backlog(config, [{"n": 0}, {"blob": b"\x00"}, {"n": 2}])

    assert _ship(config, sd, fake) == 4

    events = [r for batch in fake.sent for r in batch if r.kind == "event"]
    assert [r.seq for r in events] == [0, 1, 2]
    stored = Store(config).reader(_SID).get_event(1)
    assert (events[1].t, events[1].ts) == (stored["t"], stored["ts"])
    assert join_records([events[1]]) == {"thirdeye_unshippable": True, "error": "TypeError"}
    assert [e["phase"] for e in _errors(config)] == ["claude_cloud_ship"]
    assert _cursor_on_disk(sd) == (True, 3, 0)


def test_slices_are_capped_by_body_size(config: Config, sd: Path, fake: FakeTransport) -> None:
    _backlog(config, [{"text": "x" * 100_000} for _ in range(90)])

    _ship(config, sd, fake)

    slices = fake.sent[1:]
    assert [sorted({r.seq for r in batch}) for batch in slices] == [
        list(range(0, 39)),
        list(range(39, 78)),
        list(range(78, 90)),
    ]
    assert all(sum(len(r.body) for r in batch) <= 4_000_000 for batch in slices)


def test_oversized_event_is_sliced_alone(config: Config, sd: Path, fake: FakeTransport) -> None:
    big = {"text": "x" * 4_500_000}
    _backlog(config, [{"n": 0}, big, {"n": 2}])

    _ship(config, sd, fake)

    assert [sorted({r.seq for r in batch}) for batch in fake.sent[1:]] == [[0], [1], [2]]
    assert join_records(fake.sent[2]) == big


def test_budget_starts_once_the_lock_is_held(
    config: Config, sd: Path, fake: FakeTransport, monkeypatch: pytest.MonkeyPatch
) -> None:
    _append(config)
    now = [100.0]

    @contextlib.contextmanager
    def slow_lock(*args, **kwargs):
        with locked(*args, **kwargs):
            now[0] += 60.0
            yield

    monkeypatch.setattr(cloud_ship, "locked", slow_lock)

    assert ship_raw(config, sd, _SID, transport=fake, env=_ENV, clock=lambda: now[0]) == 2
