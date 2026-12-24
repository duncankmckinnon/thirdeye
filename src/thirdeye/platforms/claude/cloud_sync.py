"""Replay the raw records of cloud sessions into the local store.

The same record can arrive any number of times, and the records of one session
in any order, so a ledger in each session directory names the next event and
usage row wanted from each source. Only the next one is ever appended, which
keeps the store append-only and makes a pass safe to repeat.

This module never exports: the VM has already sent these turns.
"""

from __future__ import annotations

import copy
import json
import os
import re
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops
from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.meta import read_meta, write_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.claude.cloud import CLOUD_TAG
from thirdeye.platforms.claude.cloud_records import (
    SHIP_CURSOR_NAME,
    Fetched,
    RawTransport,
    join_records,
)
from thirdeye.store import Store
from thirdeye.tags import TagStore, validate_tag
from thirdeye.usage.errlog import log_capture_error
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow
from thirdeye.writer import SessionWriter

OVERLAP_S = 300
GAP_GRACE_S = 600
LEDGER_NAME = "cloud_replay.json"
SYNC_STATE_NAME = "claude_cloud_sync.json"

_PLATFORM = "claude"
_PHASE = "claude_cloud_sync"
_LOCK_NAME = "claude_cloud_sync.lock"
_LOCK_TIMEOUT_S = 30.0
# How long quiet time stays unread, as a delayed record may still turn up in it.
_RECENT_S = 3600.0
_MIN_WINDOW_S = 60.0
_TICK = timedelta.resolution
# How the transport says that a fetch matched more rows than it will read.
_ROW_CAP_RE = re.compile(r"more than \d+ rows to fetch")
# How long the watermark waits for a session whose replay keeps failing.
_FAILURE_HOLD_S = 3600
_FAILURE_LOG_S = 3600
_UNKNOWN_CWD = "."
# Record kind to the ledger field holding the next index wanted.
_NEXT = {"event": "events", "usage": "usage"}
# Session ids become directory names, and ":" qualifies a platform in lookups.
_ID_RE = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?")

# The records of one payload, by part.
_Parts = dict[int, Fetched]


@dataclass
class SyncResult:
    sessions: int = 0  # sessions that received at least one new event or usage row
    events: int = 0
    usage_rows: int = 0
    gaps: int = 0


@dataclass
class _SourceRecords:
    """What one source sent, with repeated deliveries removed."""

    indexed: dict[str, dict[int, _Parts]] = field(default_factory=lambda: {k: {} for k in _NEXT})
    # Metadata may be sent again with other content, so each delivery is kept.
    meta: dict[datetime, _Parts] = field(default_factory=dict)

    def add(self, fetched: Fetched) -> None:
        record = fetched.record
        if record.kind == "meta":
            parts = self.meta.setdefault(fetched.received_at, {})
        else:
            parts = self.indexed[record.kind].setdefault(record.seq, {})
        parts.setdefault(record.part, fetched)


def sync_once(
    config: Config,
    transport: RawTransport,
    *,
    owner: str | None = None,
    now: datetime | None = None,
    lookback: timedelta = timedelta(days=7),
    since: datetime | None = None,
) -> SyncResult:
    """Fetch what cloud sessions sent since the last pass and append what is new.

    ``since`` fetches from that time instead, however far earlier passes got.
    One pass runs at a time; a second raises ``LockTimeout`` if it cannot start.
    """
    now = datetime.now(UTC) if now is None else now
    lock = config.root / _LOCK_NAME
    with locked(lock, LockMode.EXCLUSIVE, timeout=_LOCK_TIMEOUT_S):
        return _Pass(config, transport, owner or None, now).run(lookback, since)


def read_sync_state(config: Config, owner: str | None = None) -> dict[str, Any]:
    """How far passes with this owner filter got, and how the last pass went.

    ``watermark`` and ``last_run`` are ISO times. The last two fields,
    ``last_run`` and ``last_error``, are about the last pass with any filter.
    """
    state = _load_state(config)
    return {
        "watermark": state["filters"].get(owner or "", {}).get("watermark"),
        "last_run": state["last_run"],
        "last_error": state["last_error"],
    }


def read_default_owner(config: Config) -> str | None:
    """The owner filter that applies where none is given."""
    return _load_state(config)["default_owner"]


def write_default_owner(config: Config, owner: str | None) -> None:
    """Save that filter, or clear it. Raises ``LockTimeout`` while a pass runs."""
    with locked(config.root / _LOCK_NAME, LockMode.EXCLUSIVE, timeout=_LOCK_TIMEOUT_S):
        state = _load_state(config)
        state["default_owner"] = owner or None
        _write_json(config.root / SYNC_STATE_NAME, state)


def _load_state(config: Config) -> dict[str, Any]:
    try:
        raw = json.loads(fsops.read_text(config.root / SYNC_STATE_NAME))
    except (OSError, ValueError):
        raw = None
    if not isinstance(raw, dict):
        raw = {}
    filters = raw.get("filters")
    if not isinstance(filters, dict):
        # Written before each owner filter had a watermark of its own.
        filters = {"": {"watermark": raw.get("watermark")}}
    owner = raw.get("default_owner")
    return {
        "filters": {k: _filter_state(v) for k, v in filters.items() if isinstance(v, dict)},
        "last_run": _iso_or_none(raw.get("last_run")),
        "last_error": raw.get("last_error"),
        "default_owner": owner if isinstance(owner, str) and owner else None,
    }


def _filter_state(raw: Mapping[str, Any]) -> dict[str, Any]:
    failing = raw.get("failing")
    return {
        "watermark": _iso_or_none(raw.get("watermark")),
        "failing": {
            session_id: entry
            for session_id, entry in (failing if isinstance(failing, dict) else {}).items()
            if isinstance(entry, dict)
            and _iso_or_none(entry.get("since"))
            and _iso_or_none(entry.get("logged"))
            and type(entry.get("released")) is bool
        },
    }


class _Pass:
    """One pass over what the transport holds for one owner filter."""

    def __init__(
        self, config: Config, transport: RawTransport, owner: str | None, now: datetime
    ) -> None:
        self._config = config
        self._transport = transport
        self._owner = owner
        self._now = now
        self._result = SyncResult()
        self._state = _load_state(config)
        self._filter = self._state["filters"].setdefault(owner or "", _filter_state({}))
        self._updated: set[str] = set()
        self._seen: set[str] = set()

    def run(self, lookback: timedelta, since: datetime | None) -> SyncResult:
        usual = self._now - lookback
        if self._filter["watermark"] is not None:
            watermark = datetime.fromisoformat(self._filter["watermark"])
            usual = max(usual, watermark - timedelta(seconds=OVERLAP_S))
        start = usual if since is None else since
        unsafe = 0
        # Records not applied yet. The next window needs them to see what is
        # missing, and the next pass must fetch them again.
        waiting: list[Fetched] = []
        try:
            for fetched, end in self._windows(start):
                safe = [f for f in fetched if _has_safe_ids(f)]
                unsafe += len(fetched) - len(safe)
                waiting = self._replay(waiting + safe, final=end is None)
                # Starting any later than usual leaves a stretch unread.
                if start <= usual:
                    self._advance(fetched, end, waiting)
                self._save_state(None)
        except Exception as exc:
            self._save_state(f"{type(exc).__name__}: {exc}")
            raise
        if unsafe:
            message = f"skipped {unsafe} records with an invalid session id or source"
            _log(self._config, "", message=message)
        self._forget_absent_failures()
        self._save_state(None)
        self._result.sessions = len(self._updated)
        return self._result

    def _windows(self, start: datetime) -> Iterator[tuple[list[Fetched], datetime | None]]:
        """The records since ``start``, a window at a time, with each window's end.

        There is one window unless it holds too many rows for the transport,
        when it is halved. The last window has no end, so that it includes
        records stamped by a clock ahead of this one.
        """
        ends: list[datetime | None] = [None]  # of the windows left to read, last to first
        while ends:
            end = ends[-1]
            try:
                fetched = self._transport.fetch(after=start, before=end, owner=self._owner)
            except RuntimeError as exc:
                size = ((end or self._now) - start).total_seconds()
                if size <= _MIN_WINDOW_S or not _ROW_CAP_RE.match(str(exc)):
                    raise
                ends.append(start + timedelta(seconds=max(size / 2, _MIN_WINDOW_S)))
                continue
            ends.pop()
            if end is None:
                yield fetched, None
                return
            yield [f for f in fetched if f.received_at < end], end
            # A transport may leave out a record exactly at a bound. Windows
            # overlap by the smallest step, so that none falls between two.
            start = end - _TICK

    def _replay(self, fetched: list[Fetched], *, final: bool) -> list[Fetched]:
        """Apply what can be applied and return what has to be fetched again."""
        waiting: list[Fetched] = []
        for session_id, records in _by_session(fetched).items():
            self._seen.add(session_id)
            applied = self._result.events + self._result.usage_rows
            try:
                replay = _SessionReplay(self._config, session_id, self._now, self._result)
                waiting += replay.run(_by_source(records), final=final)
                self._filter["failing"].pop(session_id, None)
            except Exception as exc:
                if self._hold_after_failure(session_id, exc):
                    waiting += records
            if self._result.events + self._result.usage_rows > applied:
                self._updated.add(session_id)
        return waiting

    def _hold_after_failure(self, session_id: str, error: Exception) -> bool:
        """Whether the watermark still waits for a session that just failed.

        It stops waiting some time after the first failure, since every pass
        fetches all sessions' records again from the watermark on.
        """
        now = self._now.isoformat()
        failing = self._filter["failing"]
        entry = failing.get(session_id)
        if entry is None or self._elapsed(entry["logged"]) >= _FAILURE_LOG_S:
            _log(self._config, session_id, error=error)
            if entry is None:
                entry = failing[session_id] = {"since": now, "released": False}
            entry["logged"] = now
        if self._elapsed(entry["since"]) < _FAILURE_HOLD_S:
            return True
        if not entry["released"]:
            entry["released"] = True
            message = f"released after failing since {entry['since']}; its records may be missed"
            _log(self._config, session_id, message=message)
        return False

    def _forget_absent_failures(self) -> None:
        """Let a later failure of a session with nothing left to fetch start afresh."""
        failing = self._filter["failing"]
        for session_id in set(failing) - self._seen:
            if self._elapsed(failing[session_id]["logged"]) >= _FAILURE_LOG_S:
                del failing[session_id]

    def _elapsed(self, since: str) -> float:
        return (self._now - datetime.fromisoformat(since)).total_seconds()

    def _advance(
        self, fetched: list[Fetched], end: datetime | None, waiting: list[Fetched]
    ) -> None:
        """Move the watermark to the latest record, or the first still waiting.

        Quiet time counts as read too, so that it is not read on every pass,
        except the most recent, where a delayed record may still turn up.
        """
        read = [min(self._now, f.received_at) for f in fetched]
        read.append(min(end or self._now, self._now - timedelta(seconds=_RECENT_S)))
        reached = min([max(read), *(f.received_at for f in waiting)])
        saved = self._filter["watermark"]
        if saved is None or reached > datetime.fromisoformat(saved):
            self._filter["watermark"] = reached.isoformat()

    def _save_state(self, last_error: str | None) -> None:
        self._state.update(last_run=self._now.isoformat(), last_error=last_error)
        _write_json(self._config.root / SYNC_STATE_NAME, self._state)


def _by_session(fetched: Iterable[Fetched]) -> dict[str, list[Fetched]]:
    sessions: dict[str, list[Fetched]] = {}
    for item in fetched:
        sessions.setdefault(item.record.session_id, []).append(item)
    return sessions


def _by_source(fetched: Iterable[Fetched]) -> dict[str, _SourceRecords]:
    sources: dict[str, _SourceRecords] = {}
    for item in fetched:
        sources.setdefault(item.record.source, _SourceRecords()).add(item)
    return sources


def _has_safe_ids(fetched: Fetched) -> bool:
    return _is_safe_id(fetched.record.session_id) and _is_safe_id(fetched.record.source)


def _is_safe_id(value: str) -> bool:
    return _ID_RE.fullmatch(value) is not None and ".." not in value


class _SessionReplay:
    """One session's share of a pass."""

    def __init__(self, config: Config, session_id: str, now: datetime, result: SyncResult) -> None:
        self._config = config
        self._session_id = session_id
        self._now = now
        self._result = result
        self._dir = session_dir(config.root, _PLATFORM, session_id)
        self._ledger = _read_ledger(self._dir)
        # Opened only to write, as opening rewrites the session's metadata.
        self._writer: SessionWriter | None = None

    def run(self, sources: Mapping[str, _SourceRecords], *, final: bool) -> list[Fetched]:
        """Append what is next, and return the records left waiting.

        Unless ``final``, there are later records to come in this pass, so
        nothing is taken for missing yet.
        """
        waiting: list[Fetched] = []
        shipped = _shipped_source(self._dir)
        sources = {source: records for source, records in sources.items() if source != shipped}
        try:
            for source, records in sources.items():
                if source not in self._ledger:
                    self._register(source)
                if not meta_path(self._dir).exists():
                    self._open()
                for kind, groups in records.indexed.items():
                    waiting += self._replay(source, kind, groups, final=final)
        finally:
            if self._writer is not None:
                self._writer.flush_and_detach()
        for source, records in sources.items():
            self._apply_meta(source, records.meta)
        return waiting

    def _register(self, source: str) -> None:
        """Start following a source.

        The ledger is written before any event, so that a directory it cannot
        be written to receives none.
        """
        created = not meta_path(self._dir).exists()
        self._add_tags([CLOUD_TAG])
        self._ledger[source] = {
            "events": 0,
            "usage": 0,
            "first_seen": {},
            "meta": None,
            "created": created,
        }
        self._save_ledger()

    def _open(self) -> SessionWriter:
        if self._writer is None:
            existing = read_meta(meta_path(self._dir))
            self._writer = Store(self._config).open_session(
                self._session_id, platform=_PLATFORM, cwd=_UNKNOWN_CWD
            )
            if existing is not None:
                # Opening reopened it, but only its own events decide that.
                self._writer._meta.status = existing.status
                self._writer._meta.ended_at = existing.ended_at
        return self._writer

    def _replay(
        self, source: str, kind: str, groups: Mapping[int, _Parts], *, final: bool
    ) -> list[Fetched]:
        """Apply consecutive payloads, stopping at one that may still arrive."""
        if not groups:
            return []
        entry = self._ledger[source]
        first_seen = entry["first_seen"]
        while True:
            seq = entry[_NEXT[kind]]
            parts = groups.get(seq, {})
            payload = join_records(f.record for f in parts.values())
            if payload is not None:
                if kind == "event":
                    self._append_event(payload, parts[0])
                else:
                    self._append_usage(source, seq, payload)
                entry[_NEXT[kind]] = seq + 1
                # Saved per payload, so that a crash repeats one at most.
                self._save_ledger()
                continue

            higher = min((s for s in groups if s > seq), default=None)
            blocker = higher if higher is not None else (seq if parts else None)
            key = f"{kind}:{blocker}"
            resolved = [k for k in first_seen if k.startswith(f"{kind}:") and k != key]
            for old in resolved:
                del first_seen[old]
            is_new = blocker is not None and key not in first_seen
            if is_new:
                first_seen[key] = self._now.isoformat()
                if parts and len(parts) == next(iter(parts.values())).record.parts:
                    message = f"{kind} {seq} of source {source} is complete but unreadable"
                    _log(self._config, self._session_id, message=message)
            if resolved or is_new:
                self._save_ledger()
            if blocker is None:
                return []

            waited = self._now - datetime.fromisoformat(first_seen[key])
            if not final or waited < timedelta(seconds=GAP_GRACE_S):
                return [f for s, p in groups.items() if s >= seq for f in p.values()]
            if higher is None:
                # Nothing follows, so there is no gap to skip. If the sender
                # does send it again it is applied then.
                return []
            gap = {"source": source, "kind": kind, "from_seq": seq, "to_seq": higher - 1}
            self._open().append("cloud_gap", gap)
            entry[_NEXT[kind]] = higher
            del first_seen[key]
            self._save_ledger()
            self._result.gaps += 1

    def _append_event(self, data: Any, fetched: Fetched) -> None:
        t, ts = fetched.record.t, fetched.record.ts
        writer = self._open()
        writer.append(t, data, ts=ts)
        self._result.events += 1
        # The session's times are those of its events, not of this replay.
        if self._created() and ts:
            writer._meta.started_at = min(writer._meta.started_at, ts)
        if t == "session_end":
            writer._meta.status = "closed"
            writer._meta.ended_at = writer._meta.last_ts
        elif t == "session_start":
            # Resumed. Any other event after the end is only a late one.
            writer._meta.status = "open"
            writer._meta.ended_at = None

    def _created(self) -> bool:
        """Whether the session exists only because of replay."""
        return any(entry["created"] for entry in self._ledger.values())

    def _append_usage(self, source: str, index: int, payload: Any) -> None:
        try:
            row = UsageRow.from_dict(payload)
        except (KeyError, TypeError, ValueError) as exc:
            # It arrived whole, so waiting would not make it valid.
            message = f"skipped malformed usage row {index} of source {source}: {exc!r}"
            _log(self._config, self._session_id, error=exc, message=message)
            return
        UsageStore(self._dir).append([row])
        self._result.usage_rows += 1

    def _apply_meta(self, source: str, deliveries: Mapping[datetime, _Parts]) -> None:
        """Merge in the source's most recent complete metadata, once."""
        entry = self._ledger[source]
        applied = datetime.fromisoformat(entry["meta"]) if entry["meta"] else None
        for received_at in sorted(deliveries, reverse=True):
            if applied is not None and received_at <= applied:
                return
            payload = join_records(f.record for f in deliveries[received_at].values())
            if isinstance(payload, dict):
                break
        else:
            return

        tags = payload.get("tags")
        self._add_tags(tags if isinstance(tags, list) else [])
        meta = read_meta(meta_path(self._dir))
        if meta is None:
            return
        before = copy.deepcopy(meta)
        cwd = payload.get("cwd")
        if self._created() and meta.cwd == _UNKNOWN_CWD and isinstance(cwd, str) and cwd:
            meta.cwd = cwd
        extra = payload.get("extra")
        if isinstance(extra, dict):
            meta.extra = {**extra, **meta.extra}
        meta.tag_count = TagStore(self._dir).tagged_seq_count()
        if meta != before:
            write_meta(meta_path(self._dir), meta)
        entry["meta"] = received_at.isoformat()
        self._save_ledger()

    def _add_tags(self, tags: Iterable[Any]) -> None:
        store = TagStore(self._dir)
        present = store.unique_tags()
        for tag in tags:
            try:
                name = validate_tag(tag)
            except ValueError as exc:
                _log(self._config, self._session_id, error=exc)
                continue
            if name not in present:
                store.add(0, name, source="auto")
                present.add(name)

    def _save_ledger(self) -> None:
        _write_json(self._dir / LEDGER_NAME, self._ledger)


def _shipped_source(session_dir_: Path) -> str | None:
    """The source this session is shipped as from this very store, if it is.

    Its records describe events that are already here.
    """
    try:
        cursor = json.loads(fsops.read_text(session_dir_ / SHIP_CURSOR_NAME))
    except (OSError, ValueError):
        return None
    return cursor.get("source") if isinstance(cursor, dict) else None


def _read_ledger(session_dir_: Path) -> dict[str, dict[str, Any]]:
    """The session's ledger, empty only if it has none.

    An unreadable one raises: taking it for empty would append every event of
    the session a second time.
    """
    try:
        ledger = json.loads(fsops.read_text(session_dir_ / LEDGER_NAME))
    except FileNotFoundError:
        return {}
    if not isinstance(ledger, dict) or not all(map(_is_ledger_entry, ledger.values())):
        raise ValueError(f"unreadable replay ledger in {session_dir_}")
    return ledger


def _is_ledger_entry(entry: Any) -> bool:
    return (
        isinstance(entry, dict)
        and all(type(entry.get(k)) is int and entry[k] >= 0 for k in _NEXT.values())
        and isinstance(entry.get("first_seen"), dict)
        and all(_iso_or_none(at) for at in entry["first_seen"].values())
        and (entry.get("meta", "") is None or _iso_or_none(entry.get("meta")) is not None)
        and type(entry.get("created")) is bool
    )


def _iso_or_none(value: Any) -> str | None:
    """``value`` if it is an ISO time with a zone."""
    try:
        return value if datetime.fromisoformat(value).tzinfo is not None else None
    except (TypeError, ValueError):
        return None


def _write_json(path: Path, data: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle)
            handle.flush()
            os.fsync(handle.fileno())
        fsops.replace(temporary, path)
    except BaseException:
        fsops.unlink(Path(temporary), missing_ok=True)
        raise


def _log(
    config: Config, session_id: str, *, error: BaseException | None = None, message: str = ""
) -> None:
    log_capture_error(
        thirdeye_home=config.root,
        phase=_PHASE,
        error=error,
        message=message,
        platform=_PLATFORM,
        session_id=session_id,
    )
