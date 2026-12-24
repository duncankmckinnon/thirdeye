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
from collections.abc import Iterable, Mapping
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
from thirdeye.platforms.claude.cloud_records import Fetched, RawTransport, join_records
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

    def received(self) -> Iterable[datetime]:
        yield from self.meta
        for groups in self.indexed.values():
            for parts in groups.values():
                yield from (fetched.received_at for fetched in parts.values())


def sync_once(
    config: Config,
    transport: RawTransport,
    *,
    owner: str | None = None,
    now: datetime | None = None,
    lookback: timedelta = timedelta(days=7),
) -> SyncResult:
    """Fetch what cloud sessions sent since the last pass and append what is new.

    One pass runs at a time; a second raises ``LockTimeout`` if it cannot start.
    """
    now = datetime.now(UTC) if now is None else now
    lock = config.root / _LOCK_NAME
    with locked(lock, LockMode.EXCLUSIVE, timeout=_LOCK_TIMEOUT_S):
        saved = read_sync_state(config)["watermark"]
        watermark = datetime.fromisoformat(saved) if saved else None
        after = now - lookback if watermark is None else watermark - timedelta(seconds=OVERLAP_S)
        try:
            fetched = transport.fetch(after=after, owner=owner)
        except Exception as exc:
            _write_sync_state(config, watermark, now, f"{type(exc).__name__}: {exc}")
            raise

        result = SyncResult()
        # Records not applied yet must still be inside the next pass's window.
        unapplied: list[datetime] = []
        for session_id, sources in _group(config, fetched).items():
            try:
                unapplied += _SessionReplay(config, session_id, now, result).run(sources)
            except Exception as exc:
                _log(config, session_id, error=exc)
                # Bounded, so a session that always fails cannot grow the window forever.
                unapplied += [
                    at
                    for records in sources.values()
                    for at in records.received()
                    if at >= now - lookback
                ]

        if fetched:
            reached = min([now, max(f.received_at for f in fetched), *unapplied])
            watermark = reached if watermark is None else max(watermark, reached)
        _write_sync_state(config, watermark, now, None)
        return result


def read_sync_state(config: Config) -> dict[str, Any]:
    """The last pass: ``watermark`` and ``last_run`` (ISO times) and ``last_error``."""
    try:
        state = json.loads(fsops.read_text(config.root / SYNC_STATE_NAME))
    except (OSError, ValueError):
        state = None
    if not isinstance(state, dict):
        state = {}
    return {
        "watermark": _iso_or_none(state.get("watermark")),
        "last_run": _iso_or_none(state.get("last_run")),
        "last_error": state.get("last_error"),
    }


def _write_sync_state(
    config: Config, watermark: datetime | None, last_run: datetime, last_error: str | None
) -> None:
    state = {
        "watermark": watermark.isoformat() if watermark else None,
        "last_run": last_run.isoformat(),
        "last_error": last_error,
    }
    _write_json(config.root / SYNC_STATE_NAME, state)


def _group(config: Config, fetched: Iterable[Fetched]) -> dict[str, dict[str, _SourceRecords]]:
    """Records by session, then source. Ids that are unsafe as paths are dropped."""
    sessions: dict[str, dict[str, _SourceRecords]] = {}
    unsafe = 0
    for item in fetched:
        record = item.record
        if not (_is_safe_id(record.session_id) and _is_safe_id(record.source)):
            unsafe += 1
            continue
        sources = sessions.setdefault(record.session_id, {})
        sources.setdefault(record.source, _SourceRecords()).add(item)
    if unsafe:
        _log(config, "", message=f"skipped {unsafe} records with an invalid session id or source")
    return sessions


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
        # Opened only to write: opening marks an ended session as open again.
        self._writer: SessionWriter | None = None

    def run(self, sources: Mapping[str, _SourceRecords]) -> list[datetime]:
        """Append what is next, and return when the records left waiting arrived."""
        waiting: list[datetime] = []
        applied_before = self._result.events + self._result.usage_rows
        try:
            for source, records in sources.items():
                if source not in self._ledger:
                    self._register(source)
                if not meta_path(self._dir).exists():
                    self._open()
                for kind, groups in records.indexed.items():
                    waiting += self._replay(source, kind, groups)
        finally:
            if self._writer is not None:
                self._writer.flush_and_detach()
            if self._result.events + self._result.usage_rows > applied_before:
                self._result.sessions += 1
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
            self._writer = Store(self._config).open_session(
                self._session_id, platform=_PLATFORM, cwd=_UNKNOWN_CWD
            )
        return self._writer

    def _replay(self, source: str, kind: str, groups: Mapping[int, _Parts]) -> list[datetime]:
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
            if waited < timedelta(seconds=GAP_GRACE_S):
                return [f.received_at for s, p in groups.items() if s >= seq for f in p.values()]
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
        ended = t == "session_end"
        writer._meta.status = "closed" if ended else "open"
        writer._meta.ended_at = writer._meta.last_ts if ended else None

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
