"""Ship a cloud session's new events and usage rows off the VM.

A cloud VM is thrown away with its store, so each turn end sends whatever a
local watcher has not been sent yet. A cursor in the session directory records
how far delivery got, and advances one accepted slice at a time.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops
from thirdeye._compat.locking import LockMode, LockTimeout, locked
from thirdeye.config import Config
from thirdeye.ids import new_ulid
from thirdeye.meta import SessionMeta, read_meta
from thirdeye.otel_export import _sync_timeout_s
from thirdeye.paths import meta_path
from thirdeye.platforms.claude.cloud import OWNER_ENV, is_cloud
from thirdeye.platforms.claude.cloud_records import (
    SHIP_CURSOR_NAME,
    LogfireTransport,
    RawRecord,
    RawTransport,
    split_record,
)
from thirdeye.reader import SessionReader
from thirdeye.tags import TagStore
from thirdeye.usage.errlog import log_capture_error
from thirdeye.usage.store import UsageStore

_LOCK_NAME = "cloud_ship.lock"
_LOCK_TIMEOUT_S = 2.0
_SLICE_RECORDS = 200
# Keeps a slice within one HTTP request.
_SLICE_BODY_CHARS = 4_000_000

# One payload's records, and the cursor position once they are delivered.
_Group = tuple[list[RawRecord], int]
# The records of one send, and the cursor fields its acceptance advances.
_Slice = tuple[list[RawRecord], dict[str, Any]]


def read_cursor(session_dir_: Path) -> dict[str, Any]:
    """How far this session has been shipped; a fresh cursor if that is unknown."""
    try:
        cursor = json.loads(fsops.read_text(session_dir_ / SHIP_CURSOR_NAME))
    except (OSError, ValueError):
        cursor = None
    if (
        isinstance(cursor, dict)
        and isinstance(cursor.get("source"), str)
        and cursor["source"]
        and all(type(cursor.get(k)) is int and cursor[k] >= 0 for k in ("events_seq", "usage_rows"))
        and type(cursor.get("meta_sent")) is bool
    ):
        return {k: cursor[k] for k in ("source", "events_seq", "usage_rows", "meta_sent")}
    return {"source": new_ulid(), "events_seq": 0, "usage_rows": 0, "meta_sent": False}


def ship_raw(
    config: Config,
    session_dir_: Path,
    session_id: str,
    *,
    transport: RawTransport | None = None,
    env: Mapping[str, str] | None = None,
    clock: Callable[[], float] = time.monotonic,
    budget_s: float | None = None,
) -> int:
    """Send what has not been shipped yet and return how many records were accepted.

    Never raises. Stops at the first failed send, or once ``budget_s`` (by
    default the sync timeout) is used up; the rest goes at the next turn end.
    """
    sent = 0
    try:
        env = os.environ if env is None else env
        if not is_cloud(env) or not (config.logfire.enabled and config.logfire.token):
            return 0
        if budget_s is None:
            budget_s = _sync_timeout_s()
        if transport is None:
            transport = LogfireTransport(config, timeout_s=budget_s)
        with locked(session_dir_ / _LOCK_NAME, LockMode.EXCLUSIVE, timeout=_LOCK_TIMEOUT_S):
            deadline = clock() + budget_s
            cursor = read_cursor(session_dir_)
            owner = env.get(OWNER_ENV, "")
            saved = False
            for records, advance in _pending(config, session_dir_, session_id, cursor, owner):
                if clock() >= deadline:
                    break
                if not saved:
                    # Records can arrive without this VM being told so. Sent again
                    # as another source, they would be replayed twice.
                    _write_cursor(session_dir_, cursor)
                    saved = True
                transport.send(records)
                sent += len(records)
                cursor.update(advance)
                _write_cursor(session_dir_, cursor)
    except LockTimeout:
        pass  # another hook is shipping this session
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="claude_cloud_ship",
            error=exc,
            platform="claude",
            session_id=session_id,
        )
    return sent


def _pending(
    config: Config,
    session_dir_: Path,
    session_id: str,
    cursor: Mapping[str, Any],
    owner: str,
) -> Iterator[_Slice]:
    """The unshipped slices: metadata, then events, then usage rows."""
    common = {"session_id": session_id, "source": cursor["source"], "owner": owner}

    if not cursor["meta_sent"]:
        meta = read_meta(meta_path(session_dir_))
        if meta is not None:
            yield _meta_records(session_dir_, meta, common), {"meta_sent": True}

    events = SessionReader(session_dir_).iter_events(seq_range=(cursor["events_seq"], sys.maxsize))
    for records, end in _slices(_event_group(config, event, common) for event in events):
        yield records, {"events_seq": end}

    rows = list(UsageStore(session_dir_).iter_rows())
    first = cursor["usage_rows"]
    groups = (
        (split_record(kind="usage", seq=index, payload=row.to_dict(), **common), index + 1)
        for index, row in enumerate(rows[first:], start=first)
    )
    for records, end in _slices(groups):
        yield records, {"usage_rows": end}


def _meta_records(
    session_dir_: Path, meta: SessionMeta, common: Mapping[str, str]
) -> list[RawRecord]:
    payload = {
        "cwd": meta.cwd,
        "tags": sorted(TagStore(session_dir_).unique_tags()),
        "extra": meta.extra,
    }
    return split_record(kind="meta", seq=0, payload=payload, **common)


def _event_group(config: Config, event: dict[str, Any], common: Mapping[str, str]) -> _Group:
    seq = event["seq"]
    fields = {"kind": "event", "seq": seq, "t": event["t"], "ts": event["ts"], **common}
    try:
        records = split_record(payload=event["data"], **fields)
    except Exception as exc:
        # One bad event must not stop everything after it from ever shipping.
        log_capture_error(
            thirdeye_home=config.root,
            phase="claude_cloud_ship",
            error=exc,
            platform="claude",
            session_id=common["session_id"],
            message=f"event seq {seq} could not be serialised: {exc}",
        )
        placeholder = {"thirdeye_unshippable": True, "error": type(exc).__name__}
        records = split_record(payload=placeholder, **fields)
    return records, seq + 1


def _slices(groups: Iterable[_Group]) -> Iterator[_Group]:
    """Pack whole groups into sends; a group over either limit goes alone."""
    batch: list[RawRecord] = []
    size = 0
    end = 0
    for records, after in groups:
        length = sum(len(record.body) for record in records)
        full = len(batch) + len(records) > _SLICE_RECORDS or size + length > _SLICE_BODY_CHARS
        if batch and full:
            yield batch, end
            batch, size = [], 0
        size += length
        batch.extend(records)
        end = after
    if batch:
        yield batch, end


def _write_cursor(session_dir_: Path, cursor: Mapping[str, Any]) -> None:
    path = session_dir_ / SHIP_CURSOR_NAME
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(cursor), encoding="utf-8", newline="\n")
    fsops.replace(temporary, path)
