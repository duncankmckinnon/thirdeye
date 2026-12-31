"""Received spans on disk, one append-only log per trace.

Each entry of ``spans.alog`` is the span's length and receive time (both 8-byte
big-endian unsigned) followed by ``ReceivedSpan.raw``. ``state.json`` records
what has been done with the trace. ``root`` is the thirdeye home throughout.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import struct
from collections.abc import Iterable, Iterator
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field, fields
from itertools import islice
from pathlib import Path
from typing import BinaryIO

from thirdeye._compat import fsops
from thirdeye._compat.locking import LockMode, locked
from thirdeye.paths import received_root, received_trace_dir

from .constants import LOG_RETENTION_MS
from .decode import BadBody, ReceivedSpan, decode_raw

_LOG_NAME = "spans.alog"
_STATE_NAME = "state.json"
_LOCK_NAME = "trace.lock"
_HEADER = struct.Struct(">QQ")  # span length, received_ms
_TRACE_ID = re.compile(r"[0-9a-fA-F]{32}")


@dataclass
class TraceState:
    last_received_ms: int = 0
    written_turn_ids: list[str] = field(default_factory=list)
    last_written_ms: int | None = None
    closed: bool = False  # interrupted turn written; later spans yield no events
    # Set when the trace is given up on, before its interrupted turn is stored: how
    # many log entries it had. Only those are ever translated from then on.
    abandoned_entries: int | None = None
    # Turns that stopped waiting for the spans above them, noted before they are
    # stored. They stay turns whatever arrives later.
    released_turn_ids: list[str] = field(default_factory=list)
    # How many log entries there were when everything a quiet trace can yield had
    # been stored. Until there are more, there is nothing to do.
    finished_entries: int | None = None


def append_spans(root: Path, spans: Iterable[ReceivedSpan], *, received_ms: int) -> set[str]:
    """Append spans to their traces' logs and return the trace ids touched."""
    by_trace: dict[str, list[ReceivedSpan]] = {}
    for span in spans:
        by_trace.setdefault(span.trace_id, []).append(span)
    # Every id is checked before the first write.
    directories = {trace_id: _trace_dir(root, trace_id) for trace_id in by_trace}

    for trace_id, received in by_trace.items():
        entries = b"".join(_HEADER.pack(len(s.raw), received_ms) + s.raw for s in received)
        with trace_lock(root, trace_id):
            # A sweep may have removed the directory while we waited for the lock.
            directories[trace_id].mkdir(parents=True, exist_ok=True)
            _append(directories[trace_id] / _LOG_NAME, entries)
            state = read_state(root, trace_id)
            state.last_received_ms = received_ms
            write_state(root, trace_id, state)
    return set(by_trace)


def read_spans(root: Path, trace_id: str, *, entries: int | None = None) -> list[ReceivedSpan]:
    """The trace's spans by start time, the last received copy of each span id.

    ``entries`` limits the read to that many entries from the start of the log.
    """
    spans: dict[str, ReceivedSpan] = {}
    try:
        with (_trace_dir(root, trace_id) / _LOG_NAME).open("rb") as log:
            for start, length, _ in islice(_entries(log), entries):
                log.seek(start)
                try:
                    span = decode_raw(log.read(length))
                except BadBody:
                    continue
                spans[span.span_id] = span
    except FileNotFoundError:
        return []
    return sorted(spans.values(), key=lambda span: span.start_ms)


def log_extent(root: Path, trace_id: str) -> tuple[int, int]:
    """How many entries the trace's log has, and when the newest was received.

    ``append_spans`` can be cut short between the log and the state, so the
    state's ``last_received_ms`` may be missing or behind.
    """
    try:
        with (_trace_dir(root, trace_id) / _LOG_NAME).open("rb") as log:
            received = [received_ms for _, _, received_ms in _entries(log)]
    except FileNotFoundError:
        return 0, 0
    return len(received), max(received, default=0)


def read_state(root: Path, trace_id: str) -> TraceState:
    """The trace's state, or a new one if there is none or its content is invalid.

    Any other read error is raised: the file may be intact, and a new state
    written over it would forget that the trace is closed.
    """
    path = _trace_dir(root, trace_id) / _STATE_NAME
    try:
        saved = json.loads(fsops.read_text(path))
    except (FileNotFoundError, ValueError, RecursionError):
        return TraceState()
    if not isinstance(saved, dict):
        return TraceState()
    known = {f.name: saved[f.name] for f in fields(TraceState) if f.name in saved}
    state = TraceState(**known)
    return state if _is_valid(state) else TraceState()


def write_state(root: Path, trace_id: str, state: TraceState) -> None:
    """Replace the trace's state.

    ``append_spans`` updates the state too, so hold ``trace_lock`` across the
    ``read_state`` and ``write_state`` of a change.
    """
    fsops.atomic_write_text(_trace_dir(root, trace_id) / _STATE_NAME, json.dumps(asdict(state)))


def trace_lock(root: Path, trace_id: str) -> AbstractContextManager[None]:
    """Exclusive lock on one trace. Not reentrant: ``append_spans`` takes it itself."""
    return locked(_trace_dir(root, trace_id) / _LOCK_NAME, LockMode.EXCLUSIVE)


def trace_ids(root: Path) -> list[str]:
    try:
        entries = list(received_root(root).iterdir())
    except FileNotFoundError:
        return []
    return sorted(p.name for p in entries if _TRACE_ID.fullmatch(p.name) and p.is_dir())


def sweep(root: Path, *, now_ms: int) -> int:
    """Delete traces last written over ``LOG_RETENTION_MS`` ago; return how many.

    While a trace is open, spans received since count too: they may still be written.
    A trace that cannot be removed now (Windows keeps open files) is left for
    the next sweep.
    """
    removed = 0
    for trace_id in trace_ids(root):
        with contextlib.suppress(OSError):
            removed += _sweep_trace(root, trace_id, now_ms)
    return removed


def _sweep_trace(root: Path, trace_id: str, now_ms: int) -> bool:
    directory = _trace_dir(root, trace_id)
    with trace_lock(root, trace_id):
        state = read_state(root, trace_id)
        last_ms = state.last_written_ms
        if last_ms is not None and not state.closed:
            last_ms = max(last_ms, state.last_received_ms)
        expired = last_ms is not None and now_ms - last_ms > LOG_RETENTION_MS
        emptied = not any((directory / name).exists() for name in (_LOG_NAME, _STATE_NAME))
        if not expired and not emptied:
            return False
        # The state goes last: while it remains, a failed removal is retried.
        for path in sorted(directory.iterdir(), key=lambda p: p.name == _STATE_NAME):
            if path.name != _LOCK_NAME:
                fsops.unlink(path, missing_ok=True)
    # The lock file can only be removed once released. ``rmdir`` refuses a
    # directory that an append has refilled in the meantime.
    with contextlib.suppress(OSError):
        (directory / _LOCK_NAME).unlink(missing_ok=True)
        directory.rmdir()
    return expired


def _trace_dir(root: Path, trace_id: str) -> Path:
    if not _TRACE_ID.fullmatch(trace_id):
        raise ValueError(f"not a trace id: {trace_id!r}")
    return received_trace_dir(root, trace_id)


def _is_valid(state: TraceState) -> bool:
    return (
        isinstance(state.last_received_ms, int)
        and isinstance(state.written_turn_ids, list)
        and all(isinstance(turn_id, str) for turn_id in state.written_turn_ids)
        and isinstance(state.last_written_ms, int | None)
        and isinstance(state.abandoned_entries, int | None)
        and isinstance(state.closed, bool)
        and isinstance(state.released_turn_ids, list)
        and all(isinstance(turn_id, str) for turn_id in state.released_turn_ids)
        and isinstance(state.finished_entries, int | None)
    )


def _entries(log: BinaryIO) -> Iterator[tuple[int, int, int]]:
    """``(offset, length, received_ms)`` of each complete entry, stopping at a torn one."""
    size = log.seek(0, os.SEEK_END)
    position = 0
    while position + _HEADER.size <= size:
        log.seek(position)
        length, received_ms = _HEADER.unpack(log.read(_HEADER.size))
        start = position + _HEADER.size
        position = start + length
        if position > size:
            return
        yield start, length, received_ms


def _append(path: Path, entries: bytes) -> None:
    with path.open("a+b") as log:
        # Cut off an entry torn by a crash, or everything after it would be lost.
        end = 0
        for start, length, _ in _entries(log):
            end = start + length
        log.truncate(end)
        log.write(entries)
