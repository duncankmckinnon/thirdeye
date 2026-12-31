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
from dataclasses import asdict, dataclass, field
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
    closed: bool = False  # abandoned and written; later spans yield no events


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


def read_spans(root: Path, trace_id: str) -> list[ReceivedSpan]:
    """The trace's spans by start time, the last received copy of each span id."""
    spans: dict[str, ReceivedSpan] = {}
    try:
        with (_trace_dir(root, trace_id) / _LOG_NAME).open("rb") as log:
            for start, length in _entries(log):
                log.seek(start)
                try:
                    span = decode_raw(log.read(length))
                except BadBody:
                    continue
                spans[span.span_id] = span
    except FileNotFoundError:
        return []
    return sorted(spans.values(), key=lambda span: span.start_ms)


def read_state(root: Path, trace_id: str) -> TraceState:
    try:
        text = fsops.read_text(_trace_dir(root, trace_id) / _STATE_NAME)
    except FileNotFoundError:
        return TraceState()
    return TraceState(**json.loads(text))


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
        written = read_state(root, trace_id).last_written_ms
        expired = written is not None and now_ms - written > LOG_RETENTION_MS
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


def _entries(log: BinaryIO) -> Iterator[tuple[int, int]]:
    """``(offset, length)`` of each complete entry's span, stopping at a torn one."""
    size = log.seek(0, os.SEEK_END)
    position = 0
    while position + _HEADER.size <= size:
        log.seek(position)
        length, _received_ms = _HEADER.unpack(log.read(_HEADER.size))
        start = position + _HEADER.size
        position = start + length
        if position > size:
            return
        yield start, length


def _append(path: Path, entries: bytes) -> None:
    with path.open("a+b") as log:
        # Cut off an entry torn by a crash, or everything after it would be lost.
        end = 0
        for start, length in _entries(log):
            end = start + length
        log.truncate(end)
        log.write(entries)
