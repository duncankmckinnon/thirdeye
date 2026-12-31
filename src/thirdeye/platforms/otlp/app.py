"""The receiver's HTTP app: log the spans of a request, build sessions afterwards.

The request handler only appends to the span log and queues the trace ids. One
worker thread turns them into sessions, so a sender never waits for that.
"""

from __future__ import annotations

import contextlib
import json
import queue
import threading
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route

from thirdeye._compat import fsops
from thirdeye.config import Config
from thirdeye.usage.errlog import log_capture_error

from . import decode
from .constants import OWN_SCOPE_NAME
from .decode import BadBody, BodyTooLarge, decode_request, success_response
from .spanlog import append_spans
from .sync import sync_due, sync_trace

SWEEP_INTERVAL_S = 30.0
# How long shutdown waits for a sync in progress. The span log keeps what is cut off.
_STOP_TIMEOUT_S = 10.0
_STAT_NAMES = ("spans", "dropped_own", "requests")
_stats_lock = threading.Lock()

# Trace ids to sync; None stops the worker.
_TraceQueue = queue.Queue[str | None]


def create_receiver_app(config: Config, *, background: bool = True) -> Starlette:
    """``POST /v1/traces``. Without ``background`` nothing drains the queued traces."""
    pending: _TraceQueue = queue.Queue()

    async def receive_traces(request: Request) -> Response:
        try:
            return await _receive(config, request, pending)
        except Exception as exc:
            log_capture_error(thirdeye_home=config.root, phase="otlp_receive", error=exc)
            # 503 tells an OTLP sender to try again, which a storage error may survive.
            return Response(status_code=503 if isinstance(exc, OSError) else 500)

    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette) -> AsyncIterator[None]:
        if not background:
            yield
            return
        worker = threading.Thread(
            target=_work, args=(config, pending), name="otlp-receiver", daemon=True
        )
        worker.start()
        try:
            yield
        finally:
            pending.put(None)
            await run_in_threadpool(worker.join, _STOP_TIMEOUT_S)

    return Starlette(
        routes=[Route("/v1/traces", receive_traces, methods=["POST"])], lifespan=lifespan
    )


def read_stats(config: Config) -> dict[str, int]:
    """What has been received: spans logged, own spans dropped, requests accepted."""
    try:
        return _load_stats(config)
    except OSError:
        return dict.fromkeys(_STAT_NAMES, 0)


async def _receive(config: Config, request: Request, pending: _TraceQueue) -> Response:
    length = request.headers.get("content-length", "")
    if length.isdecimal() and int(length) > decode.MAX_BODY_BYTES:
        return Response(status_code=413)
    body = await request.body()
    content_type = request.headers.get("content-type", "")
    try:
        trace_ids = await run_in_threadpool(
            _log_spans, config, body, content_type, request.headers.get("content-encoding")
        )
    except BodyTooLarge:
        return Response(status_code=413)
    except BadBody:
        return Response(status_code=400)
    for trace_id in trace_ids:
        pending.put(trace_id)
    content, media_type = success_response(content_type)
    return Response(content, media_type=media_type)


def _log_spans(
    config: Config, body: bytes, content_type: str, content_encoding: str | None
) -> set[str]:
    spans = decode_request(body, content_type, content_encoding)
    # thirdeye's own exports, pointed back here, are sessions already.
    kept = [span for span in spans if span.scope_name != OWN_SCOPE_NAME]
    trace_ids = append_spans(config.root, kept, received_ms=time.time_ns() // 1_000_000)
    _count_request(config, spans=len(kept), dropped_own=len(spans) - len(kept))
    return trace_ids


def _stats_path(config: Config) -> Path:
    return config.root / "state" / "receiver-stats.json"


def _load_stats(config: Config) -> dict[str, int]:
    """The saved counts, zero where missing or invalid. Other read errors are raised."""
    try:
        saved = json.loads(fsops.read_text(_stats_path(config)))
    except (FileNotFoundError, ValueError, RecursionError):
        saved = None
    if not isinstance(saved, dict):
        saved = {}
    return {name: n if isinstance(n := saved.get(name), int) else 0 for name in _STAT_NAMES}


def _count_request(config: Config, *, spans: int, dropped_own: int) -> None:
    # The spans are logged by now, so a failure here must not fail the request.
    try:
        with _stats_lock:
            stats = _load_stats(config)
            stats["spans"] += spans
            stats["dropped_own"] += dropped_own
            stats["requests"] += 1
            # Only shown to the user, so not worth a disk flush on every request.
            fsops.atomic_write_text(_stats_path(config), json.dumps(stats), fsync=False)
    except OSError as exc:
        log_capture_error(thirdeye_home=config.root, phase="otlp_stats", error=exc)


def _work(config: Config, pending: _TraceQueue) -> None:
    """Sync queued traces, and every ``SWEEP_INTERVAL_S`` all that are due.

    The first pass runs at once, for what was logged before a restart. Each pass
    loads the config again, so export turned on meanwhile applies without a restart.
    """
    next_sweep = time.monotonic()
    while True:
        if time.monotonic() >= next_sweep:
            _attempt(config, lambda: sync_due(Config.load(config.root)), phase="otlp_sweep")
            next_sweep = time.monotonic() + SWEEP_INTERVAL_S
        try:
            trace_id = pending.get(timeout=max(0.0, next_sweep - time.monotonic()))
        except queue.Empty:
            continue
        if trace_id is None:
            return
        _attempt(
            config,
            lambda trace_id=trace_id: sync_trace(Config.load(config.root), trace_id),
            phase="otlp_sync",
            trace_id=trace_id,
        )


def _attempt(config: Config, sync: Callable[[], object], *, phase: str, trace_id: str = "") -> None:
    try:
        sync()
    except Exception as exc:
        log_capture_error(thirdeye_home=config.root, phase=phase, error=exc, source_path=trace_id)
