"""Foreground poll + SSE watch loop for Cursor Cloud Agents."""

from __future__ import annotations

import inspect
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from thirdeye.config import Config
from thirdeye.platforms.cursor.cloud.client import CursorCloudApiError, CursorCloudClient
from thirdeye.platforms.cursor.cloud.config import load_cursor_cloud_config
from thirdeye.platforms.cursor.cloud.state import (
    read_cloud_state,
    validate_agent_id,
    validate_run_id,
)
from thirdeye.platforms.cursor.cloud.stream import (
    ACTIVE_RUN_STATUSES,
    TERMINAL_RUN_STATUSES,
    OnRunCompleted,
    stream_run_to_store,
)
from thirdeye.platforms.cursor.cloud.sync import (
    CloudSyncSummary,
    _agent_id,
    _paginate_agents,
    _paginate_runs,
    _run_id,
    _unwrap_agent,
    sync_cloud_agents,
)
from thirdeye.usage.errlog import log_capture_error

_PLATFORM = "cursor"
_SLEEP: Callable[[float], None] = time.sleep


def _invoke_poll_tick(
    callback: Callable[..., Any],
    cycle: int,
    summary: CloudSyncSummary,
) -> None:
    try:
        sig = inspect.signature(callback)
    except (TypeError, ValueError):
        callback(cycle, summary)
        return

    params = list(sig.parameters.values())
    has_varargs = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    if has_varargs:
        callback(cycle, summary)
        return

    positional = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) == 0:
        callback()
    elif len(positional) == 1:
        callback(summary)
    else:
        callback(cycle, summary)


def _discover_agents(
    client: CursorCloudClient, *, agent_id: str | None, limit: int = 50
) -> list[dict[str, Any]]:
    if agent_id is not None:
        validate_agent_id(agent_id)
        return [_unwrap_agent(client.get_agent(agent_id))]
    return _paginate_agents(client, limit=limit)


def _prune_finished_threads(active_threads: dict[tuple[str, str], threading.Thread]) -> None:
    finished = [key for key, thread in active_threads.items() if not thread.is_alive()]
    for key in finished:
        del active_threads[key]


def _stream_worker(
    config: Config,
    client: CursorCloudClient,
    agent_id: str,
    run_id: str,
    *,
    agent_meta: dict[str, Any],
    run_meta: dict[str, Any],
    export: bool,
    on_run_completed: OnRunCompleted | None,
) -> None:
    try:
        stream_run_to_store(
            config,
            client,
            agent_id,
            run_id,
            agent_meta=agent_meta,
            run_meta=run_meta,
            export=export,
            on_run_completed=on_run_completed,
        )
    except CursorCloudApiError as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="cursor_cloud_watch_stream",
            error=exc,
            platform=_PLATFORM,
            session_id=agent_id,
        )
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="cursor_cloud_watch_stream",
            error=exc,
            platform=_PLATFORM,
            session_id=agent_id,
        )


def _stream_active_runs(
    config: Config,
    client: CursorCloudClient,
    *,
    agent_id: str | None,
    export: bool,
    on_run_completed: OnRunCompleted | None,
    active_threads: dict[tuple[str, str], threading.Thread] | None = None,
) -> None:
    standalone = active_threads is None
    threads_map = active_threads if active_threads is not None else {}
    _prune_finished_threads(threads_map)

    try:
        agents = _discover_agents(client, agent_id=agent_id)
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="cursor_cloud_watch_discover",
            error=exc,
            platform=_PLATFORM,
            session_id=agent_id or "",
        )
        return

    for agent in agents:
        aid = _agent_id(agent) or agent_id
        if not aid:
            continue
        try:
            validate_agent_id(aid)
        except ValueError:
            continue

        try:
            runs = _paginate_runs(client, aid, limit=50)
        except Exception as exc:
            log_capture_error(
                thirdeye_home=config.root,
                phase="cursor_cloud_watch_list_runs",
                error=exc,
                platform=_PLATFORM,
                session_id=aid,
            )
            continue

        cloud_state = read_cloud_state(config.root, aid)
        for run in runs:
            rid = _run_id(run)
            if not rid:
                continue
            try:
                validate_run_id(rid)
            except ValueError:
                continue
            key = (aid, rid)
            existing_thread = threads_map.get(key)
            if existing_thread is not None and existing_thread.is_alive():
                continue
            if cloud_state["runs"].get(rid, {}).get("finalized"):
                continue
            status_upper = str(run.get("status") or agent.get("status") or "").strip().upper()
            if status_upper in TERMINAL_RUN_STATUSES:
                continue
            if status_upper and status_upper not in ACTIVE_RUN_STATUSES:
                continue

            worker = threading.Thread(
                target=_stream_worker,
                args=(config, client, aid, rid),
                kwargs={
                    "agent_meta": agent,
                    "run_meta": run,
                    "export": export,
                    "on_run_completed": on_run_completed,
                },
                daemon=True,
                name=f"cursor-cloud-stream-{aid}-{rid}",
            )
            threads_map[key] = worker
            worker.start()

    if standalone:
        for worker in list(threads_map.values()):
            worker.join()


def watch_cloud_agents(
    config: Config,
    client: CursorCloudClient | None = None,
    *,
    interval: float = 5.0,
    agent_id: str | None = None,
    export: bool = True,
    on_run_completed: OnRunCompleted | None = None,
    on_poll_tick: Callable[..., Any] | None = None,
    max_cycles: int | None = None,
) -> None:
    """Poll Cursor Cloud agents and stream active runs until interrupted or max_cycles."""
    if not isinstance(interval, (int, float)) or isinstance(interval, bool):
        raise ValueError("interval must be a finite non-negative number of seconds")
    if not math.isfinite(interval) or interval < 0.0:
        raise ValueError("interval must be a finite non-negative number of seconds")
    if max_cycles is not None and (isinstance(max_cycles, bool) or max_cycles < 0):
        raise ValueError("max_cycles must be a non-negative integer or None")

    resolved_client = (
        client if client is not None else CursorCloudClient(load_cursor_cloud_config(config))
    )
    if agent_id is not None:
        validate_agent_id(agent_id)

    active_threads: dict[tuple[str, str], threading.Thread] = {}

    try:
        sync_cloud_agents(
            config,
            resolved_client,
            agent_id=agent_id,
            export=export,
            on_run_completed=on_run_completed,
        )
        _stream_active_runs(
            config,
            resolved_client,
            agent_id=agent_id,
            export=export,
            on_run_completed=on_run_completed,
            active_threads=active_threads,
        )
        cycle = 1
        while max_cycles is None or cycle <= max_cycles:
            _SLEEP(float(interval))
            _stream_active_runs(
                config,
                resolved_client,
                agent_id=agent_id,
                export=export,
                on_run_completed=on_run_completed,
                active_threads=active_threads,
            )
            _prune_finished_threads(active_threads)
            sync_kwargs: dict[str, Any] = {
                "agent_id": agent_id,
                "export": export,
                "on_run_completed": on_run_completed,
            }
            if active_threads:
                sync_kwargs["skip_runs"] = set(active_threads)
            summary: CloudSyncSummary | None = None
            try:
                summary = sync_cloud_agents(config, resolved_client, **sync_kwargs)
            except CursorCloudApiError as exc:
                log_capture_error(
                    thirdeye_home=config.root,
                    phase="cursor_cloud_watch_sync",
                    error=exc,
                    platform=_PLATFORM,
                    session_id=agent_id or "",
                )
            if on_poll_tick is not None and summary is not None:
                _invoke_poll_tick(on_poll_tick, cycle, summary)
            cycle += 1
        if max_cycles is not None:
            for worker in list(active_threads.values()):
                worker.join()
            _prune_finished_threads(active_threads)
    except KeyboardInterrupt:
        return
