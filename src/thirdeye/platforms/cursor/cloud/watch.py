"""Foreground poll + SSE watch loop for Cursor Cloud Agents."""

from __future__ import annotations

import inspect
import math
import threading
import time
from collections.abc import Callable
from typing import Any

from thirdeye.config import Config
from thirdeye.platforms.cursor.cloud.admin_usage import (
    SettlementScheduler,
    resolve_admin_api_key,
    sync_usage_window,
)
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


def _sleep_interval(interval: float, stop_event: threading.Event | None) -> bool:
    if stop_event is not None and _SLEEP is time.sleep:
        return stop_event.wait(timeout=float(interval))
    _SLEEP(float(interval))
    return bool(stop_event and stop_event.is_set())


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
    include_usage: bool = True,
    stop_event: threading.Event | None = None,
    reload_config: bool = False,
) -> None:
    """Poll Cursor Cloud agents and stream active runs until interrupted or max_cycles."""
    if not isinstance(interval, (int, float)) or isinstance(interval, bool):
        raise ValueError("interval must be a finite non-negative number of seconds")
    if not math.isfinite(interval) or interval < 0.0:
        raise ValueError("interval must be a finite non-negative number of seconds")
    if max_cycles is not None and (isinstance(max_cycles, bool) or max_cycles < 0):
        raise ValueError("max_cycles must be a non-negative integer or None")

    current_cfg = config
    resolved_client: CursorCloudClient | None
    active_client_key: tuple[str | None, str] | None = None
    if client is not None:
        resolved_client = client
    else:
        cloud_cfg = load_cursor_cloud_config(current_cfg)
        resolved_client = CursorCloudClient(cloud_cfg)
        active_client_key = (cloud_cfg.api_key, cloud_cfg.api_base)

    if agent_id is not None:
        validate_agent_id(agent_id)

    scheduler = SettlementScheduler() if include_usage else None
    scheduler_lock = threading.Lock()
    active_threads: dict[tuple[str, str], threading.Thread] = {}
    run_windows: dict[str, tuple[str, str]] = {}
    newly_completed: list[str] = []
    missing_key_logged = False

    def _resolve_run_since(aid: str, outcome: Any) -> str:
        from datetime import UTC, datetime, timedelta

        from thirdeye.meta import read_meta
        from thirdeye.paths import meta_path, session_dir
        from thirdeye.platforms.cursor.cloud.admin_usage import _format_utc_iso_ms, _parse_ts

        for attr in ("started_at", "created_at"):
            raw = getattr(outcome, attr, None)
            if isinstance(raw, str) and raw.strip():
                dt = _parse_ts(raw)
                if dt is not None:
                    return _format_utc_iso_ms(dt - timedelta(seconds=60))
        try:
            meta = read_meta(meta_path(session_dir(current_cfg.root, _PLATFORM, aid)))
        except Exception:
            meta = None
        if meta is not None and meta.started_at:
            dt = _parse_ts(meta.started_at)
            if dt is not None:
                return _format_utc_iso_ms(dt - timedelta(seconds=60))
        return _format_utc_iso_ms(datetime.now(UTC) - timedelta(hours=1))

    def _combined_on_run_completed(aid: str, rid: str, outcome: Any) -> Any:
        if scheduler is not None and resolve_admin_api_key(current_cfg):
            since_ts = _resolve_run_since(aid, outcome)
            with scheduler_lock:
                existing = run_windows.get(aid)
                if existing is None or existing[0] != rid:
                    run_windows[aid] = (rid, since_ts)
                if scheduler.run_id_for(aid) != rid and aid not in newly_completed:
                    newly_completed.append(aid)
                scheduler.schedule(aid, rid)
        if on_run_completed is not None:
            return on_run_completed(aid, rid, outcome)
        return None

    def _run_due_settlements() -> None:
        if scheduler is None or not resolve_admin_api_key(current_cfg):
            return
        from thirdeye.writer import utc_iso_ms

        with scheduler_lock:
            due_list = list(scheduler.due_agents())
            for imm_aid in newly_completed:
                if imm_aid not in due_list and scheduler.run_id_for(imm_aid) is not None:
                    due_list.append(imm_aid)
            newly_completed.clear()
            windows_snapshot = {aid: run_windows.get(aid, ("", "")) for aid in due_list}

        for due_aid in due_list:
            try:
                due_rid, due_since = windows_snapshot.get(due_aid, ("", ""))
                if not due_since:
                    due_since = _resolve_run_since(due_aid, None)
                res = sync_usage_window(
                    current_cfg,
                    since=due_since,
                    until=utc_iso_ms(),
                    agent_id=due_aid,
                    export=export,
                )
                if res.appended > 0:
                    with scheduler_lock:
                        if scheduler.run_id_for(due_aid) == due_rid:
                            scheduler.mark_settled(due_aid)
                            run_windows.pop(due_aid, None)
            except Exception as exc:
                log_capture_error(
                    thirdeye_home=current_cfg.root,
                    phase="cursor_cloud_watch_usage",
                    error=exc,
                    platform=_PLATFORM,
                    session_id=due_aid,
                )

    try:
        try:
            sync_cloud_agents(
                current_cfg,
                resolved_client,
                agent_id=agent_id,
                export=export,
                on_run_completed=_combined_on_run_completed,
                include_usage=include_usage,
            )
        except CursorCloudApiError as exc:
            log_capture_error(
                thirdeye_home=current_cfg.root,
                phase="cursor_cloud_watch_sync",
                error=exc,
                platform=_PLATFORM,
                session_id=agent_id or "",
            )

        if stop_event is None or not stop_event.is_set():
            _stream_active_runs(
                current_cfg,
                resolved_client,
                agent_id=agent_id,
                export=export,
                on_run_completed=_combined_on_run_completed,
                active_threads=active_threads,
            )

        cycle = 1
        while (max_cycles is None or cycle <= max_cycles) and (
            stop_event is None or not stop_event.is_set()
        ):
            if _sleep_interval(interval, stop_event):
                break
            if reload_config:
                current_cfg = Config.load(config.root)
                if client is None:
                    new_cloud_cfg = load_cursor_cloud_config(current_cfg)
                    if not new_cloud_cfg.api_key:
                        if not missing_key_logged:
                            log_capture_error(
                                thirdeye_home=current_cfg.root,
                                phase="cursor_cloud_watch_config",
                                message="Cloud API key is missing; skipping poll cycle until configured",
                                platform=_PLATFORM,
                                session_id=agent_id or "",
                            )
                            missing_key_logged = True
                        resolved_client = None
                        _run_due_settlements()
                        cycle += 1
                        continue
                    missing_key_logged = False
                    new_key = (new_cloud_cfg.api_key, new_cloud_cfg.api_base)
                    if resolved_client is None or new_key != active_client_key:
                        resolved_client = CursorCloudClient(new_cloud_cfg)
                        active_client_key = new_key

            if resolved_client is None:
                _run_due_settlements()
                cycle += 1
                continue

            _stream_active_runs(
                current_cfg,
                resolved_client,
                agent_id=agent_id,
                export=export,
                on_run_completed=_combined_on_run_completed,
                active_threads=active_threads,
            )
            _prune_finished_threads(active_threads)
            sync_kwargs: dict[str, Any] = {
                "agent_id": agent_id,
                "export": export,
                "on_run_completed": _combined_on_run_completed,
                "include_usage": False,
            }
            if active_threads:
                sync_kwargs["skip_runs"] = set(active_threads)
            summary: CloudSyncSummary | None = None
            try:
                summary = sync_cloud_agents(current_cfg, resolved_client, **sync_kwargs)
            except CursorCloudApiError as exc:
                log_capture_error(
                    thirdeye_home=current_cfg.root,
                    phase="cursor_cloud_watch_sync",
                    error=exc,
                    platform=_PLATFORM,
                    session_id=agent_id or "",
                )
            _run_due_settlements()
            if on_poll_tick is not None and summary is not None:
                _invoke_poll_tick(on_poll_tick, cycle, summary)
            cycle += 1

        if max_cycles is not None or (stop_event is not None and stop_event.is_set()):
            join_timeout = 2.0 if (stop_event is not None and stop_event.is_set()) else None
            for worker in list(active_threads.values()):
                worker.join(timeout=join_timeout)
            _prune_finished_threads(active_threads)
            _run_due_settlements()
    except KeyboardInterrupt:
        return
