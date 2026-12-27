"""Watch loop and background service that replay cloud sessions on an interval."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable

from thirdeye._compat import service as compat_service
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.config import Config
from thirdeye.platforms.claude.cloud_records import RawTransport
from thirdeye.platforms.claude.cloud_sync import SyncResult, sync_once

DEFAULT_INTERVAL_S = 30.0
MIN_INTERVAL_S = 5.0
SERVICE_BASE_NAME = "thirdeye-claude-cloud-watch"
SERVICE_BASE_LABEL = "io.thirdeye.claude-cloud-watch"
LOCK_FILENAME = "claude-cloud-watch.lock"
PID_FILENAME = "claude-cloud-watch.pid"
LOG_FILENAME = "claude-cloud-watch.log"


def _watcher(config: Config) -> compat_service.Watcher:
    return compat_service.Watcher(
        root=config.root,
        base_name=SERVICE_BASE_NAME,
        base_label=SERVICE_BASE_LABEL,
        description="thirdeye Claude Code cloud session background watcher",
        lock_filename=LOCK_FILENAME,
        pid_filename=PID_FILENAME,
        log_filename=LOG_FILENAME,
    )


def build_watch_spec(
    config: Config, *, interval: float = DEFAULT_INTERVAL_S, owner: str | None = None
) -> ServiceSpec:
    """Build the OS-neutral :class:`ServiceSpec` for the watcher."""
    subargs = ["cloud", "watch", "--claude", "--service", "--interval", str(interval)]
    if owner:
        subargs += ["--owner", owner]
    return _watcher(config).build_spec(*subargs)


def install_watch_service(
    config: Config, *, interval: float = DEFAULT_INTERVAL_S, owner: str | None = None
) -> ServiceStatus:
    """Install and start the background watcher.

    The service gets no secrets in its environment, so the read token it needs
    must already be in ``config.yaml``.
    """
    if not config.persisted_logfire_settings().read_token:
        raise ValueError("A Logfire read token must be saved before enabling the watcher.")
    return _watcher(config).install(build_watch_spec(config, interval=interval, owner=owner))


def uninstall_watch_service(config: Config) -> None:
    """Stop and remove the background watcher."""
    _watcher(config).uninstall(build_watch_spec(config))


def watch_service_status(config: Config) -> ServiceStatus:
    """Return combined OS-service and PID-file status for the watcher."""
    return _watcher(config).status(build_watch_spec(config))


def watch(
    config: Config,
    transport: RawTransport,
    *,
    interval: float = DEFAULT_INTERVAL_S,
    owner: str | None = None,
    stop_event: threading.Event | None = None,
    on_pass: Callable[[SyncResult | Exception], None] | None = None,
) -> None:
    """Run a sync pass every ``interval`` seconds until stopped or interrupted.

    A failed pass is handed to ``on_pass`` like a result, and the next one still
    runs. Raises ``LockTimeout`` if another watcher is already running.
    """
    stop = stop_event if stop_event is not None else threading.Event()
    if not math.isfinite(interval):
        interval = DEFAULT_INTERVAL_S
    # A wait longer than the maximum raises.
    interval = min(max(interval, MIN_INTERVAL_S), threading.TIMEOUT_MAX)
    with _watcher(config).instance_lock():
        try:
            while not stop.is_set():
                outcome: SyncResult | Exception
                try:
                    outcome = sync_once(config, transport, owner=owner)
                except Exception as exc:
                    outcome = exc
                if on_pass is not None:
                    on_pass(outcome)
                stop.wait(interval)
        except KeyboardInterrupt:
            return
