"""Background watcher service specification, lifecycle helpers, and single-instance lock."""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from pathlib import Path

from thirdeye._compat import service as compat_service
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.config import Config

DEFAULT_SERVICE_INTERVAL_S = 15.0
SERVICE_BASE_NAME = "thirdeye-cloud-watch"
SERVICE_BASE_LABEL = "io.thirdeye.cloud-watch"
LOCK_FILENAME = "cloud-watch.lock"
PID_FILENAME = "cloud-watch.pid"
LOG_FILENAME = "cloud-watch.log"


def _watcher(config: Config) -> compat_service.Watcher:
    return compat_service.Watcher(
        root=config.root,
        base_name=SERVICE_BASE_NAME,
        base_label=SERVICE_BASE_LABEL,
        description="thirdeye Grok Build / Cursor Cloud Agents background watcher",
        lock_filename=LOCK_FILENAME,
        pid_filename=PID_FILENAME,
        log_filename=LOG_FILENAME,
    )


def cloud_watch_lock_path(config: Config) -> Path:
    return _watcher(config).lock_path


def cloud_watch_pid_path(config: Config) -> Path:
    return _watcher(config).pid_path


def cloud_watch_log_path(config: Config) -> Path:
    return _watcher(config).log_path


def build_cloud_watch_spec(
    config: Config,
    *,
    interval: float = DEFAULT_SERVICE_INTERVAL_S,
    export: bool = True,
    include_usage: bool = True,
) -> ServiceSpec:
    """Build the OS-neutral :class:`ServiceSpec` for the Cloud watcher."""
    subargs: list[str] = [
        "grok",
        "watch",
        "--service",
        "--interval",
        str(interval),
    ]
    if not export:
        subargs.append("--no-export")
    if not include_usage:
        subargs.append("--no-usage")
    return _watcher(config).build_spec(*subargs)


def install_cloud_watch_service(
    config: Config,
    *,
    interval: float = DEFAULT_SERVICE_INTERVAL_S,
    export: bool = True,
    include_usage: bool = True,
) -> ServiceStatus:
    """Persist-checked install & start of the Cloud background watcher."""
    persisted = config.persisted_cursor_settings()
    if not persisted.api_key:
        raise ValueError(
            "A Cloud API key must be saved in config.yaml before enabling the background watcher."
        )
    spec = build_cloud_watch_spec(
        config,
        interval=interval,
        export=export,
        include_usage=include_usage,
    )
    return _watcher(config).install(spec)


def uninstall_cloud_watch_service(config: Config) -> None:
    """Stop and remove the Cloud background watcher service."""
    _watcher(config).uninstall(build_cloud_watch_spec(config))


def cloud_watch_service_status(config: Config) -> ServiceStatus:
    """Return combined OS-service and PID-file status for the Cloud watcher."""
    return _watcher(config).status(build_cloud_watch_spec(config))


@contextlib.contextmanager
def acquire_watch_instance_lock(config: Config) -> Iterator[None]:
    """Ensure only one ``watch --service`` runs per ``THIRDEYE_HOME``."""
    with _watcher(config).instance_lock():
        yield
