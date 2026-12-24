"""Background watcher service specification, lifecycle helpers, and single-instance lock."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from pathlib import Path

from thirdeye._compat import service as compat_service
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.config import Config

DEFAULT_COPILOT_WATCH_INTERVAL_S = 2.0
SERVICE_BASE_NAME = "thirdeye-copilot-watch"
SERVICE_BASE_LABEL = "io.thirdeye.copilot-watch"
LOCK_FILENAME = "copilot-watch.lock"
PID_FILENAME = "copilot-watch.pid"
LOG_FILENAME = "copilot-watch.log"


def _watcher(config: Config) -> compat_service.Watcher:
    return compat_service.Watcher(
        root=config.root,
        base_name=SERVICE_BASE_NAME,
        base_label=SERVICE_BASE_LABEL,
        description="thirdeye Copilot (CLI & VS Code) background watcher",
        lock_filename=LOCK_FILENAME,
        pid_filename=PID_FILENAME,
        log_filename=LOG_FILENAME,
    )


def copilot_watch_lock_path(config: Config) -> Path:
    return _watcher(config).lock_path


def copilot_watch_pid_path(config: Config) -> Path:
    return _watcher(config).pid_path


def copilot_watch_log_path(config: Config) -> Path:
    return _watcher(config).log_path


def build_copilot_watch_spec(
    config: Config,
    *,
    interval: float = DEFAULT_COPILOT_WATCH_INTERVAL_S,
    source_home: Path | None = None,
    otel_file: Path | None = None,
) -> ServiceSpec:
    """Build the OS-neutral :class:`ServiceSpec` for the Copilot background watcher."""

    subargs: list[str] = [
        "copilot",
        "watch",
        "--service",
        "--interval",
        str(interval),
    ]
    if source_home is not None:
        subargs.extend(["--source-home", str(source_home)])
    if otel_file is not None:
        subargs.extend(["--otel-file", str(otel_file)])

    env: dict[str, str] = {}
    if source_home is None:
        copilot_home = os.environ.get("COPILOT_HOME", "").strip()
        if copilot_home:
            env["COPILOT_HOME"] = copilot_home
    if otel_file is None:
        for env_key in ("COPILOT_OTEL_FILE_PATH", "COPILOT_OTEL_FILE_EXPORTER_PATH"):
            val = os.environ.get(env_key, "").strip()
            if val:
                env[env_key] = val
    return _watcher(config).build_spec(*subargs, extra_env=env)


def install_copilot_watch_service(
    config: Config,
    *,
    interval: float = DEFAULT_COPILOT_WATCH_INTERVAL_S,
    source_home: Path | None = None,
    otel_file: Path | None = None,
) -> ServiceStatus:
    """Install and start the Copilot background watcher service."""

    spec = build_copilot_watch_spec(
        config,
        interval=interval,
        source_home=source_home,
        otel_file=otel_file,
    )
    return _watcher(config).install(spec)


def uninstall_copilot_watch_service(config: Config) -> None:
    """Stop and remove the Copilot background watcher service."""

    _watcher(config).uninstall(build_copilot_watch_spec(config))


def copilot_watch_service_status(config: Config) -> ServiceStatus:
    """Return combined OS-service and PID-file status for the Copilot watcher."""

    return _watcher(config).status(build_copilot_watch_spec(config))


@contextlib.contextmanager
def acquire_copilot_watch_lock(config: Config) -> Iterator[None]:
    """Ensure only one ``copilot watch --service`` runs per ``THIRDEYE_HOME``."""

    with _watcher(config).instance_lock():
        yield
