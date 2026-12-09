"""Background watcher service specification, lifecycle helpers, and single-instance lock."""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

from thirdeye._compat import fsops, proc
from thirdeye._compat import service as compat_service
from thirdeye._compat.locking import LockMode, locked
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.config import Config

DEFAULT_SERVICE_INTERVAL_S = 15.0
SERVICE_BASE_NAME = "thirdeye-cloud-watch"
SERVICE_BASE_LABEL = "io.thirdeye.cloud-watch"
LOCK_FILENAME = "cloud-watch.lock"
PID_FILENAME = "cloud-watch.pid"
LOG_FILENAME = "cloud-watch.log"


def _service_ids(root: Path) -> tuple[str, str]:
    default_home = (Path.home() / ".thirdeye").resolve()
    resolved = Path(root).expanduser().resolve()
    if resolved == default_home:
        return SERVICE_BASE_NAME, SERVICE_BASE_LABEL
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    return f"{SERVICE_BASE_NAME}-{digest}", f"{SERVICE_BASE_LABEL}.{digest}"


def cloud_watch_lock_path(config: Config) -> Path:
    return config.root / "state" / LOCK_FILENAME


def cloud_watch_pid_path(config: Config) -> Path:
    return config.root / "state" / PID_FILENAME


def cloud_watch_log_path(config: Config) -> Path:
    return config.root / "logs" / LOG_FILENAME


def _read_pid_file(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        pid = int(fsops.read_text(path, encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def build_cloud_watch_spec(
    config: Config,
    *,
    interval: float = DEFAULT_SERVICE_INTERVAL_S,
    export: bool = True,
    include_usage: bool = True,
) -> ServiceSpec:
    """Build the OS-neutral :class:`ServiceSpec` for the Cloud watcher."""
    name, label = _service_ids(config.root)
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

    argv = compat_service.resolve_thirdeye_argv(*subargs)
    env = compat_service.build_service_env(config.root, argv[0])
    return ServiceSpec(
        name=name,
        label=label,
        description="thirdeye Grok Build / Cursor Cloud Agents background watcher",
        argv=argv,
        env=env,
        log_path=cloud_watch_log_path(config),
        state_dir=config.root / "state",
    )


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
    status = compat_service.install_service(spec)
    return _augment_status_with_pid(config, status)


def uninstall_cloud_watch_service(config: Config) -> None:
    """Stop and remove the Cloud background watcher service."""
    spec = build_cloud_watch_spec(config)
    compat_service.uninstall_service(spec)
    pid_path = cloud_watch_pid_path(config)
    pid = _read_pid_file(pid_path)
    if pid is None or not proc.pid_alive(pid):
        fsops.unlink(pid_path, missing_ok=True)


def _augment_status_with_pid(config: Config, status: ServiceStatus) -> ServiceStatus:
    if status.pid is not None:
        return status
    live_pid = _read_pid_file(cloud_watch_pid_path(config))
    if live_pid is not None and proc.pid_alive(live_pid):
        return replace(status, pid=live_pid, running=True)
    return status


def cloud_watch_service_status(config: Config) -> ServiceStatus:
    """Return combined OS-service and PID-file status for the Cloud watcher."""
    spec = build_cloud_watch_spec(config)
    status = compat_service.service_status(spec)
    return _augment_status_with_pid(config, status)


def _write_pid_file(path: Path, pid: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(f"{pid}\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsops.replace(tmp_path, path)
    except BaseException:
        fsops.unlink(tmp_path, missing_ok=True)
        raise


@contextlib.contextmanager
def acquire_watch_instance_lock(config: Config) -> Iterator[None]:
    """Ensure only one ``watch --service`` runs per ``THIRDEYE_HOME``."""
    lock_path = cloud_watch_lock_path(config)
    pid_path = cloud_watch_pid_path(config)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    with locked(lock_path, mode=LockMode.EXCLUSIVE, timeout=0.0):
        _write_pid_file(pid_path, my_pid)
        try:
            yield
        finally:
            if _read_pid_file(pid_path) == my_pid:
                fsops.unlink(pid_path, missing_ok=True)
