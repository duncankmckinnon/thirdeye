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

DEFAULT_COPILOT_WATCH_INTERVAL_S = 2.0
SERVICE_BASE_NAME = "thirdeye-copilot-watch"
SERVICE_BASE_LABEL = "io.thirdeye.copilot-watch"
LOCK_FILENAME = "copilot-watch.lock"
PID_FILENAME = "copilot-watch.pid"
LOG_FILENAME = "copilot-watch.log"


def _service_ids(root: Path) -> tuple[str, str]:
    default_home = (Path.home() / ".thirdeye").resolve()
    resolved = Path(root).expanduser().resolve()
    if resolved == default_home:
        return SERVICE_BASE_NAME, SERVICE_BASE_LABEL
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    return f"{SERVICE_BASE_NAME}-{digest}", f"{SERVICE_BASE_LABEL}.{digest}"


def copilot_watch_lock_path(config: Config) -> Path:
    return config.root / "state" / LOCK_FILENAME


def copilot_watch_pid_path(config: Config) -> Path:
    return config.root / "state" / PID_FILENAME


def copilot_watch_log_path(config: Config) -> Path:
    return config.root / "logs" / LOG_FILENAME


def _read_pid_file(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        pid = int(fsops.read_text(path, encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def build_copilot_watch_spec(
    config: Config,
    *,
    interval: float = DEFAULT_COPILOT_WATCH_INTERVAL_S,
    source_home: Path | None = None,
    otel_file: Path | None = None,
) -> ServiceSpec:
    """Build the OS-neutral :class:`ServiceSpec` for the Copilot background watcher."""

    name, label = _service_ids(config.root)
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

    argv = compat_service.resolve_thirdeye_argv(*subargs)
    env = compat_service.build_service_env(config.root, argv[0])
    if source_home is None:
        copilot_home = os.environ.get("COPILOT_HOME", "").strip()
        if copilot_home:
            env["COPILOT_HOME"] = copilot_home
    if otel_file is None:
        for env_key in ("COPILOT_OTEL_FILE_PATH", "COPILOT_OTEL_FILE_EXPORTER_PATH"):
            val = os.environ.get(env_key, "").strip()
            if val:
                env[env_key] = val
    return ServiceSpec(
        name=name,
        label=label,
        description="thirdeye GitHub Copilot (CLI & VS Code) background watcher",
        argv=argv,
        env=env,
        log_path=copilot_watch_log_path(config),
        state_dir=config.root / "state",
    )


def _augment_status_with_pid(config: Config, status: ServiceStatus) -> ServiceStatus:
    if status.pid is not None:
        return status
    live_pid = _read_pid_file(copilot_watch_pid_path(config))
    if live_pid is not None and proc.pid_alive(live_pid):
        return replace(status, pid=live_pid, running=True)
    return status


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
    status = compat_service.install_service(spec)
    return _augment_status_with_pid(config, status)


def uninstall_copilot_watch_service(config: Config) -> None:
    """Stop and remove the Copilot background watcher service."""

    spec = build_copilot_watch_spec(config)
    compat_service.uninstall_service(spec)
    pid_path = copilot_watch_pid_path(config)
    pid = _read_pid_file(pid_path)
    if pid is None or not proc.pid_alive(pid):
        fsops.unlink(pid_path, missing_ok=True)


def copilot_watch_service_status(config: Config) -> ServiceStatus:
    """Return combined OS-service and PID-file status for the Copilot watcher."""

    spec = build_copilot_watch_spec(config)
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
def acquire_copilot_watch_lock(config: Config) -> Iterator[None]:
    """Ensure only one ``copilot watch --service`` runs per ``THIRDEYE_HOME``."""

    lock_path = copilot_watch_lock_path(config)
    pid_path = copilot_watch_pid_path(config)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    my_pid = os.getpid()
    with locked(lock_path, mode=LockMode.EXCLUSIVE, timeout=0.0):
        _write_pid_file(pid_path, my_pid)
        try:
            yield
        finally:
            if _read_pid_file(pid_path) == my_pid:
                fsops.unlink(pid_path, missing_ok=True)
