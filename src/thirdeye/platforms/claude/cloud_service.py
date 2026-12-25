"""Watch loop and background service that replay cloud sessions on an interval."""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import tempfile
import threading
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path

from thirdeye._compat import fsops, proc
from thirdeye._compat import service as compat_service
from thirdeye._compat.locking import LockMode, locked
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


def _service_ids(root: Path) -> tuple[str, str]:
    default_home = (Path.home() / ".thirdeye").resolve()
    resolved = Path(root).expanduser().resolve()
    if resolved == default_home:
        return SERVICE_BASE_NAME, SERVICE_BASE_LABEL
    digest = hashlib.sha256(str(resolved).encode("utf-8")).hexdigest()[:8]
    return f"{SERVICE_BASE_NAME}-{digest}", f"{SERVICE_BASE_LABEL}.{digest}"


def _pid_path(config: Config) -> Path:
    return config.root / "state" / PID_FILENAME


def _read_pid_file(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        pid = int(fsops.read_text(path, encoding="utf-8").strip())
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def build_watch_spec(
    config: Config, *, interval: float = DEFAULT_INTERVAL_S, owner: str | None = None
) -> ServiceSpec:
    """Build the OS-neutral :class:`ServiceSpec` for the watcher."""
    name, label = _service_ids(config.root)
    subargs = ["claude", "cloud", "watch", "--service", "--interval", str(interval)]
    if owner:
        subargs += ["--owner", owner]

    argv = compat_service.resolve_thirdeye_argv(*subargs)
    return ServiceSpec(
        name=name,
        label=label,
        description="thirdeye Claude Code cloud session background watcher",
        argv=argv,
        env=compat_service.build_service_env(config.root, argv[0]),
        log_path=config.root / "logs" / LOG_FILENAME,
        state_dir=config.root / "state",
    )


def install_watch_service(
    config: Config, *, interval: float = DEFAULT_INTERVAL_S, owner: str | None = None
) -> ServiceStatus:
    """Install and start the background watcher.

    The service gets no secrets in its environment, so the read token it needs
    must already be in ``config.yaml``.
    """
    if not config.persisted_logfire_settings().read_token:
        raise ValueError("A Logfire read token must be saved before enabling the watcher.")
    spec = build_watch_spec(config, interval=interval, owner=owner)
    return _augment_status_with_pid(config, compat_service.install_service(spec))


def uninstall_watch_service(config: Config) -> None:
    """Stop and remove the background watcher."""
    compat_service.uninstall_service(build_watch_spec(config))
    pid_path = _pid_path(config)
    pid = _read_pid_file(pid_path)
    if pid is None or not proc.pid_alive(pid):
        fsops.unlink(pid_path, missing_ok=True)


def _augment_status_with_pid(config: Config, status: ServiceStatus) -> ServiceStatus:
    if status.pid is not None:
        return status
    live_pid = _read_pid_file(_pid_path(config))
    if live_pid is not None and proc.pid_alive(live_pid):
        return replace(status, pid=live_pid, running=True)
    return status


def watch_service_status(config: Config) -> ServiceStatus:
    """Return combined OS-service and PID-file status for the watcher."""
    status = compat_service.service_status(build_watch_spec(config))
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
def _acquire_watch_instance_lock(config: Config) -> Iterator[None]:
    """Ensure only one watcher runs per ``THIRDEYE_HOME``; a second gets ``LockTimeout``."""
    pid_path = _pid_path(config)
    my_pid = os.getpid()
    with locked(config.root / "state" / LOCK_FILENAME, mode=LockMode.EXCLUSIVE, timeout=0.0):
        _write_pid_file(pid_path, my_pid)
        try:
            yield
        finally:
            if _read_pid_file(pid_path) == my_pid:
                fsops.unlink(pid_path, missing_ok=True)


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
    with _acquire_watch_instance_lock(config):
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
