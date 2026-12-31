"""The receiver as a background service: port check, spec, lifecycle and instance lock.

The web stack is imported only by :func:`run_receiver`, so that managing the
service does not load it.
"""

from __future__ import annotations

import contextlib
import socket
from collections.abc import Iterator

from thirdeye._compat import IS_WINDOWS
from thirdeye._compat import service as compat_service
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.config import Config

SERVICE_BASE_NAME = "thirdeye-receiver"
SERVICE_BASE_LABEL = "io.thirdeye.receiver"
LOCK_FILENAME = "receiver.lock"
PID_FILENAME = "receiver.pid"
LOG_FILENAME = "receiver.log"

_HOST = "127.0.0.1"
_CONNECT_TIMEOUT_S = 0.5


class PortInUse(Exception):
    """The receiver's port cannot be bound."""


def check_port_free(port: int) -> None:
    """Raise :class:`PortInUse` unless the receiver could listen on ``port`` now."""
    # A listener on every address (a local collector) does not always stop a
    # bind to loopback, but it does answer a connection.
    with socket.socket() as client:
        client.settimeout(_CONNECT_TIMEOUT_S)
        if client.connect_ex((_HOST, port)) == 0:
            raise PortInUse(port)
    with socket.socket() as server:
        # As the server binds, so connections a stopped receiver left closing
        # do not count. On Windows the option would allow taking a used port.
        if not IS_WINDOWS:
            server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind((_HOST, port))
        except OSError as exc:
            raise PortInUse(port) from exc


def _watcher(config: Config) -> compat_service.Watcher:
    return compat_service.Watcher(
        root=config.root,
        base_name=SERVICE_BASE_NAME,
        base_label=SERVICE_BASE_LABEL,
        description="thirdeye OTLP trace receiver",
        lock_filename=LOCK_FILENAME,
        pid_filename=PID_FILENAME,
        log_filename=LOG_FILENAME,
    )


def build_receiver_spec(config: Config, *, port: int) -> ServiceSpec:
    """Describe the service that runs ``thirdeye receiver run`` on ``port``."""
    return _watcher(config).build_spec("receiver", "run", "--service", "--port", str(port))


def install_receiver_service(config: Config, *, port: int) -> ServiceStatus:
    return _watcher(config).install(build_receiver_spec(config, port=port))


def uninstall_receiver_service(config: Config) -> None:
    _watcher(config).uninstall(build_receiver_spec(config, port=config.receiver.port))


def receiver_service_status(config: Config) -> ServiceStatus:
    """OS service status, completed from the PID file of any running receiver."""
    return _watcher(config).status(build_receiver_spec(config, port=config.receiver.port))


@contextlib.contextmanager
def acquire_receiver_instance_lock(config: Config) -> Iterator[None]:
    """Ensure only one receiver writes to ``THIRDEYE_HOME``; raises ``LockTimeout``."""
    with _watcher(config).instance_lock():
        yield


def run_receiver(config: Config, *, port: int) -> None:
    """Serve the receiver on loopback until the process is stopped."""
    import uvicorn

    from .app import create_receiver_app

    uvicorn.run(
        create_receiver_app(config),
        host=_HOST,
        port=port,
        log_level="warning",
        access_log=False,
    )
