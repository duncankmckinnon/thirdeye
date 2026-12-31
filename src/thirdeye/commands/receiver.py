"""``thirdeye receiver``: run the local OTLP trace receiver, or manage its service."""

from __future__ import annotations

import subprocess
import time

import click

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.config import Config, ReceiverSettings, UnreadableConfig
from thirdeye.platforms.otlp import service

_SERVICE_ERRORS = (ServiceError, ValueError, OSError, subprocess.SubprocessError)

# A service process told to stop may take a moment to exit.
_STOP_WAIT_S = 5.0
_STOP_POLL_S = 0.2

_port_option = click.option(
    "--port",
    type=click.IntRange(1, 65535),
    help="Port to listen on. Defaults to the last one used, at first 4318.",
)


def _check_port(port: int) -> None:
    try:
        service.check_port_free(port)
    except service.PortInUse:
        raise click.ClickException(
            f"Port {port} is already in use. Choose another with --port, "
            "and point your agent at that port."
        ) from None


def _save_port(config: Config, port: int) -> None:
    try:
        config.write_receiver_settings(ReceiverSettings(port=port))
    except UnreadableConfig:
        click.echo("Could not save the port: config.yaml is not readable.")


def _runs_in_terminal(status: ServiceStatus) -> bool:
    """A receiver is running that no installed service accounts for."""
    return status.running and not status.installed


def _warn_env_only(config: Config) -> None:
    names = config.env_only_destinations()
    if names:
        click.echo(
            f"Not exported to {', '.join(names)}: set only in this shell's environment. "
            "Save it with thirdeye logfire enable or thirdeye otel enable."
        )


def _echo_agent_setup(port: int) -> None:
    click.echo("Point an agent at it with:")
    click.echo(f"  OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:{port}")
    click.echo("  OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf")


@click.group(name="receiver", help="Receive OpenTelemetry traces from SDK agents as sessions.")
def receiver_group() -> None:
    pass


@receiver_group.command(name="run", help="Run the receiver in the foreground.")
@_port_option
# Set in the background service's command line. Its port was saved by `start`.
@click.option("--service", "as_service", is_flag=True, hidden=True)
def run_cmd(port: int | None, as_service: bool) -> None:
    config = Config.load()
    port = port or config.receiver.port
    try:
        # Two receivers on one store could each write the same turn.
        with service.acquire_receiver_instance_lock(config):
            _check_port(port)
            if not as_service:
                _save_port(config, port)
            _warn_env_only(config)
            service.run_receiver(config, port=port)
    except LockTimeout:
        raise click.ClickException(
            "The receiver is already running. Stop it with: thirdeye receiver stop "
            "(or Ctrl-C if it runs in a terminal)."
        ) from None
    except OSError as exc:
        raise click.ClickException(str(exc)) from exc


@receiver_group.command(name="start", help="Run the receiver as a background service.")
@_port_option
def start_cmd(port: int | None) -> None:
    config = Config.load()
    port = port or config.receiver.port
    try:
        current = service.receiver_service_status(config)
        # A new service would exit at once on the lock the terminal one holds.
        if _runs_in_terminal(current):
            raise click.ClickException(
                "The receiver is already running in a terminal. Stop it there with Ctrl-C, "
                "then run: thirdeye receiver start"
            )
        replacing = current.installed and current.running
        # A running service holds its own port, so only another port is checked.
        if not (replacing and port == config.receiver.port):
            _check_port(port)
        if replacing:
            service.uninstall_receiver_service(config)
        status = service.install_receiver_service(config, port=port)
        _save_port(config, port)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"receiver: started on http://127.0.0.1:{port}")
    if status.detail:
        click.echo(status.detail)
    _echo_agent_setup(port)
    _warn_env_only(config)


@receiver_group.command(name="stop", help="Stop and remove the background service.")
def stop_cmd() -> None:
    config = Config.load()
    try:
        service.uninstall_receiver_service(config)
        deadline = time.monotonic() + _STOP_WAIT_S
        status = service.receiver_service_status(config)
        while _runs_in_terminal(status) and time.monotonic() < deadline:
            time.sleep(_STOP_POLL_S)
            status = service.receiver_service_status(config)
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    if _runs_in_terminal(status):
        click.echo("A receiver is still running in a terminal. Stop it there with Ctrl-C.")
    else:
        click.echo("receiver: service stopped and removed")


@receiver_group.command(name="status", help="Show whether the receiver is running.")
def status_cmd() -> None:
    # Imports the web stack, which no other command should have to load.
    from thirdeye.platforms.otlp.app import read_stats

    config = Config.load()
    try:
        running = service.receiver_service_status(config).running
    except _SERVICE_ERRORS as exc:
        raise click.ClickException(str(exc)) from exc
    if running:
        port = config.receiver.port
        stats = read_stats(config)
        click.echo(f"receiver: running on http://127.0.0.1:{port}")
        click.echo(f"received: {stats['spans']} spans in {stats['requests']} requests")
        if stats["dropped_own"] > 0:
            click.echo(f"ignored: {stats['dropped_own']} spans from thirdeye's own export")
        _echo_agent_setup(port)
    else:
        click.echo("receiver: not running. Start it with: thirdeye receiver start")
    _warn_env_only(config)
