from __future__ import annotations

import hashlib
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from thirdeye._compat import proc
from thirdeye._compat import service as compat_service
from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.config import Config
from thirdeye.platforms.claude import cloud_service
from thirdeye.platforms.claude.cloud_records import Fetched
from thirdeye.platforms.claude.cloud_service import (
    DEFAULT_INTERVAL_S,
    build_watch_spec,
    install_watch_service,
    uninstall_watch_service,
    watch,
    watch_service_status,
)
from thirdeye.platforms.claude.cloud_sync import SyncResult
from thirdeye.platforms.cursor.cloud import service as cursor_service


class FakeTransport:
    def __init__(self, *errors: BaseException | None) -> None:
        self.errors = list(errors)
        self.owners: list[str | None] = []

    def fetch(
        self,
        *,
        after: datetime,
        before: datetime | None = None,
        owner: str | None = None,
        limit: int = 10_000,
    ) -> list[Fetched]:
        error = self.errors.pop(0) if self.errors else None
        if error is not None or before is None:  # the last fetch of a pass
            self.owners.append(owner)
        if error is not None:
            raise error
        return []


class RecordingEvent(threading.Event):
    """A stop event whose waits are recorded and never sleep."""

    def __init__(self, *, stop_after: int = 1) -> None:
        super().__init__()
        self.waits: list[float | None] = []
        self.stop_after = stop_after

    def wait(self, timeout: float | None = None) -> bool:
        self.waits.append(timeout)
        if len(self.waits) >= self.stop_after:
            self.set()
        return self.is_set()


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config(root=tmp_path / "home")


@pytest.fixture
def services(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, ServiceSpec]]:
    """Replace the OS service layer; returns the calls made to it."""
    calls: list[tuple[str, ServiceSpec]] = []

    def fake(action: str, installed: bool) -> Any:
        def call(spec: ServiceSpec, *, backend: str | None = None) -> ServiceStatus:
            calls.append((action, spec))
            return ServiceStatus(backend="systemd", installed=installed, running=False)

        return call

    monkeypatch.setattr(compat_service, "install_service", fake("install", True))
    monkeypatch.setattr(compat_service, "uninstall_service", fake("uninstall", False))
    monkeypatch.setattr(compat_service, "service_status", fake("status", True))
    return calls


def _save_read_token(config: Config) -> None:
    config.root.mkdir(parents=True, exist_ok=True)
    config.config_file.write_text("logfire:\n  read_token: test-read-token\n", encoding="utf-8")


def test_spec_argv_and_owner(config: Config) -> None:
    spec = build_watch_spec(config, interval=45, owner="dm")
    assert list(spec.argv[-8:]) == [
        "cloud",
        "watch",
        "--claude",
        "--service",
        "--interval",
        "45",
        "--owner",
        "dm",
    ]
    assert "--owner" not in build_watch_spec(config).argv


def test_spec_names_log_and_environment(config: Config) -> None:
    spec = build_watch_spec(config)
    digest = hashlib.sha256(str(config.root.resolve()).encode("utf-8")).hexdigest()[:8]
    assert spec.name == f"thirdeye-claude-cloud-watch-{digest}"
    assert spec.label == f"io.thirdeye.claude-cloud-watch.{digest}"
    assert spec.log_path == config.root / "logs" / "claude-cloud-watch.log"
    assert spec.state_dir == config.root / "state"
    assert spec.env["THIRDEYE_HOME"] == str(config.root)
    assert spec.argv[-1] == str(DEFAULT_INTERVAL_S) == "30.0"


def test_spec_for_default_home_has_no_digest() -> None:
    spec = build_watch_spec(Config(root=Path.home() / ".thirdeye"))
    assert spec.name == "thirdeye-claude-cloud-watch"
    assert spec.label == "io.thirdeye.claude-cloud-watch"


def test_install_requires_persisted_read_token(
    config: Config, services: list[tuple[str, ServiceSpec]], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A token in the environment does not reach the service, so it does not count.
    monkeypatch.setenv("THIRDEYE_LOGFIRE_READ_TOKEN", "test-env-token")
    with pytest.raises(ValueError, match="A Logfire read token must be saved"):
        install_watch_service(config)
    assert services == []


def test_install_uninstall_and_status(
    config: Config, services: list[tuple[str, ServiceSpec]]
) -> None:
    _save_read_token(config)

    assert install_watch_service(config, interval=45, owner="dm").installed
    assert services[-1][0] == "install"
    assert services[-1][1] == build_watch_spec(config, interval=45, owner="dm")

    assert watch_service_status(config).pid is None
    pid_path = config.root / "state" / "claude-cloud-watch.pid"
    pid_path.parent.mkdir(parents=True, exist_ok=True)
    pid_path.write_text(f"{os.getpid()}\n", encoding="utf-8")
    status = watch_service_status(config)
    assert (status.pid, status.running) == (os.getpid(), True)

    # A live process keeps its pid file through uninstall.
    uninstall_watch_service(config)
    assert services[-1][0] == "uninstall"
    assert pid_path.exists()


def test_uninstall_removes_stale_pid_file(
    config: Config, services: list[tuple[str, ServiceSpec]], monkeypatch: pytest.MonkeyPatch
) -> None:
    pid_path = config.root / "state" / "claude-cloud-watch.pid"
    pid_path.parent.mkdir(parents=True)
    pid_path.write_text("123\n", encoding="utf-8")
    monkeypatch.setattr(proc, "pid_alive", lambda pid: False)

    assert not watch_service_status(config).running
    uninstall_watch_service(config)
    assert not pid_path.exists()


def test_watch_survives_failed_pass_and_stops(config: Config) -> None:
    transport = FakeTransport(RuntimeError("boom"))
    stop = RecordingEvent(stop_after=100)
    seen: list[SyncResult | Exception] = []

    def on_pass(outcome: SyncResult | Exception) -> None:
        seen.append(outcome)
        if len(seen) == 3:
            stop.set()

    watch(config, transport, owner="dm", stop_event=stop, on_pass=on_pass)

    assert [type(outcome) for outcome in seen] == [RuntimeError, SyncResult, SyncResult]
    assert transport.owners == ["dm"] * 3
    assert stop.waits == [DEFAULT_INTERVAL_S] * 3


def test_watch_survives_a_pass_that_cannot_take_the_sync_lock(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def locked_out(*args: Any, **kwargs: Any) -> SyncResult:
        raise LockTimeout("busy")

    monkeypatch.setattr(cloud_service, "sync_once", locked_out)
    seen: list[SyncResult | Exception] = []

    watch(config, FakeTransport(), stop_event=RecordingEvent(stop_after=2), on_pass=seen.append)

    assert [type(outcome) for outcome in seen] == [LockTimeout, LockTimeout]


@pytest.mark.parametrize(
    ("interval", "waited"),
    [
        (0.0, 5.0),
        (4.9, 5.0),
        (7.0, 7.0),
        (1e300, threading.TIMEOUT_MAX),
        (float("nan"), DEFAULT_INTERVAL_S),
        (float("inf"), DEFAULT_INTERVAL_S),
        (float("-inf"), DEFAULT_INTERVAL_S),
    ],
)
def test_watch_waits_a_usable_interval(config: Config, interval: float, waited: float) -> None:
    stop = RecordingEvent()
    watch(config, FakeTransport(), interval=interval, stop_event=stop)
    assert stop.waits == [waited]


def test_watch_ends_on_keyboard_interrupt(config: Config) -> None:
    seen: list[SyncResult | Exception] = []
    watch(config, FakeTransport(KeyboardInterrupt()), on_pass=seen.append)
    assert seen == []
    assert not (config.root / "state" / "claude-cloud-watch.pid").exists()


def test_second_watch_instance_is_refused(config: Config) -> None:
    transport = FakeTransport()
    pid_path = config.root / "state" / "claude-cloud-watch.pid"
    stop = RecordingEvent()

    def on_pass(outcome: SyncResult | Exception) -> None:
        assert pid_path.read_text(encoding="utf-8") == f"{os.getpid()}\n"
        with pytest.raises(LockTimeout):
            watch(config, transport, stop_event=RecordingEvent())
        # The Cursor watcher holds its own lock, so both can run at once.
        with cursor_service.acquire_watch_instance_lock(config):
            pass
        assert pid_path.exists()

    watch(config, transport, stop_event=stop, on_pass=on_pass)

    assert len(transport.owners) == 1
    assert stop.waits, "on_pass assertions must have run to completion"
    assert not pid_path.exists()
