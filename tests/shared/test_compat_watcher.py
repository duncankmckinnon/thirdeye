"""Tests for the shared background watcher in thirdeye._compat.service."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from pathlib import Path

import pytest

from thirdeye._compat import service as svc_mod
from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceSpec, ServiceStatus, Watcher


def _watcher(root: Path, stem: str = "demo-watch") -> Watcher:
    return Watcher(
        root=root,
        base_name=f"thirdeye-{stem}",
        base_label=f"io.thirdeye.{stem}",
        description="thirdeye demo watcher",
        lock_filename=f"{stem}.lock",
        pid_filename=f"{stem}.pid",
        log_filename=f"{stem}.log",
    )


@pytest.fixture
def watcher(tmp_path: Path) -> Watcher:
    return _watcher(tmp_path / "home")


def _write_pid(watcher: Watcher, text: str) -> None:
    watcher.pid_path.parent.mkdir(parents=True, exist_ok=True)
    watcher.pid_path.write_text(text, encoding="utf-8")


def _fake_services(
    monkeypatch: pytest.MonkeyPatch, *, pid: int | None = None
) -> list[tuple[str, ServiceSpec]]:
    """Replace the OS service layer; returns the calls made to it."""
    calls: list[tuple[str, ServiceSpec]] = []

    def fake(action: str) -> Callable[[ServiceSpec], ServiceStatus]:
        def call(spec: ServiceSpec) -> ServiceStatus:
            calls.append((action, spec))
            return ServiceStatus(
                backend="systemd", installed=True, running=pid is not None, pid=pid
            )

        return call

    for action in ("install_service", "uninstall_service", "service_status"):
        monkeypatch.setattr(svc_mod, action, fake(action))
    return calls


def test_paths(watcher: Watcher) -> None:
    assert watcher.lock_path == watcher.root / "state" / "demo-watch.lock"
    assert watcher.pid_path == watcher.root / "state" / "demo-watch.pid"
    assert watcher.log_path == watcher.root / "logs" / "demo-watch.log"


def test_service_ids_are_per_home(watcher: Watcher) -> None:
    digest = hashlib.sha256(str(watcher.root.resolve()).encode("utf-8")).hexdigest()[:8]
    assert watcher.service_ids() == (
        f"thirdeye-demo-watch-{digest}",
        f"io.thirdeye.demo-watch.{digest}",
    )
    default = _watcher(Path.home() / ".thirdeye")
    assert default.service_ids() == ("thirdeye-demo-watch", "io.thirdeye.demo-watch")


def test_build_spec(watcher: Watcher, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(svc_mod, "resolve_thirdeye_argv", lambda *args: ("/bin/thirdeye", *args))

    spec = watcher.build_spec("demo", "watch", extra_env={"DEMO_HOME": "/demo"})

    assert (spec.name, spec.label) == watcher.service_ids()
    assert spec.description == "thirdeye demo watcher"
    assert spec.argv == ("/bin/thirdeye", "demo", "watch")
    base_env = svc_mod.build_service_env(watcher.root, "/bin/thirdeye")
    assert spec.env == {**base_env, "DEMO_HOME": "/demo"}
    assert spec.log_path == watcher.log_path
    assert spec.state_dir == watcher.root / "state"
    assert watcher.build_spec("demo").env == base_env


@pytest.mark.parametrize(
    ("method", "action"), [("install", "install_service"), ("status", "service_status")]
)
def test_status_is_completed_from_pid_file(
    watcher: Watcher, monkeypatch: pytest.MonkeyPatch, method: str, action: str
) -> None:
    calls = _fake_services(monkeypatch)
    spec = watcher.build_spec("demo")
    run = getattr(watcher, method)

    assert run(spec).pid is None
    assert calls == [(action, spec)]

    _write_pid(watcher, "4242\n")
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: False)
    assert (run(spec).pid, run(spec).running) == (None, False)

    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: pid == 4242)
    assert (run(spec).pid, run(spec).running) == (4242, True)


def test_status_keeps_the_service_pid(watcher: Watcher, monkeypatch: pytest.MonkeyPatch) -> None:
    _fake_services(monkeypatch, pid=7)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: True)
    _write_pid(watcher, "4242\n")
    assert watcher.status(watcher.build_spec("demo")).pid == 7


@pytest.mark.parametrize("text", ["", "not a pid", "0", "-5"])
def test_invalid_pid_file_is_ignored_and_removed(
    watcher: Watcher, monkeypatch: pytest.MonkeyPatch, text: str
) -> None:
    _fake_services(monkeypatch)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: True)
    _write_pid(watcher, text)
    spec = watcher.build_spec("demo")
    assert watcher.status(spec).pid is None
    watcher.uninstall(spec)
    assert not watcher.pid_path.exists()


@pytest.mark.parametrize("alive", [True, False])
def test_uninstall_keeps_pid_file_of_a_running_process(
    watcher: Watcher, monkeypatch: pytest.MonkeyPatch, alive: bool
) -> None:
    calls = _fake_services(monkeypatch)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: alive)
    _write_pid(watcher, "4242\n")
    spec = watcher.build_spec("demo")
    watcher.uninstall(spec)
    assert calls == [("uninstall_service", spec)]
    assert watcher.pid_path.exists() is alive


def test_instance_lock_is_exclusive_and_publishes_pid(watcher: Watcher) -> None:
    with watcher.instance_lock():
        assert watcher.pid_path.read_bytes() == f"{os.getpid()}\n".encode()
        with pytest.raises(LockTimeout), watcher.instance_lock():
            pytest.fail("second watcher got the lock")
        assert watcher.pid_path.exists()
        with _watcher(watcher.root, "other-watch").instance_lock():
            pass
    assert not watcher.pid_path.exists()

    with pytest.raises(RuntimeError), watcher.instance_lock():
        raise RuntimeError
    assert not watcher.pid_path.exists()


def test_instance_lock_leaves_another_process_pid(watcher: Watcher) -> None:
    with watcher.instance_lock():
        _write_pid(watcher, "4242\n")
    assert watcher.pid_path.read_text(encoding="utf-8") == "4242\n"
