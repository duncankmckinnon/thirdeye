"""Tests for cross-platform OS background service helpers in thirdeye._compat.service."""

from __future__ import annotations

import json
import plistlib
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from thirdeye._compat import service as svc_mod
from thirdeye._compat.service import (
    ServiceError,
    ServiceSpec,
    build_service_env,
    install_service,
    resolve_thirdeye_argv,
    service_status,
    uninstall_service,
)


def _sample_spec(tmp_path: Path) -> ServiceSpec:
    root = tmp_path / "te_home"
    return ServiceSpec(
        name="thirdeye-cloud-watch",
        label="io.thirdeye.cloud-watch",
        description="thirdeye cloud watcher",
        argv=("/usr/local/bin/thirdeye", "grok", "watch", "--service", "--interval", "15.0"),
        env={"THIRDEYE_HOME": str(root), "PATH": "/usr/local/bin:/usr/bin:/bin"},
        log_path=root / "logs" / "cloud-watch.log",
        state_dir=root / "state",
    )


def test_build_service_env_does_not_leak_secrets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "pylf_secret")
    monkeypatch.setenv("THIRDEYE_CURSOR_API_KEY", "crsr_secret")
    monkeypatch.setenv("THIRDEYE_GROK_CLOUD_API_KEY", "grok_secret")

    env = build_service_env(tmp_path / "home", "/opt/bin/thirdeye")
    assert env["THIRDEYE_HOME"] == str(tmp_path / "home")
    assert set(env.keys()) <= {"THIRDEYE_HOME", "PATH"}
    serialized = json.dumps(env)
    assert "pylf_secret" not in serialized
    assert "crsr_secret" not in serialized
    assert "grok_secret" not in serialized


def test_resolve_thirdeye_argv_preserves_shim_without_resolving_symlink(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(svc_mod.shutil, "which", lambda name: "/Users/me/.local/bin/thirdeye")
    argv = resolve_thirdeye_argv("grok", "watch", "--service")
    assert argv[0].replace("\\", "/").endswith("/Users/me/.local/bin/thirdeye")
    assert argv[1:] == ("grok", "watch", "--service")

    monkeypatch.setattr(svc_mod.shutil, "which", lambda name: None)
    monkeypatch.setattr(Path, "is_file", lambda self: False)
    fallback = resolve_thirdeye_argv("grok", "watch")
    assert fallback == (sys.executable, "-m", "thirdeye", "grok", "watch")


def test_launchd_install_status_and_uninstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _sample_spec(tmp_path)
    calls: list[list[str]] = []

    def _fake_run(argv: list[str], *, timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if argv[:2] == ["launchctl", "print"]:
            return subprocess.CompletedProcess(
                argv, 0, stdout="\tstate = running\n\tpid = 4242\n", stderr=""
            )
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(svc_mod, "_run_cmd", _fake_run)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: False)

    # Uninstalled status short-circuits with zero launchctl calls.
    initial = service_status(spec, backend="launchd")
    assert initial.installed is False
    assert initial.running is False
    assert calls == []

    installed = install_service(spec, backend="launchd")
    assert installed.backend == "launchd"
    assert installed.installed is True
    assert installed.running is True
    assert installed.pid == 4242
    assert installed.unit_path is not None and installed.unit_path.is_file()

    plist = plistlib.loads(installed.unit_path.read_bytes())
    assert plist["Label"] == spec.label
    assert plist["ProgramArguments"] == list(spec.argv)
    assert plist["KeepAlive"] is True
    assert plist["RunAtLoad"] is True
    assert plist["ThrottleInterval"] == 10
    assert plist["EnvironmentVariables"]["THIRDEYE_HOME"] == str(tmp_path / "te_home")

    assert any(cmd[:2] == ["launchctl", "bootstrap"] for cmd in calls)

    uninstall_service(spec, backend="launchd")
    assert not installed.unit_path.exists()
    assert any(cmd[:2] == ["launchctl", "bootout"] for cmd in calls)


def test_launchd_bootstrap_failure_raises_service_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _sample_spec(tmp_path)

    def _fail_run(argv: list[str], *, timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
        if argv[:2] in (["launchctl", "bootstrap"], ["launchctl", "load"]):
            return subprocess.CompletedProcess(argv, 1, stdout="", stderr="permission denied")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(svc_mod, "_run_cmd", _fail_run)
    with pytest.raises(ServiceError, match="bootstrap launchd service"):
        install_service(spec, backend="launchd")


def test_systemd_install_status_and_uninstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _sample_spec(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(svc_mod.shutil, "which", lambda name: "/usr/bin/systemctl")
    calls: list[list[str]] = []

    def _fake_run(argv: list[str], *, timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if argv[:3] == ["systemctl", "--user", "show"]:
            return subprocess.CompletedProcess(argv, 0, stdout="active\n7373\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(svc_mod, "_run_cmd", _fake_run)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: False)

    assert service_status(spec, backend="systemd").installed is False
    assert calls == []

    installed = install_service(spec, backend="systemd")
    assert installed.backend == "systemd"
    assert installed.installed is True
    assert installed.running is True
    assert installed.pid == 7373
    assert installed.unit_path == tmp_path / "xdg" / "systemd" / "user" / f"{spec.name}.service"
    unit_text = installed.unit_path.read_text(encoding="utf-8")
    assert "ExecStart=/usr/local/bin/thirdeye grok watch --service --interval 15.0" in unit_text
    assert 'Environment="THIRDEYE_HOME=' in unit_text
    assert "Restart=on-failure" in unit_text
    assert ["systemctl", "--user", "daemon-reload"] in calls
    assert ["systemctl", "--user", "enable", "--now", f"{spec.name}.service"] in calls

    uninstall_service(spec, backend="systemd")
    assert not installed.unit_path.exists()
    assert ["systemctl", "--user", "disable", "--now", f"{spec.name}.service"] in calls


def test_systemd_falls_back_to_detached_when_unavailable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _sample_spec(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(svc_mod.shutil, "which", lambda name: None)

    spawned: list[list[str]] = []
    terminated: list[int] = []
    alive = {"9191": True}

    def _fake_spawn(argv: list[str], **kwargs: object) -> SimpleNamespace:
        spawned.append(argv)
        return SimpleNamespace(pid=9191)

    monkeypatch.setattr(svc_mod.proc, "spawn_detached", _fake_spawn)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: alive.get(str(pid), False))
    monkeypatch.setattr(
        svc_mod.proc,
        "terminate_pid",
        lambda pid: terminated.append(pid) or alive.pop(str(pid), None) is not None,
    )

    installed = install_service(spec, backend="systemd")
    assert installed.backend == "detached"
    assert installed.installed is True
    assert installed.running is True
    assert installed.pid == 9191
    assert "systemd --user unavailable" in installed.detail
    assert spawned == [list(spec.argv)]

    st = service_status(spec, backend="systemd")
    assert st.backend == "detached"
    assert st.installed is True
    assert st.running is True
    assert st.pid == 9191

    uninstall_service(spec, backend="systemd")
    assert terminated == [9191]
    assert service_status(spec, backend="systemd").installed is False


def test_schtasks_install_status_and_uninstall(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    spec = _sample_spec(tmp_path)
    calls: list[list[str]] = []

    def _fake_run(argv: list[str], *, timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
        calls.append(argv)
        if argv[:2] == ["schtasks", "/Query"]:
            return subprocess.CompletedProcess(argv, 0, stdout="Status:       Running\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(svc_mod, "_run_cmd", _fake_run)
    monkeypatch.setattr(svc_mod.proc, "pid_alive", lambda pid: False)

    assert service_status(spec, backend="schtasks").installed is False
    assert calls == []

    installed = install_service(spec, backend="schtasks")
    assert installed.backend == "schtasks"
    assert installed.installed is True
    assert installed.running is True
    assert installed.unit_path is not None and installed.unit_path.is_file()
    raw_bytes = installed.unit_path.read_bytes()
    assert b"\r\n" in raw_bytes
    assert b'@echo off\r\nset "THIRDEYE_HOME=' in raw_bytes

    assert any(cmd[:2] == ["schtasks", "/Create"] for cmd in calls)
    assert any(cmd[:2] == ["schtasks", "/Run"] for cmd in calls)

    uninstall_service(spec, backend="schtasks")
    assert not installed.unit_path.exists()
    assert any(cmd[:2] == ["schtasks", "/Delete"] for cmd in calls)


def test_vscode_user_settings_path_platforms(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr(svc_mod.sys, "platform", "darwin")
    assert svc_mod.vscode_user_settings_path() == (
        tmp_path / "home" / "Library" / "Application Support" / "Code" / "User" / "settings.json"
    )

    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setattr(svc_mod.sys, "platform", "win32")
    assert svc_mod.vscode_user_settings_path() == (
        tmp_path / "appdata" / "Code" / "User" / "settings.json"
    )

    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    monkeypatch.setattr(svc_mod.sys, "platform", "linux")
    assert svc_mod.vscode_user_settings_path("Code - Insiders") == (
        tmp_path / "xdg" / "Code - Insiders" / "User" / "settings.json"
    )
