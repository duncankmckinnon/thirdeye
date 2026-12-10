"""Hermetic tests for Copilot background watcher service, watch extensions, and CLI."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceSpec, ServiceStatus
from thirdeye.cli import main
from thirdeye.config import Config
from thirdeye.platforms.copilot import service as copilot_service
from thirdeye.platforms.copilot import watch as watch_mod


def test_build_copilot_watch_spec_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config.load()
    installed_specs: list[ServiceSpec] = []
    uninstalled_specs: list[ServiceSpec] = []

    monkeypatch.setattr(
        copilot_service.compat_service,
        "install_service",
        lambda spec: (
            installed_specs.append(spec),
            ServiceStatus(
                backend="launchd",
                installed=True,
                running=True,
                pid=4242,
                unit_path=tmp_path / "unit.plist",
                log_path=spec.log_path,
            ),
        )[1],
    )
    monkeypatch.setattr(
        copilot_service.compat_service,
        "service_status",
        lambda spec: ServiceStatus(
            backend="launchd",
            installed=bool(installed_specs),
            running=bool(installed_specs),
            pid=4242 if installed_specs else None,
            unit_path=tmp_path / "unit.plist",
            log_path=spec.log_path,
        ),
    )
    monkeypatch.setattr(
        copilot_service.compat_service,
        "uninstall_service",
        lambda spec: uninstalled_specs.append(spec),
    )

    spec = copilot_service.build_copilot_watch_spec(config, interval=3.0)
    assert "copilot" in spec.argv and "watch" in spec.argv and "--service" in spec.argv
    assert "--interval" in spec.argv and "3.0" in spec.argv

    monkeypatch.setenv("COPILOT_HOME", str(tmp_path / "custom-copilot"))
    monkeypatch.setenv("COPILOT_OTEL_FILE_PATH", str(tmp_path / "custom-otel.jsonl"))
    spec_with_env = copilot_service.build_copilot_watch_spec(config)
    assert spec_with_env.env["COPILOT_HOME"] == str(tmp_path / "custom-copilot")
    assert spec_with_env.env["COPILOT_OTEL_FILE_PATH"] == str(tmp_path / "custom-otel.jsonl")

    status = copilot_service.install_copilot_watch_service(config, interval=3.0)
    assert status.installed is True
    assert status.running is True
    assert status.pid == 4242

    queried = copilot_service.copilot_watch_service_status(config)
    assert queried.running is True

    copilot_service.uninstall_copilot_watch_service(config)
    assert len(uninstalled_specs) == 1


def test_foreground_watch_with_otel_file_enables_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "thirdeye.commands.copilot.watch_loop",
        lambda _cfg, _paths, **kwargs: calls.append(kwargs),
    )
    monkeypatch.setenv("COPILOT_HOME", str(tmp_path))
    otel_file = tmp_path / "vs.jsonl"
    res = CliRunner().invoke(main, ["copilot", "watch", "--otel-file", str(otel_file)])
    assert res.exit_code == 0, res.output
    assert calls and calls[0].get("ingest_vscode_otel") is True
    assert calls[0].get("otel_file") == otel_file


def test_single_instance_lock_blocks_second_owner() -> None:
    config = Config.load()
    with copilot_service.acquire_copilot_watch_lock(config):
        pid_file = copilot_service.copilot_watch_pid_path(config)
        assert pid_file.is_file()
        with pytest.raises(LockTimeout):
            with copilot_service.acquire_copilot_watch_lock(config):
                pass
    assert not pid_file.exists()


def test_watch_loop_stop_event_reload_config_and_vscode_otel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = Config.load()
    otel_calls: list[Path | None] = []
    reload_calls = 0

    monkeypatch.setattr(watch_mod, "sync", lambda _c, _p, **_kw: {"pending": 0, "errors": 0})
    monkeypatch.setattr(watch_mod, "reconcile_archived_sessions", lambda *_a, **_kw: 0)
    monkeypatch.setattr(
        watch_mod,
        "_source_snapshot",
        lambda _c, _p: {"sessions": set(), "transcripts": {}, "spool": {}, "database": None},
    )
    monkeypatch.setattr(
        watch_mod,
        "ingest_vscode_otel_file",
        lambda _c, otel_file, export=True: (otel_calls.append(otel_file), {"spans_read": 0})[1],
    )

    stop_event = threading.Event()
    original_wait = watch_mod._wait_poll

    def _fake_load() -> Config:
        nonlocal reload_calls
        reload_calls += 1
        return config

    monkeypatch.setattr(watch_mod.Config, "load", staticmethod(_fake_load))

    def _one_poll(interval: float, ev: threading.Event | None) -> bool:
        if reload_calls >= 1 and ev is not None:
            ev.set()
            return True
        if ev is not None:
            return False
        return original_wait(interval, ev)

    monkeypatch.setattr(watch_mod, "_wait_poll", _one_poll)

    custom_otel = tmp_path / "otel.jsonl"
    watch_mod.watch(
        config,
        {"home": str(tmp_path), "source_key": "k"},
        interval=1.0,
        stop_event=stop_event,
        reload_config=True,
        ingest_vscode_otel=True,
        otel_file=custom_otel,
    )
    assert reload_calls >= 1
    assert otel_calls and otel_calls[0] == custom_otel


def test_cli_copilot_enable_disable_and_status_json(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    runner = CliRunner()
    fake_status = ServiceStatus(
        backend="launchd",
        installed=True,
        running=True,
        pid=9999,
        unit_path=tmp_path / "copilot.plist",
        log_path=tmp_path / "copilot.log",
    )
    monkeypatch.setattr(
        "thirdeye.commands.copilot.install_copilot_watch_service",
        lambda *_a, **_kw: fake_status,
    )
    monkeypatch.setattr(
        "thirdeye.commands.copilot.copilot_watch_service_status",
        lambda *_a, **_kw: fake_status,
    )
    removed: list[bool] = []
    monkeypatch.setattr(
        "thirdeye.commands.copilot.uninstall_copilot_watch_service",
        lambda *_a, **_kw: removed.append(True),
    )

    en = runner.invoke(main, ["copilot", "enable", "--json"])
    assert en.exit_code == 0, en.output
    en_data = json.loads(en.output)
    assert en_data["installed"] is True
    assert en_data["pid"] == 9999

    monkeypatch.setenv("COPILOT_HOME", str(tmp_path))
    st = runner.invoke(main, ["copilot", "status", "--json"])
    assert st.exit_code == 0, st.output
    st_data: dict[str, Any] = json.loads(st.output)
    assert st_data["watch_service"]["running"] is True
    assert "vscode_otel" in st_data

    dis = runner.invoke(main, ["copilot", "disable", "--json"])
    assert dis.exit_code == 0, dis.output
    assert json.loads(dis.output)["installed"] is False
    assert removed == [True]
