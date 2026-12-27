"""`thirdeye claude cloud` commands, with a fake Logfire layer."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from thirdeye._compat.locking import LockTimeout
from thirdeye.cli import main
from thirdeye.commands import claude as claude_cmd
from thirdeye.config import Config
from thirdeye.platforms.claude.cloud_sync import (
    SyncResult,
    write_default_owner,
)

SHIM = Path(".claude") / "hooks" / "thirdeye_hook.sh"
SETTINGS = Path(".claude") / "settings.json"
ATTRIBUTES = Path(".claude") / "hooks" / ".gitattributes"
IGNORE_WARNING = (
    "Warning: .claude/ is ignored by git in this repository; the hooks reach a cloud session only "
    "if .claude/settings.json and the files in .claude/hooks/ are committed."
)
SUBDIRECTORY_WARNING = "is not the top of its git repository"


class FakeTransport:
    instances: list[FakeTransport] = []
    error: Exception | None = None

    def __init__(self, config: Config, **kwargs: object) -> None:
        self.config = config
        self.fetches: list[dict[str, object]] = []
        FakeTransport.instances.append(self)

    def fetch(self, **kwargs: object) -> list[object]:
        self.fetches.append(kwargs)
        if FakeTransport.error is not None:
            raise FakeTransport.error
        return []


@pytest.fixture(autouse=True)
def transport(monkeypatch: pytest.MonkeyPatch) -> type[FakeTransport]:
    FakeTransport.instances = []
    FakeTransport.error = None
    monkeypatch.setattr(claude_cmd, "LogfireTransport", FakeTransport)
    return FakeTransport


def run(*args: str, **kwargs: object):
    return CliRunner().invoke(main, ["claude", "cloud", *args], **kwargs)


def save_read_token(token: str) -> None:
    config = Config.load()
    config.write_logfire_settings(
        replace(config.persisted_logfire_settings(), read_token=token, token="wt", enabled=True)
    )


def saved() -> object:
    return Config.load().persisted_logfire_settings()


# -- sync -------------------------------------------------------------------


@pytest.mark.parametrize("interval", ["inf", "-inf", "nan", "4.9", "0", "-30"])
def test_unusable_interval_is_a_usage_error(monkeypatch: pytest.MonkeyPatch, interval: str) -> None:
    calls = fake_watch(monkeypatch)
    save_read_token("saved-secret")

    result = run("watch", "--interval", interval)

    assert result.exit_code == 2
    assert "--interval" in result.output
    assert "at least 5 seconds" in result.output
    assert calls == []


OWNER_CASES = [
    ([], "saved"),
    (["--owner", "other"], "other"),
    (["--owner", ""], "saved"),
    (["--all-owners"], None),
]


@pytest.mark.parametrize(("args", "owner"), OWNER_CASES)
def test_watch_uses_the_saved_owner(
    monkeypatch: pytest.MonkeyPatch, args: list[str], owner: str | None
) -> None:
    write_default_owner(Config.load(), "saved")
    calls = fake_watch(monkeypatch)
    assert run("watch", *args).exit_code == 0
    assert [call["owner"] for call in calls] == [owner]


def test_watch_owner_and_all_owners_exclude_each_other(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_watch(monkeypatch)
    result = run("watch", "--owner", "dm", "--all-owners")
    assert result.exit_code == 2
    assert "--all-owners" in result.output
    assert calls == []


# -- watch ------------------------------------------------------------------


def fake_watch(monkeypatch: pytest.MonkeyPatch, *outcomes: object) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def watch(config, transport, *, interval, owner, on_pass) -> None:
        calls.append({"interval": interval, "owner": owner})
        for outcome in outcomes:
            on_pass(outcome)

    monkeypatch.setattr(claude_cmd, "watch", watch)
    return calls


def capture_errors() -> str:
    log = Config.load().root / "logs" / "usage-errors.jsonl"
    return log.read_text(encoding="utf-8") if log.exists() else ""


def test_watch_prints_passes_and_logs_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_watch(monkeypatch, SyncResult(sessions=2), RuntimeError("query failed"))

    result = run("watch", "--interval", "7.5", "--owner", "dm")

    assert result.exit_code == 0, result.output
    assert calls == [{"interval": 7.5, "owner": "dm"}]
    assert "2 sessions, 0 events, 0 usage rows, 0 gaps" in result.output
    assert "query failed" in result.output
    assert "claude_cloud_watch" in capture_errors()


def test_watch_service_is_silent_but_logs(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = fake_watch(monkeypatch, SyncResult(sessions=2), RuntimeError("query failed"))

    result = run("watch", "--service")

    assert result.exit_code == 0, result.output
    assert result.output == ""
    assert calls == [{"interval": 30.0, "owner": None}]
    assert "query failed" in capture_errors()


def watch_log(
    monkeypatch: pytest.MonkeyPatch, *passes: tuple[float, object]
) -> list[tuple[str, str]]:
    """Run the watcher's callback at each time; returns what was logged."""
    now = [0.0]

    def watch(config, transport, *, interval, owner, on_pass) -> None:
        for at, outcome in passes:
            now[0] = at
            on_pass(outcome)

    monkeypatch.setattr(claude_cmd, "monotonic", lambda: now[0])
    monkeypatch.setattr(claude_cmd, "watch", watch)
    assert run("watch", "--service").output == ""
    entries = [json.loads(line) for line in capture_errors().splitlines()]
    assert {entry["phase"] for entry in entries} <= {"claude_cloud_watch"}
    return [(entry["level"], entry["message"]) for entry in entries]


def test_watch_logs_the_same_failure_hourly(monkeypatch: pytest.MonkeyPatch) -> None:
    passes = [(at, RuntimeError("offline")) for at in range(0, 7201, 30)]
    assert watch_log(monkeypatch, *passes) == [("warn", "offline")] * 3


def test_watch_logs_a_changed_failure_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    logged = watch_log(
        monkeypatch,
        (0, RuntimeError("offline")),
        (30, RuntimeError("denied")),
        (60, ValueError("denied")),
        (90, ValueError("denied")),
    )
    assert logged == [("warn", "offline"), ("warn", "denied"), ("warn", "denied")]


def test_watch_logs_recovery_once(monkeypatch: pytest.MonkeyPatch) -> None:
    logged = watch_log(
        monkeypatch,
        (0, SyncResult()),
        (30, RuntimeError("offline")),
        (60, SyncResult()),
        (90, SyncResult()),
    )
    assert logged == [("warn", "offline"), ("info", "passes succeed again")]


def test_watch_that_fails_on_and_off_does_not_fill_the_log(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    passes = [
        (30 * index, SyncResult() if index % 2 else RuntimeError("offline")) for index in range(120)
    ]
    assert len(watch_log(monkeypatch, *passes)) == 2


def test_watch_callback_never_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(*args: object, **kwargs: object) -> None:
        raise OSError("closed stream")

    fake_watch(monkeypatch, RuntimeError("query failed"), SyncResult())
    monkeypatch.setattr(claude_cmd, "log_capture_error", broken)
    monkeypatch.setattr(claude_cmd, "_summary", broken)

    result = run("watch")

    assert result.exit_code == 0, result.output


def test_watch_second_instance_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def locked(*args: object, **kwargs: object) -> None:
        raise LockTimeout("held")

    monkeypatch.setattr(claude_cmd, "watch", locked)

    result = run("watch")

    assert result.exit_code == 1
    assert result.output == "Error: another watcher is already running\n"


def test_setup_script_prints_only_the_script_on_stdout() -> None:
    result = CliRunner().invoke(main, ["claude", "cloud", "setup-script"])

    assert result.exit_code == 0, result.stderr
    assert result.stdout.startswith("#!/bin/sh\n") and result.stdout.endswith("exit 0\n")
    assert "PACKAGE=thrdi\n" in result.stdout
    assert "thirdeye add --claude" in result.stdout
    assert "THIRDEYE_LOGFIRE_TOKEN" not in result.stdout
    assert "THIRDEYE_LOGFIRE_TOKEN" in result.stderr


def test_setup_script_quotes_the_package() -> None:
    package = "thrdi @ git+https://example.com/x.git@feat/a; echo $(pwned)"
    result = CliRunner().invoke(main, ["claude", "cloud", "setup-script", "--package", package])

    assert result.exit_code == 0, result.stderr
    assert (
        "PACKAGE='thrdi @ git+https://example.com/x.git@feat/a; echo $(pwned)'\n" in result.stdout
    )


@pytest.mark.parametrize("package", ["", "  ", "a\nb"])
def test_setup_script_rejects_an_unusable_package(package: str) -> None:
    result = CliRunner().invoke(main, ["claude", "cloud", "setup-script", "--package", package])
    assert result.exit_code != 0
    assert "--package" in result.output
