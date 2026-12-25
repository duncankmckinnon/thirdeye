"""`thirdeye claude cloud` commands, with fake Logfire and service layers."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from click.testing import CliRunner

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.cli import main
from thirdeye.commands import claude as claude_cmd
from thirdeye.config import Config
from thirdeye.platforms.claude.cloud_sync import (
    SyncResult,
    read_default_owner,
    sync_once,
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


class Services:
    def __init__(self) -> None:
        self.installs: list[dict[str, object]] = []
        self.uninstalls = 0
        self.status = ServiceStatus(backend="launchd", installed=False, running=False)
        self.install_error: Exception | None = None

    def install(self, config: Config, *, interval: float, owner: str | None) -> ServiceStatus:
        if self.install_error is not None:
            raise self.install_error
        self.installs.append({"interval": interval, "owner": owner})
        return ServiceStatus(backend="launchd", installed=True, running=True, pid=42)

    def uninstall(self, config: Config) -> None:
        self.uninstalls += 1


@pytest.fixture(autouse=True)
def transport(monkeypatch: pytest.MonkeyPatch) -> type[FakeTransport]:
    FakeTransport.instances = []
    FakeTransport.error = None
    monkeypatch.setattr(claude_cmd, "LogfireTransport", FakeTransport)
    return FakeTransport


@pytest.fixture(autouse=True)
def services(monkeypatch: pytest.MonkeyPatch) -> Services:
    fake = Services()
    monkeypatch.setattr(claude_cmd, "install_watch_service", fake.install)
    monkeypatch.setattr(claude_cmd, "uninstall_watch_service", fake.uninstall)
    monkeypatch.setattr(claude_cmd, "watch_service_status", lambda config: fake.status)
    return fake


def run(*args: str, **kwargs: object):
    return CliRunner().invoke(main, ["claude", "cloud", *args], **kwargs)


def save_read_token(token: str) -> None:
    config = Config.load()
    config.write_logfire_settings(
        replace(config.persisted_logfire_settings(), read_token=token, token="wt", enabled=True)
    )


def saved() -> object:
    return Config.load().persisted_logfire_settings()


# -- init / remove ----------------------------------------------------------


def test_init_and_remove(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()

    result = run("init", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (repo / SETTINGS).is_file()
    assert (repo / SHIM).is_file()
    assert str(repo / SETTINGS) in result.output
    assert str(repo / SHIM) in result.output
    assert str(repo / ATTRIBUTES) in result.output
    for path in (SETTINGS, SHIM, ATTRIBUTES):
        assert path.as_posix() in claude_cmd.CHECKLIST
    assert claude_cmd.CHECKLIST in result.output
    assert "THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>" in result.output
    assert IGNORE_WARNING not in result.output

    result = run("remove", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert not (repo / SHIM).exists()
    assert "thirdeye" not in (repo / SETTINGS).read_text(encoding="utf-8")
    assert "shim removed" in result.output


def test_init_defaults_to_current_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.chdir(repo)

    result = run("init")

    assert result.exit_code == 0, result.output
    assert (repo / SHIM).is_file()


@pytest.mark.parametrize("command", ["init", "remove", "status"])
def test_bad_settings_exits_1(tmp_path: Path, command: str) -> None:
    (tmp_path / ".claude").mkdir()
    (tmp_path / SETTINGS).write_text("{not json", encoding="utf-8")

    result = run(command, "--dir", str(tmp_path))

    assert result.exit_code == 1
    assert "is not valid JSON" in result.output
    assert (tmp_path / SETTINGS).read_text(encoding="utf-8") == "{not json"


@pytest.mark.parametrize("ignore", [".claude/\n", ".claude/hooks/\n", ".gitattributes\n"])
def test_init_warns_when_files_are_git_ignored(tmp_path: Path, ignore: str) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    (tmp_path / ".gitignore").write_text(ignore, encoding="utf-8")

    result = run("init", "--dir", str(tmp_path))

    assert result.exit_code == 0, result.output
    assert IGNORE_WARNING in result.output


def test_init_does_not_warn_when_files_are_not_ignored(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)

    result = run("init", "--dir", str(tmp_path))

    assert result.exit_code == 0, result.output
    assert IGNORE_WARNING not in result.output
    assert SUBDIRECTORY_WARNING not in result.output


def test_init_warns_below_the_top_of_a_repository(tmp_path: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True, capture_output=True)
    nested = tmp_path / "packages" / "app"
    nested.mkdir(parents=True)

    result = run("init", "--dir", str(nested))

    assert result.exit_code == 0, result.output
    assert (nested / SHIM).is_file()
    assert result.stderr == (
        f"Warning: {nested} is not the top of its git repository; "
        "Claude Code reads hooks from the repository root.\n"
    )


def test_init_does_not_warn_outside_a_repository(tmp_path: Path) -> None:
    assert run("init", "--dir", str(tmp_path)).stderr == ""


def test_init_tolerates_missing_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_git(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(claude_cmd.subprocess, "run", no_git)

    result = run("init", "--dir", str(tmp_path))

    assert result.exit_code == 0, result.output
    assert IGNORE_WARNING not in result.output


# -- enable / disable -------------------------------------------------------


def test_enable_saves_token_checks_and_installs(
    services: Services, transport: type[FakeTransport]
) -> None:
    before = datetime.now(UTC)

    result = run("enable", "--read-token", "rt-secret", "--owner", "dm")

    assert result.exit_code == 0, result.output
    assert saved().read_token == "rt-secret"
    [fake] = transport.instances
    [fetch] = fake.fetches
    assert fake.config.logfire.read_token == "rt-secret"
    assert list(fetch) == ["after"]
    assert before <= fetch["after"] <= datetime.now(UTC)
    assert services.installs == [{"interval": 30.0, "owner": "dm"}]
    assert "rt-secret" not in result.output


def test_enable_keeps_other_logfire_settings(services: Services) -> None:
    save_read_token("old")

    result = run("enable", "--read-token", "new-secret", "--interval", "12.5")

    assert result.exit_code == 0, result.output
    assert (saved().read_token, saved().token, saved().enabled) == ("new-secret", "wt", True)
    assert services.installs == [{"interval": 12.5, "owner": None}]


def test_enable_uses_saved_token_without_prompting(services: Services) -> None:
    save_read_token("saved-secret")

    result = run("enable", input="")

    assert result.exit_code == 0, result.output
    assert saved().read_token == "saved-secret"
    assert len(services.installs) == 1
    assert "saved-secret" not in result.output


def test_enable_prompts_with_hidden_input(services: Services) -> None:
    result = run("enable", input="typed-secret\n")

    assert result.exit_code == 0, result.output
    assert saved().read_token == "typed-secret"
    assert "typed-secret" not in result.output


def test_enable_checks_the_saved_token_not_the_environment(
    transport: type[FakeTransport], monkeypatch: pytest.MonkeyPatch
) -> None:
    save_read_token("saved-secret")
    monkeypatch.setenv("THIRDEYE_LOGFIRE_READ_TOKEN", "env-secret")

    result = run("enable")

    assert result.exit_code == 0, result.output
    assert transport.instances[0].config.logfire.read_token == "saved-secret"


def test_enable_reports_failed_check_and_does_not_install(
    services: Services, transport: type[FakeTransport]
) -> None:
    transport.error = RuntimeError("401 for token rt-secret")

    result = run("enable", "--read-token", "rt-secret")

    assert result.exit_code == 1
    assert "401 for token" in result.output
    assert "rt-secret" not in result.output
    assert services.installs == []
    assert saved().read_token == "rt-secret"


@pytest.mark.parametrize("error", [ServiceError("launchctl said no"), ValueError("bad unit")])
def test_enable_reports_service_failure(services: Services, error: Exception) -> None:
    services.install_error = error

    result = run("enable", "--read-token", "rt-secret")

    assert result.exit_code == 1
    assert str(error) in result.output


def test_enable_saves_the_owner_and_a_later_enable_clears_it(services: Services) -> None:
    assert run("enable", "--read-token", "rt", "--owner", "dm").exit_code == 0
    assert read_default_owner(Config.load()) == "dm"

    assert run("disable").exit_code == 0
    assert read_default_owner(Config.load()) == "dm"

    assert run("enable").exit_code == 0
    assert read_default_owner(Config.load()) is None
    assert [install["owner"] for install in services.installs] == ["dm", None]


def test_enable_reports_a_running_sync(services: Services, monkeypatch: pytest.MonkeyPatch) -> None:
    def busy(*args: object) -> None:
        raise LockTimeout("held")

    monkeypatch.setattr(claude_cmd, "write_default_owner", busy)

    result = run("enable", "--read-token", "rt-secret", "--owner", "dm")

    assert result.exit_code == 1
    assert "another sync is running" in result.output
    assert services.installs == []


@pytest.mark.parametrize("command", ["enable", "watch"])
@pytest.mark.parametrize("interval", ["inf", "-inf", "nan", "4.9", "0", "-30"])
def test_unusable_interval_is_a_usage_error(
    services: Services, monkeypatch: pytest.MonkeyPatch, command: str, interval: str
) -> None:
    calls = fake_watch(monkeypatch)
    save_read_token("saved-secret")

    result = run(command, "--interval", interval)

    assert result.exit_code == 2
    assert "--interval" in result.output
    assert "at least 5 seconds" in result.output
    assert (calls, services.installs) == ([], [])


def test_disable_keeps_token(services: Services) -> None:
    save_read_token("saved-secret")

    result = run("disable")

    assert result.exit_code == 0, result.output
    assert services.uninstalls == 1
    assert saved().read_token == "saved-secret"


def test_disable_clear_token(services: Services) -> None:
    save_read_token("saved-secret")

    result = run("disable", "--clear-token")

    assert result.exit_code == 0, result.output
    assert services.uninstalls == 1
    assert (saved().read_token, saved().token, saved().enabled) == (None, "wt", True)
    assert "saved-secret" not in result.output


# -- status -----------------------------------------------------------------


def test_status_json_never_contains_token(
    tmp_path: Path, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_read_token("saved-secret")
    services.status = ServiceStatus(backend="launchd", installed=True, running=True, pid=7)
    monkeypatch.setattr(
        claude_cmd,
        "read_sync_state",
        lambda config, owner=None: {
            "watermark": "2026-01-01T00:00:00+00:00",
            "last_run": None,
            "last_error": "denied for saved-secret",
        },
    )

    result = run("status", "--dir", str(tmp_path), "--json")

    assert result.exit_code == 0, result.output
    assert "saved-secret" not in result.output
    report = json.loads(result.output)
    assert report["project"] == {
        "dir": str(tmp_path),
        "installed": False,
        "events": 0,
        "shim": False,
    }
    assert report["read_token"] is True
    assert report["service"]["running"] is True
    assert report["service"]["pid"] == 7
    assert report["sync"]["watermark"] == "2026-01-01T00:00:00+00:00"


def test_status_text(tmp_path: Path) -> None:
    assert run("init", "--dir", str(tmp_path)).exit_code == 0

    result = run("status", "--dir", str(tmp_path))

    assert result.exit_code == 0, result.output
    assert "project hooks : installed" in result.output
    assert "read token    : missing" in result.output
    assert "watcher       : not installed" in result.output
    assert "last sync     : never" in result.output
    assert "synced up to  : never (no owner filter)" in result.output


def test_status_shows_the_saved_owner_and_its_watermark(tmp_path: Path) -> None:
    config = Config.load()
    unfiltered, filtered = (datetime(2026, 1, day, tzinfo=UTC) for day in (1, 2))
    sync_once(config, FakeTransport(config), now=unfiltered)
    sync_once(config, FakeTransport(config), owner="dm", now=filtered)

    def status() -> tuple[str, dict]:
        text = run("status", "--dir", str(tmp_path)).output
        return text, json.loads(run("status", "--dir", str(tmp_path), "--json").output)

    text, report = status()
    assert "owner filter  : (none)" in text
    assert "synced up to  : 2025-12-31T23:00:00+00:00 (no owner filter)" in text
    assert report["owner"] is None
    assert report["sync"]["watermark"] == "2025-12-31T23:00:00+00:00"

    write_default_owner(config, "dm")
    text, report = status()
    assert "owner filter  : dm" in text
    assert "synced up to  : 2026-01-01T23:00:00+00:00 (owner dm)" in text
    assert report["owner"] == "dm"
    assert report["sync"]["watermark"] == "2026-01-01T23:00:00+00:00"


# -- sync -------------------------------------------------------------------


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_sync_once(config: Config, transport: object, **kwargs: object) -> SyncResult:
        calls.append(kwargs)
        return SyncResult(sessions=1, events=3)

    monkeypatch.setattr(claude_cmd, "sync_once", fake_sync_once)
    return calls


def test_sync_prints_summary(passes: list[dict[str, object]]) -> None:
    result = run("sync")

    assert result.exit_code == 0, result.output
    assert result.output == "1 sessions, 3 events, 0 usage rows, 0 gaps\n"
    assert passes == [{"owner": None}]


OWNER_CASES = [
    ([], "saved"),
    (["--owner", "other"], "other"),
    (["--owner", ""], "saved"),
    (["--all-owners"], None),
]


@pytest.mark.parametrize(("args", "owner"), OWNER_CASES)
def test_sync_uses_the_saved_owner(
    passes: list[dict[str, object]], args: list[str], owner: str | None
) -> None:
    write_default_owner(Config.load(), "saved")
    assert run("sync", *args).exit_code == 0
    assert passes == [{"owner": owner}]
    assert read_default_owner(Config.load()) == "saved"


@pytest.mark.parametrize(("args", "owner"), OWNER_CASES)
def test_watch_uses_the_saved_owner(
    monkeypatch: pytest.MonkeyPatch, args: list[str], owner: str | None
) -> None:
    write_default_owner(Config.load(), "saved")
    calls = fake_watch(monkeypatch)
    assert run("watch", *args).exit_code == 0
    assert [call["owner"] for call in calls] == [owner]


@pytest.mark.parametrize("command", ["sync", "watch"])
def test_owner_and_all_owners_exclude_each_other(
    monkeypatch: pytest.MonkeyPatch, passes: list[dict[str, object]], command: str
) -> None:
    calls = fake_watch(monkeypatch)
    result = run(command, "--owner", "dm", "--all-owners")
    assert result.exit_code == 2
    assert "--all-owners" in result.output
    assert (calls, passes) == ([], [])


@pytest.mark.parametrize(
    ("text", "duration"),
    [("7d", timedelta(days=7)), ("3h", timedelta(hours=3)), ("15m", timedelta(minutes=15))],
)
def test_sync_since(passes: list[dict[str, object]], text: str, duration: timedelta) -> None:
    before = datetime.now(UTC)

    result = run("sync", "--since", text, "--owner", "dm")

    assert result.exit_code == 0, result.output
    [call] = passes
    assert call["owner"] == "dm"
    assert before - duration <= call["since"] <= datetime.now(UTC) - duration


@pytest.mark.parametrize("text", ["", "7", "d", "1w", "-1d", "1.5h", "7d ", "999999999999d"])
def test_sync_rejects_bad_since(passes: list[dict[str, object]], text: str) -> None:
    result = run("sync", "--since", text)

    assert result.exit_code == 2
    assert "--since" in result.output
    assert passes == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (LockTimeout("busy"), "another sync is running"),
        (RuntimeError("no Logfire read token"), "no Logfire read token"),
        (ConnectionError("no route to host"), "no route to host"),
    ],
)
def test_sync_failures_exit_1(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(claude_cmd, "sync_once", fail)

    result = run("sync")

    assert result.exit_code == 1
    assert result.output == f"Error: {message}\n"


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
