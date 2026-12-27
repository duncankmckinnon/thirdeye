"""`thirdeye cloud` commands, with fake Logfire and service layers."""

from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.cli import main
from thirdeye.commands import claude as claude_cmd
from thirdeye.commands import cloud as cloud_cmd
from thirdeye.config import Config, CursorSettings
from thirdeye.platforms.claude.cloud_sync import (
    SyncResult,
    read_default_owner,
    sync_once,
    write_default_owner,
)
from thirdeye.platforms.cursor.cloud import cli_helpers as agents_cli

CLAUDE_SETTINGS = Path(".claude") / "settings.json"
CLAUDE_SHIM = Path(".claude") / "hooks" / "thirdeye_hook.sh"
CURSOR_HOOKS = Path(".cursor") / "hooks.json"
AGENT_ENVIRONMENT = Path(".cursor") / "environment.json"
GROK_HOOKS = Path(".grok") / "hooks" / "thirdeye.json"
COPILOT_HOOKS = Path(".github") / "hooks" / "thirdeye.json"
COPILOT_WORKFLOW = Path(".github") / "workflows" / "copilot-setup-steps.yml"
EVERY_PLATFORM = ("--claude", "--cursor", "--grok", "--copilot")
RUNNING = ServiceStatus(backend="launchd", installed=True, running=True, pid=42)
ABSENT = ServiceStatus(backend="launchd", installed=False, running=False)


class FakeTransport:
    instances: list[FakeTransport] = []
    error: Exception | None = None

    def __init__(self, config: Config, **kwargs: object) -> None:
        self.config = config
        FakeTransport.instances.append(self)

    def fetch(self, **kwargs: object) -> list[object]:
        if FakeTransport.error is not None:
            raise FakeTransport.error
        return []


class Services:
    """The Claude watcher and the watcher that Cursor and Grok Build share."""

    def __init__(self) -> None:
        self.claude_installs: list[dict[str, object]] = []
        self.claude_uninstalls = 0
        self.claude_status = ABSENT
        self.claude_error: Exception | None = None
        self.agent_enables = 0
        self.agent_uninstalls = 0
        self.agent_status = ABSENT

    def install_claude(
        self, config: Config, *, interval: float, owner: str | None
    ) -> ServiceStatus:
        if self.claude_error is not None:
            raise self.claude_error
        self.claude_installs.append({"interval": interval, "owner": owner})
        return RUNNING

    def uninstall_claude(self, config: Config) -> None:
        self.claude_uninstalls += 1

    def enable_agents(
        self, config: Config, *, interactive: bool
    ) -> tuple[CursorSettings, ServiceStatus]:
        self.agent_enables += 1
        return CursorSettings(api_key="key"), RUNNING

    def uninstall_agents(self, config: Config) -> None:
        self.agent_uninstalls += 1


@pytest.fixture(autouse=True)
def transport(monkeypatch: pytest.MonkeyPatch) -> type[FakeTransport]:
    FakeTransport.instances = []
    FakeTransport.error = None
    monkeypatch.setattr(claude_cmd, "LogfireTransport", FakeTransport)
    return FakeTransport


@pytest.fixture(autouse=True)
def services(monkeypatch: pytest.MonkeyPatch) -> Services:
    fake = Services()
    monkeypatch.setattr(claude_cmd, "install_watch_service", fake.install_claude)
    monkeypatch.setattr(cloud_cmd, "uninstall_watch_service", fake.uninstall_claude)
    monkeypatch.setattr(cloud_cmd, "watch_service_status", lambda config: fake.claude_status)
    monkeypatch.setattr(cloud_cmd, "enable_cloud_watch", fake.enable_agents)
    monkeypatch.setattr(cloud_cmd, "uninstall_cloud_watch_service", fake.uninstall_agents)
    monkeypatch.setattr(cloud_cmd, "cloud_watch_service_status", lambda config: fake.agent_status)
    return fake


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def run(*args: str, **kwargs: object):
    return CliRunner().invoke(main, ["cloud", *args], **kwargs)


def save_read_token(token: str = "saved-secret") -> None:
    config = Config.load()
    config.write_logfire_settings(
        replace(config.persisted_logfire_settings(), read_token=token, token="wt", enabled=True)
    )


def saved() -> object:
    return Config.load().persisted_logfire_settings()


# -- add ----------------------------------------------------------------------


@pytest.mark.parametrize("command", ["add", "remove"])
def test_a_platform_is_required(command: str) -> None:
    result = run(command)

    assert result.exit_code == 2
    assert "Pick a platform: --claude, --cursor, --grok, --copilot" in result.output


def test_add_claude_writes_the_hooks_and_starts_the_watcher(repo: Path, services: Services) -> None:
    save_read_token()

    result = run("add", "--claude", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (repo / CLAUDE_SETTINGS).is_file()
    assert (repo / CLAUDE_SHIM).is_file()
    assert services.claude_installs == [{"interval": 30.0, "owner": None}]
    assert services.agent_enables == 0
    assert "Claude Code hooks" in result.output
    assert "Watcher started (launchd)" in result.output
    assert "Commit the new files, then set these in each cloud environment:" in result.output
    assert "THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>" in result.output
    assert "Cursor" not in result.output
    assert "saved-secret" not in result.output


def test_add_defaults_to_the_current_directory(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)

    result = run("add", "--copilot")

    assert result.exit_code == 0, result.output
    assert (repo / COPILOT_HOOKS).is_file()


def test_add_every_platform(repo: Path, services: Services) -> None:
    save_read_token()

    result = run("add", *EVERY_PLATFORM, "--dir", str(repo))

    assert result.exit_code == 0, result.output
    for path in (
        CLAUDE_SETTINGS,
        CURSOR_HOOKS,
        GROK_HOOKS,
        COPILOT_HOOKS,
        AGENT_ENVIRONMENT,
        COPILOT_WORKFLOW,
    ):
        assert (repo / path).is_file(), path
    assert "thrdi" in (repo / AGENT_ENVIRONMENT).read_text(encoding="utf-8")
    # Cursor and Grok Build share a watcher; Copilot has none.
    assert (len(services.claude_installs), services.agent_enables) == (1, 1)
    assert "Cursor and Grok Build watcher" in result.output
    assert "Copilot watcher" not in result.output
    for line in ("THIRDEYE_CURSOR_CLOUD=1", "THIRDEYE_GROK_CLOUD=1", "Environments, copilot"):
        assert line in result.output


def test_add_one_platform_leaves_the_others_alone(repo: Path, services: Services) -> None:
    result = run("add", "--grok", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (repo / GROK_HOOKS).is_file()
    assert (repo / AGENT_ENVIRONMENT).is_file()
    assert not (repo / CURSOR_HOOKS).exists()
    assert not (repo / CLAUDE_SETTINGS).exists()
    assert (services.claude_installs, services.agent_enables) == ([], 1)


def test_add_no_install_writes_only_hooks(repo: Path) -> None:
    result = run("add", "--cursor", "--grok", "--copilot", "--no-install", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (repo / CURSOR_HOOKS).is_file()
    assert (repo / COPILOT_HOOKS).is_file()
    assert not (repo / AGENT_ENVIRONMENT).exists()
    assert not (repo / COPILOT_WORKFLOW).exists()


def test_add_keeps_a_setup_workflow_it_does_not_manage(repo: Path) -> None:
    workflow = repo / COPILOT_WORKFLOW
    workflow.parent.mkdir(parents=True)
    workflow.write_text("name: mine\n", encoding="utf-8")

    result = run("add", "--copilot", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert workflow.read_text(encoding="utf-8") == "name: mine\n"
    assert "uv tool install thrdi" in result.output


def test_add_no_watcher_asks_for_nothing(repo: Path, services: Services) -> None:
    result = run("add", "--claude", "--cursor", "--no-watcher", "--dir", str(repo), input="")

    assert result.exit_code == 0, result.output
    assert (repo / CLAUDE_SETTINGS).is_file()
    assert (services.claude_installs, services.agent_enables) == ([], 0)
    assert " watcher\n" not in result.output


def test_add_no_hooks_only_starts_the_watcher(repo: Path, services: Services) -> None:
    save_read_token()

    result = run("add", "--claude", "--no-hooks", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert not (repo / ".claude").exists()
    assert len(services.claude_installs) == 1
    assert "\nSet these in each cloud environment:" in result.output


def test_add_prompts_for_the_read_token_without_showing_it(repo: Path) -> None:
    result = run("add", "--claude", "--dir", str(repo), input="typed-secret\n")

    assert result.exit_code == 0, result.output
    assert saved().read_token == "typed-secret"
    assert "Logfire read token" in result.output
    assert "typed-secret" not in result.output


def test_add_checks_the_saved_token_not_the_environment(
    repo: Path, transport: type[FakeTransport], monkeypatch: pytest.MonkeyPatch
) -> None:
    save_read_token()
    monkeypatch.setenv("THIRDEYE_LOGFIRE_READ_TOKEN", "env-secret")

    result = run("add", "--claude", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert transport.instances[0].config.logfire.read_token == "saved-secret"


def test_add_leaves_a_running_watcher_alone(repo: Path, services: Services) -> None:
    services.claude_status = services.agent_status = RUNNING

    result = run("add", "--claude", "--cursor", "--dir", str(repo), input="")

    assert result.exit_code == 0, result.output
    assert (services.claude_installs, services.agent_enables) == ([], 0)
    assert result.output.count("Watcher already running (launchd)") == 2


@pytest.mark.parametrize(
    ("args", "owner"),
    [((), "dm"), (("--owner", "other"), "other"), (("--all-owners",), None)],
)
def test_add_owner_filter(
    repo: Path, services: Services, args: tuple[str, ...], owner: str | None
) -> None:
    save_read_token()
    write_default_owner(Config.load(), "dm")

    result = run("add", "--claude", "--dir", str(repo), *args)

    assert result.exit_code == 0, result.output
    assert services.claude_installs == [{"interval": 30.0, "owner": owner}]
    assert read_default_owner(Config.load()) == owner


def test_add_owner_restarts_a_running_watcher(repo: Path, services: Services) -> None:
    save_read_token()
    services.claude_status = RUNNING

    result = run("add", "--claude", "--owner", "dm", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert services.claude_installs == [{"interval": 30.0, "owner": "dm"}]


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--cursor", "--owner", "dm"), "apply to the Claude Code watcher"),
        (("--claude", "--no-watcher", "--all-owners"), "apply to the Claude Code watcher"),
        (("--claude", "--owner", "dm", "--all-owners"), "cannot be used together"),
        (("--claude", "--no-hooks", "--no-watcher"), "leave nothing to do"),
    ],
)
def test_add_usage_errors(
    repo: Path, services: Services, args: tuple[str, ...], message: str
) -> None:
    result = run("add", *args, "--dir", str(repo))

    assert result.exit_code == 2
    assert message in result.output
    assert list(repo.iterdir()) == []
    assert (services.claude_installs, services.agent_enables) == ([], 0)


def test_add_goes_on_after_one_platform_fails(repo: Path, services: Services) -> None:
    (repo / ".claude").mkdir()
    (repo / CLAUDE_SETTINGS).write_text("{not json", encoding="utf-8")

    result = run("add", "--claude", "--copilot", "--cursor", "--no-watcher", "--dir", str(repo))

    assert result.exit_code == 1
    assert "Error: " in result.output
    assert "is not valid JSON" in result.output
    assert (repo / CLAUDE_SETTINGS).read_text(encoding="utf-8") == "{not json"
    assert (repo / COPILOT_HOOKS).is_file()
    assert (repo / CURSOR_HOOKS).is_file()


def test_add_reports_a_failed_token_check_and_keeps_the_hooks(
    repo: Path, services: Services, transport: type[FakeTransport]
) -> None:
    transport.error = RuntimeError("401 for token typed-secret")

    result = run("add", "--claude", "--cursor", "--dir", str(repo), input="typed-secret\n")

    assert result.exit_code == 1
    assert "401 for token" in result.output
    assert "typed-secret" not in result.output
    assert services.claude_installs == []
    assert services.agent_enables == 1
    assert (repo / CLAUDE_SHIM).is_file()


@pytest.mark.parametrize("error", [ServiceError("launchctl said no"), ValueError("bad unit")])
def test_add_reports_a_watcher_failure(repo: Path, services: Services, error: Exception) -> None:
    save_read_token()
    services.claude_error = error

    result = run("add", "--claude", "--dir", str(repo))

    assert result.exit_code == 1
    assert str(error) in result.output


def test_add_claude_warns_when_the_files_are_git_ignored(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    (repo / ".gitignore").write_text(".claude/\n", encoding="utf-8")

    result = run("add", "--claude", "--no-watcher", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert claude_cmd.IGNORED_WARNING in result.stderr


def test_add_claude_warns_below_the_top_of_a_repository(repo: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    nested = repo / "packages" / "app"
    nested.mkdir(parents=True)

    result = run("add", "--claude", "--no-watcher", "--dir", str(nested))

    assert result.exit_code == 0, result.output
    assert result.stderr == (
        f"Warning: {nested} is not the top of its git repository; "
        "Claude Code reads hooks from the repository root.\n"
    )


def test_add_claude_does_not_warn_outside_a_repository(repo: Path) -> None:
    assert run("add", "--claude", "--no-watcher", "--dir", str(repo)).stderr == ""


# -- remove -------------------------------------------------------------------


def test_remove_takes_out_the_hooks_and_keeps_the_watchers(repo: Path, services: Services) -> None:
    save_read_token()
    assert run("add", *EVERY_PLATFORM, "--dir", str(repo)).exit_code == 0

    result = run("remove", *EVERY_PLATFORM, "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert not (repo / CLAUDE_SHIM).exists()
    assert "thirdeye" not in (repo / CLAUDE_SETTINGS).read_text(encoding="utf-8")
    for path in (CURSOR_HOOKS, GROK_HOOKS, COPILOT_HOOKS):
        assert not (repo / path).exists(), path
    assert (services.claude_uninstalls, services.agent_uninstalls) == (0, 0)
    assert saved().read_token == "saved-secret"


def test_remove_one_platform_leaves_the_others(repo: Path) -> None:
    assert run("add", "--cursor", "--grok", "--no-watcher", "--dir", str(repo)).exit_code == 0

    result = run("remove", "--cursor", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert not (repo / CURSOR_HOOKS).exists()
    assert (repo / GROK_HOOKS).is_file()


def test_remove_watcher_stops_each_watcher_once(repo: Path, services: Services) -> None:
    save_read_token()

    result = run("remove", *EVERY_PLATFORM, "--watcher", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (services.claude_uninstalls, services.agent_uninstalls) == (1, 1)
    assert saved().read_token == "saved-secret"


def test_remove_clear_credentials(repo: Path, services: Services) -> None:
    save_read_token()
    Config.load().write_cursor_settings(CursorSettings(api_key="cloud-key"))

    result = run("remove", "--claude", "--watcher", "--clear-credentials", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (saved().read_token, saved().token, saved().enabled) == (None, "wt", True)
    assert Config.load().persisted_cursor_settings().api_key == "cloud-key"
    assert "saved-secret" not in result.output

    result = run("remove", "--grok", "--watcher", "--clear-credentials", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert Config.load().persisted_cursor_settings().api_key is None


def test_remove_watcher_can_leave_the_hooks(repo: Path, services: Services) -> None:
    assert run("add", "--claude", "--no-watcher", "--dir", str(repo)).exit_code == 0

    result = run("remove", "--claude", "--watcher", "--no-hooks", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert services.claude_uninstalls == 1
    assert (repo / CLAUDE_SHIM).is_file()


def test_remove_no_hooks_needs_watcher(repo: Path) -> None:
    result = run("remove", "--claude", "--no-hooks", "--dir", str(repo))

    assert result.exit_code == 2
    assert "leaves nothing to do" in result.output


def test_remove_clear_credentials_needs_watcher(repo: Path, services: Services) -> None:
    result = run("remove", "--claude", "--clear-credentials", "--dir", str(repo))

    assert result.exit_code == 2
    assert "--clear-credentials needs --watcher" in result.output


@pytest.mark.parametrize("command", ["remove", "status"])
def test_bad_settings_exit_1(repo: Path, command: str) -> None:
    (repo / ".claude").mkdir()
    (repo / CLAUDE_SETTINGS).write_text("{not json", encoding="utf-8")

    result = run(command, "--claude", "--dir", str(repo))

    assert result.exit_code == 1
    assert "is not valid JSON" in result.output
    assert (repo / CLAUDE_SETTINGS).read_text(encoding="utf-8") == "{not json"


# -- status -------------------------------------------------------------------


def test_status_covers_every_platform_by_default(repo: Path, services: Services) -> None:
    assert run("add", "--claude", "--copilot", "--no-watcher", "--dir", str(repo)).exit_code == 0
    services.agent_status = RUNNING

    report = json.loads(run("status", "--dir", str(repo), "--json").output)

    assert report["dir"] == str(repo)
    platforms = report["platforms"]
    assert list(platforms) == ["claude", "cursor", "grok", "copilot"]
    assert platforms["claude"]["hooks"]["installed"] is True
    assert platforms["claude"]["watcher"]["service"]["installed"] is False
    assert platforms["cursor"]["hooks"] == {"installed": False}
    assert platforms["cursor"]["watcher"]["service"]["pid"] == 42
    assert platforms["grok"]["watcher"] == platforms["cursor"]["watcher"]
    assert platforms["copilot"] == {"hooks": {"installed": True, "workflow": True}, "watcher": None}


def test_status_of_one_platform(repo: Path) -> None:
    report = json.loads(run("status", "--copilot", "--dir", str(repo), "--json").output)

    assert list(report["platforms"]) == ["copilot"]


def test_status_never_contains_a_token(
    repo: Path, services: Services, monkeypatch: pytest.MonkeyPatch
) -> None:
    save_read_token()
    Config.load().write_cursor_settings(CursorSettings(api_key="cloud-key"))
    monkeypatch.setattr(
        cloud_cmd,
        "read_claude_sync_state",
        lambda config, owner=None: {
            "watermark": "2026-01-01T00:00:00+00:00",
            "last_run": None,
            "last_error": "denied for saved-secret",
        },
    )

    for args in ((), ("--json",)):
        result = run("status", "--dir", str(repo), *args)

        assert result.exit_code == 0, result.output
        assert "saved-secret" not in result.output
        assert "cloud-key" not in result.output
        assert "denied for ********" in result.output
    report = json.loads(result.output)["platforms"]
    assert report["claude"]["watcher"]["credential"] is True
    assert report["cursor"]["watcher"]["credential"] is True


def test_status_text(repo: Path, services: Services) -> None:
    assert run("add", "--claude", "--no-watcher", "--dir", str(repo)).exit_code == 0
    services.agent_status = RUNNING

    result = run("status", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert result.output.startswith("Claude Code\n")
    assert f"  hooks        : installed (16 events) in {repo}" in result.output
    assert "  watcher      : not installed" in result.output
    assert "  credential   : Logfire read token missing" in result.output
    assert "  owner filter : (none)" in result.output
    assert "  last sync    : never" in result.output
    assert "  watcher      : running (launchd)" in result.output
    assert "  credential   : Cloud API key missing" in result.output
    assert "  sessions     : 0" in result.output
    assert result.output.endswith(
        f"Copilot\n  hooks        : not installed in {repo}\n  watcher      : none needed\n"
    )


def test_status_shows_the_saved_owner_and_its_watermark(repo: Path) -> None:
    config = Config.load()
    unfiltered, filtered = (datetime(2026, 1, day, tzinfo=UTC) for day in (1, 2))
    sync_once(config, FakeTransport(config), now=unfiltered)
    sync_once(config, FakeTransport(config), owner="dm", now=filtered)

    def status() -> tuple[str, dict]:
        text = run("status", "--claude", "--dir", str(repo)).output
        report = json.loads(run("status", "--claude", "--dir", str(repo), "--json").output)
        return text, report["platforms"]["claude"]["watcher"]

    text, watcher = status()
    assert "owner filter : (none)" in text
    assert "synced up to : 2025-12-31T23:00:00+00:00" in text
    assert watcher["owner"] is None

    write_default_owner(config, "dm")
    text, watcher = status()
    assert "owner filter : dm" in text
    assert "synced up to : 2026-01-01T23:00:00+00:00" in text
    assert (watcher["owner"], watcher["sync"]["watermark"]) == ("dm", "2026-01-01T23:00:00+00:00")


# -- sync ---------------------------------------------------------------------


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_sync_once(config: Config, transport: object, **kwargs: object) -> SyncResult:
        calls.append(kwargs)
        return SyncResult(sessions=1, events=3)

    monkeypatch.setattr(claude_cmd, "sync_once", fake_sync_once)
    return calls


@pytest.fixture
def agent_passes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_sync(config: Config, **kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(
            agents_seen=2, runs_seen=5, runs_synced=3, runs_skipped=1, runs_active=1, runs_errored=0
        )

    monkeypatch.setattr(cloud_cmd, "sync_cloud_agents", fake_sync)
    return calls


def test_sync_claude_prints_a_summary(passes: list[dict[str, object]]) -> None:
    result = run("sync", "--claude")

    assert result.exit_code == 0, result.output
    assert result.output == "Claude Code\n  1 sessions, 3 events, 0 usage rows, 0 gaps\n"
    assert passes == [{"owner": None}]


@pytest.mark.parametrize("flags", [("--grok",), ("--cursor",), ("--cursor", "--grok")])
def test_sync_agents_runs_once(
    agent_passes: list[dict[str, object]], passes: list[dict[str, object]], flags: tuple[str, ...]
) -> None:
    result = run("sync", *flags)

    assert result.exit_code == 0, result.output
    assert "  2 agents, 5 runs: 3 synced, 1 skipped, 1 active, 0 errored\n" in result.output
    assert (agent_passes, passes) == ([{"since": None}], [])


def test_sync_without_a_platform_pulls_what_is_set_up(
    agent_passes: list[dict[str, object]], passes: list[dict[str, object]]
) -> None:
    result = run("sync")

    assert result.exit_code == 1
    assert "run `thirdeye cloud add` first" in result.output

    save_read_token()
    assert run("sync").output.startswith("Claude Code\n")
    assert (len(passes), len(agent_passes)) == (1, 0)

    Config.load().write_cursor_settings(CursorSettings(api_key="cloud-key"))
    result = run("sync")
    assert "Claude Code\n" in result.output
    assert "Cursor and Grok Build\n" in result.output
    assert (len(passes), len(agent_passes)) == (2, 1)


def test_sync_copilot_has_nothing_to_pull(passes: list[dict[str, object]]) -> None:
    result = run("sync", "--copilot", "--claude")

    assert result.exit_code == 0, result.output
    assert "Copilot\n  Nothing to pull" in result.output
    assert len(passes) == 1


@pytest.mark.parametrize(
    ("args", "owner"),
    [([], "saved"), (["--owner", "other"], "other"), (["--all-owners"], None)],
)
def test_sync_uses_the_saved_owner(
    passes: list[dict[str, object]], args: list[str], owner: str | None
) -> None:
    write_default_owner(Config.load(), "saved")

    assert run("sync", "--claude", *args).exit_code == 0

    assert passes == [{"owner": owner}]
    assert read_default_owner(Config.load()) == "saved"


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (("--claude", "--owner", "dm", "--all-owners"), "cannot be used together"),
        (("--grok", "--owner", "dm"), "apply to Claude Code"),
    ],
)
def test_sync_usage_errors(
    passes: list[dict[str, object]],
    agent_passes: list[dict[str, object]],
    args: tuple[str, ...],
    message: str,
) -> None:
    result = run("sync", *args)

    assert result.exit_code == 2
    assert message in result.output
    assert (passes, agent_passes) == ([], [])


@pytest.mark.parametrize(
    ("text", "duration"),
    [("7d", timedelta(days=7)), ("3h", timedelta(hours=3)), ("15m", timedelta(minutes=15))],
)
def test_sync_since(
    passes: list[dict[str, object]],
    agent_passes: list[dict[str, object]],
    text: str,
    duration: timedelta,
) -> None:
    before = datetime.now(UTC)

    result = run("sync", "--claude", "--grok", "--since", text)

    assert result.exit_code == 0, result.output
    for call in (*passes, *agent_passes):
        assert before - duration <= call["since"] <= datetime.now(UTC) - duration


@pytest.mark.parametrize("text", ["", "7", "d", "1w", "-1d", "1.5h", "7d ", "999999999999d"])
def test_sync_rejects_bad_since(passes: list[dict[str, object]], text: str) -> None:
    result = run("sync", "--claude", "--since", text)

    assert result.exit_code == 2
    assert "--since" in result.output
    assert passes == []


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (LockTimeout("busy"), "another sync is running"),
        (RuntimeError("denied for saved-secret"), "denied for ********"),
        (ConnectionError("no route to host"), "no route to host"),
    ],
)
def test_sync_goes_on_after_a_failure_and_exits_1(
    monkeypatch: pytest.MonkeyPatch,
    agent_passes: list[dict[str, object]],
    error: Exception,
    message: str,
) -> None:
    save_read_token()

    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(claude_cmd, "sync_once", fail)

    result = run("sync", "--claude", "--cursor")

    assert result.exit_code == 1
    assert f"  Error: {message}\n" in result.output
    assert "saved-secret" not in result.output
    assert len(agent_passes) == 1


# -- list ---------------------------------------------------------------------


@dataclass
class Meta:
    session_id: str
    platform: str
    cwd: str = "/repo"
    status: str = "ended"
    event_count: int = 3


@pytest.fixture
def stored(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    queries: list[dict[str, object]] = []

    class FakeStore:
        def __init__(self, config: Config) -> None:
            pass

        def list_sessions(self, **kwargs: object) -> list[Meta]:
            queries.append(kwargs)
            return [Meta("c1", "claude"), Meta("g1", "grok"), Meta("p1", "copilot")]

    monkeypatch.setattr(cloud_cmd, "Store", FakeStore)
    return queries


def test_list_shows_sessions_tagged_cloud(stored: list[dict[str, object]]) -> None:
    result = run("list")

    assert result.exit_code == 0, result.output
    assert [json.loads(line)["session_id"] for line in result.output.splitlines()] == [
        "c1",
        "g1",
        "p1",
    ]
    assert stored == [{"tags": {"cloud"}, "since": None, "until": None}]


def test_list_filters_by_platform_and_prints_a_tree(stored: list[dict[str, object]]) -> None:
    result = run("list", "--claude", "--copilot", "--tree")

    assert result.output == (
        "c1  [claude]  /repo  ended  events=3\np1  [copilot]  /repo  ended  events=3\n"
    )


def test_list_passes_the_time_window(stored: list[dict[str, object]]) -> None:
    assert run("list", "--since", "2026-01-01", "--until", "2026-02-01").exit_code == 0

    [query] = stored
    assert (query["since"].month, query["until"].month) == (1, 2)


def test_list_rejects_a_bad_time(stored: list[dict[str, object]]) -> None:
    result = run("list", "--since", "not a time")

    assert result.exit_code == 1
    assert "could not parse --since" in result.output


# -- watch --------------------------------------------------------------------


@pytest.fixture
def watches(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[dict[str, object]]]:
    calls: dict[str, list[dict[str, object]]] = {"claude": [], "agents": []}

    def claude_watch(config: Config, transport: object, **kwargs: object) -> None:
        calls["claude"].append(kwargs)

    def agents_watch(config: Config, **kwargs: object) -> None:
        calls["agents"].append(kwargs)

    monkeypatch.setattr(claude_cmd, "watch", claude_watch)
    monkeypatch.setattr(agents_cli, "watch_cloud_agents", agents_watch)
    return calls


def test_watch_claude(watches: dict[str, list[dict[str, object]]]) -> None:
    write_default_owner(Config.load(), "saved")

    result = run("watch", "--claude")

    assert result.exit_code == 0, result.output
    [call] = watches["claude"]
    assert (call["interval"], call["owner"]) == (30.0, "saved")
    assert watches["agents"] == []


@pytest.mark.parametrize("flags", [("--cursor",), ("--grok",), ("--cursor", "--grok")])
def test_watch_agents(watches: dict[str, list[dict[str, object]]], flags: tuple[str, ...]) -> None:
    result = run("watch", *flags, "--interval", "2")

    assert result.exit_code == 0, result.output
    [call] = watches["agents"]
    assert (call["interval"], call["agent_id"], call["export"]) == (2.0, None, True)
    assert watches["claude"] == []


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        ((), 2, "Pick a platform"),
        (("--claude", "--grok"), 2, "one watcher at a time"),
        (("--copilot",), 1, "nothing to watch"),
        (("--grok", "--owner", "dm"), 2, "apply to Claude Code"),
        (("--claude", "--owner", "dm", "--all-owners"), 2, "cannot be used together"),
        (("--claude", "--interval", "4.9"), 2, "at least 5 seconds"),
        (("--grok", "--interval", "0"), 2, "at least 0.1 seconds"),
        (("--grok", "--interval", "nan"), 2, "--interval"),
    ],
)
def test_watch_errors(
    watches: dict[str, list[dict[str, object]]], args: tuple[str, ...], code: int, message: str
) -> None:
    result = run("watch", *args)

    assert result.exit_code == code
    assert message in result.output
    assert watches == {"claude": [], "agents": []}


# -- setup --------------------------------------------------------------------


def test_setup_claude_prints_the_script_on_stdout() -> None:
    result = run("setup", "--claude")

    assert result.exit_code == 0, result.stderr
    assert result.stdout.startswith("#!/bin/sh\n")
    assert "Setup script" in result.stderr


@pytest.mark.parametrize("flags", [("--cursor",), ("--grok",), ("--cursor", "--grok")])
def test_setup_agents_prints_the_environment_file(flags: tuple[str, ...]) -> None:
    result = run("setup", *flags)

    assert result.exit_code == 0, result.stderr
    assert "uv tool install --quiet thrdi" in json.loads(result.stdout)["install"]
    assert ".cursor/environment.json" in result.stderr


def test_setup_copilot_prints_the_workflow() -> None:
    result = run("setup", "--copilot")

    assert result.exit_code == 0, result.stderr
    assert result.stdout.startswith("# managed-by: thirdeye\n")
    assert "uv tool install thrdi" in result.stdout
    assert "copilot-setup-steps.yml" in result.stderr


@pytest.mark.parametrize(
    ("args", "message"),
    [
        ((), "Pick a platform"),
        (("--claude", "--copilot"), "one platform's file at a time"),
        (("--cursor", "--package", "x"), "--package applies to Claude Code"),
    ],
)
def test_setup_errors(args: tuple[str, ...], message: str) -> None:
    result = run("setup", *args)

    assert result.exit_code == 2
    assert message in result.output
    assert result.stdout == ""
