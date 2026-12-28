"""`thirdeye cloud` commands, with a fake service layer."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.cli import main
from thirdeye.commands import cloud as cloud_cmd
from thirdeye.config import Config, CursorSettings, LogfireSettings, OtelSettings
from thirdeye.platforms.cursor.cloud import cli_helpers as agents_cli

CURSOR_HOOKS = Path(".cursor") / "hooks.json"
AGENT_ENVIRONMENT = Path(".cursor") / "environment.json"
GROK_HOOKS = Path(".grok") / "hooks" / "thirdeye.json"
COPILOT_HOOKS = Path(".github") / "hooks" / "thirdeye.json"
COPILOT_WORKFLOW = Path(".github") / "workflows" / "copilot-setup-steps.yml"
EVERY_PLATFORM = ("--cursor", "--grok", "--copilot")
RUNNING = ServiceStatus(backend="launchd", installed=True, running=True, pid=42)
ABSENT = ServiceStatus(backend="launchd", installed=False, running=False)
LOGFIRE_LINE = "THIRDEYE_LOGFIRE_TOKEN=<Logfire write token>"
OTLP_LINE = "THIRDEYE_OTEL_ENDPOINT=<OTLP/HTTP URL>"


class Services:
    """The watcher that Cursor and Grok Build share."""

    def __init__(self) -> None:
        self.enables = 0
        self.uninstalls = 0
        self.status = ABSENT
        self.error: Exception | None = None

    def enable(self, config: Config, *, interactive: bool) -> tuple[CursorSettings, ServiceStatus]:
        if self.error is not None:
            raise self.error
        self.enables += 1
        return CursorSettings(api_key="key"), RUNNING

    def uninstall(self, config: Config) -> None:
        self.uninstalls += 1


@pytest.fixture(autouse=True)
def services(monkeypatch: pytest.MonkeyPatch) -> Services:
    fake = Services()
    monkeypatch.setattr(cloud_cmd, "enable_cloud_watch", fake.enable)
    monkeypatch.setattr(cloud_cmd, "uninstall_cloud_watch_service", fake.uninstall)
    monkeypatch.setattr(cloud_cmd, "cloud_watch_service_status", lambda config: fake.status)
    return fake


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    path = tmp_path / "repo"
    path.mkdir()
    return path


def run(*args: str, **kwargs: object):
    return CliRunner().invoke(main, ["cloud", *args], **kwargs)


# -- add ----------------------------------------------------------------------


@pytest.mark.parametrize("command", ["add", "remove"])
def test_a_platform_is_required(command: str) -> None:
    result = run(command)

    assert result.exit_code == 2
    assert "Pick a platform: --cursor, --grok, --copilot" in result.output


def test_claude_is_not_a_cloud_platform() -> None:
    result = run("add", "--claude")

    assert result.exit_code == 2
    assert "No such option" in result.output


def test_add_writes_the_hooks_and_starts_the_watcher(repo: Path, services: Services) -> None:
    result = run("add", "--cursor", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert (repo / CURSOR_HOOKS).is_file()
    assert services.enables == 1
    assert "Cursor hooks" in result.output
    assert "Watcher started (launchd)" in result.output
    assert "Commit the new files, then set these in each cloud environment:" in result.output
    assert "Grok" not in result.output


def test_add_defaults_to_the_current_directory(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(repo)

    result = run("add", "--copilot")

    assert result.exit_code == 0, result.output
    assert (repo / COPILOT_HOOKS).is_file()


def test_add_every_platform(repo: Path, services: Services) -> None:
    result = run("add", *EVERY_PLATFORM, "--dir", str(repo))

    assert result.exit_code == 0, result.output
    for path in (CURSOR_HOOKS, GROK_HOOKS, COPILOT_HOOKS, AGENT_ENVIRONMENT, COPILOT_WORKFLOW):
        assert (repo / path).is_file(), path
    assert "thrdi" in (repo / AGENT_ENVIRONMENT).read_text(encoding="utf-8")
    # Cursor and Grok Build share a watcher; Copilot has none.
    assert services.enables == 1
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
    assert services.enables == 1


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
    result = run("add", "--cursor", "--no-watcher", "--dir", str(repo), input="")

    assert result.exit_code == 0, result.output
    assert (repo / CURSOR_HOOKS).is_file()
    assert services.enables == 0
    assert " watcher\n" not in result.output


def test_add_no_hooks_only_starts_the_watcher(repo: Path, services: Services) -> None:
    result = run("add", "--grok", "--no-hooks", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert list(repo.iterdir()) == []
    assert services.enables == 1
    assert "\nSet these in each cloud environment:" in result.output


def test_add_leaves_a_running_watcher_alone(repo: Path, services: Services) -> None:
    services.status = RUNNING

    result = run("add", "--cursor", "--grok", "--dir", str(repo), input="")

    assert result.exit_code == 0, result.output
    assert services.enables == 0
    assert result.output.count("Watcher already running (launchd)") == 1


def test_add_needs_something_to_do(repo: Path, services: Services) -> None:
    result = run("add", "--cursor", "--no-hooks", "--no-watcher", "--dir", str(repo))

    assert result.exit_code == 2
    assert "leave nothing to do" in result.output
    assert list(repo.iterdir()) == []
    assert services.enables == 0


def test_add_goes_on_after_one_platform_fails(repo: Path, services: Services) -> None:
    (repo / ".cursor").mkdir()
    (repo / CURSOR_HOOKS).write_text("{not json", encoding="utf-8")

    result = run("add", "--cursor", "--copilot", "--no-watcher", "--dir", str(repo))

    assert result.exit_code == 1
    assert "Error: " in result.output
    assert (repo / CURSOR_HOOKS).read_text(encoding="utf-8") == "{not json"
    assert (repo / COPILOT_HOOKS).is_file()


@pytest.mark.parametrize("error", [ServiceError("launchctl said no"), ValueError("bad unit")])
def test_add_reports_a_watcher_failure(repo: Path, services: Services, error: Exception) -> None:
    services.error = error

    result = run("add", "--cursor", "--dir", str(repo))

    assert result.exit_code == 1
    assert str(error) in result.output
    assert (repo / CURSOR_HOOKS).is_file()


# -- where the notes say to send traces ----------------------------------------


def notes(repo: Path, *args: str) -> str:
    result = run("add", *EVERY_PLATFORM, "--no-watcher", "--dir", str(repo), *args)
    assert result.exit_code == 0, result.output
    return result.output


def test_notes_show_both_destinations_when_none_is_known(repo: Path) -> None:
    output = notes(repo)

    # Once per platform.
    assert output.count(LOGFIRE_LINE) == 3
    assert output.count(OTLP_LINE) == 3
    assert output.count("or, for another OTLP endpoint:") == 3
    assert "  Secret THIRDEYE_OTEL_ENDPOINT=<OTLP/HTTP URL>" in output


@pytest.mark.parametrize(("destination", "shown", "hidden"), [
    ("logfire", LOGFIRE_LINE, OTLP_LINE),
    ("otlp", OTLP_LINE, LOGFIRE_LINE),
])  # fmt: skip
def test_notes_follow_the_destination_flag(
    repo: Path, destination: str, shown: str, hidden: str
) -> None:
    output = notes(repo, "--destination", destination)

    assert output.count(shown) == 3
    assert hidden not in output
    assert "or, for another" not in output


def test_notes_follow_a_saved_logfire_token(repo: Path) -> None:
    Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="write-secret"))

    output = notes(repo)

    assert LOGFIRE_LINE in output
    assert OTLP_LINE not in output
    assert "write-secret" not in output


def test_notes_follow_a_saved_otlp_endpoint(repo: Path) -> None:
    endpoint = OtelSettings(endpoint="https://collector.example/v1/traces", enabled=True)
    Config.load().write_otel_endpoints([endpoint])

    output = notes(repo)

    assert OTLP_LINE in output
    assert "THIRDEYE_OTEL_HEADERS=" in output
    assert LOGFIRE_LINE not in output
    assert "collector.example" not in output


def test_the_destination_flag_overrides_saved_settings(repo: Path) -> None:
    Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="write-secret"))

    output = notes(repo, "--destination", "otlp")

    assert OTLP_LINE in output
    assert LOGFIRE_LINE not in output


def test_notes_show_both_when_both_are_saved(repo: Path) -> None:
    config = Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="w"))
    config.write_otel_endpoints([OtelSettings(endpoint="https://collector.example", enabled=True)])

    output = notes(repo)

    assert LOGFIRE_LINE in output
    assert OTLP_LINE in output


# -- remove -------------------------------------------------------------------


def test_remove_takes_out_the_hooks_and_keeps_the_watcher(repo: Path, services: Services) -> None:
    assert run("add", *EVERY_PLATFORM, "--dir", str(repo)).exit_code == 0

    result = run("remove", *EVERY_PLATFORM, "--dir", str(repo))

    assert result.exit_code == 0, result.output
    for path in (CURSOR_HOOKS, GROK_HOOKS, COPILOT_HOOKS):
        assert not (repo / path).exists(), path
    assert services.uninstalls == 0


def test_remove_one_platform_leaves_the_others(repo: Path) -> None:
    assert run("add", "--cursor", "--grok", "--no-watcher", "--dir", str(repo)).exit_code == 0

    result = run("remove", "--cursor", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert not (repo / CURSOR_HOOKS).exists()
    assert (repo / GROK_HOOKS).is_file()


def test_remove_watcher_stops_the_shared_watcher_once(repo: Path, services: Services) -> None:
    result = run("remove", *EVERY_PLATFORM, "--watcher", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert services.uninstalls == 1


def test_remove_clear_credentials(repo: Path, services: Services) -> None:
    Config.load().write_cursor_settings(CursorSettings(api_key="cloud-key"))

    result = run("remove", "--grok", "--watcher", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert Config.load().persisted_cursor_settings().api_key == "cloud-key"

    result = run("remove", "--grok", "--watcher", "--clear-credentials", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert Config.load().persisted_cursor_settings().api_key is None
    assert "cloud-key" not in result.output


def test_remove_watcher_can_leave_the_hooks(repo: Path, services: Services) -> None:
    assert run("add", "--cursor", "--no-watcher", "--dir", str(repo)).exit_code == 0

    result = run("remove", "--cursor", "--watcher", "--no-hooks", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert services.uninstalls == 1
    assert (repo / CURSOR_HOOKS).is_file()


def test_remove_no_hooks_needs_watcher(repo: Path) -> None:
    result = run("remove", "--cursor", "--no-hooks", "--dir", str(repo))

    assert result.exit_code == 2
    assert "leaves nothing to do" in result.output


def test_remove_clear_credentials_needs_watcher(repo: Path, services: Services) -> None:
    result = run("remove", "--cursor", "--clear-credentials", "--dir", str(repo))

    assert result.exit_code == 2
    assert "--clear-credentials needs --watcher" in result.output


def test_remove_leaves_settings_it_cannot_read(repo: Path) -> None:
    (repo / ".cursor").mkdir()
    (repo / CURSOR_HOOKS).write_text("{not json", encoding="utf-8")

    result = run("remove", "--cursor", "--dir", str(repo))

    assert result.exit_code == 1
    assert (repo / CURSOR_HOOKS).read_text(encoding="utf-8") == "{not json"


# -- status -------------------------------------------------------------------


def test_status_covers_every_platform_by_default(repo: Path, services: Services) -> None:
    assert run("add", "--copilot", "--no-watcher", "--dir", str(repo)).exit_code == 0
    services.status = RUNNING

    report = json.loads(run("status", "--dir", str(repo), "--json").output)

    assert report["dir"] == str(repo)
    platforms = report["platforms"]
    assert list(platforms) == ["cursor", "grok", "copilot"]
    assert platforms["cursor"]["hooks"] == {"installed": False}
    assert platforms["cursor"]["watcher"]["service"]["pid"] == 42
    assert platforms["grok"]["watcher"] == platforms["cursor"]["watcher"]
    assert platforms["copilot"] == {"hooks": {"installed": True, "workflow": True}, "watcher": None}


def test_status_of_one_platform(repo: Path) -> None:
    report = json.loads(run("status", "--copilot", "--dir", str(repo), "--json").output)

    assert list(report["platforms"]) == ["copilot"]


def test_status_never_contains_a_key(repo: Path) -> None:
    Config.load().write_cursor_settings(CursorSettings(api_key="cloud-key"))

    for args in ((), ("--json",)):
        result = run("status", "--dir", str(repo), *args)

        assert result.exit_code == 0, result.output
        assert "cloud-key" not in result.output
    assert json.loads(result.output)["platforms"]["cursor"]["watcher"]["credential"] is True


def test_status_text(repo: Path, services: Services) -> None:
    assert run("add", "--cursor", "--no-watcher", "--dir", str(repo)).exit_code == 0
    services.status = RUNNING

    result = run("status", "--dir", str(repo))

    assert result.exit_code == 0, result.output
    assert result.output.startswith(f"Cursor\n  hooks        : installed in {repo}\n")
    assert "  watcher      : running (launchd)" in result.output
    assert "  credential   : Cloud API key missing" in result.output
    assert "  sessions     : 0" in result.output
    assert "  last sync    : never" in result.output
    assert result.output.endswith(
        f"Copilot\n  hooks        : not installed in {repo}\n  watcher      : none needed\n"
    )


# -- sync ---------------------------------------------------------------------


@pytest.fixture
def passes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def fake_sync(config: Config, **kwargs: object) -> SimpleNamespace:
        calls.append(kwargs)
        return SimpleNamespace(
            agents_seen=2, runs_seen=5, runs_synced=3, runs_skipped=1, runs_active=1, runs_errored=0
        )

    monkeypatch.setattr(cloud_cmd, "sync_cloud_agents", fake_sync)
    return calls


@pytest.mark.parametrize("flags", [("--grok",), ("--cursor",), ("--cursor", "--grok")])
def test_sync_runs_once(passes: list[dict[str, object]], flags: tuple[str, ...]) -> None:
    result = run("sync", *flags)

    assert result.exit_code == 0, result.output
    assert "  2 agents, 5 runs: 3 synced, 1 skipped, 1 active, 0 errored\n" in result.output
    assert passes == [{"since": None}]


def test_sync_without_a_platform_pulls_what_is_set_up(passes: list[dict[str, object]]) -> None:
    result = run("sync")

    assert result.exit_code == 1
    assert "run `thirdeye cloud add` first" in result.output

    Config.load().write_cursor_settings(CursorSettings(api_key="cloud-key"))
    result = run("sync")

    assert result.output.startswith("Cursor and Grok Build\n")
    assert len(passes) == 1


def test_sync_copilot_has_nothing_to_pull(passes: list[dict[str, object]]) -> None:
    result = run("sync", "--copilot", "--grok")

    assert result.exit_code == 0, result.output
    assert "Copilot\n  Nothing to pull" in result.output
    assert len(passes) == 1


@pytest.mark.parametrize(
    ("text", "duration"),
    [("7d", timedelta(days=7)), ("3h", timedelta(hours=3)), ("15m", timedelta(minutes=15))],
)
def test_sync_since(passes: list[dict[str, object]], text: str, duration: timedelta) -> None:
    before = datetime.now(UTC)

    result = run("sync", "--grok", "--since", text)

    assert result.exit_code == 0, result.output
    [call] = passes
    assert before - duration <= call["since"] <= datetime.now(UTC) - duration


@pytest.mark.parametrize("text", ["", "7", "d", "1w", "-1d", "1.5h", "7d ", "999999999999d"])
def test_sync_rejects_bad_since(passes: list[dict[str, object]], text: str) -> None:
    result = run("sync", "--grok", "--since", text)

    assert result.exit_code == 2
    assert "--since" in result.output
    assert passes == []


def test_sync_reports_a_failure_and_exits_1(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise ValueError("no Cloud API key")

    monkeypatch.setattr(cloud_cmd, "sync_cloud_agents", fail)

    result = run("sync", "--cursor")

    assert result.exit_code == 1
    assert "  Error: no Cloud API key\n" in result.output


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
            return [Meta("c1", "cursor"), Meta("g1", "grok"), Meta("p1", "copilot")]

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
    result = run("list", "--cursor", "--copilot", "--tree")

    assert result.output == (
        "c1  [cursor]  /repo  ended  events=3\np1  [copilot]  /repo  ended  events=3\n"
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
def watches(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, object]]:
    calls: list[dict[str, object]] = []

    def watch(config: Config, **kwargs: object) -> None:
        calls.append(kwargs)

    monkeypatch.setattr(agents_cli, "watch_cloud_agents", watch)
    return calls


@pytest.mark.parametrize("flags", [("--cursor",), ("--grok",), ("--cursor", "--grok")])
def test_watch(watches: list[dict[str, object]], flags: tuple[str, ...]) -> None:
    result = run("watch", *flags, "--interval", "2")

    assert result.exit_code == 0, result.output
    [call] = watches
    assert (call["interval"], call["agent_id"], call["export"]) == (2.0, None, True)


@pytest.mark.parametrize(
    ("args", "code", "message"),
    [
        ((), 2, "Pick a platform"),
        (("--copilot",), 1, "nothing to watch"),
        (("--grok", "--interval", "0"), 2, "at least 0.1 seconds"),
        (("--grok", "--interval", "nan"), 2, "--interval"),
    ],
)
def test_watch_errors(
    watches: list[dict[str, object]], args: tuple[str, ...], code: int, message: str
) -> None:
    result = run("watch", *args)

    assert result.exit_code == code
    assert message in result.output
    assert watches == []


# -- setup --------------------------------------------------------------------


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
    for name in ("THIRDEYE_LOGFIRE_TOKEN", "THIRDEYE_OTEL_ENDPOINT", "THIRDEYE_OTEL_HEADERS"):
        assert f"{name}: ${{{{ secrets.{name} }}}}" in result.stdout
    assert "copilot-setup-steps.yml" in result.stderr


@pytest.mark.parametrize(
    ("args", "message"),
    [((), "Pick a platform"), (("--cursor", "--copilot"), "one platform's file at a time")],
)
def test_setup_errors(args: tuple[str, ...], message: str) -> None:
    result = run("setup", *args)

    assert result.exit_code == 2
    assert message in result.output
    assert result.stdout == ""
