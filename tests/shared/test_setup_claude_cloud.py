from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest
from click.testing import CliRunner

from thirdeye._compat import service as compat_service
from thirdeye._compat.service import ServiceStatus
from thirdeye.cli import main
from thirdeye.config import Config
from thirdeye.platforms.claude.project_install import PROJECT_SETTINGS_REL, PROJECT_SHIM_REL

_ALL_PLATFORMS = ("claude", "codex", "cursor", "copilot", "antigravity", "grok", "opencode", "pi")
_TOKEN = "pylf_v1_us_readsecret"


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("thirdeye.commands.setup._install_new_skills", lambda _: "up to date")
    monkeypatch.setattr("thirdeye.commands.setup.logfire_cmd.is_available", lambda: False)


def _platforms(monkeypatch: pytest.MonkeyPatch, *, claude: bool = True) -> None:
    def fake(name: str, **_: object) -> MagicMock:
        platform = MagicMock()
        platform.display_name = name
        platform.is_installed.return_value = claude or name != "claude"
        return platform

    monkeypatch.setattr("thirdeye.commands.setup.add_commands._resolve_platform", fake)


def _services(monkeypatch: pytest.MonkeyPatch, *, running: bool = False) -> list[object]:
    installed: list[object] = []

    def status(spec: object, *, backend: str | None = None) -> ServiceStatus:
        return ServiceStatus(backend="launchd", installed=running, running=running)

    def install(spec: object, *, backend: str | None = None) -> ServiceStatus:
        installed.append(spec)
        return ServiceStatus(backend="launchd", installed=True, running=True, pid=7)

    monkeypatch.setattr(compat_service, "service_status", status)
    monkeypatch.setattr(compat_service, "install_service", install)
    return installed


def _logfire(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    queries: list[object] = []

    class FakeTransport:
        def __init__(self, config: Config) -> None:
            self.token = config.logfire.read_token

        def fetch(self, **kwargs: object) -> None:
            queries.append(self.token)

    monkeypatch.setattr("thirdeye.commands.claude.LogfireTransport", FakeTransport)
    return queries


def test_setup_does_not_offer_cloud_sessions_without_claude_tracing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _platforms(monkeypatch, claude=False)
    installed = _services(monkeypatch)

    # Decline Claude Code tracing, then Cloud Agents; nothing else is asked.
    result = CliRunner().invoke(main, ["setup"], input="none\nn\n")

    assert result.exit_code == 0, result.output
    assert (
        "Claude Code cloud sessions: skipped (Claude Code tracing is not set up)" in result.output
    )
    assert installed == []


def test_setup_can_decline_cloud_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    _platforms(monkeypatch)
    installed = _services(monkeypatch)

    result = CliRunner().invoke(main, ["setup"], input="n\nn\n")

    assert result.exit_code == 0, result.output
    assert "Claude Code cloud sessions: skipped" in result.output
    assert installed == []
    assert Config.load().persisted_logfire_settings().read_token is None


def test_setup_saves_the_read_token_checks_it_and_starts_the_watcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _platforms(monkeypatch)
    installed = _services(monkeypatch)
    queries = _logfire(monkeypatch)

    result = CliRunner().invoke(main, ["setup"], input=f"n\ny\n{_TOKEN}\n")

    assert result.exit_code == 0, result.output
    assert "Claude Code cloud sessions: enabled (launchd)" in result.output
    assert _TOKEN not in result.output
    assert queries == [_TOKEN]
    assert len(installed) == 1
    assert "--claude" in installed[0].argv and "watch" in installed[0].argv  # type: ignore[attr-defined]
    assert Config.load().persisted_logfire_settings().read_token == _TOKEN
    # Not a git repository, so the hooks are pointed to rather than offered.
    assert "thirdeye cloud add --claude" in result.output
    assert not Path(PROJECT_SHIM_REL).exists()


def test_setup_does_not_start_the_watcher_when_the_token_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _platforms(monkeypatch)
    installed = _services(monkeypatch)

    class Rejecting:
        def __init__(self, config: Config) -> None:
            pass

        def fetch(self, **kwargs: object) -> None:
            raise RuntimeError(f"401 for {_TOKEN}")

    monkeypatch.setattr("thirdeye.commands.claude.LogfireTransport", Rejecting)

    result = CliRunner().invoke(main, ["setup"], input=f"n\ny\n{_TOKEN}\n")

    assert result.exit_code != 0
    assert "could not query Logfire" in result.output
    assert _TOKEN not in result.output
    assert installed == []


def test_setup_offers_the_repository_hooks_at_a_git_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _platforms(monkeypatch)
    _services(monkeypatch)
    _logfire(monkeypatch)
    Path(".git").mkdir()

    result = CliRunner().invoke(main, ["setup"], input=f"n\ny\n{_TOKEN}\ny\n")

    assert result.exit_code == 0, result.output
    assert Path(PROJECT_SHIM_REL).is_file()
    assert "thirdeye_hook.sh" in Path(PROJECT_SETTINGS_REL).read_text(encoding="utf-8")
    assert "THIRDEYE_LOGFIRE_TOKEN" in result.output


def test_setup_leaves_the_repository_alone_when_hooks_are_declined(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _platforms(monkeypatch)
    _services(monkeypatch)
    _logfire(monkeypatch)
    Path(".git").mkdir()

    result = CliRunner().invoke(main, ["setup"], input=f"n\ny\n{_TOKEN}\nn\n")

    assert result.exit_code == 0, result.output
    assert not Path(".claude").exists()


def test_setup_reuses_a_saved_read_token(monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    _platforms(monkeypatch)
    installed = _services(monkeypatch)
    config = Config.load()
    config.write_logfire_settings(replace(config.persisted_logfire_settings(), read_token=_TOKEN))

    result = CliRunner().invoke(main, ["setup"], input="n\ny\n")

    assert result.exit_code == 0, result.output
    assert "Claude Code cloud sessions: enabled (launchd)" in result.output
    assert len(installed) == 1


def test_setup_reports_a_running_watcher_without_asking(monkeypatch: pytest.MonkeyPatch) -> None:
    _platforms(monkeypatch)
    installed = _services(monkeypatch, running=True)

    result = CliRunner().invoke(main, ["setup"], input="")

    assert result.exit_code == 0, result.output
    assert "Claude Code cloud sessions: already running (launchd)" in result.output
    assert installed == []
