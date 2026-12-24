from __future__ import annotations

from pathlib import Path

import pytest

from thirdeye.platforms.claude.cloud import (
    is_cloud,
    remote_session,
    should_skip_project_hook,
)
from thirdeye.platforms.claude.install import ClaudePlatform


@pytest.mark.parametrize(
    "value,expected",
    [("true", True), ("TRUE", True), ("1", True), ("yes", True), ("", False), ("false", False)],
)
def test_is_cloud(value: str, expected: bool) -> None:
    assert is_cloud({"CLAUDE_CODE_REMOTE": value}) is expected


def test_is_cloud_reads_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    assert is_cloud() is True
    assert is_cloud({}) is False


def test_remote_session_builds_url() -> None:
    assert remote_session({"CLAUDE_CODE_REMOTE_SESSION_ID": "cse_abc"}) == {
        "remote_session_id": "cse_abc",
        "remote_url": "https://claude.ai/code/session_abc",
    }
    assert remote_session({}) == {}


def test_skip_only_for_local_project_hook_with_user_hooks(tmp_path: Path) -> None:
    installed = tmp_path / "settings.json"
    ClaudePlatform(installed).install()
    empty = tmp_path / "none.json"
    project = {"THIRDEYE_CLAUDE_PROJECT": "1"}
    assert should_skip_project_hook(project, user_settings=installed) is True
    assert should_skip_project_hook(project, user_settings=empty) is False
    assert should_skip_project_hook({}, user_settings=installed) is False
    assert (
        should_skip_project_hook({**project, "CLAUDE_CODE_REMOTE": "true"}, user_settings=installed)
        is False
    )
