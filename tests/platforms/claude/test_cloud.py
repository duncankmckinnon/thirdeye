from __future__ import annotations

import json
from pathlib import Path

import pytest

from thirdeye.platforms.claude.cloud import (
    is_cloud,
    remote_session,
    should_skip_project_hook,
)
from thirdeye.platforms.claude.constants import HOOK_EVENTS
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


STOP = HOOK_EVENTS["Stop"]
PROJECT = {"THIRDEYE_CLAUDE_PROJECT": "1"}


def test_skip_only_for_local_project_hook_with_user_hooks(tmp_path: Path) -> None:
    installed = tmp_path / "settings.json"
    ClaudePlatform(installed).install()
    empty = tmp_path / "none.json"
    cloud = {**PROJECT, "CLAUDE_CODE_REMOTE": "true"}
    assert should_skip_project_hook(STOP, PROJECT, user_settings=installed) is True
    assert should_skip_project_hook(STOP, PROJECT, user_settings=empty) is False
    assert should_skip_project_hook(STOP, {}, user_settings=installed) is False
    assert should_skip_project_hook(STOP, cloud, user_settings=installed) is False


def test_skip_is_decided_per_hook(tmp_path: Path) -> None:
    installed = tmp_path / "settings.json"
    ClaudePlatform(installed).install()
    settings = json.loads(installed.read_text(encoding="utf-8"))
    settings["hooks"] = {e: settings["hooks"][e] for e in ("Stop", "SessionStart")}
    installed.write_text(json.dumps(settings), encoding="utf-8")

    skipped = {
        event
        for event, script in HOOK_EVENTS.items()
        if should_skip_project_hook(script, PROJECT, user_settings=installed)
    }

    assert skipped == {"Stop", "SessionStart"}


@pytest.mark.parametrize("hooks", [[], {"Stop": None}, {"Stop": ["x", {"hooks": ["y"]}]}])
def test_malformed_user_hooks_do_not_skip(tmp_path: Path, hooks: object) -> None:
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"hooks": hooks}), encoding="utf-8")
    assert should_skip_project_hook(STOP, PROJECT, user_settings=path) is False
