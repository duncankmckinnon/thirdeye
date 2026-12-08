from __future__ import annotations

import json
from pathlib import Path

import pytest

from thirdeye.platforms.grok.constants import HOOK_BIN_NAME, HOOK_TIMEOUT_S, TRACED_EVENTS
from thirdeye.platforms.grok.install import GrokPlatform


def test_install_creates_hooks_file_with_all_traced_events(tmp_path: Path) -> None:
    hooks_file = tmp_path / ".grok" / "hooks" / "thirdeye.json"
    platform = GrokPlatform(hooks_file=hooks_file)

    assert platform.is_installed() is False
    platform.install()
    assert platform.is_installed() is True

    data = json.loads(hooks_file.read_text(encoding="utf-8"))
    hooks = data["hooks"]
    assert set(hooks.keys()) == set(TRACED_EVENTS)
    assert len(TRACED_EVENTS) == 13
    assert "PreToolUse" not in hooks

    for event in TRACED_EVENTS:
        groups = hooks[event]
        assert isinstance(groups, list) and len(groups) == 1
        handlers = groups[0]["hooks"]
        assert isinstance(handlers, list) and len(handlers) == 1
        assert handlers[0]["type"] == "command"
        assert HOOK_BIN_NAME in handlers[0]["command"]
        assert handlers[0]["timeout"] == HOOK_TIMEOUT_S


def test_install_respects_grok_home_env_and_home_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    custom_grok_home = tmp_path / "custom-grok"
    monkeypatch.setenv("GROK_HOME", str(custom_grok_home))

    platform = GrokPlatform()
    assert platform.hooks_file == custom_grok_home / "hooks" / "thirdeye.json"
    platform.install()
    assert (custom_grok_home / "hooks" / "thirdeye.json").is_file()
    assert platform.is_installed() is True

    monkeypatch.delenv("GROK_HOME")
    monkeypatch.setattr("thirdeye.platforms.grok.install.HOOKS_FILE", tmp_path / "redirect.json")
    fallback = GrokPlatform()
    assert fallback.hooks_file == tmp_path / "redirect.json"


def test_install_is_idempotent_and_preserves_unrelated_hooks(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks" / "thirdeye.json"
    hooks_file.parent.mkdir(parents=True)
    hooks_file.write_text(
        json.dumps(
            {
                "hooks": {
                    "SessionStart": [
                        {"hooks": [{"type": "command", "command": "/usr/local/bin/other-hook"}]}
                    ]
                },
                "customKey": True,
            }
        ),
        encoding="utf-8",
    )

    platform = GrokPlatform(hooks_file=hooks_file)
    platform.install()
    first = hooks_file.read_text(encoding="utf-8")
    platform.install()
    second = hooks_file.read_text(encoding="utf-8")
    assert first == second

    data = json.loads(second)
    assert data["customKey"] is True
    assert len(data["hooks"]["SessionStart"]) == 2
    assert data["hooks"]["SessionStart"][0]["hooks"][0]["command"] == "/usr/local/bin/other-hook"


def test_uninstall_removes_only_ours_and_deletes_empty_file(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks" / "thirdeye.json"
    platform = GrokPlatform(hooks_file=hooks_file)
    platform.install()
    assert platform.is_installed() is True

    platform.uninstall()
    assert platform.is_installed() is False
    assert not hooks_file.exists()


def test_uninstall_preserves_unrelated_hooks_and_shared_groups(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks" / "thirdeye.json"
    hooks_file.parent.mkdir(parents=True)
    hooks_file.write_text(
        json.dumps(
            {
                "hooks": {
                    "Stop": [
                        {
                            "hooks": [
                                {"type": "command", "command": "/usr/local/bin/other-stop"},
                                {"type": "command", "command": f"/opt/bin/{HOOK_BIN_NAME}"},
                            ]
                        }
                    ]
                }
            }
        ),
        encoding="utf-8",
    )

    platform = GrokPlatform(hooks_file=hooks_file)
    platform.uninstall()
    assert hooks_file.is_file()
    data = json.loads(hooks_file.read_text(encoding="utf-8"))
    assert data["hooks"]["Stop"] == [
        {"hooks": [{"type": "command", "command": "/usr/local/bin/other-stop"}]}
    ]


def test_load_json_dict_handles_invalid_utf8_bytes(tmp_path: Path) -> None:
    hooks_file = tmp_path / "hooks" / "thirdeye.json"
    hooks_file.parent.mkdir(parents=True)
    hooks_file.write_bytes(b"\xff\xfe\x00\x01")

    platform = GrokPlatform(hooks_file=hooks_file)
    assert platform.is_installed() is False
    platform.install()
    assert platform.is_installed() is True
