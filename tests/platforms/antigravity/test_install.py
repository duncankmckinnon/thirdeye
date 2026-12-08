from __future__ import annotations

import json
from pathlib import Path

from thirdeye.platforms.antigravity.constants import (
    FLAT_EVENTS,
    HOOK_BIN_NAME,
    HOOK_KEY,
    PLUGIN_NAME,
    TOOL_EVENTS,
)
from thirdeye.platforms.antigravity.install import AntigravityPlatform


def test_install_creates_plugin_manifest_and_hooks(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins" / "thirdeye"
    platform = AntigravityPlatform(plugin_dir=plugin_dir, config_file=tmp_path / "config.json")

    assert platform.is_installed() is False
    platform.install()
    assert platform.is_installed() is True

    manifest = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    assert manifest["name"] == PLUGIN_NAME
    assert manifest["displayName"] == "thirdeye"
    assert manifest["description"]

    hooks_doc = json.loads((plugin_dir / "hooks.json").read_text(encoding="utf-8"))
    spec = hooks_doc[HOOK_KEY]
    for event in FLAT_EVENTS:
        assert isinstance(spec[event], list) and len(spec[event]) == 1
        assert spec[event][0]["type"] == "command"
        assert HOOK_BIN_NAME in spec[event][0]["command"]
    for event in TOOL_EVENTS:
        assert isinstance(spec[event], list) and len(spec[event]) == 1
        assert spec[event][0]["matcher"] == "*"
        assert HOOK_BIN_NAME in spec[event][0]["hooks"][0]["command"]
    assert "PreToolUse" not in spec


def test_install_is_idempotent_and_preserves_other_hooks(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins" / "thirdeye"
    plugin_dir.mkdir(parents=True)
    (plugin_dir / "hooks.json").write_text(
        json.dumps({"other-hook": {"Stop": [{"type": "command", "command": "echo hi"}]}}),
        encoding="utf-8",
    )

    platform = AntigravityPlatform(plugin_dir=plugin_dir, config_file=tmp_path / "config.json")
    platform.install()
    first = (plugin_dir / "hooks.json").read_text(encoding="utf-8")
    platform.install()
    second = (plugin_dir / "hooks.json").read_text(encoding="utf-8")
    assert first == second

    hooks_doc = json.loads(second)
    assert "other-hook" in hooks_doc
    assert HOOK_KEY in hooks_doc


def test_uninstall_removes_empty_plugin_dir_cleanly(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins" / "thirdeye"
    platform = AntigravityPlatform(plugin_dir=plugin_dir, config_file=tmp_path / "config.json")
    platform.install()
    assert platform.is_installed() is True

    platform.uninstall()
    assert platform.is_installed() is False
    assert not (plugin_dir / "hooks.json").exists()
    assert not (plugin_dir / "plugin.json").exists()
    assert not plugin_dir.exists()


def test_uninstall_preserves_manifest_when_skills_are_present(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins" / "thirdeye"
    platform = AntigravityPlatform(plugin_dir=plugin_dir, config_file=tmp_path / "config.json")
    platform.install()

    skill_file = plugin_dir / "skills" / "use-thirdeye" / "SKILL.md"
    skill_file.parent.mkdir(parents=True)
    skill_file.write_text("# skill\n", encoding="utf-8")

    platform.uninstall()
    assert platform.is_installed() is False
    assert not (plugin_dir / "hooks.json").exists()
    assert (plugin_dir / "plugin.json").is_file()
    assert skill_file.is_file()


def test_is_disabled_in_config_reads_without_mutating(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "plugins" / "thirdeye"
    config_file = tmp_path / "config.json"
    original = json.dumps(
        {
            "userSettings": {"theme": "dark"},
            "plugins": {"thirdeye": {"enabled": False}},
        },
        indent=2,
    )
    config_file.write_text(original, encoding="utf-8")

    platform = AntigravityPlatform(plugin_dir=plugin_dir, config_file=config_file)
    assert platform.is_disabled_in_config() is True

    platform.install()
    assert config_file.read_text(encoding="utf-8") == original

    config_file.write_text(
        json.dumps({"plugins": {"thirdeye": {"enabled": True}}}), encoding="utf-8"
    )
    assert platform.is_disabled_in_config() is False


def test_default_paths_respect_isolated_home() -> None:
    platform = AntigravityPlatform()
    assert platform.plugin_dir == Path.home() / ".gemini" / "config" / "plugins" / "thirdeye"
