"""Install and manage the local Antigravity plugin for thirdeye tracing.

Antigravity auto-discovers global plugins under ``~/.gemini/config/plugins/<dir>/``.
A native plugin requires ``plugin.json`` and places its ``hooks.json`` directly at
the plugin root. Bundling thirdeye's hooks inside its own plugin directory avoids
mutating a shared user-edited ``~/.gemini/config/hooks.json`` and lets users
pause/resume or inspect thirdeye from Antigravity's Plugins UI.

Antigravity records per-plugin disablement in ``~/.gemini/config/config.json``,
which also stores unrelated user settings and permission grants. This module
only ever reads that file (to warn when the plugin is disabled) and never writes
to it.
"""

from __future__ import annotations

import json
import shutil  # noqa: F401  -- kept importable so tests can monkeypatch shutil.which
from pathlib import Path
from typing import Any

from thirdeye.platforms.antigravity.constants import (
    DISPLAY_NAME,
    FLAT_EVENTS,
    HOOK_BIN_NAME,
    HOOK_KEY,
    HOOK_TIMEOUT_S,
    PLATFORM_NAME,
    PLUGIN_DESCRIPTION,
    PLUGIN_DISPLAY_NAME,
    PLUGIN_HOMEPAGE,
    PLUGIN_NAME,
    PLUGIN_REPOSITORY,
    TOOL_EVENTS,
    default_antigravity_config_file,
    default_plugin_dir,
)
from thirdeye.platforms.base import Platform, command_matches, resolve_command


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def _handler_is_ours(entry: object) -> bool:
    return isinstance(entry, dict) and command_matches(entry.get("command"), HOOK_BIN_NAME)


def _flat_event_installed(entries: object) -> bool:
    return isinstance(entries, list) and any(_handler_is_ours(entry) for entry in entries)


def _tool_event_installed(groups: object) -> bool:
    if not isinstance(groups, list):
        return False
    for group in groups:
        if not isinstance(group, dict):
            continue
        hooks = group.get("hooks")
        if isinstance(hooks, list) and any(_handler_is_ours(entry) for entry in hooks):
            return True
    return False


def _has_other_plugin_contents(plugin_dir: Path) -> bool:
    """True when the plugin directory holds anything beyond plugin.json/hooks.json."""
    if not plugin_dir.is_dir():
        return False
    for child in plugin_dir.iterdir():
        if child.name in {"plugin.json", "hooks.json"}:
            continue
        if child.is_dir():
            if any(child.iterdir()):
                return True
        else:
            return True
    return False


class AntigravityPlatform(Platform):
    name = PLATFORM_NAME
    display_name = DISPLAY_NAME

    def __init__(
        self,
        plugin_dir: Path | None = None,
        config_file: Path | None = None,
    ) -> None:
        self._plugin_dir = plugin_dir if plugin_dir is not None else default_plugin_dir()
        self._config_file = (
            config_file if config_file is not None else default_antigravity_config_file()
        )

    @property
    def plugin_dir(self) -> Path:
        return self._plugin_dir

    @property
    def manifest_file(self) -> Path:
        return self._plugin_dir / "plugin.json"

    @property
    def hooks_file(self) -> Path:
        return self._plugin_dir / "hooks.json"

    def _build_manifest(self, existing: dict[str, Any]) -> dict[str, Any]:
        manifest = dict(existing)
        manifest["name"] = PLUGIN_NAME
        manifest["displayName"] = PLUGIN_DISPLAY_NAME
        manifest["description"] = PLUGIN_DESCRIPTION
        manifest["homepage"] = PLUGIN_HOMEPAGE
        manifest["repository"] = PLUGIN_REPOSITORY
        return manifest

    def _build_hook_spec(self, command: str) -> dict[str, Any]:
        handler = {"type": "command", "command": command, "timeout": HOOK_TIMEOUT_S}
        spec: dict[str, Any] = {}
        for event in FLAT_EVENTS:
            spec[event] = [dict(handler)]
        for event in TOOL_EVENTS:
            spec[event] = [{"matcher": "*", "hooks": [dict(handler)]}]
        return spec

    def install(self) -> None:
        manifest = self._build_manifest(_load_json_dict(self.manifest_file))
        _save_json(self.manifest_file, manifest)

        hooks_doc = _load_json_dict(self.hooks_file)
        command = resolve_command(HOOK_BIN_NAME)
        hooks_doc[HOOK_KEY] = self._build_hook_spec(command)
        _save_json(self.hooks_file, hooks_doc)

    def is_installed(self) -> bool:
        manifest = _load_json_dict(self.manifest_file)
        if not manifest:
            return False
        hooks_doc = _load_json_dict(self.hooks_file)
        spec = hooks_doc.get(HOOK_KEY)
        if not isinstance(spec, dict):
            return False
        if spec.get("enabled") is False:
            return False
        return all(_flat_event_installed(spec.get(event)) for event in FLAT_EVENTS) and all(
            _tool_event_installed(spec.get(event)) for event in TOOL_EVENTS
        )

    def is_disabled_in_config(self) -> bool:
        """Read-only check for whether the user disabled this plugin in Antigravity."""
        data = _load_json_dict(self._config_file)
        plugins = data.get("plugins")
        if not isinstance(plugins, dict):
            return False
        entry = plugins.get(self._plugin_dir.name)
        return isinstance(entry, dict) and entry.get("enabled") is False

    def uninstall(self) -> None:
        if self.hooks_file.is_file():
            hooks_doc = _load_json_dict(self.hooks_file)
            hooks_doc.pop(HOOK_KEY, None)
            if hooks_doc:
                _save_json(self.hooks_file, hooks_doc)
            else:
                self.hooks_file.unlink(missing_ok=True)

        if not self._plugin_dir.is_dir():
            return

        # Keep plugin.json and the directory when skills or other bundled files
        # are still present; otherwise remove the plugin directory cleanly.
        if not self.hooks_file.exists() and not _has_other_plugin_contents(self._plugin_dir):
            self.manifest_file.unlink(missing_ok=True)
            skills_dir = self._plugin_dir / "skills"
            if skills_dir.is_dir():
                try:
                    skills_dir.rmdir()
                except OSError:
                    pass
            try:
                self._plugin_dir.rmdir()
            except OSError:
                pass
