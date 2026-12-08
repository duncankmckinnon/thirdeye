"""Install and manage passive Grok Build CLI hooks in ``$GROK_HOME/hooks/thirdeye.json``."""

from __future__ import annotations

import json
import os
import shutil  # noqa: F401  -- kept importable so tests can monkeypatch shutil.which
import tempfile
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops
from thirdeye.platforms.base import Platform, command_matches, resolve_command
from thirdeye.platforms.grok.constants import (
    DISPLAY_NAME,
    GROK_HOME_ENV,
    GROK_HOOKS_FILE,
    HOOK_BIN_NAME,
    HOOK_TIMEOUT_S,
    PLATFORM_NAME,
    TRACED_EVENTS,
    default_hooks_file,
)

HOOKS_FILE = GROK_HOOKS_FILE


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(data, indent=2) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        fsops.replace(tmp_name, path)
    except BaseException:
        fsops.unlink(Path(tmp_name), missing_ok=True)
        raise


def _handler_is_ours(entry: object) -> bool:
    return isinstance(entry, dict) and command_matches(entry.get("command"), HOOK_BIN_NAME)


def _event_installed(entries: object) -> bool:
    if not isinstance(entries, list):
        return False
    for group in entries:
        if not isinstance(group, dict):
            continue
        hooks = group.get("hooks")
        if isinstance(hooks, list) and any(_handler_is_ours(h) for h in hooks):
            return True
    return False


class GrokPlatform(Platform):
    """Passive hook installer for ``xai-org/grok-build`` (``grok`` CLI)."""

    name = PLATFORM_NAME
    display_name = DISPLAY_NAME

    def __init__(self, hooks_file: Path | None = None) -> None:
        self._explicit_hooks_file = hooks_file

    @property
    def hooks_file(self) -> Path:
        if self._explicit_hooks_file is not None:
            return self._explicit_hooks_file
        if os.environ.get(GROK_HOME_ENV, "").strip():
            return default_hooks_file()
        if HOOKS_FILE != GROK_HOOKS_FILE:
            return HOOKS_FILE
        return default_hooks_file()

    def install(self) -> None:
        path = self.hooks_file
        data = _load_json_dict(path)
        hooks = data.get("hooks")
        if not isinstance(hooks, dict):
            hooks = {}
            data["hooks"] = hooks

        command = resolve_command(HOOK_BIN_NAME)
        handler = {"type": "command", "command": command, "timeout": HOOK_TIMEOUT_S}
        for event in TRACED_EVENTS:
            entries = hooks.get(event)
            if not isinstance(entries, list):
                entries = []
                hooks[event] = entries
            if not _event_installed(entries):
                entries.append({"hooks": [dict(handler)]})

        _save_json(path, data)

    def is_installed(self) -> bool:
        path = self.hooks_file
        if not path.is_file():
            return False
        hooks = _load_json_dict(path).get("hooks")
        if not isinstance(hooks, dict):
            return False
        return all(_event_installed(hooks.get(event)) for event in TRACED_EVENTS)

    def uninstall(self) -> None:
        path = self.hooks_file
        if not path.is_file():
            return
        data = _load_json_dict(path)
        hooks = data.get("hooks")
        if not isinstance(hooks, dict):
            return

        changed = False
        for event in list(hooks.keys()):
            entries = hooks[event]
            if not isinstance(entries, list):
                continue
            filtered_groups: list[Any] = []
            for group in entries:
                if isinstance(group, dict) and isinstance(group.get("hooks"), list):
                    remaining = [h for h in group["hooks"] if not _handler_is_ours(h)]
                    if len(remaining) != len(group["hooks"]):
                        changed = True
                    if remaining:
                        filtered_groups.append({**group, "hooks": remaining})
                else:
                    filtered_groups.append(group)
            if filtered_groups:
                hooks[event] = filtered_groups
            else:
                del hooks[event]

        if not hooks:
            del data["hooks"]
            changed = True

        if not data:
            fsops.unlink(path, missing_ok=True)
        elif changed:
            _save_json(path, data)
