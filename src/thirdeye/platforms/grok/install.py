"""Install and manage passive Grok Build CLI hooks in ``$GROK_HOME/hooks/thirdeye.json``."""

from __future__ import annotations

import json
import os
import shlex
import shutil  # noqa: F401  -- kept importable so tests can monkeypatch shutil.which
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import thirdeye._compat as _compat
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
    is_cloud_hosting,
)

HOOKS_FILE = GROK_HOOKS_FILE

_PROJECT_SHIM_NAME = "thirdeye_hook.sh"
_PROJECT_HOOK_COMMAND = f"sh .grok/hooks/{_PROJECT_SHIM_NAME}"
_PROJECT_SHIM_SOURCE = r"""#!/bin/sh
# Fail-open project-scoped Grok Build hook shim for thirdeye.

_find_bin() {
  if _found=$(command -v thirdeye-grok-hook 2>/dev/null) \
    && [ -n "$_found" ] && [ -f "$_found" ] && [ -x "$_found" ]; then
    printf '%s\n' "$_found"
    return 0
  fi
  for _dir in \
    "${UV_TOOL_BIN_DIR:-}" \
    "${XDG_BIN_HOME:-}" \
    "${HOME:+$HOME/.local/bin}" \
    "${HOME:+$HOME/.cargo/bin}"
  do
    [ -n "$_dir" ] || continue
    for _name in thirdeye-grok-hook thirdeye-grok-hook.exe; do
      _candidate="$_dir/$_name"
      if [ -f "$_candidate" ] && [ -x "$_candidate" ]; then
        printf '%s\n' "$_candidate"
        return 0
      fi
    done
  done
  return 1
}

if _bin=$(_find_bin); then
  exec "$_bin" --project
fi

exit 0
"""


def _load_json_dict(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _atomic_write_text(path: Path, content: str, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if not _compat.IS_WINDOWS:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        fsops.replace(tmp_path, path)
        fsops.sync_directory(path.parent)
    except BaseException:
        fsops.unlink(tmp_path, missing_ok=True)
        raise


def _load_strict(path: Path) -> dict[str, Any]:
    try:
        raw = fsops.read_text(path, encoding="utf-8")
    except FileNotFoundError:
        return {"hooks": {}}
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} (comments/JSONC or syntax error): {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    hooks = data.get("hooks")
    if hooks is None and "hooks" not in data:
        data["hooks"] = {}
    elif not isinstance(hooks, dict):
        raise ValueError(f"Expected 'hooks' to be a JSON object in {path}")
    return data


def _save_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2) + "\n", mode=0o644)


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


def _split_command_tokens(command: str) -> list[str]:
    try:
        tokens = shlex.split(command, posix=not _compat.IS_WINDOWS)
    except ValueError:
        tokens = command.split()
    return [token.strip("\"'") for token in tokens if token.strip("\"'")]


def _token_matches_project_shim(token: str) -> bool:
    normalized = token.replace("\\", "/")
    if PurePosixPath(normalized).name == _PROJECT_SHIM_NAME:
        return True
    return normalized == f".grok/hooks/{_PROJECT_SHIM_NAME}" or normalized.endswith(
        f"/.grok/hooks/{_PROJECT_SHIM_NAME}"
    )


def _is_project_handler(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    command = entry.get("command")
    if not isinstance(command, str) or not command.strip():
        return False
    return any(_token_matches_project_shim(token) for token in _split_command_tokens(command))


def _event_project_installed(entries: object) -> bool:
    if not isinstance(entries, list):
        return False
    for group in entries:
        if not isinstance(group, dict):
            continue
        hooks = group.get("hooks")
        if isinstance(hooks, list) and any(_is_project_handler(h) for h in hooks):
            return True
    return False


def should_skip_project_hook(
    argv: Sequence[str] | None = None,
    *,
    event: str | None = None,
    global_hooks_file: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when a ``--project`` Grok hook invocation should defer to global hooks."""
    args = sys.argv[1:] if argv is None else argv
    if "--project" not in args:
        return False
    environ = os.environ if env is None else env
    if is_cloud_hosting(environ):
        return False
    if global_hooks_file is not None:
        target_file = global_hooks_file
    elif environ.get(GROK_HOME_ENV, "").strip():
        target_file = default_hooks_file()
    elif HOOKS_FILE != GROK_HOOKS_FILE:
        target_file = HOOKS_FILE
    else:
        target_file = default_hooks_file()
    hooks = _load_json_dict(target_file).get("hooks")
    if not isinstance(hooks, dict):
        return False
    if event:
        return _event_installed(hooks.get(event))
    return any(_event_installed(entries) for entries in hooks.values())


class GrokProjectHooks:
    """Manage project-scoped ``.grok/hooks/`` fail-open shim and hook config."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = Path(project_dir)
        self.hooks_file = self.project_dir / ".grok" / "hooks" / "thirdeye.json"
        self.shim_file = self.project_dir / ".grok" / "hooks" / _PROJECT_SHIM_NAME

    def validate(self) -> dict[str, Any]:
        """Validate ``.grok/hooks/thirdeye.json`` syntax before mutating project files."""
        return _load_strict(self.hooks_file)

    def install(self) -> dict[str, Any]:
        data = _load_strict(self.hooks_file)
        _atomic_write_text(self.shim_file, _PROJECT_SHIM_SOURCE, mode=0o755)

        hooks = data["hooks"]
        desired_handler = {
            "type": "command",
            "command": _PROJECT_HOOK_COMMAND,
            "timeout": HOOK_TIMEOUT_S,
        }
        for event in TRACED_EVENTS:
            entries = hooks.get(event)
            if not isinstance(entries, list):
                entries = []
            new_entries: list[Any] = []
            matched = False
            for group in entries:
                if (
                    isinstance(group, dict)
                    and isinstance(group.get("hooks"), list)
                    and any(_is_project_handler(h) for h in group["hooks"])
                ):
                    if not matched:
                        updated_hooks: list[Any] = []
                        replaced = False
                        for h in group["hooks"]:
                            if _is_project_handler(h):
                                if not replaced:
                                    updated = dict(h)
                                    updated.update(desired_handler)
                                    updated_hooks.append(updated)
                                    replaced = True
                            else:
                                updated_hooks.append(h)
                        new_entries.append({**group, "hooks": updated_hooks})
                        matched = True
                    else:
                        remaining_hooks = [h for h in group["hooks"] if not _is_project_handler(h)]
                        if remaining_hooks:
                            new_entries.append({**group, "hooks": remaining_hooks})
                else:
                    new_entries.append(group)
            if not matched:
                new_entries.append({"hooks": [dict(desired_handler)]})
            hooks[event] = new_entries

        _save_json(self.hooks_file, data)
        return {
            "hooks_file": self.hooks_file,
            "shim_file": self.shim_file,
            "events": list(TRACED_EVENTS),
        }

    def is_installed(self) -> bool:
        if not self.shim_file.is_file() or not self.hooks_file.is_file():
            return False
        hooks = _load_json_dict(self.hooks_file).get("hooks")
        if not isinstance(hooks, dict):
            return False
        return all(_event_project_installed(hooks.get(event)) for event in TRACED_EVENTS)

    def uninstall(self) -> None:
        if self.hooks_file.exists():
            data = _load_strict(self.hooks_file)
            hooks = data["hooks"]
            for event in list(hooks.keys()):
                entries = hooks[event]
                if not isinstance(entries, list):
                    continue
                filtered_groups: list[Any] = []
                for group in entries:
                    if isinstance(group, dict) and isinstance(group.get("hooks"), list):
                        remaining = [h for h in group["hooks"] if not _is_project_handler(h)]
                        if remaining:
                            filtered_groups.append({**group, "hooks": remaining})
                    else:
                        filtered_groups.append(group)
                if filtered_groups:
                    hooks[event] = filtered_groups
                else:
                    del hooks[event]
            extra_top_keys = {key for key in data if key != "hooks"}
            if not hooks and not extra_top_keys:
                fsops.unlink(self.hooks_file, missing_ok=True)
            else:
                _save_json(self.hooks_file, data)

        fsops.unlink(self.shim_file, missing_ok=True)
        hooks_dir = self.shim_file.parent
        if hooks_dir.is_dir():
            try:
                hooks_dir.rmdir()
            except OSError:
                pass
