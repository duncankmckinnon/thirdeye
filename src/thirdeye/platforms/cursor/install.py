from __future__ import annotations

import json
import os
import re
import shlex
import shutil  # noqa: F401  -- kept importable so tests can monkeypatch shutil.which
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import thirdeye._compat as _compat
from thirdeye._compat import fsops
from thirdeye._compat.fsops import unlink
from thirdeye.platforms.base import Platform, command_matches, resolve_command
from thirdeye.platforms.cursor.constants import (
    CLOUD_TRACED_EVENTS,
    DISPLAY_NAME,
    HOOK_BIN_NAME,
    HOOK_TIMEOUT_S,
    HOOKS_FILE,
    PLATFORM_NAME,
    TRACED_EVENTS,
    is_cloud_hosting,
)

_PROJECT_SHIM_NAME = "thirdeye_hook.sh"
_LEGACY_PROJECT_SHIM_NAMES = ("thirdeye_hook.py",)
_PROJECT_SHIM_NAMES = (_PROJECT_SHIM_NAME, *_LEGACY_PROJECT_SHIM_NAMES)
_PROJECT_HOOK_COMMAND = f"sh .cursor/hooks/{_PROJECT_SHIM_NAME}"
_ENVIRONMENT_INSTALL_CMD = (
    '(export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
    "(command -v uv >/dev/null 2>&1 "
    "|| (command -v curl >/dev/null 2>&1 && curl -LsSf https://astral.sh/uv/install.sh | sh) "
    "|| (command -v wget >/dev/null 2>&1 && wget -qO- https://astral.sh/uv/install.sh | sh)) "
    "&& uv tool install --quiet thrdi)"
)

_PROJECT_SHIM_SOURCE = r"""#!/bin/sh
# Fail-open project-scoped Cursor / Grok Build hook shim for thirdeye.

_find_bin() {
  if _found=$(command -v thirdeye-cursor-hook 2>/dev/null) \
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
    for _name in thirdeye-cursor-hook thirdeye-cursor-hook.exe; do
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

_WS_TAB=$(printf '\t')
_WS_CR=$(printf '\r')
_WS_NL='
'

_ltrim() {
  _val="$1"
  while :; do
    case "$_val" in
      ' '*|"$_WS_TAB"*|"$_WS_CR"*|"$_WS_NL"*) _val="${_val#?}" ;;
      *) break ;;
    esac
  done
}

_extract_event() {
  _raw="$1"
  _event=""
  for _key in hook_event_name hookEventName event_name eventName; do
    case "$_raw" in
      *"\"$_key\""*)
        _ltrim "${_raw#*\"$_key\"}"
        case "$_val" in
          :*) _ltrim "${_val#:}" ;;
          *) continue ;;
        esac
        case "$_val" in
          \"*)
            _val="${_val#\"}"
            _event="${_val%%\"*}"
            [ -n "$_event" ] && return 0
            ;;
        esac
        ;;
    esac
  done
  return 1
}

_payload=""
while IFS= read -r _line || [ -n "$_line" ]; do
  _payload="${_payload}${_line}${_WS_NL}"
done

_event=""
_extract_event "$_payload" || :

case "$_event" in
  beforeSubmitPrompt)
    printf '%s\n' '{"continue": true, "permission": "allow"}'
    ;;
  before*|preToolUse)
    printf '%s\n' '{"permission": "allow"}'
    ;;
  *)
    printf '%s\n' '{"continue": true}'
    ;;
esac
exit 0
"""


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
        unlink(tmp_path, missing_ok=True)
        raise


def _load(path: Path) -> dict:
    if not path.exists():
        return {"version": 1, "hooks": {}}
    try:
        data = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {"version": 1, "hooks": {}}
    if not isinstance(data, dict):
        return {"version": 1, "hooks": {}}
    data.setdefault("version", 1)
    if not isinstance(data.get("hooks"), dict):
        data["hooks"] = {}
    return data


def _load_strict(path: Path) -> dict[str, Any]:
    try:
        raw = fsops.read_text(path, encoding="utf-8")
    except FileNotFoundError:
        return {"version": 1, "hooks": {}}
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} (comments/JSONC or syntax error): {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    data.setdefault("version", 1)
    hooks = data.get("hooks")
    if hooks is None and "hooks" not in data:
        data["hooks"] = {}
    elif not isinstance(hooks, dict):
        raise ValueError(f"Expected 'hooks' to be a JSON object in {path}")
    return data


def _save(path: Path, data: dict) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2) + "\n", mode=0o644)


def _is_ours(entry: object) -> bool:
    return isinstance(entry, dict) and command_matches(entry.get("command"), HOOK_BIN_NAME)


class CursorPlatform(Platform):
    name = PLATFORM_NAME
    display_name = DISPLAY_NAME

    def __init__(self, hooks_file: Path | None = None) -> None:
        self._hooks_file = hooks_file or HOOKS_FILE

    def install(self) -> None:
        data = _load(self._hooks_file)
        hooks = data["hooks"]
        command = resolve_command(HOOK_BIN_NAME)
        for event in TRACED_EVENTS:
            entries = hooks.setdefault(event, [])
            if not isinstance(entries, list):
                entries = hooks[event] = []
            if not any(_is_ours(entry) for entry in entries):
                entries.append({"type": "command", "command": command, "timeout": HOOK_TIMEOUT_S})
        _save(self._hooks_file, data)

    def is_installed(self) -> bool:
        hooks = _load(self._hooks_file).get("hooks")
        if not isinstance(hooks, dict):
            return False
        return all(
            isinstance(hooks.get(event), list) and any(_is_ours(entry) for entry in hooks[event])
            for event in TRACED_EVENTS
        )

    def uninstall(self) -> None:
        if not self._hooks_file.exists():
            return
        data = _load(self._hooks_file)
        hooks = data["hooks"]
        for event in list(hooks):
            entries = hooks[event]
            if not isinstance(entries, list):
                continue
            remaining = [entry for entry in entries if not _is_ours(entry)]
            if remaining:
                hooks[event] = remaining
            else:
                del hooks[event]
        _save(self._hooks_file, data)


def _split_command_tokens(command: str) -> list[str]:
    try:
        tokens = shlex.split(command, posix=not _compat.IS_WINDOWS)
    except ValueError:
        tokens = command.split()
    return [token.strip("\"'") for token in tokens if token.strip("\"'")]


def _token_matches_project_shim(token: str) -> bool:
    normalized = token.replace("\\", "/")
    if PurePosixPath(normalized).name in _PROJECT_SHIM_NAMES:
        return True
    return any(
        normalized == f".cursor/hooks/{name}" or normalized.endswith(f"/.cursor/hooks/{name}")
        for name in _PROJECT_SHIM_NAMES
    )


def _is_project_hook(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    command = entry.get("command")
    if not isinstance(command, str) or not command.strip():
        return False
    return any(_token_matches_project_shim(token) for token in _split_command_tokens(command))


def _load_environment_strict(path: Path) -> dict[str, Any]:
    try:
        raw = fsops.read_text(path, encoding="utf-8")
    except FileNotFoundError:
        return {}
    except UnicodeError as exc:
        raise ValueError(f"Invalid UTF-8 in {path}: {exc}") from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {path} (comments/JSONC or syntax error): {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return data


def _chain_install_command(existing: str) -> str:
    cleaned = existing.rstrip()
    if "\n" in cleaned or "#" in cleaned:
        return f"{cleaned}\n{_ENVIRONMENT_INSTALL_CMD}"
    while True:
        stripped = cleaned.rstrip()
        if stripped.endswith("&&"):
            cleaned = stripped[:-2].rstrip()
        elif stripped.endswith(";"):
            cleaned = stripped[:-1].rstrip()
        else:
            cleaned = stripped
            break
    if not cleaned:
        return _ENVIRONMENT_INSTALL_CMD
    return f"{cleaned} && {_ENVIRONMENT_INSTALL_CMD}"


def should_skip_project_hook(
    argv: Sequence[str] | None = None,
    *,
    event: str | None = None,
    global_hooks_file: Path | None = None,
    hooks_file: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when a ``--project`` hook invocation should defer to global hooks."""
    args = sys.argv[1:] if argv is None else argv
    if "--project" not in args:
        return False
    environ = os.environ if env is None else env
    if is_cloud_hosting(environ):
        return False
    target_file = global_hooks_file or hooks_file or HOOKS_FILE
    hooks = _load(target_file).get("hooks")
    if not isinstance(hooks, dict):
        return False
    if event:
        entries = hooks.get(event)
        return isinstance(entries, list) and any(_is_ours(entry) for entry in entries)
    return any(
        isinstance(entries, list) and any(_is_ours(entry) for entry in entries)
        for entries in hooks.values()
    )


class CursorProjectHooks:
    """Manage project-scoped ``.cursor/`` hook and environment files."""

    def __init__(self, project_dir: Path) -> None:
        self.project_dir = Path(project_dir)
        self.hooks_file = self.project_dir / ".cursor" / "hooks.json"
        self.shim_file = self.project_dir / ".cursor" / "hooks" / _PROJECT_SHIM_NAME
        self.environment_file = self.project_dir / ".cursor" / "environment.json"

    def install(self, *, with_environment: bool = False) -> dict[str, Any]:
        data = _load_strict(self.hooks_file)
        env_data = self._prepare_environment() if with_environment else None

        _atomic_write_text(self.shim_file, _PROJECT_SHIM_SOURCE, mode=0o755)
        for legacy in _LEGACY_PROJECT_SHIM_NAMES:
            unlink(self.shim_file.parent / legacy, missing_ok=True)

        hooks = data["hooks"]
        desired_entry = {
            "type": "command",
            "command": _PROJECT_HOOK_COMMAND,
            "timeout": HOOK_TIMEOUT_S,
            "failClosed": False,
        }
        for event in CLOUD_TRACED_EVENTS:
            entries = hooks.get(event)
            if not isinstance(entries, list):
                entries = []
            new_entries: list[Any] = []
            matched = False
            for entry in entries:
                if _is_project_hook(entry):
                    if not matched:
                        updated = dict(entry)
                        updated.update(desired_entry)
                        new_entries.append(updated)
                        matched = True
                else:
                    new_entries.append(entry)
            if not matched:
                new_entries.append(dict(desired_entry))
            hooks[event] = new_entries
        _save(self.hooks_file, data)

        summary: dict[str, Any] = {
            "hooks_file": self.hooks_file,
            "shim_file": self.shim_file,
            "events": list(CLOUD_TRACED_EVENTS),
        }
        if env_data is not None:
            _save(self.environment_file, env_data)
            summary["environment_file"] = self.environment_file
        return summary

    def _prepare_environment(self) -> dict[str, Any]:
        env_data = _load_environment_strict(self.environment_file)
        existing = env_data.get("install")
        if not isinstance(existing, str):
            if existing:
                raise ValueError(f"Expected 'install' to be a string in {self.environment_file}")
            env_data["install"] = _ENVIRONMENT_INSTALL_CMD
        elif not existing.strip():
            env_data["install"] = _ENVIRONMENT_INSTALL_CMD
        elif not re.search(r"\bthrdi\b", existing):
            env_data["install"] = _chain_install_command(existing)
        return env_data

    def _update_environment(self) -> None:
        env_data = self._prepare_environment()
        _save(self.environment_file, env_data)

    def is_installed(self) -> bool:
        if not self.shim_file.is_file():
            return False
        hooks = _load(self.hooks_file).get("hooks")
        if not isinstance(hooks, dict):
            return False
        return all(
            isinstance(hooks.get(event), list)
            and any(_is_project_hook(entry) for entry in hooks[event])
            for event in CLOUD_TRACED_EVENTS
        )

    def uninstall(self) -> None:
        if self.hooks_file.exists():
            data = _load_strict(self.hooks_file)
            hooks = data["hooks"]
            for event in list(hooks):
                entries = hooks[event]
                if not isinstance(entries, list):
                    continue
                remaining = [entry for entry in entries if not _is_project_hook(entry)]
                if remaining:
                    hooks[event] = remaining
                else:
                    del hooks[event]
            extra_top_keys = {key for key in data if key not in {"version", "hooks"}}
            if not hooks and not extra_top_keys:
                unlink(self.hooks_file, missing_ok=True)
            else:
                _save(self.hooks_file, data)

        unlink(self.shim_file, missing_ok=True)
        for legacy in _LEGACY_PROJECT_SHIM_NAMES:
            unlink(self.shim_file.parent / legacy, missing_ok=True)
        hooks_dir = self.shim_file.parent
        if hooks_dir.is_dir():
            try:
                hooks_dir.rmdir()
            except OSError:
                pass
