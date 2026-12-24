"""Repository-scoped Claude Code hooks, so cloud sessions are captured.

Writes a fail-open ``/bin/sh`` wrapper to ``.claude/hooks/thirdeye_hook.sh`` and
points every hook event in ``.claude/settings.json`` at it. A settings file that
cannot be understood is reported and left as it is.
"""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops

from .constants import HOOK_EVENTS

PROJECT_SETTINGS_REL = Path(".claude") / "settings.json"
PROJECT_SHIM_REL = Path(".claude") / "hooks" / "thirdeye_hook.sh"

_OWNED_MARKER = PROJECT_SHIM_REL.as_posix()

_SHIM_SCRIPT = """#!/bin/sh
# Fail-open thirdeye hook wrapper for Claude Code project hooks.
set +e
NAME="$1"
find_bin() {
    if command -v "$NAME" >/dev/null 2>&1; then
        BIN="$NAME"
    elif [ -x "$HOME/.local/bin/$NAME" ]; then
        BIN="$HOME/.local/bin/$NAME"
    else
        BIN=""
    fi
}
find_bin
if [ -z "$BIN" ] && [ "$CLAUDE_CODE_REMOTE" = "true" ] && [ "$NAME" = "thirdeye-claude-session-start" ]; then
    if command -v uv >/dev/null 2>&1; then
        uv tool install thrdi >/dev/null 2>&1
    else
        python3 -m pip install --user thrdi >/dev/null 2>&1
    fi
    find_bin
fi
if [ -n "$BIN" ]; then
    THIRDEYE_CLAUDE_PROJECT=1 "$BIN" >/dev/null 2>&1 || true
else
    cat >/dev/null 2>&1 || true
fi
exit 0
"""


class ProjectSettingsError(ValueError):
    """The repository's ``.claude/settings.json`` cannot be safely edited."""


def _load_settings(path: Path) -> dict[str, Any]:
    """Return the settings document, or ``{}`` for a missing or blank file."""
    if not path.exists():
        return {}
    try:
        text = fsops.read_text(path)
        document = json.loads(text) if text.strip() else {}
    except ValueError as exc:
        raise ProjectSettingsError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(document, dict):
        raise ProjectSettingsError(f"{path} root must be a JSON object")
    hooks = document.get("hooks", {})
    if not isinstance(hooks, dict) or not all(isinstance(v, list) for v in hooks.values()):
        raise ProjectSettingsError(f'{path}: "hooks" must map event names to lists')
    return document


def _atomic_write_text(path: Path, content: str, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
        os.chmod(tmp, mode)
        fsops.replace(tmp, path)
    except BaseException:
        fsops.unlink(tmp, missing_ok=True)
        raise


def _save_settings(path: Path, document: dict[str, Any]) -> None:
    mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644
    content = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    _atomic_write_text(path, content, mode=mode)


def _is_owned(hook: object) -> bool:
    if not isinstance(hook, dict):
        return False
    command = hook.get("command")
    return isinstance(command, str) and _OWNED_MARKER in command


def _owned_commands(entries: list[Any]) -> list[str]:
    return [
        hook["command"]
        for entry in entries
        if isinstance(entry, dict) and isinstance(entry.get("hooks"), list)
        for hook in entry["hooks"]
        if _is_owned(hook)
    ]


def _without_owned(entries: list[Any]) -> list[Any]:
    """Drop thirdeye's hooks, and any entry that held nothing else."""
    kept: list[Any] = []
    for entry in entries:
        if not _owned_commands([entry]):
            kept.append(entry)
            continue
        others = [hook for hook in entry["hooks"] if not _is_owned(hook)]
        if others:
            kept.append({**entry, "hooks": others})
    return kept


def install_project_hooks(project_dir: Path) -> dict[str, Any]:
    """Write the shim and add thirdeye's entry to every hook event that lacks it."""
    root = Path(project_dir)
    settings_path = root / PROJECT_SETTINGS_REL
    shim_path = root / PROJECT_SHIM_REL
    document = _load_settings(settings_path)

    hooks = document.setdefault("hooks", {})
    added = 0
    for event, script in HOOK_EVENTS.items():
        # Run through ``sh``: a shim committed from Windows has no executable bit.
        command = f'sh "$CLAUDE_PROJECT_DIR"/{_OWNED_MARKER} {script}'
        entries = hooks.get(event, [])
        # An entry for this script counts with or without the ``sh`` prefix.
        if any(c.endswith(f"{_OWNED_MARKER} {script}") for c in _owned_commands(entries)):
            continue
        hooks[event] = [
            *_without_owned(entries),
            {"hooks": [{"type": "command", "command": command}]},
        ]
        added += 1

    _atomic_write_text(shim_path, _SHIM_SCRIPT, mode=0o755)
    if added:
        _save_settings(settings_path, document)
    return {"settings": settings_path, "shim": shim_path, "added": added}


def uninstall_project_hooks(project_dir: Path) -> dict[str, Any]:
    """Remove thirdeye's hook entries and shim, leaving everything else in place."""
    root = Path(project_dir)
    settings_path = root / PROJECT_SETTINGS_REL
    shim_path = root / PROJECT_SHIM_REL
    document = _load_settings(settings_path)

    hooks = document.get("hooks", {})
    removed = 0
    for event, entries in list(hooks.items()):
        owned = len(_owned_commands(entries))
        if not owned:
            continue
        removed += owned
        kept = _without_owned(entries)
        if kept:
            hooks[event] = kept
        else:
            del hooks[event]
    if removed:
        if not hooks:
            del document["hooks"]
        _save_settings(settings_path, document)

    shim_removed = shim_path.exists()
    if shim_removed:
        fsops.unlink(shim_path, missing_ok=True)
    return {"removed": removed, "shim_removed": shim_removed}


def project_hooks_status(project_dir: Path) -> dict[str, Any]:
    """Report how many hook events point at thirdeye and whether the shim exists."""
    root = Path(project_dir)
    hooks = _load_settings(root / PROJECT_SETTINGS_REL).get("hooks", {})
    events = sum(1 for event in HOOK_EVENTS if _owned_commands(hooks.get(event, [])))
    shim = (root / PROJECT_SHIM_REL).is_file()
    return {"installed": shim and events == len(HOOK_EVENTS), "events": events, "shim": shim}
