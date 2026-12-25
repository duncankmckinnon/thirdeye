"""Repository-scoped Claude Code hooks, so cloud sessions are captured.

Writes a fail-open ``/bin/sh`` wrapper to ``.claude/hooks/thirdeye_hook.sh`` and
points every hook event in ``.claude/settings.json`` at it. A ``.gitattributes``
beside the wrapper keeps its line endings, since ``sh`` cannot run it with CRLF.
A settings file that cannot be understood is reported and left as it is.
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
PROJECT_ATTRIBUTES_REL = Path(".claude") / "hooks" / ".gitattributes"

_OWNED_MARKER = PROJECT_SHIM_REL.as_posix()
_ATTRIBUTES_LINE = f"{PROJECT_SHIM_REL.name} text eol=lf".encode()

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


def _atomic_write(path: Path, content: bytes, *, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(content)
        os.chmod(tmp, mode)
        fsops.replace(tmp, path)
    except BaseException:
        fsops.unlink(tmp, missing_ok=True)
        raise


def _current_mode(path: Path) -> int:
    return stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644


def _save_settings(path: Path, document: dict[str, Any]) -> None:
    content = json.dumps(document, indent=2, ensure_ascii=False) + "\n"
    _atomic_write(path, content.encode(), mode=_current_mode(path))


def _add_attributes(path: Path) -> None:
    """Add the shim's line to ``.gitattributes``, keeping what is there."""
    content = path.read_bytes() if path.exists() else b""
    if any(line.strip() == _ATTRIBUTES_LINE for line in content.splitlines()):
        return
    if content and not content.endswith(b"\n"):
        content += b"\n"
    _atomic_write(path, content + _ATTRIBUTES_LINE + b"\n", mode=_current_mode(path))


def _remove_attributes(path: Path) -> None:
    """Take the shim's line out again, and the file if that leaves it empty."""
    if not path.exists():
        return
    lines = path.read_bytes().splitlines(keepends=True)
    kept = [line for line in lines if line.strip() != _ATTRIBUTES_LINE]
    if len(kept) == len(lines):
        return
    if b"".join(kept).strip():
        _atomic_write(path, b"".join(kept), mode=_current_mode(path))
    else:
        fsops.unlink(path, missing_ok=True)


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


def _with_command(entries: list[Any], script: str, command: str) -> list[Any]:
    """Make ``command`` thirdeye's only hook, in place of an older form of it."""
    placed = False
    result: list[Any] = []
    for entry in entries:
        if not _owned_commands([entry]):
            result.append(entry)
            continue
        hooks: list[Any] = []
        for hook in entry["hooks"]:
            if not _is_owned(hook):
                hooks.append(hook)
            elif not placed and script in hook["command"].replace(";", " ").split():
                hooks.append({**hook, "command": command})
                placed = True
        if hooks:
            result.append({**entry, "hooks": hooks})
    if not placed:
        result.append({"hooks": [{"type": "command", "command": command}]})
    return result


def install_project_hooks(project_dir: Path) -> dict[str, Any]:
    """Write the shim and point every hook event at it.

    ``added`` counts the events whose entry was missing or of an older form.
    """
    root = Path(project_dir)
    settings_path = root / PROJECT_SETTINGS_REL
    shim_path = root / PROJECT_SHIM_REL
    document = _load_settings(settings_path)

    hooks = document.setdefault("hooks", {})
    added = 0
    for event, script in HOOK_EVENTS.items():
        # Run through ``sh``: a shim committed from Windows has no executable bit.
        # ``; exit 0``: Claude Code takes exit code 2, which is also how ``sh``
        # reports a script it cannot run, as an order to block the tool call.
        # It is ``;`` and not ``||`` because Claude Code on Windows without Git
        # Bash runs this line in PowerShell, and Windows PowerShell 5.1 cannot
        # parse ``||``; there ``sh`` is not found and the line still exits 0.
        command = f'sh "$CLAUDE_PROJECT_DIR"/{_OWNED_MARKER} {script}; exit 0'
        entries = hooks.get(event, [])
        if _owned_commands(entries) == [command]:
            continue
        hooks[event] = _with_command(entries, script, command)
        added += 1

    _add_attributes(root / PROJECT_ATTRIBUTES_REL)
    _atomic_write(shim_path, _SHIM_SCRIPT.encode(), mode=0o755)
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
    _remove_attributes(root / PROJECT_ATTRIBUTES_REL)
    return {"removed": removed, "shim_removed": shim_removed}


def project_hooks_status(project_dir: Path) -> dict[str, Any]:
    """Report how many hook events point at thirdeye and whether the shim exists."""
    root = Path(project_dir)
    hooks = _load_settings(root / PROJECT_SETTINGS_REL).get("hooks", {})
    events = sum(1 for event in HOOK_EVENTS if _owned_commands(hooks.get(event, [])))
    shim = (root / PROJECT_SHIM_REL).is_file()
    return {"installed": shim and events == len(HOOK_EVENTS), "events": events, "shim": shim}


def project_hook_scripts(project_dir: Path) -> set[str]:
    """The hook scripts this repository's own thirdeye hooks run; empty without the shim."""
    root = Path(project_dir)
    if not (root / PROJECT_SHIM_REL).is_file():
        return set()
    hooks = _load_settings(root / PROJECT_SETTINGS_REL).get("hooks", {})
    return {
        script
        for event, script in HOOK_EVENTS.items()
        if any(
            script in command.replace(";", " ").split()
            for command in _owned_commands(hooks.get(event, []))
        )
    }
