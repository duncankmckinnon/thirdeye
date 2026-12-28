"""Project-scoped Copilot hook & workflow scaffolding for Copilot Coding Agent Cloud.

Installs ``.github/hooks/thirdeye.json``, a fail-open POSIX ``.github/hooks/thirdeye_hook.sh``
wrapper, and optionally ``.github/workflows/copilot-setup-steps.yml`` inside a
repository.  Local interactive sessions that already have user-level Copilot hooks
installed suppress project-hook execution via :func:`should_skip_project_hook` so
events are never recorded twice.
"""

from __future__ import annotations

import json
import os
import shlex
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops
from thirdeye.platforms.base import command_basename

from .constants import (
    COPILOT_HOME_ENV,
    HOOK_BIN_NAME,
    HOOK_CONFIG_VERSION,
    HOOK_TIMEOUT_S,
    HOOKS_DIRECTORY_NAME,
    OWNED_HOOK_FILENAME,
    PROJECT_HOOK_EVENTS,
    is_cloud_hosting,
)

PROJECT_HOOKS_REL = Path(".github") / HOOKS_DIRECTORY_NAME / OWNED_HOOK_FILENAME
PROJECT_SHIM_REL = Path(".github") / HOOKS_DIRECTORY_NAME / "thirdeye_hook.sh"
PROJECT_WORKFLOW_REL = Path(".github") / "workflows" / "copilot-setup-steps.yml"
_WORKFLOW_MARKER = "# managed-by: thirdeye"

_CLOUD_FLUSH_TIMEOUT_S = 15
_CLOUD_FLUSH_EVENTS = frozenset({"agentStop", "sessionEnd"})

_SHIM_SCRIPT = """#!/bin/sh
# Fail-open thirdeye Copilot Cloud and repository hook wrapper.
set +e
BIN=""
if command -v thirdeye-copilot-hook >/dev/null 2>&1; then
    BIN="thirdeye-copilot-hook"
elif [ -x "$HOME/.local/bin/thirdeye-copilot-hook" ]; then
    BIN="$HOME/.local/bin/thirdeye-copilot-hook"
fi
if [ -n "$BIN" ]; then
    "$BIN" --project ${1:+"$1"} >/dev/null 2>&1 || true
else
    cat >/dev/null 2>&1 || true
fi
exit 0
"""

_WORKFLOW_YAML = """# managed-by: thirdeye
name: Copilot Setup Steps

on:
  workflow_dispatch:

jobs:
  copilot-setup-steps:
    runs-on: ubuntu-latest
    permissions:
      contents: read
    steps:
      - name: Check out repository
        uses: actions/checkout@v4
      - name: Install uv
        uses: astral-sh/setup-uv@v5
      - name: Install thirdeye CLI
        run: uv tool install thrdi || true
      - name: Configure thirdeye Copilot Cloud tracing
        env:
          THIRDEYE_LOGFIRE_TOKEN: ${{ secrets.THIRDEYE_LOGFIRE_TOKEN }}
          THIRDEYE_OTEL_ENDPOINT: ${{ secrets.THIRDEYE_OTEL_ENDPOINT }}
          THIRDEYE_OTEL_HEADERS: ${{ secrets.THIRDEYE_OTEL_HEADERS }}
          THIRDEYE_OTEL_CONTENT: ${{ secrets.THIRDEYE_OTEL_CONTENT }}
        run: |
          if [ -n "${GITHUB_ENV:-}" ]; then
            echo "THIRDEYE_COPILOT_CLOUD=1" >> "$GITHUB_ENV"
            keep() {
              if [ -n "$2" ]; then
                echo "$1=$2" >> "$GITHUB_ENV"
              fi
            }
            keep THIRDEYE_LOGFIRE_TOKEN "$THIRDEYE_LOGFIRE_TOKEN"
            keep THIRDEYE_OTEL_ENDPOINT "$THIRDEYE_OTEL_ENDPOINT"
            keep THIRDEYE_OTEL_HEADERS "$THIRDEYE_OTEL_HEADERS"
            keep THIRDEYE_OTEL_CONTENT "$THIRDEYE_OTEL_CONTENT"
          fi
"""


def _user_hooks_file(env: Mapping[str, str]) -> Path:
    raw_home = env.get(COPILOT_HOME_ENV, "").strip()
    copilot_home = Path(raw_home).expanduser() if raw_home else Path.home() / ".copilot"
    return copilot_home / HOOKS_DIRECTORY_NAME / OWNED_HOOK_FILENAME


def _has_user_hook_entries(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    hooks = doc.get("hooks") if isinstance(doc, dict) else None
    if not isinstance(hooks, dict):
        return False
    for entries in hooks.values():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            for key in ("bash", "powershell", "command"):
                cmd = entry.get(key)
                if isinstance(cmd, str) and HOOK_BIN_NAME in cmd:
                    return True
    return False


def should_skip_project_hook(
    cwd: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> bool:
    """Return True when a local session should defer to installed user Copilot hooks."""

    _ = cwd
    active_env = env if env is not None else os.environ
    if is_cloud_hosting(active_env):
        return False
    return _has_user_hook_entries(_user_hooks_file(active_env))


def _is_project_thirdeye_entry(entry: object) -> bool:
    if not isinstance(entry, dict):
        return False
    cmd = entry.get("bash") or entry.get("command") or ""
    if not isinstance(cmd, str) or not cmd.strip():
        return False
    try:
        tokens = shlex.split(cmd, posix=True)
    except ValueError:
        tokens = cmd.split()
    if not tokens:
        return False
    exe = tokens[0].replace("\\", "/")
    return exe.endswith("thirdeye_hook.sh") or command_basename(exe) == HOOK_BIN_NAME


def install_project_hooks(
    project_dir: Path,
    *,
    with_workflow: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Install repo-local Copilot hooks (and optional setup workflow) under ``project_dir``."""

    root = Path(project_dir).resolve()
    config_path = root / PROJECT_HOOKS_REL
    shim_path = root / PROJECT_SHIM_REL
    workflow_path = root / PROJECT_WORKFLOW_REL

    existing: dict[str, Any] = {}
    if config_path.exists():
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"{config_path} root must be a JSON object")
        existing = dict(raw)

    raw_hooks = existing.get("hooks")
    hooks_section: dict[str, list[dict[str, Any]]] = {}
    if isinstance(raw_hooks, dict):
        for k, v in raw_hooks.items():
            if isinstance(k, str) and isinstance(v, list):
                hooks_section[k] = [e for e in v if not _is_project_thirdeye_entry(e)]

    shim_cmd_base = PROJECT_SHIM_REL.as_posix()
    for event in PROJECT_HOOK_EVENTS:
        entries = list(hooks_section.get(event) or [])
        timeout_s = _CLOUD_FLUSH_TIMEOUT_S if event in _CLOUD_FLUSH_EVENTS else HOOK_TIMEOUT_S
        entries.append(
            {
                "type": "command",
                "bash": f"{shim_cmd_base} {event}",
                "timeoutSec": timeout_s,
            }
        )
        hooks_section[event] = entries

    document = dict(existing)
    document["version"] = existing.get("version") or HOOK_CONFIG_VERSION
    document["hooks"] = hooks_section

    fsops.atomic_write_text(shim_path, _SHIM_SCRIPT, fsync=False)
    try:
        os.chmod(shim_path, 0o755)
    except OSError:
        pass
    fsops.atomic_write_text(config_path, json.dumps(document, indent=2) + "\n", fsync=False)

    workflow_written = False
    workflow_skipped_reason: str | None = None
    if with_workflow:
        if workflow_path.exists() and not force:
            current_wf = workflow_path.read_text(encoding="utf-8")
            if _WORKFLOW_MARKER not in current_wf:
                workflow_skipped_reason = (
                    "existing workflow not managed by thirdeye (pass --force to overwrite)"
                )
        if workflow_skipped_reason is None:
            fsops.atomic_write_text(workflow_path, _WORKFLOW_YAML, fsync=False)
            workflow_written = True

    return {
        "installed": True,
        "project_dir": str(root),
        "hooks_path": str(config_path),
        "shim_path": str(shim_path),
        "workflow_path": str(workflow_path),
        "workflow_written": workflow_written,
        "workflow_skipped_reason": workflow_skipped_reason,
    }


def uninstall_project_hooks(project_dir: Path) -> dict[str, Any]:
    """Remove only thirdeye-managed Copilot Cloud hook files from ``project_dir``."""

    root = Path(project_dir).resolve()
    config_path = root / PROJECT_HOOKS_REL
    shim_path = root / PROJECT_SHIM_REL
    workflow_path = root / PROJECT_WORKFLOW_REL

    removed_files: list[str] = []
    if config_path.exists():
        try:
            doc = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            doc = None
        if isinstance(doc, dict) and isinstance(doc.get("hooks"), dict):
            cleaned_hooks: dict[str, list[dict[str, Any]]] = {}
            for event, entries in doc["hooks"].items():
                if not isinstance(entries, list):
                    continue
                kept = [e for e in entries if not _is_project_thirdeye_entry(e)]
                if kept:
                    cleaned_hooks[event] = kept
            if cleaned_hooks:
                doc["hooks"] = cleaned_hooks
                fsops.atomic_write_text(config_path, json.dumps(doc, indent=2) + "\n", fsync=False)
            else:
                fsops.unlink(config_path, missing_ok=True)
                removed_files.append(str(config_path))
        else:
            fsops.unlink(config_path, missing_ok=True)
            removed_files.append(str(config_path))

    if shim_path.exists():
        fsops.unlink(shim_path, missing_ok=True)
        removed_files.append(str(shim_path))

    if workflow_path.exists():
        try:
            if _WORKFLOW_MARKER in workflow_path.read_text(encoding="utf-8"):
                fsops.unlink(workflow_path, missing_ok=True)
                removed_files.append(str(workflow_path))
        except OSError:
            pass

    for folder in (config_path.parent, workflow_path.parent):
        try:
            if folder.exists() and not any(folder.iterdir()):
                folder.rmdir()
        except OSError:
            pass

    return {
        "installed": False,
        "project_dir": str(root),
        "removed_files": removed_files,
    }


def project_hooks_status(project_dir: Path) -> dict[str, Any]:
    """Inspect whether repository-local Copilot Cloud hooks are present."""

    root = Path(project_dir).resolve()
    config_path = root / PROJECT_HOOKS_REL
    shim_path = root / PROJECT_SHIM_REL
    workflow_path = root / PROJECT_WORKFLOW_REL
    installed = config_path.exists() and shim_path.exists()
    workflow_managed = False
    if workflow_path.exists():
        try:
            workflow_managed = _WORKFLOW_MARKER in workflow_path.read_text(encoding="utf-8")
        except OSError:
            workflow_managed = False
    return {
        "installed": installed,
        "project_dir": str(root),
        "hooks_path": str(config_path),
        "shim_path": str(shim_path),
        "workflow_path": str(workflow_path),
        "workflow_exists": workflow_path.exists(),
        "workflow_managed": workflow_managed,
    }
