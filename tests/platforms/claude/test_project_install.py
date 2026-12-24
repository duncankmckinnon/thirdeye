from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from thirdeye.platforms.claude.constants import HOOK_EVENTS
from thirdeye.platforms.claude.project_install import (
    PROJECT_SETTINGS_REL,
    PROJECT_SHIM_REL,
    ProjectSettingsError,
    install_project_hooks,
    project_hooks_status,
    uninstall_project_hooks,
)

FOREIGN_ENTRY = {"hooks": [{"type": "command", "command": "other"}]}
PERMISSIONS = {"allow": ["Bash(ls)"]}


def _write_settings(project: Path, content: str) -> Path:
    path = project / PROJECT_SETTINGS_REL
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def _write_foreign(project: Path) -> Path:
    return _write_settings(
        project,
        json.dumps({"permissions": PERMISSIONS, "hooks": {"Stop": [FOREIGN_ENTRY]}}),
    )


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def test_install_writes_shim_and_all_events(tmp_path):
    result = install_project_hooks(tmp_path)
    settings = _read(tmp_path / PROJECT_SETTINGS_REL)
    assert set(settings["hooks"]) == set(HOOK_EVENTS)
    stop_cmd = settings["hooks"]["Stop"][0]["hooks"][0]["command"]
    assert stop_cmd == (
        'sh "$CLAUDE_PROJECT_DIR"/.claude/hooks/thirdeye_hook.sh thirdeye-claude-stop'
    )
    shim = (tmp_path / PROJECT_SHIM_REL).read_bytes()
    assert shim.startswith(b"#!/bin/sh\n") and b"\r" not in shim
    assert b'THIRDEYE_CLAUDE_PROJECT=1 "$BIN"' in shim
    if os.name != "nt":
        assert os.access(tmp_path / PROJECT_SHIM_REL, os.X_OK)
    assert result == {
        "settings": tmp_path / PROJECT_SETTINGS_REL,
        "shim": tmp_path / PROJECT_SHIM_REL,
        "added": len(HOOK_EVENTS),
    }


def test_install_is_idempotent_and_preserves_foreign_content(tmp_path):
    p = _write_foreign(tmp_path)
    install_project_hooks(tmp_path)
    first = p.read_bytes()
    assert install_project_hooks(tmp_path)["added"] == 0
    assert p.read_bytes() == first
    settings = _read(p)
    assert settings["permissions"] == PERMISSIONS
    assert len(settings["hooks"]["Stop"]) == 2


def test_uninstall_removes_only_thirdeye_entries(tmp_path):
    p = _write_foreign(tmp_path)
    install_project_hooks(tmp_path)
    result = uninstall_project_hooks(tmp_path)
    settings = _read(p)
    assert settings["hooks"] == {"Stop": [FOREIGN_ENTRY]}
    assert settings["permissions"] == PERMISSIONS
    assert not (tmp_path / PROJECT_SHIM_REL).exists()
    assert result == {"removed": len(HOOK_EVENTS), "shim_removed": True}


def test_uninstall_keeps_foreign_hook_sharing_an_entry(tmp_path):
    install_project_hooks(tmp_path)
    p = tmp_path / PROJECT_SETTINGS_REL
    settings = _read(p)
    settings["hooks"]["Stop"][0]["hooks"].append({"type": "command", "command": "other"})
    p.write_text(json.dumps(settings), encoding="utf-8")
    uninstall_project_hooks(tmp_path)
    assert _read(p) == {"hooks": {"Stop": [FOREIGN_ENTRY]}}


def test_uninstall_drops_empty_hooks_section(tmp_path):
    install_project_hooks(tmp_path)
    uninstall_project_hooks(tmp_path)
    assert _read(tmp_path / PROJECT_SETTINGS_REL) == {}


def test_install_refuses_unparseable_settings(tmp_path):
    p = _write_settings(tmp_path, "{not json")
    with pytest.raises(ProjectSettingsError):
        install_project_hooks(tmp_path)
    assert p.read_text() == "{not json"
    assert not (tmp_path / PROJECT_SHIM_REL).exists()
    p.write_text('{"hooks": []}')
    with pytest.raises(ProjectSettingsError):
        install_project_hooks(tmp_path)
    assert p.read_text() == '{"hooks": []}'


@pytest.mark.parametrize("content", ["[]", '{"hooks": {"Stop": {}}}'])
def test_install_refuses_unexpected_shapes(tmp_path, content):
    p = _write_settings(tmp_path, content)
    with pytest.raises(ProjectSettingsError):
        install_project_hooks(tmp_path)
    assert p.read_text() == content


@pytest.mark.parametrize("content", ["", " \n\t\n"])
def test_install_treats_blank_settings_as_empty(tmp_path, content):
    p = _write_settings(tmp_path, content)
    assert install_project_hooks(tmp_path)["added"] == len(HOOK_EVENTS)
    assert set(_read(p)["hooks"]) == set(HOOK_EVENTS)


def test_uninstall_never_scaffolded_writes_nothing(tmp_path):
    project = tmp_path / "project"  # tmp_path itself holds conftest's fake home
    project.mkdir()
    assert uninstall_project_hooks(project) == {"removed": 0, "shim_removed": False}
    assert list(project.iterdir()) == []


def test_uninstall_leaves_foreign_only_settings_untouched(tmp_path):
    p = _write_foreign(tmp_path)
    before = p.read_bytes()
    assert uninstall_project_hooks(tmp_path) == {"removed": 0, "shim_removed": False}
    assert p.read_bytes() == before


@pytest.mark.parametrize("operation", [uninstall_project_hooks, project_hooks_status])
def test_uninstall_and_status_refuse_unparseable_settings(tmp_path, operation):
    install_project_hooks(tmp_path)
    p = _write_settings(tmp_path, "{not json")
    with pytest.raises(ProjectSettingsError):
        operation(tmp_path)
    assert p.read_text() == "{not json"
    assert (tmp_path / PROJECT_SHIM_REL).exists()


def test_status(tmp_path):
    assert project_hooks_status(tmp_path) == {"installed": False, "events": 0, "shim": False}
    install_project_hooks(tmp_path)
    assert project_hooks_status(tmp_path) == {
        "installed": True,
        "events": len(HOOK_EVENTS),
        "shim": True,
    }


def test_unprefixed_command_counts_as_installed_and_is_removed(tmp_path):
    hooks = {
        event: [
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f'"$CLAUDE_PROJECT_DIR"/.claude/hooks/thirdeye_hook.sh {script}',
                    }
                ]
            }
        ]
        for event, script in HOOK_EVENTS.items()
    }
    p = _write_settings(tmp_path, json.dumps({"hooks": hooks}))
    before = p.read_bytes()
    assert install_project_hooks(tmp_path)["added"] == 0
    assert p.read_bytes() == before
    assert project_hooks_status(tmp_path)["events"] == len(HOOK_EVENTS)
    assert uninstall_project_hooks(tmp_path) == {
        "removed": len(HOOK_EVENTS),
        "shim_removed": True,
    }
    assert _read(p) == {}
