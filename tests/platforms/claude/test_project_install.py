from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from thirdeye.platforms.claude.constants import HOOK_EVENTS
from thirdeye.platforms.claude.project_install import (
    PROJECT_ATTRIBUTES_REL,
    PROJECT_SETTINGS_REL,
    PROJECT_SHIM_REL,
    ProjectSettingsError,
    install_project_hooks,
    project_hooks_status,
    uninstall_project_hooks,
)

FOREIGN_ENTRY = {"hooks": [{"type": "command", "command": "other"}]}
PERMISSIONS = {"allow": ["Bash(ls)"]}
ATTRIBUTES_LINE = "thirdeye_hook.sh text eol=lf"
SHIM_COMMAND = '"$CLAUDE_PROJECT_DIR"/.claude/hooks/thirdeye_hook.sh'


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
        'sh "$CLAUDE_PROJECT_DIR"/.claude/hooks/thirdeye_hook.sh thirdeye-claude-stop; exit 0'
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


def _command(script: str) -> str:
    return f"sh {SHIM_COMMAND} {script}; exit 0"


@pytest.fixture(
    params=[("", ""), ("sh ", ""), ("sh ", " || true")], ids=["unprefixed", "sh", "or-true"]
)
def older_settings(request: pytest.FixtureRequest, tmp_path: Path) -> Path:
    """Settings scaffolded with one of the earlier forms of the command."""
    prefix, suffix = request.param
    hooks = {
        event: [
            FOREIGN_ENTRY,
            {
                "hooks": [
                    {
                        "type": "command",
                        "command": f"{prefix}{SHIM_COMMAND} {script}{suffix}",
                        "timeout": 20,
                    }
                ]
            },
        ]
        for event, script in HOOK_EVENTS.items()
    }
    return _write_settings(tmp_path, json.dumps({"hooks": hooks}))


def test_older_commands_are_upgraded_in_place(tmp_path, older_settings):
    assert install_project_hooks(tmp_path)["added"] == len(HOOK_EVENTS)
    assert _read(older_settings)["hooks"] == {
        event: [
            FOREIGN_ENTRY,
            {"hooks": [{"type": "command", "command": _command(script), "timeout": 20}]},
        ]
        for event, script in HOOK_EVENTS.items()
    }
    assert install_project_hooks(tmp_path)["added"] == 0


def test_older_commands_are_counted_and_removed(tmp_path, older_settings):
    assert project_hooks_status(tmp_path)["events"] == len(HOOK_EVENTS)
    assert uninstall_project_hooks(tmp_path)["removed"] == len(HOOK_EVENTS)
    assert _read(older_settings) == {"hooks": {event: [FOREIGN_ENTRY] for event in HOOK_EVENTS}}


def test_upgrade_leaves_one_hook_where_forms_were_mixed(tmp_path):
    script = HOOK_EVENTS["Stop"]
    entries = [
        {"hooks": [{"type": "command", "command": command}]}
        for command in (f"{SHIM_COMMAND} {script}", _command(script))
    ]
    p = _write_settings(tmp_path, json.dumps({"hooks": {"Stop": entries}}))
    install_project_hooks(tmp_path)
    assert _read(p)["hooks"]["Stop"] == entries[1:]


# -- line endings ----------------------------------------------------------------


def test_attributes_file_is_written_once_and_removed(tmp_path):
    path = tmp_path / PROJECT_ATTRIBUTES_REL
    assert PROJECT_ATTRIBUTES_REL.as_posix() == ".claude/hooks/.gitattributes"
    for _ in range(2):
        install_project_hooks(tmp_path)
        assert path.read_bytes() == f"{ATTRIBUTES_LINE}\n".encode()
    uninstall_project_hooks(tmp_path)
    assert not path.exists()


@pytest.mark.parametrize("existing", [b"*.py text\n", b"*.py text", b"# caf\xe9\r\n*.py text\r\n"])
def test_attributes_file_keeps_other_lines(tmp_path, existing):
    path = tmp_path / PROJECT_ATTRIBUTES_REL
    path.parent.mkdir(parents=True)
    path.write_bytes(existing)
    for _ in range(2):
        install_project_hooks(tmp_path)
        lines = path.read_bytes().splitlines()
        assert lines == [*existing.splitlines(), ATTRIBUTES_LINE.encode()]
    uninstall_project_hooks(tmp_path)
    assert path.read_bytes().splitlines() == existing.splitlines()


def test_uninstall_leaves_an_attributes_file_without_our_line(tmp_path):
    path = tmp_path / PROJECT_ATTRIBUTES_REL
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    uninstall_project_hooks(tmp_path)
    assert path.read_bytes() == b""


# -- running the shim ------------------------------------------------------------

posix_only = pytest.mark.skipif(os.name == "nt", reason="runs the shim under /bin/sh")


@pytest.fixture
def shell(tmp_path: Path):
    """Run a script line in a scaffolded project, with only ``cat`` and ``sh`` on PATH."""
    install_project_hooks(tmp_path)
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for name in ("cat", "sh"):
        found = shutil.which(name)
        assert found is not None
        (bin_dir / name).symlink_to(found)
    home = tmp_path / "shell-home"
    home.mkdir()
    payload = tmp_path / "payload.json"
    payload.write_text("x" * 200_000, encoding="utf-8")

    def run(line: str) -> tuple[subprocess.CompletedProcess[bytes], int]:
        with payload.open("rb", buffering=0) as stdin:
            result = subprocess.run(
                [str(bin_dir / "sh"), "-c", line],
                stdin=stdin,
                capture_output=True,
                env={
                    "PATH": str(bin_dir),
                    "HOME": str(home),
                    "CLAUDE_PROJECT_DIR": str(tmp_path),
                },
                timeout=30,
                check=False,
            )
            # The child shares this file offset, so it tells how much was read.
            return result, payload.stat().st_size - stdin.tell()

    return run


@posix_only
def test_shim_without_thirdeye_drains_stdin_and_succeeds(shell):
    result, unread = shell(_command("thirdeye-claude-stop").removesuffix("; exit 0"))
    assert (result.returncode, result.stdout, unread) == (0, b"", 0)


@posix_only
def test_shim_runs_the_hook_marked_as_a_project_hook(tmp_path, shell):
    seen = tmp_path / "seen"
    hook = tmp_path / "bin" / "thirdeye-claude-stop"
    hook.write_text(
        f"#!{shutil.which('sh')}\n"
        f'echo "$THIRDEYE_CLAUDE_PROJECT" > "{seen}"\n'
        "cat >/dev/null\necho noise\nexit 2\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    result, unread = shell(_command("thirdeye-claude-stop").removesuffix("; exit 0"))
    assert (result.returncode, result.stdout, unread) == (0, b"", 0)
    assert seen.read_text(encoding="utf-8") == "1\n"


@posix_only
def test_crlf_shim_fails_but_the_scaffolded_command_does_not(tmp_path, shell):
    shim = tmp_path / PROJECT_SHIM_REL
    shim.write_bytes(shim.read_bytes().replace(b"\n", b"\r\n"))
    command = _read(tmp_path / PROJECT_SETTINGS_REL)["hooks"]["Stop"][0]["hooks"][0]["command"]
    assert command == _command("thirdeye-claude-stop")

    assert shell(command.removesuffix("; exit 0"))[0].returncode != 0
    result, _ = shell(command)
    assert (result.returncode, result.stdout) == (0, b"")


def test_command_uses_nothing_windows_powershell_cannot_parse(tmp_path):
    """Windows PowerShell 5.1 has no ``||`` or ``&&``; either one fails the whole line."""
    install_project_hooks(tmp_path)
    for entries in _read(tmp_path / PROJECT_SETTINGS_REL)["hooks"].values():
        command = entries[0]["hooks"][0]["command"]
        assert "||" not in command and "&&" not in command
        assert command.endswith("; exit 0")
