from __future__ import annotations

import io
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from thirdeye._compat import IS_WINDOWS
from thirdeye.cli import main
from thirdeye.config import Config
from thirdeye.platforms.cursor.install import CursorProjectHooks
from thirdeye.platforms.grok import hooks as grok_hooks
from thirdeye.platforms.grok.constants import HOOK_TIMEOUT_S, TRACED_EVENTS
from thirdeye.platforms.grok.install import (
    GrokPlatform,
    GrokProjectHooks,
    should_skip_project_hook,
)
from thirdeye.reader import SessionReader
from thirdeye.tags import TagStore

_POSIX_SH_SKIP = pytest.mark.skipif(
    IS_WINDOWS or shutil.which("sh") is None,
    reason="POSIX sh shim execution requires POSIX environment",
)


def _sh_bin() -> str:
    return shutil.which("sh") or "/bin/sh"


def _clean_shim_env(home: Path, path_val: str = "", **extra: str) -> dict[str, str]:
    env = dict(os.environ)
    env.pop("UV_TOOL_BIN_DIR", None)
    env.pop("XDG_BIN_HOME", None)
    env["HOME"] = str(home)
    env["PATH"] = path_val
    env.update(extra)
    return env


def _write_grok_hook_wrapper(bin_dir: Path, script_body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    impl = bin_dir / "_grok_hook_impl.py"
    impl.write_text(script_body, encoding="utf-8")
    wrapper = bin_dir / "thirdeye-grok-hook"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{impl}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


def test_grok_project_install_idempotent_and_preserves_unrelated_hooks(tmp_path: Path) -> None:
    hooks = GrokProjectHooks(tmp_path)
    assert not hooks.is_installed()

    hooks.hooks_file.parent.mkdir(parents=True, exist_ok=True)
    hooks.hooks_file.write_text(
        json.dumps(
            {
                "hooks": {
                    "PreToolUse": [
                        {"matcher": "Bash", "hooks": [{"type": "command", "command": "guard.sh"}]}
                    ],
                    "Stop": [{"hooks": [{"type": "command", "command": "custom-stop.sh"}]}],
                }
            }
        ),
        encoding="utf-8",
    )

    summary = hooks.install()
    assert summary["hooks_file"] == hooks.hooks_file
    assert summary["shim_file"] == hooks.shim_file
    assert hooks.is_installed()
    assert hooks.shim_file.is_file()
    shim_text = hooks.shim_file.read_text(encoding="utf-8")
    assert shim_text.startswith("#!/bin/sh\n")
    assert "python3" not in shim_text
    if not IS_WINDOWS:
        assert hooks.shim_file.stat().st_mode & stat.S_IXUSR

    data = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    for event in TRACED_EVENTS:
        assert event in data["hooks"]
    assert data["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == "guard.sh"
    stop_cmds = [h["command"] for group in data["hooks"]["Stop"] for h in group.get("hooks", [])]
    assert "custom-stop.sh" in stop_cmds
    assert "sh .grok/hooks/thirdeye_hook.sh" in stop_cmds
    for group in data["hooks"]["Stop"]:
        for handler in group["hooks"]:
            if handler["command"] == "sh .grok/hooks/thirdeye_hook.sh":
                assert handler["timeout"] == HOOK_TIMEOUT_S

    # Idempotent reinstall does not duplicate entries.
    hooks.install()
    data_again = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    stop_cmds_again = [
        h["command"] for group in data_again["hooks"]["Stop"] for h in group.get("hooks", [])
    ]
    assert stop_cmds_again.count("sh .grok/hooks/thirdeye_hook.sh") == 1

    # Uninstall removes only thirdeye handlers and keeps unrelated entries.
    hooks.uninstall()
    assert not hooks.is_installed()
    assert not hooks.shim_file.exists()
    remaining = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    assert remaining["hooks"]["PreToolUse"][0]["hooks"][0]["command"] == "guard.sh"
    assert [
        h["command"] for group in remaining["hooks"]["Stop"] for h in group.get("hooks", [])
    ] == ["custom-stop.sh"]


def test_grok_project_uninstall_removes_empty_config_and_rejects_jsonc(tmp_path: Path) -> None:
    hooks = GrokProjectHooks(tmp_path)
    hooks.install()
    hooks.uninstall()
    assert not hooks.hooks_file.exists()
    assert not hooks.shim_file.exists()
    assert not hooks.shim_file.parent.exists()

    hooks.hooks_file.parent.mkdir(parents=True, exist_ok=True)
    jsonc = b'// comment\n{"hooks": {}}\n'
    hooks.hooks_file.write_bytes(jsonc)
    with pytest.raises(ValueError, match="Invalid JSON"):
        hooks.install()
    with pytest.raises(ValueError, match="Invalid JSON"):
        hooks.uninstall()
    assert hooks.hooks_file.read_bytes() == jsonc


@_POSIX_SH_SKIP
def test_grok_shim_silent_when_missing_and_forwards_project_flag(tmp_path: Path) -> None:
    proj = tmp_path / "repo"
    proj.mkdir()
    hooks = GrokProjectHooks(proj)
    hooks.install()

    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    payload = json.dumps({"hook_event_name": "SessionStart", "session_id": "s1"})
    missing_proc = subprocess.run(
        [_sh_bin(), ".grok/hooks/thirdeye_hook.sh"],
        cwd=proj,
        input=payload,
        text=True,
        capture_output=True,
        env=_clean_shim_env(empty_home, path_val="/bin:/usr/bin"),
    )
    assert missing_proc.returncode == 0
    assert missing_proc.stdout == ""

    uv_dir = tmp_path / "uv_bin"
    out_file = tmp_path / "captured.json"
    _write_grok_hook_wrapper(
        uv_dir,
        f"""
import json, sys
from pathlib import Path
Path({str(out_file)!r}).write_text(
    json.dumps({{"argv": sys.argv[1:], "stdin": sys.stdin.read()}}),
    encoding="utf-8",
)
""",
    )
    present_proc = subprocess.run(
        [_sh_bin(), ".grok/hooks/thirdeye_hook.sh"],
        cwd=proj,
        input=payload,
        text=True,
        capture_output=True,
        env=_clean_shim_env(empty_home, path_val="/bin:/usr/bin", UV_TOOL_BIN_DIR=str(uv_dir)),
    )
    assert present_proc.returncode == 0
    assert present_proc.stdout == ""
    captured = json.loads(out_file.read_text(encoding="utf-8"))
    assert captured["argv"] == ["--project"]
    assert captured["stdin"] == payload


def test_grok_should_skip_project_hook_and_cloud_tagging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    global_hooks_file = tmp_path / "global_grok.json"
    GrokPlatform(hooks_file=global_hooks_file).install()

    assert not should_skip_project_hook(
        [], event="SessionStart", global_hooks_file=global_hooks_file
    )
    assert should_skip_project_hook(
        ["--project"], event="SessionStart", global_hooks_file=global_hooks_file
    )
    assert not should_skip_project_hook(
        ["--project"],
        event="SessionStart",
        global_hooks_file=global_hooks_file,
        env={"THIRDEYE_GROK_CLOUD": "1"},
    )
    assert not should_skip_project_hook(
        ["--project"],
        event="SessionStart",
        global_hooks_file=global_hooks_file,
        env={"THIRDEYE_CURSOR_CLOUD": "1"},
    )

    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path / "te_home"))
    monkeypatch.setattr("thirdeye.platforms.grok.install.HOOKS_FILE", global_hooks_file)
    monkeypatch.delenv("THIRDEYE_GROK_CLOUD", raising=False)
    monkeypatch.delenv("THIRDEYE_CURSOR_CLOUD", raising=False)

    # Local --project call defers when global hooks exist and cloud env is unset.
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "SessionStart",
                    "session_id": "grok_local_skip",
                    "cwd": str(tmp_path),
                }
            )
        ),
    )
    grok_hooks.main(["--project"])
    assert capsys.readouterr().out == ""
    assert not (tmp_path / "te_home" / "traces" / "grok" / "grok_local_skip").exists()

    # With THIRDEYE_GROK_CLOUD=1, project hook records, tags 'cloud', and stamps grok.hosting='cloud'.
    exported: list[tuple[str, dict]] = []
    monkeypatch.setenv("THIRDEYE_GROK_CLOUD", "1")
    monkeypatch.setattr(
        "thirdeye.otel_export.export_turn",
        lambda config, sd, sid, platform, cwd, turn: exported.append((sid, turn)),
    )
    for event_payload in (
        {"hook_event_name": "SessionStart", "session_id": "grok_cloud_1", "cwd": str(tmp_path)},
        {
            "hook_event_name": "UserPromptSubmit",
            "session_id": "grok_cloud_1",
            "cwd": str(tmp_path),
            "prompt": "Fix bug in cloud",
        },
        {
            "hook_event_name": "Stop",
            "session_id": "grok_cloud_1",
            "cwd": str(tmp_path),
            "lastAssistantMessage": "Fixed.",
        },
    ):
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(event_payload)))
        grok_hooks.main(["--project"])
        assert capsys.readouterr().out == ""

    sd = Path(Config.load().root) / "traces" / "grok" / "grok_cloud_1"
    assert "cloud" in TagStore(sd).unique_tags()
    assert len(list(SessionReader(sd).iter_events())) >= 3
    assert len(exported) == 1
    assert exported[0][1]["attributes"]["grok.hosting"] == "cloud"


def test_cli_cloud_add_and_remove_scaffold_both_harnesses(tmp_path: Path) -> None:
    runner = CliRunner()
    project_dir = tmp_path / "repo"
    project_dir.mkdir()

    init_res = runner.invoke(
        main,
        ["cloud", "add", "--grok", "--cursor", "--no-watcher", "--dir", str(project_dir)],
    )
    assert init_res.exit_code == 0, init_res.output
    assert "THIRDEYE_GROK_CLOUD=1" in init_res.output
    assert "THIRDEYE_CURSOR_CLOUD=1" in init_res.output

    grok_hooks = GrokProjectHooks(project_dir)
    cursor_hooks = CursorProjectHooks(project_dir)
    assert grok_hooks.is_installed()
    assert cursor_hooks.is_installed()
    assert cursor_hooks.environment_file.is_file()

    remove_res = runner.invoke(
        main, ["cloud", "remove", "--grok", "--cursor", "--dir", str(project_dir)]
    )
    assert remove_res.exit_code == 0, remove_res.output
    assert "left untouched" in remove_res.output
    assert not grok_hooks.is_installed()
    assert not cursor_hooks.is_installed()

    # A corrupt .grok/hooks/thirdeye.json is reported and left as it is.
    grok_hooks.hooks_file.parent.mkdir(parents=True, exist_ok=True)
    corrupt = b"// invalid jsonc\n{}\n"
    grok_hooks.hooks_file.write_bytes(corrupt)
    bad_res = runner.invoke(
        main, ["cloud", "add", "--grok", "--no-watcher", "--dir", str(project_dir)]
    )
    assert bad_res.exit_code != 0
    assert "Invalid JSON" in bad_res.output
    assert grok_hooks.hooks_file.read_bytes() == corrupt
    assert not cursor_hooks.hooks_file.exists()
