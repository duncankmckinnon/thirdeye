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
from thirdeye.platforms.cursor.constants import CLOUD_TRACED_EVENTS, HOOK_TIMEOUT_S
from thirdeye.platforms.cursor.install import (
    _ENVIRONMENT_INSTALL_CMD,
    CursorPlatform,
    CursorProjectHooks,
    should_skip_project_hook,
)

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


def _write_hook_wrapper(bin_dir: Path, script_body: str) -> Path:
    bin_dir.mkdir(parents=True, exist_ok=True)
    impl = bin_dir / "_hook_impl.py"
    impl.write_text(script_body, encoding="utf-8")
    if IS_WINDOWS:
        wrapper = bin_dir / "thirdeye-cursor-hook.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{impl}" %*\r\n',
            encoding="utf-8",
        )
        return impl
    wrapper = bin_dir / "thirdeye-cursor-hook"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{impl}" "$@"\n', encoding="utf-8")
    wrapper.chmod(0o755)
    return wrapper


def test_project_install_creates_shim_and_cloud_hooks(tmp_path: Path) -> None:
    hooks = CursorProjectHooks(tmp_path)
    assert not hooks.is_installed()

    summary = hooks.install()

    assert summary["hooks_file"] == hooks.hooks_file
    assert summary["shim_file"] == hooks.shim_file
    assert hooks.shim_file.name == "thirdeye_hook.sh"
    assert "environment_file" not in summary
    assert hooks.is_installed()
    assert hooks.shim_file.is_file()
    shim_text = hooks.shim_file.read_text(encoding="utf-8")
    assert shim_text.startswith("#!/bin/sh\n")
    assert "python3" not in shim_text
    assert "pip" not in shim_text
    if not IS_WINDOWS:
        mode = hooks.shim_file.stat().st_mode
        assert mode & stat.S_IXUSR

    data = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert set(data["hooks"]) == set(CLOUD_TRACED_EVENTS)
    for omitted in (
        "sessionStart",
        "sessionEnd",
        "beforeMCPExecution",
        "afterMCPExecution",
        "beforeTabFileRead",
        "afterTabFileEdit",
    ):
        assert omitted not in data["hooks"]
    for required in ("postToolUseFailure", "preCompact", "preToolUse", "stop"):
        assert required in data["hooks"]

    expected_entry = {
        "type": "command",
        "command": "sh .cursor/hooks/thirdeye_hook.sh",
        "timeout": HOOK_TIMEOUT_S,
        "failClosed": False,
    }
    for event in CLOUD_TRACED_EVENTS:
        assert data["hooks"][event] == [expected_entry]


def test_project_install_is_idempotent_preserves_unrelated_and_updates_stale(
    tmp_path: Path,
) -> None:
    hooks = CursorProjectHooks(tmp_path)
    foreign = {"type": "command", "command": "/opt/team/check.sh", "timeout": 5}
    similar_sh = {"type": "command", "command": "sh .cursor/hooks/my_thirdeye_hook.sh"}
    similar_py = {"type": "command", "command": "python3 .cursor/hooks/my_thirdeye_hook.py"}
    stale_sh = {"type": "command", "command": "bash .cursor/hooks/thirdeye_hook.sh", "timeout": 5}
    stale_py = {
        "type": "command",
        "command": "python3 .cursor/hooks/thirdeye_hook.py",
        "timeout": 5,
    }
    legacy_shim = hooks.shim_file.parent / "thirdeye_hook.py"
    legacy_shim.parent.mkdir(parents=True, exist_ok=True)
    legacy_shim.write_text("#!/usr/bin/env python3\n", encoding="utf-8")
    hooks.hooks_file.write_text(
        json.dumps(
            {
                "version": 1,
                "theme": "dark",
                "hooks": {
                    "stop": [foreign, similar_sh, similar_py],
                    "preToolUse": [stale_sh],
                    "postToolUseFailure": [stale_py],
                    "sessionStart": [foreign],
                },
            }
        ),
        encoding="utf-8",
    )

    hooks.install()
    hooks.install()

    assert not legacy_shim.exists()
    assert hooks.shim_file.is_file()
    data = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    assert data["theme"] == "dark"
    assert data["hooks"]["sessionStart"] == [foreign]
    assert data["hooks"]["stop"][:3] == [foreign, similar_sh, similar_py]
    assert len(data["hooks"]["stop"]) == 4
    expected_updated = [
        {
            "type": "command",
            "command": "sh .cursor/hooks/thirdeye_hook.sh",
            "timeout": HOOK_TIMEOUT_S,
            "failClosed": False,
        }
    ]
    assert data["hooks"]["preToolUse"] == expected_updated
    assert data["hooks"]["postToolUseFailure"] == expected_updated


def test_project_is_installed_detects_missing_shim_or_event_and_is_tolerant(
    tmp_path: Path,
) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.install()
    assert hooks.is_installed()

    hooks.shim_file.unlink()
    assert not hooks.is_installed()

    hooks.install()
    data = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    del data["hooks"]["stop"]
    hooks.hooks_file.write_text(json.dumps(data), encoding="utf-8")
    assert not hooks.is_installed()

    hooks.hooks_file.write_text("// jsonc comment\n{}", encoding="utf-8")
    assert not hooks.is_installed()


def test_project_uninstall_removes_only_ours_and_keeps_environment(tmp_path: Path) -> None:
    hooks = CursorProjectHooks(tmp_path)
    foreign = {"type": "command", "command": "/opt/team/check.sh", "timeout": 5}
    similar = {"type": "command", "command": "sh .cursor/hooks/my_thirdeye_hook.sh"}
    hooks.hooks_file.parent.mkdir(parents=True, exist_ok=True)
    hooks.hooks_file.write_text(
        json.dumps({"version": 1, "hooks": {"stop": [foreign, similar]}}),
        encoding="utf-8",
    )

    hooks.install(with_environment=True)
    hooks.uninstall()

    assert not hooks.is_installed()
    assert not hooks.shim_file.exists()
    assert not hooks.shim_file.parent.exists()
    assert hooks.environment_file.is_file()
    data = json.loads(hooks.hooks_file.read_text(encoding="utf-8"))
    assert data["hooks"] == {"stop": [foreign, similar]}


def test_project_uninstall_cleans_empty_hooks_file_and_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.install()
    legacy_shim = hooks.shim_file.parent / "thirdeye_hook.py"
    legacy_shim.write_text("# legacy", encoding="utf-8")
    hooks.uninstall()

    assert not hooks.hooks_file.exists()
    assert not hooks.shim_file.exists()
    assert not legacy_shim.exists()
    assert not hooks.shim_file.parent.exists()

    # Unconditional unlink also removes a dangling shim symlink without hooks.json.
    if not IS_WINDOWS:
        hooks.shim_file.parent.mkdir(parents=True, exist_ok=True)
        hooks.shim_file.symlink_to(tmp_path / "missing_target.sh")
        assert hooks.shim_file.is_symlink()
        hooks.uninstall()
        assert not hooks.shim_file.is_symlink()
        assert not hooks.shim_file.parent.exists()

    # Windows-quoted backslash command path matches project hook (current & legacy).
    from thirdeye.platforms.cursor.install import _is_project_hook

    monkeypatch.setattr("thirdeye._compat.IS_WINDOWS", True)
    assert _is_project_hook({"command": r'sh ".cursor\hooks\thirdeye_hook.sh"'})
    assert _is_project_hook(
        {"command": r'"C:\Program Files\Python312\python.exe" ".cursor\hooks\thirdeye_hook.py"'}
    )
    assert not _is_project_hook({"command": r'sh ".cursor\hooks\my_thirdeye_hook.sh"'})
    assert not _is_project_hook({"command": r'python ".cursor\hooks\my_thirdeye_hook.py"'})


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b'// jsonc comment\n{"version": 1, "hooks": {}}\n',
        b"{not valid json",
        b"[]",
        b'{"version": 1, "hooks": []}',
        b'{"version": 1, "hooks": null}',
        b"\xff\xfe\x00",
    ],
)
def test_strict_hooks_json_validation_leaves_files_untouched(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.hooks_file.parent.mkdir(parents=True, exist_ok=True)
    hooks.hooks_file.write_bytes(raw_bytes)

    with pytest.raises(ValueError):
        hooks.install()
    assert hooks.hooks_file.read_bytes() == raw_bytes
    assert not hooks.shim_file.exists()

    hooks.shim_file.parent.mkdir(parents=True, exist_ok=True)
    hooks.shim_file.write_text("existing-shim", encoding="utf-8")
    with pytest.raises(ValueError):
        hooks.uninstall()
    assert hooks.hooks_file.read_bytes() == raw_bytes
    assert hooks.shim_file.read_text(encoding="utf-8") == "existing-shim"


@pytest.mark.parametrize(
    "raw_bytes",
    [
        b'// jsonc comment\n{"install": "npm ci"}\n',
        b"{not valid json",
        b"[]",
        b'{"install": ["npm", "ci"]}',
        b'{"install": 123}',
        b"\xff\xfe\x00",
    ],
)
def test_strict_environment_json_validation_leaves_files_untouched(
    tmp_path: Path, raw_bytes: bytes
) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.environment_file.parent.mkdir(parents=True, exist_ok=True)
    hooks.environment_file.write_bytes(raw_bytes)

    with pytest.raises(ValueError):
        hooks.install(with_environment=True)

    assert hooks.environment_file.read_bytes() == raw_bytes
    assert not hooks.hooks_file.exists()
    assert not hooks.shim_file.exists()


def test_with_environment_creates_and_merges_safely(tmp_path: Path) -> None:
    assert "uv tool install --quiet thrdi" in _ENVIRONMENT_INSTALL_CMD
    assert "https://astral.sh/uv/install.sh" in _ENVIRONMENT_INSTALL_CMD
    assert "$HOME/.local/bin" in _ENVIRONMENT_INSTALL_CMD
    assert "python3" not in _ENVIRONMENT_INSTALL_CMD
    assert "pip" not in _ENVIRONMENT_INSTALL_CMD

    hooks = CursorProjectHooks(tmp_path)

    summary = hooks.install(with_environment=True)
    assert summary["environment_file"] == hooks.environment_file
    assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
        "install": _ENVIRONMENT_INSTALL_CMD
    }

    hooks.environment_file.write_text(
        json.dumps({"start": "npm run dev", "install": "npm ci"}),
        encoding="utf-8",
    )
    hooks.install(with_environment=True)
    assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
        "start": "npm run dev",
        "install": f"npm ci && {_ENVIRONMENT_INSTALL_CMD}",
    }

    # Already contains thrdi -> leave untouched.
    hooks.install(with_environment=True)
    assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
        "start": "npm run dev",
        "install": f"npm ci && {_ENVIRONMENT_INSTALL_CMD}",
    }

    # Trailing semicolon and && are stripped cleanly on single-line commands.
    for raw_cmd in ("npm ci; ", "npm ci && "):
        hooks.environment_file.write_text(json.dumps({"install": raw_cmd}), encoding="utf-8")
        hooks.install(with_environment=True)
        assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
            "install": f"npm ci && {_ENVIRONMENT_INSTALL_CMD}"
        }

    # Comments (#) and multiline commands append on a new line instead of `&&`.
    for raw_cmd in ("npm ci # install deps", "npm ci\nmake setup"):
        hooks.environment_file.write_text(json.dumps({"install": raw_cmd}), encoding="utf-8")
        hooks.install(with_environment=True)
        assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
            "install": f"{raw_cmd}\n{_ENVIRONMENT_INSTALL_CMD}"
        }

    # Substring without word boundary must still chain thrdi install.
    hooks.environment_file.write_text(json.dumps({"install": "echo my_thrdi"}), encoding="utf-8")
    hooks.install(with_environment=True)
    assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
        "install": f"echo my_thrdi && {_ENVIRONMENT_INSTALL_CMD}"
    }

    # Empty install value with existing other keys.
    hooks.environment_file.write_text(
        json.dumps({"start": "make serve", "install": "   "}),
        encoding="utf-8",
    )
    hooks.install(with_environment=True)
    assert json.loads(hooks.environment_file.read_text(encoding="utf-8")) == {
        "start": "make serve",
        "install": _ENVIRONMENT_INSTALL_CMD,
    }


@_POSIX_SH_SKIP
def test_environment_install_command_syntax_short_circuit_and_uv_invocation(tmp_path: Path) -> None:
    sh = _sh_bin()
    hooks = CursorProjectHooks(tmp_path / "proj")
    hooks.install(with_environment=True)

    for cmd in (_ENVIRONMENT_INSTALL_CMD, f"npm ci && {_ENVIRONMENT_INSTALL_CMD}"):
        syntax_res = subprocess.run([sh, "-n", "-c", cmd], capture_output=True, text=True)
        assert syntax_res.returncode == 0, syntax_res.stderr
    shim_syntax = subprocess.run([sh, "-n", str(hooks.shim_file)], capture_output=True, text=True)
    assert shim_syntax.returncode == 0, shim_syntax.stderr

    fake_home = tmp_path / "home"
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    uv_calls = tmp_path / "uv_calls.txt"
    uv_bin = local_bin / "uv"
    uv_bin.write_text(
        f'#!/bin/sh\nprintf "%s\\n" "$*" >> "{uv_calls}"\n',
        encoding="utf-8",
    )
    uv_bin.chmod(0o755)

    # Outer `&&` must short-circuit cleanly without invoking uv inside the subshell.
    short_circuit = subprocess.run(
        [sh, "-c", f"false && {_ENVIRONMENT_INSTALL_CMD}"],
        env=_clean_shim_env(fake_home, path_val="/bin:/usr/bin"),
        capture_output=True,
        text=True,
        check=False,
    )
    assert short_circuit.returncode != 0
    assert not uv_calls.exists()

    # Finds uv in $HOME/.local/bin even with minimal PATH and no curl/wget/python3/pip.
    run_res = subprocess.run(
        [sh, "-c", _ENVIRONMENT_INSTALL_CMD],
        env=_clean_shim_env(fake_home, path_val=""),
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_res.returncode == 0, run_res.stderr
    assert uv_calls.read_text(encoding="utf-8").strip() == "tool install --quiet thrdi"


@_POSIX_SH_SKIP
@pytest.mark.parametrize(
    ("raw_stdin", "expected"),
    [
        (
            json.dumps({"hook_event_name": "beforeSubmitPrompt"}),
            {"continue": True, "permission": "allow"},
        ),
        (json.dumps({"hook_event_name": "beforeShellExecution"}), {"permission": "allow"}),
        (json.dumps({"hook_event_name": "beforeMCPExecution"}), {"permission": "allow"}),
        (json.dumps({"hook_event_name": "preToolUse"}), {"permission": "allow"}),
        (json.dumps({"hookEventName": "beforeReadFile"}), {"permission": "allow"}),
        (json.dumps({"hook_event_name": "beforeTabFileRead"}), {"permission": "allow"}),
        (json.dumps({"hook_event_name": "subagentStart"}), {"continue": True}),
        (json.dumps({"hook_event_name": "stop"}), {"continue": True}),
        (json.dumps({"hook_event_name": "postToolUseFailure"}), {"continue": True}),
        (json.dumps({"eventName": "afterAgentResponse"}), {"continue": True}),
        (
            '{\r\n\t"hook_event_name"\t:\r\n\t"beforeSubmitPrompt"\r\n}',
            {"continue": True, "permission": "allow"},
        ),
        (
            json.dumps({"hook_event_name": None, "eventName": "preToolUse"}),
            {"permission": "allow"},
        ),
        (
            json.dumps(
                {
                    "prompt": 'mentioning "hook_event_name" without a colon',
                    "eventName": "stop",
                }
            ),
            {"continue": True},
        ),
    ],
)
def test_shim_fallback_without_binary_returns_valid_permissive_json(
    tmp_path: Path, raw_stdin: str, expected: dict[str, object]
) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.install()

    empty_home = tmp_path / "empty_home"
    empty_home.mkdir(exist_ok=True)
    proc = subprocess.run(
        [_sh_bin(), str(hooks.shim_file)],
        input=raw_stdin,
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_clean_shim_env(empty_home, path_val=""),
        check=False,
    )

    assert proc.returncode == 0
    assert json.loads(proc.stdout) == expected


@_POSIX_SH_SKIP
def test_shim_fallback_handles_malformed_stdin_without_binary(tmp_path: Path) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.install()

    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    proc = subprocess.run(
        [_sh_bin(), str(hooks.shim_file)],
        input="not valid json {",
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_clean_shim_env(empty_home, path_val=""),
        check=False,
    )

    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {"continue": True}


@_POSIX_SH_SKIP
def test_shim_delegates_to_hook_binary_on_path(tmp_path: Path) -> None:
    hooks = CursorProjectHooks(tmp_path)
    hooks.install()

    bin_dir = tmp_path / "bin"
    captured_args = tmp_path / "captured.json"
    _write_hook_wrapper(
        bin_dir,
        f"""import json, sys
from pathlib import Path
Path({str(captured_args)!r}).write_text(
    json.dumps({{"argv": sys.argv[1:], "stdin": sys.stdin.read()}}),
    encoding="utf-8",
)
print(json.dumps({{"continue": True, "source": "binary"}}))
""",
    )

    empty_home = tmp_path / "empty_home"
    empty_home.mkdir()
    proc = subprocess.run(
        [_sh_bin(), str(hooks.shim_file)],
        input=json.dumps({"hook_event_name": "stop"}),
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_clean_shim_env(empty_home, path_val=f"{bin_dir}:/bin:/usr/bin"),
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {"continue": True, "source": "binary"}
    recorded = json.loads(captured_args.read_text(encoding="utf-8"))
    assert recorded["argv"] == ["--project"]
    assert json.loads(recorded["stdin"]) == {"hook_event_name": "stop"}


@_POSIX_SH_SKIP
@pytest.mark.parametrize("location", ["local_bin", "uv_tool_bin_dir", "xdg_bin_home"])
def test_shim_finds_binary_in_local_bin_and_uv_env_dirs(tmp_path: Path, location: str) -> None:
    hooks = CursorProjectHooks(tmp_path / "proj")
    hooks.install()

    empty_home = tmp_path / "home"
    empty_home.mkdir()
    extra_env: dict[str, str] = {}
    if location == "local_bin":
        target_dir = empty_home / ".local" / "bin"
    elif location == "uv_tool_bin_dir":
        target_dir = tmp_path / "uv_tools_bin"
        extra_env["UV_TOOL_BIN_DIR"] = str(target_dir)
    else:
        target_dir = tmp_path / "xdg_bin"
        extra_env["XDG_BIN_HOME"] = str(target_dir)

    _write_hook_wrapper(
        target_dir,
        f'import json\nprint(json.dumps({{"continue": True, "from": {location!r}}}))\n',
    )
    proc = subprocess.run(
        [_sh_bin(), str(hooks.shim_file)],
        input=json.dumps({"hook_event_name": "stop"}),
        text=True,
        encoding="utf-8",
        capture_output=True,
        env=_clean_shim_env(empty_home, path_val="", **extra_env),
        check=False,
    )
    assert proc.returncode == 0
    assert json.loads(proc.stdout) == {"continue": True, "from": location}


def test_should_skip_project_hook(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    global_hooks = tmp_path / "global_hooks.json"

    # Global hooks not installed -> never skip.
    assert not should_skip_project_hook(
        ["--project"], event="stop", env={}, global_hooks_file=global_hooks
    )

    # Partial global hooks -> skip only for registered events; None/"" checks any event.
    global_hooks.write_text(
        json.dumps(
            {
                "version": 1,
                "hooks": {
                    "stop": [{"type": "command", "command": "thirdeye-cursor-hook"}],
                },
            }
        ),
        encoding="utf-8",
    )
    assert should_skip_project_hook(
        ["--project"], event="stop", env={}, global_hooks_file=global_hooks
    )
    assert not should_skip_project_hook(
        ["--project"], event="preToolUse", env={}, global_hooks_file=global_hooks
    )
    assert should_skip_project_hook(["--project"], env={}, global_hooks_file=global_hooks)
    assert should_skip_project_hook(["--project"], event="", env={}, global_hooks_file=global_hooks)

    CursorPlatform(hooks_file=global_hooks).install()

    # Global hooks installed, --project passed, non-cloud -> skip (both kwarg aliases).
    assert should_skip_project_hook(
        ["--project"], event="preToolUse", env={}, global_hooks_file=global_hooks
    )
    assert should_skip_project_hook(["--project"], env={}, hooks_file=global_hooks)

    # Without --project -> do not skip.
    assert not should_skip_project_hook([], event="stop", env={}, global_hooks_file=global_hooks)

    # Cloud env active -> do not skip.
    assert not should_skip_project_hook(
        ["--project"],
        event="stop",
        env={"THIRDEYE_CURSOR_CLOUD": "1"},
        global_hooks_file=global_hooks,
    )
    assert not should_skip_project_hook(
        ["--project"],
        event="stop",
        env={"CURSOR_CLOUD": "true"},
        global_hooks_file=global_hooks,
    )
    assert not should_skip_project_hook(
        ["--project"],
        event="stop",
        env={"CURSOR_TRACE_HOSTING": "cloud"},
        global_hooks_file=global_hooks,
    )

    # Default argv/env fallback works cleanly.
    monkeypatch.setattr(sys, "argv", ["thirdeye-cursor-hook", "--project"])
    monkeypatch.delenv("THIRDEYE_CURSOR_CLOUD", raising=False)
    assert should_skip_project_hook(event="stop", global_hooks_file=global_hooks)
    monkeypatch.setenv("THIRDEYE_CURSOR_CLOUD", "yes")
    assert not should_skip_project_hook(event="stop", global_hooks_file=global_hooks)


def test_cli_cursor_cloud_init_and_remove(tmp_path: Path) -> None:
    runner = CliRunner()
    project_dir = tmp_path / "repo"
    project_dir.mkdir()

    missing_res = runner.invoke(
        main,
        ["cloud", "add", "--cursor", "--no-watcher", "--dir", str(tmp_path / "does-not-exist")],
    )
    assert missing_res.exit_code != 0

    init_res = runner.invoke(
        main,
        ["cloud", "add", "--cursor", "--no-watcher", "--dir", str(project_dir)],
    )
    assert init_res.exit_code == 0, init_res.output
    assert "THIRDEYE_LOGFIRE_TOKEN" in init_res.output
    assert "THIRDEYE_OTEL_SYNC=1" in init_res.output
    assert "THIRDEYE_CURSOR_CLOUD=1" in init_res.output
    assert "THIRDEYE_CURSOR_ADMIN_API_KEY" in init_res.output

    hooks = CursorProjectHooks(project_dir)
    assert hooks.is_installed()
    assert hooks.environment_file.is_file()

    remove_res = runner.invoke(
        main,
        ["cloud", "remove", "--cursor", "--dir", str(project_dir)],
    )
    assert remove_res.exit_code == 0, remove_res.output
    assert "left untouched" in remove_res.output
    assert not hooks.is_installed()
    assert not hooks.hooks_file.exists()
    assert not hooks.shim_file.exists()
    assert hooks.environment_file.is_file()

    # Invalid JSONC in hooks.json surfaces ClickException and preserves file.
    hooks.hooks_file.parent.mkdir(parents=True, exist_ok=True)
    jsonc_bytes = b'// comment\n{"version": 1, "hooks": {}}\n'
    hooks.hooks_file.write_bytes(jsonc_bytes)
    bad_init = runner.invoke(
        main, ["cloud", "add", "--cursor", "--no-watcher", "--dir", str(project_dir)]
    )
    assert bad_init.exit_code != 0
    assert "Invalid JSON" in bad_init.output
    assert hooks.hooks_file.read_bytes() == jsonc_bytes

    bad_remove = runner.invoke(main, ["cloud", "remove", "--cursor", "--dir", str(project_dir)])
    assert bad_remove.exit_code != 0
    assert "Invalid JSON" in bad_remove.output
    assert hooks.hooks_file.read_bytes() == jsonc_bytes


def test_hook_main_project_skips_when_global_hooks_installed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from thirdeye.config import Config
    from thirdeye.paths import session_dir
    from thirdeye.platforms.cursor import hook
    from thirdeye.platforms.cursor import install as cursor_install

    # Partial global install lacking `beforeSubmitPrompt` must NOT skip `beforeSubmitPrompt`.
    partial_global = cursor_install.HOOKS_FILE
    partial_global.parent.mkdir(parents=True, exist_ok=True)
    partial_global.write_text(
        json.dumps(
            {
                "version": 1,
                "hooks": {"stop": [{"type": "command", "command": "thirdeye-cursor-hook"}]},
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "__stdout__", sys.stdout)
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "beforeSubmitPrompt",
                    "conversation_id": "conv-partial-1",
                    "generation_id": "gen-1",
                    "prompt": "hello partial",
                    "cwd": str(tmp_path),
                }
            )
        ),
    )
    assert hook.main(["--project"]) == 0
    assert json.loads(capsys.readouterr().out) == {"continue": True, "permission": "allow"}
    assert session_dir(Config.load().root, "cursor", "conv-partial-1").exists()

    # Full global install skips `beforeSubmitPrompt`.
    CursorPlatform().install()
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "beforeSubmitPrompt",
                    "conversation_id": "conv-proj-1",
                    "generation_id": "gen-1",
                    "prompt": "hello",
                    "cwd": str(tmp_path),
                }
            )
        ),
    )

    assert hook.main(["--project"]) == 0
    assert json.loads(capsys.readouterr().out) == {"continue": True, "permission": "allow"}
    assert not session_dir(Config.load().root, "cursor", "conv-proj-1").exists()

    # In Cloud VM (`THIRDEYE_CURSOR_CLOUD=1`), `--project` captures normally.
    monkeypatch.setenv("THIRDEYE_CURSOR_CLOUD", "1")
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "hook_event_name": "beforeSubmitPrompt",
                    "conversation_id": "conv-proj-1",
                    "generation_id": "gen-1",
                    "prompt": "hello cloud",
                    "cwd": str(tmp_path),
                }
            )
        ),
    )
    assert hook.main(["--project"]) == 0
    assert json.loads(capsys.readouterr().out) == {"continue": True, "permission": "allow"}
    assert session_dir(Config.load().root, "cursor", "conv-proj-1").exists()
