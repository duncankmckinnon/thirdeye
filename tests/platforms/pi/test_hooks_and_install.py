from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pytest
from click.testing import CliRunner

from thirdeye.cli import main
from thirdeye.config import Config
from thirdeye.paths import session_dir, usage_log_path
from thirdeye.platforms.pi import hooks
from thirdeye.platforms.pi.constants import default_extension_file, sessions_dir
from thirdeye.platforms.pi.install import PiPlatform, extension_source
from thirdeye.reader import SessionReader


def _run_hook(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr("sys.argv", ["thirdeye-pi-hook", *argv])
    with pytest.raises(SystemExit) as exit_info:
        hooks.main()
    assert exit_info.value.code == 0


def _populate(new_session, session_id: str = "s1") -> Path:
    s = new_session(session_id)
    s.user("u1", "hi", 2_000)
    s.assistant("a1", 2_100, "hello")
    return s.path


def test_paths_follow_pi_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert sessions_dir() == Path.home() / ".pi" / "agent" / "sessions"
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path / "agent"))
    assert default_extension_file() == tmp_path / "agent" / "extensions" / "thirdeye.js"
    settings = tmp_path / "agent" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"sessionDir": "relative"}), encoding="utf-8")
    assert sessions_dir() == tmp_path / "agent" / "sessions"
    settings.write_text(json.dumps({"sessionDir": str(tmp_path / "set")}), encoding="utf-8")
    assert sessions_dir() == tmp_path / "set"
    monkeypatch.setenv("PI_CODING_AGENT_SESSION_DIR", str(tmp_path / "env"))
    assert sessions_dir() == tmp_path / "env"


@pytest.mark.parametrize("argv", [[], ["not json"], ["[]"], ["{}"], ['{"file": 5}']])
def test_hook_ignores_bad_input_silently(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    _run_hook(monkeypatch, *argv)
    assert capsys.readouterr() == ("", "")


def test_hook_captures_the_named_file(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], new_session
) -> None:
    file = _populate(new_session)
    _run_hook(monkeypatch, json.dumps({"file": str(file), "idle": True, "at": 5_000}))
    sd = session_dir(Config.load().root, "pi", "s1")
    assert [event["t"] for event in SessionReader(sd).iter_events()] == [
        "user_message",
        "assistant_step",
        "assistant_message",
    ]
    assert capsys.readouterr() == ("", "")


def test_hook_logs_failures_and_still_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    _run_hook(monkeypatch, json.dumps({"file": str(tmp_path / "gone.jsonl")}))
    assert "gone.jsonl" in usage_log_path(Config.load().root).read_text(encoding="utf-8")
    assert capsys.readouterr() == ("", "")


def test_sync_command_imports_history_once(new_session) -> None:
    _populate(new_session)
    old = _populate(new_session, "s2")
    os.utime(old, (1_000, 1_000))
    runner = CliRunner()
    recent = runner.invoke(main, ["pi", "sync", "--since", "1d"])
    assert "Checked 1 sessions: 1 updated, 3 events added" in recent.output
    everything = runner.invoke(main, ["pi", "sync"])
    assert everything.exit_code == 0
    assert "Checked 2 sessions: 1 updated, 3 events added" in everything.output
    assert "0 events added" in runner.invoke(main, ["pi", "sync", "s2"]).output


def test_sync_command_reports_problems_and_carries_on(new_session) -> None:
    runner = CliRunner()
    missing = runner.invoke(main, ["pi", "sync"])
    assert missing.exit_code == 1 and "folder not found" in missing.output
    _populate(new_session)
    new_session("old", version=1)
    result = runner.invoke(main, ["pi", "sync"])
    assert result.exit_code == 1
    assert "open it in Pi once" in result.output and "1 updated" in result.output
    assert runner.invoke(main, ["pi", "sync", "../x"]).exit_code == 2
    assert "not found" in runner.invoke(main, ["pi", "sync", "unknown"]).output


def test_install_is_repeatable_removable_and_careful(tmp_path: Path) -> None:
    platform = PiPlatform(tmp_path / "extensions" / "thirdeye.js")
    platform.install()
    platform.install()
    assert platform.is_installed()
    platform.uninstall()
    assert not platform.plugin_file.exists()
    platform.plugin_file.write_text("export default () => {}\n", encoding="utf-8")
    with pytest.raises(Exception, match="not written by thirdeye"):
        platform.install()
    platform.uninstall()
    assert platform.plugin_file.exists()


_DRIVER = """
import extension from "./thirdeye.mjs"
const handlers = {}
extension({ on: (name, handler) => { handlers[name] = handler } })
const ctx = (file) => ({ sessionManager: { getSessionFile: () => file } })
for (const name of ["turn_end", "agent_settled", "session_compact", "session_shutdown"])
  handlers[name]({}, ctx(`/${name} "quoted".jsonl`))
handlers.turn_end({}, ctx(undefined))
handlers.turn_end({}, {})
// Pi may exit as soon as the last handler returns.
process.exit(0)
"""


def _drive(tmp_path: Path, hook: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "thirdeye.mjs").write_text(extension_source(hook), encoding="utf-8")
    (tmp_path / "driver.mjs").write_text(_DRIVER, encoding="utf-8")
    return subprocess.run(
        ["node", "driver.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=30
    )


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the extension")
@pytest.mark.skipif(sys.platform == "win32", reason="the fake hook is a POSIX script")
def test_extension_reports_saved_sessions(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    calls.mkdir()
    hook = tmp_path / "hook"
    hook.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"path = os.path.join({str(calls)!r}, str(os.getpid()))\n"
        "open(path + '.tmp', 'w').write(sys.argv[1])\nos.rename(path + '.tmp', path)\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    result = _drive(tmp_path, str(hook))
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
    deadline = time.monotonic() + 10
    received: list[dict] = []
    while len(received) < 4 and time.monotonic() < deadline:
        time.sleep(0.1)
        received = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in calls.iterdir()
            if path.suffix != ".tmp"
        ]
    assert all(isinstance(item.pop("at"), int) for item in received)
    assert sorted(received, key=lambda item: item["file"]) == [
        {"file": '/agent_settled "quoted".jsonl', "idle": True},
        {"file": '/session_compact "quoted".jsonl', "idle": False},
        {"file": '/session_shutdown "quoted".jsonl', "idle": True},
        {"file": '/turn_end "quoted".jsonl', "idle": False},
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the extension")
def test_extension_survives_a_missing_hook_binary(tmp_path: Path) -> None:
    result = _drive(tmp_path, str(tmp_path / "does-not-exist"))
    assert (result.returncode, result.stderr) == (0, "")
