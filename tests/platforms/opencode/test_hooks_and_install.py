from __future__ import annotations

import io
import json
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
from thirdeye.platforms.opencode import hooks
from thirdeye.platforms.opencode.constants import default_database, default_plugin_file
from thirdeye.platforms.opencode.install import OpenCodePlatform, plugin_source
from thirdeye.reader import SessionReader

from .conftest import FakeDatabase


def _run_hook(monkeypatch: pytest.MonkeyPatch, raw: str) -> str:
    stdout = io.StringIO()
    monkeypatch.setattr(
        "sys.stdin", io.TextIOWrapper(io.BytesIO(raw.encode("utf-8")), encoding="utf-8")
    )
    monkeypatch.setattr("sys.stdout", stdout)
    with pytest.raises(SystemExit) as exit_info:
        hooks.main()
    assert exit_info.value.code == 0
    return stdout.getvalue()


def _populated(path: Path) -> FakeDatabase:
    db = FakeDatabase(path)
    db.session("ses_a", at=1_000)
    db.v1_user("ses_a", "msg_1", "hi", at=1_000)
    db.v1_assistant("ses_a", "msg_2", parent="msg_1", at=1_100, done=1_200, text="hello")
    return db


def test_paths_follow_opencode_overrides(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert default_database() == Path.home() / ".local" / "share" / "opencode" / "opencode.db"
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("OPENCODE_DB", "other.db")
    assert default_database() == tmp_path / "data" / "opencode" / "other.db"
    monkeypatch.setenv("OPENCODE_DB", str(tmp_path / "abs.db"))
    assert default_database() == tmp_path / "abs.db"
    monkeypatch.setenv("OPENCODE_CONFIG_DIR", str(tmp_path / "config"))
    assert default_plugin_file() == tmp_path / "config" / "plugins" / "thirdeye.js"


@pytest.mark.parametrize("raw", ["", "not json", "[]", "{}", '{"sessionID": 5}'])
def test_hook_ignores_bad_input_silently(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    assert _run_hook(monkeypatch, raw) == ""


def test_hook_captures_the_named_session(monkeypatch: pytest.MonkeyPatch) -> None:
    _populated(default_database())
    payload = {"api": 1, "idle": True, "sessionID": "ses_a", "at": 5_000}
    assert _run_hook(monkeypatch, json.dumps(payload)) == ""
    sd = session_dir(Config.load().root, "opencode", "ses_a")
    assert [event["t"] for event in SessionReader(sd).iter_events()] == [
        "user_message",
        "assistant_step",
        "assistant_message",
    ]


def test_hook_logs_a_missing_database_and_still_exits_cleanly(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    _run_hook(monkeypatch, json.dumps({"api": 2, "sessionID": "ses_a"}))
    assert "database not found" in usage_log_path(Config.load().root).read_text(encoding="utf-8")
    assert capsys.readouterr().err == ""


def test_sync_command_imports_history_once() -> None:
    _populated(default_database())
    runner = CliRunner()
    first = runner.invoke(main, ["opencode", "sync"])
    assert first.exit_code == 0, first.output
    assert "Checked 1 sessions: 1 updated, 3 events added" in first.output
    assert "0 events added" in runner.invoke(main, ["opencode", "sync", "ses_a"]).output
    assert "Checked 0 sessions" in runner.invoke(main, ["opencode", "sync", "--since", "1d"]).output


def test_sync_command_reports_problems() -> None:
    runner = CliRunner()
    missing = runner.invoke(main, ["opencode", "sync"])
    assert missing.exit_code == 1 and "database not found" in missing.output
    _populated(default_database())
    assert runner.invoke(main, ["opencode", "sync", "../x"]).exit_code == 2
    unknown = runner.invoke(main, ["opencode", "sync", "ses_unknown"])
    assert unknown.exit_code == 1 and "not found" in unknown.output


def test_install_is_repeatable_and_removable(tmp_path: Path) -> None:
    platform = OpenCodePlatform(tmp_path / "plugins" / "thirdeye.js")
    assert not platform.is_installed()
    platform.install()
    platform.install()
    assert platform.is_installed()
    assert [path.name for path in platform.plugin_file.parent.iterdir()] == ["thirdeye.js"]
    platform.uninstall()
    assert not platform.plugin_file.exists()


def test_install_leaves_someone_elses_file_alone(tmp_path: Path) -> None:
    plugin = tmp_path / "thirdeye.js"
    plugin.write_text("export default {}\n", encoding="utf-8")
    platform = OpenCodePlatform(plugin)
    with pytest.raises(Exception, match="not written by thirdeye"):
        platform.install()
    platform.uninstall()
    assert plugin.read_text(encoding="utf-8") == "export default {}\n"


def test_command_paths_are_escaped_for_javascript() -> None:
    source = plugin_source(r'C:\Program "Files"\thirdeye-opencode-hook.exe')
    assert r'const HOOK = "C:\\Program \"Files\"\\thirdeye-opencode-hook.exe"' in source


_DRIVER = """
import plugin from "./thirdeye.mjs"
const v1 = await plugin.server({})
const send = (type, properties, id) => v1.event({ event: { id, type, properties } })
await send("message.updated", { info: { role: "user", id: "u", sessionID: "s1" } })
await send("message.updated", { info: { role: "assistant", id: "a", sessionID: "s1", time: {} } })
const done = { role: "assistant", id: "a", sessionID: "s1", time: { completed: 1 } }
await send("message.updated", { info: done })
await send("message.updated", { info: done })
await send("session.idle", { sessionID: "s1" }, "evt_1")
await send("session.idle", { sessionID: "s1" }, "evt_1")
await v1.event({})
// Late OpenCode 1 releases call setup without an event API.
if (plugin.setup({}) !== undefined) throw new Error("setup should do nothing on OpenCode 1")
const events = [
  { id: "e1", type: "session.step.started", data: { sessionID: "s2" } },
  { id: "e2", type: "session.step.ended", data: { sessionID: "s2" } },
  { id: "e3", type: "session.execution.interrupted", data: { sessionID: "s2" } },
]
const stop = plugin.setup({ event: { subscribe: async function* () { yield* events } } })
await new Promise((resolve) => setTimeout(resolve, 200))
stop()
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the plugin")
@pytest.mark.skipif(sys.platform == "win32", reason="the fake hook is a POSIX script")
def test_plugin_notifies_once_per_step_and_idle(tmp_path: Path) -> None:
    calls = tmp_path / "calls"
    calls.mkdir()
    hook = tmp_path / "hook"
    hook.write_text(
        f"#!{sys.executable}\nimport os, sys\n"
        f"open(os.path.join({str(calls)!r}, str(os.getpid())), 'w').write(sys.stdin.read())\n",
        encoding="utf-8",
    )
    hook.chmod(0o755)
    (tmp_path / "thirdeye.mjs").write_text(plugin_source(str(hook)), encoding="utf-8")
    (tmp_path / "driver.mjs").write_text(_DRIVER, encoding="utf-8")
    subprocess.run(["node", "driver.mjs"], cwd=tmp_path, check=True, timeout=30)

    deadline = time.monotonic() + 10
    received: list[dict] = []
    while len(received) < 4 and time.monotonic() < deadline:
        time.sleep(0.1)
        texts = [path.read_text(encoding="utf-8") for path in calls.iterdir()]
        received = [json.loads(text) for text in texts if text]
    assert all(isinstance(item.pop("at"), int) for item in received)
    assert sorted(received, key=lambda item: (item["sessionID"], "idle" in item)) == [
        {"api": 1, "sessionID": "s1"},
        {"api": 1, "idle": True, "sessionID": "s1"},
        {"api": 2, "sessionID": "s2"},
        {"api": 2, "idle": True, "sessionID": "s2"},
    ]


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node to run the plugin")
def test_plugin_survives_a_missing_hook_binary(tmp_path: Path) -> None:
    source = plugin_source(str(tmp_path / "does-not-exist"))
    (tmp_path / "thirdeye.mjs").write_text(source, encoding="utf-8")
    (tmp_path / "driver.mjs").write_text(_DRIVER, encoding="utf-8")
    result = subprocess.run(
        ["node", "driver.mjs"], cwd=tmp_path, capture_output=True, text=True, timeout=30
    )
    assert (result.returncode, result.stdout, result.stderr) == (0, "", "")
