"""Hermetic tests for Copilot Coding Agent Cloud repository hook scaffolding."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from thirdeye.cli import main
from thirdeye.platforms.copilot import hooks as hooks_mod
from thirdeye.platforms.copilot.constants import PROJECT_HOOK_EVENTS
from thirdeye.platforms.copilot.project_install import (
    install_project_hooks,
    project_hooks_status,
    should_skip_project_hook,
    uninstall_project_hooks,
)


def test_install_status_and_uninstall_project_hooks(tmp_path: Path) -> None:
    hooks_dir = tmp_path / ".github" / "hooks"
    hooks_dir.mkdir(parents=True)
    custom_hook = {"type": "command", "bash": "./scripts/custom.sh", "timeoutSec": 5}
    (hooks_dir / "thirdeye.json").write_text(
        json.dumps({"version": 1, "hooks": {"preToolUse": [custom_hook]}}),
        encoding="utf-8",
    )

    installed = install_project_hooks(tmp_path, with_workflow=True)
    assert installed["installed"] is True
    assert installed["workflow_written"] is True

    doc = json.loads((hooks_dir / "thirdeye.json").read_text(encoding="utf-8"))
    assert doc["version"] == 1
    for event in PROJECT_HOOK_EVENTS:
        entries = doc["hooks"][event]
        assert any(".github/hooks/thirdeye_hook.sh" in e.get("bash", "") for e in entries)
        if event in {"agentStop", "sessionEnd"}:
            assert any(e.get("timeoutSec") == 15 for e in entries)
        else:
            assert any(e.get("timeoutSec") == 5 for e in entries)
    assert custom_hook in doc["hooks"]["preToolUse"]

    shim = hooks_dir / "thirdeye_hook.sh"
    assert shim.is_file()
    if os.name != "nt":
        assert shim.stat().st_mode & stat.S_IXUSR
        proc = subprocess.run(
            ["/bin/sh", str(shim), "userPromptSubmitted"],
            input='{"sessionId":"s1"}',
            text=True,
            capture_output=True,
            env={"PATH": "/usr/bin:/bin", "HOME": str(tmp_path / "no-home")},
            check=False,
        )
        assert proc.returncode == 0
        assert proc.stdout == ""
        assert proc.stderr == ""

    wf = tmp_path / ".github" / "workflows" / "copilot-setup-steps.yml"
    assert wf.is_file()
    wf_text = wf.read_text(encoding="utf-8")
    assert "copilot-setup-steps:" in wf_text
    assert "THIRDEYE_COPILOT_CLOUD=1" in wf_text

    assert project_hooks_status(tmp_path)["installed"] is True

    # Uninstall preserves custom non-thirdeye hook entry while removing managed files.
    uninstall_project_hooks(tmp_path)
    assert not shim.exists()
    assert not wf.exists()
    remaining = json.loads((hooks_dir / "thirdeye.json").read_text(encoding="utf-8"))
    assert remaining["hooks"] == {"preToolUse": [custom_hook]}


def test_existing_unmanaged_workflow_preserved_without_force(tmp_path: Path) -> None:
    wf = tmp_path / ".github" / "workflows" / "copilot-setup-steps.yml"
    wf.parent.mkdir(parents=True)
    wf.write_text("name: Custom Setup\n", encoding="utf-8")

    res = install_project_hooks(tmp_path, with_workflow=True, force=False)
    assert res["workflow_written"] is False
    assert res["workflow_skipped_reason"] is not None
    assert wf.read_text(encoding="utf-8") == "name: Custom Setup\n"

    forced = install_project_hooks(tmp_path, with_workflow=True, force=True)
    assert forced["workflow_written"] is True
    assert "# managed-by: thirdeye" in wf.read_text(encoding="utf-8")


def test_should_skip_project_hook_behavior(tmp_path: Path) -> None:
    copilot_home = tmp_path / "copilot_home"
    user_hooks = copilot_home / "hooks" / "thirdeye.json"
    user_hooks.parent.mkdir(parents=True)
    user_hooks.write_text(
        json.dumps(
            {
                "version": 1,
                "hooks": {
                    "userPromptSubmitted": [
                        {"type": "command", "bash": "thirdeye-copilot-hook userPromptSubmitted"}
                    ]
                },
            }
        ),
        encoding="utf-8",
    )

    # Local run with user hooks installed skips project hook to avoid double-firing.
    assert should_skip_project_hook(cwd=tmp_path, env={"COPILOT_HOME": str(copilot_home)}) is True
    # Cloud run never skips project hook even if user hooks exist.
    assert (
        should_skip_project_hook(
            cwd=tmp_path,
            env={"COPILOT_HOME": str(copilot_home), "THIRDEYE_COPILOT_CLOUD": "1"},
        )
        is False
    )
    # Local run with no user hooks runs project hook.
    assert (
        should_skip_project_hook(cwd=tmp_path, env={"COPILOT_HOME": str(tmp_path / "empty")})
        is False
    )


def test_cloud_hook_tags_cloud_and_flushes_sync(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from thirdeye import otel_export
    from thirdeye.config import Config
    from thirdeye.paths import session_dir
    from thirdeye.platforms.copilot import export_transport
    from thirdeye.platforms.copilot.identity import resolve_sources, stored_session_id
    from thirdeye.tags import TagStore

    copilot_home = tmp_path / "copilot_home"
    copilot_home.mkdir()
    monkeypatch.setenv("COPILOT_HOME", str(copilot_home))
    monkeypatch.setenv("THIRDEYE_COPILOT_CLOUD", "1")
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "pylf_v1_test_token")

    sync_waits: list[tuple[list[str], float]] = []
    monkeypatch.setattr(
        otel_export.proc,
        "spawn_and_wait",
        lambda argv, *, timeout_s: (sync_waits.append((list(argv), timeout_s)), True)[1],
    )
    monkeypatch.setattr(
        otel_export,
        "_spawn",
        lambda *_a, **_kw: pytest.fail(
            "cloud flush must use spawn_and_wait instead of detached spawn"
        ),
    )
    monkeypatch.setattr(
        export_transport.otel_export,
        "_spawn_terminal",
        otel_export._spawn_terminal,
    )

    monkeypatch.setattr(sys, "argv", ["thirdeye-copilot-hook", "--project", "userPromptSubmitted"])
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "sessionId": "cloud-s1",
                    "cwd": str(tmp_path),
                    "timestamp": 1789060100000,
                    "prompt": "Run task",
                }
            )
        ),
    )
    hooks_mod.main()

    # On stop, disallow followup detached scheduling too and assert synchronous flush runs.
    monkeypatch.setattr(
        otel_export.proc,
        "spawn_detached",
        lambda *_a, **_kw: pytest.fail("cloud stop must flush synchronously"),
    )
    monkeypatch.setattr(sys, "argv", ["thirdeye-copilot-hook", "--project", "agentStop"])
    monkeypatch.setattr(
        sys,
        "stdin",
        io.StringIO(
            json.dumps(
                {
                    "sessionId": "cloud-s1",
                    "cwd": str(tmp_path),
                    "timestamp": 1789060105000,
                    "last_assistant_message": "Done",
                }
            )
        ),
    )
    hooks_mod.main()

    assert len(sync_waits) == 1
    assert "--drain" in sync_waits[0][0]
    assert sync_waits[0][1] >= 10.0
    assert "THIRDEYE_OTEL_SYNC" not in os.environ

    cfg = Config.load()
    paths = resolve_sources(copilot_home)
    sdir = session_dir(cfg.root, "copilot", stored_session_id(paths, "cloud-s1"))
    assert "cloud" in TagStore(sdir).unique_tags()


def test_cli_copilot_cloud_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    init_res = runner.invoke(
        main,
        ["copilot", "cloud", "init", "--project-dir", str(tmp_path), "--with-workflow", "--json"],
    )
    assert init_res.exit_code == 0, init_res.output
    assert json.loads(init_res.output)["installed"] is True

    status_res = runner.invoke(
        main, ["copilot", "cloud", "status", "--project-dir", str(tmp_path), "--json"]
    )
    assert status_res.exit_code == 0, status_res.output
    assert json.loads(status_res.output)["workflow_managed"] is True

    rm_res = runner.invoke(
        main, ["copilot", "cloud", "remove", "--project-dir", str(tmp_path), "--json"]
    )
    assert rm_res.exit_code == 0, rm_res.output
    assert json.loads(rm_res.output)["installed"] is False
