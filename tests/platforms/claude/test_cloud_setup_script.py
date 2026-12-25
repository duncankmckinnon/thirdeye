"""Run the environment setup script under ``sh`` with stand-in tools on PATH."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from thirdeye.platforms.claude.cloud_setup_script import render_setup_script

pytestmark = pytest.mark.skipif(os.name == "nt", reason="runs the script under /bin/sh")


def _tool(bin_dir: Path, name: str, body: str) -> None:
    path = bin_dir / name
    path.write_text(f"#!{shutil.which('sh')}\n{body}\n", encoding="utf-8")
    path.chmod(0o755)


def _run(tmp_path: Path, script: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [shutil.which("sh") or "sh", "-c", script],
        capture_output=True,
        text=True,
        env={"PATH": str(tmp_path / "bin"), "HOME": str(tmp_path)},
        timeout=30,
        check=False,
    )


@pytest.fixture
def bin_dir(tmp_path: Path) -> Path:
    path = tmp_path / "bin"
    path.mkdir()
    return path


def test_installs_with_uv_then_adds_the_hooks(tmp_path: Path, bin_dir: Path) -> None:
    log = tmp_path / "calls"
    _tool(bin_dir, "uv", f'echo "uv $* [$UV_TOOL_BIN_DIR]" >> "{log}"')
    _tool(bin_dir, "thirdeye", f'echo "thirdeye $*" >> "{log}"')

    result = _run(tmp_path, render_setup_script("thrdi==1.2.3"))

    assert result.returncode == 0
    assert log.read_text(encoding="utf-8").splitlines() == [
        "uv tool install --force thrdi==1.2.3 [/usr/local/bin]",
        "thirdeye add --claude",
    ]


def test_a_failed_install_is_reported_and_does_not_fail_the_session_start(
    tmp_path: Path, bin_dir: Path
) -> None:
    _tool(bin_dir, "uv", "exit 1")

    result = _run(tmp_path, render_setup_script())

    assert result.returncode == 0
    assert "install failed" in result.stderr


def test_a_failing_thirdeye_does_not_fail_the_session_start(tmp_path: Path, bin_dir: Path) -> None:
    _tool(bin_dir, "uv", "exit 0")
    _tool(bin_dir, "thirdeye", "exit 3")

    assert _run(tmp_path, render_setup_script()).returncode == 0
