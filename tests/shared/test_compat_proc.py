"""Tests for cross-platform detached-process helpers."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

from thirdeye._compat.proc import pid_alive, spawn_and_wait, spawn_detached, terminate_pid


def test_spawn_detached_child_completes(tmp_path: Path) -> None:
    marker = tmp_path / "completed"
    process = spawn_detached(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; Path(__import__('sys').argv[1]).touch()",
            str(marker),
        ]
    )

    assert process.wait(timeout=2) == 0
    assert marker.is_file()


def test_pid_alive_true_then_false() -> None:
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(1)"])
    try:
        assert pid_alive(process.pid) is True
        assert process.wait(timeout=2) == 0
        assert pid_alive(process.pid) is False
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=2)


def test_pid_alive_does_not_terminate_target() -> None:
    process = subprocess.Popen(
        [sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE
    )
    try:
        assert pid_alive(process.pid) is True
        assert pid_alive(process.pid) is True
        time.sleep(0.05)
        assert process.poll() is None

        assert process.stdin is not None
        process.stdin.close()
        assert process.wait(timeout=2) == 0
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=2)


def test_spawn_and_wait_returns_true_on_clean_exit(tmp_path: Path) -> None:
    marker = tmp_path / "done"
    ok = spawn_and_wait(
        [
            sys.executable,
            "-c",
            "from pathlib import Path; Path(__import__('sys').argv[1]).touch()",
            str(marker),
        ],
        timeout_s=5.0,
    )
    assert ok is True
    assert marker.is_file()


def test_spawn_and_wait_returns_false_on_nonzero_exit() -> None:
    ok = spawn_and_wait([sys.executable, "-c", "import sys; sys.exit(2)"], timeout_s=5.0)
    assert ok is False


def test_spawn_and_wait_times_out_without_killing_child(tmp_path: Path) -> None:
    marker = tmp_path / "finished-after-timeout"
    ok = spawn_and_wait(
        [
            sys.executable,
            "-c",
            (
                "import sys, time; from pathlib import Path; "
                "time.sleep(0.25); Path(sys.argv[1]).touch()"
            ),
            str(marker),
        ],
        timeout_s=0.05,
    )
    assert ok is False

    deadline = time.monotonic() + 5.0
    while not marker.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert marker.is_file()


def test_spawn_and_wait_produces_zero_stdout_and_stderr(tmp_path: Path, capfd) -> None:
    marker = tmp_path / "quiet"
    ok = spawn_and_wait(
        [
            sys.executable,
            "-c",
            (
                "import sys; from pathlib import Path; "
                "print('noisy stdout'); print('noisy stderr', file=sys.stderr); "
                "Path(sys.argv[1]).touch()"
            ),
            str(marker),
        ],
        timeout_s=5.0,
    )
    captured = capfd.readouterr()
    assert ok is True
    assert marker.is_file()
    assert captured.out == ""
    assert captured.err == ""


def test_spawn_detached_passes_explicit_env(tmp_path: Path) -> None:
    out = tmp_path / "env.txt"
    process = spawn_detached(
        [
            sys.executable,
            "-c",
            "import os, sys; from pathlib import Path; Path(sys.argv[1]).write_text(os.environ.get('TE_PROC_TEST', ''), encoding='utf-8')",
            str(out),
        ],
        env={**os.environ, "TE_PROC_TEST": "custom-env-value"},
    )
    assert process.wait(timeout=5) == 0
    assert out.read_text(encoding="utf-8") == "custom-env-value"


def test_terminate_pid_stops_running_process_and_handles_invalid_pids() -> None:
    assert terminate_pid(0) is False
    assert terminate_pid(-10) is False

    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert pid_alive(process.pid) is True
        assert terminate_pid(process.pid) is True
        process.wait(timeout=5)
        assert pid_alive(process.pid) is False
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=2)
