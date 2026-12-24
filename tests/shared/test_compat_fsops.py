"""Tests for Windows-aware filesystem operations."""

from __future__ import annotations

from pathlib import Path

import pytest

from thirdeye._compat import IS_WINDOWS, fsops


def test_replace_matches_os_replace(tmp_path: Path) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.write_text("new", encoding="utf-8")
    destination.write_text("old", encoding="utf-8")

    fsops.replace(source, destination)

    assert not source.exists()
    assert destination.read_text(encoding="utf-8") == "new"


def test_unlink_missing_ok_semantics(tmp_path: Path) -> None:
    missing = tmp_path / "missing"

    fsops.unlink(missing, missing_ok=True)

    with pytest.raises(FileNotFoundError):
        fsops.unlink(missing)


def test_posix_never_retries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = 0

    def denied(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        raise PermissionError("denied")

    monkeypatch.setattr(fsops, "IS_WINDOWS", False)
    monkeypatch.setattr(fsops.os, "replace", denied)

    with pytest.raises(PermissionError, match="denied"):
        fsops.replace(tmp_path / "source", tmp_path / "destination")
    assert calls == 1


def test_windows_retries_then_succeeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = 0

    def flaky(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("locked")

    monkeypatch.setattr(fsops, "IS_WINDOWS", True)
    monkeypatch.setattr(fsops.os, "replace", flaky)
    monkeypatch.setattr(fsops.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(fsops.time, "sleep", lambda delay: None)

    fsops.replace(tmp_path / "source", tmp_path / "destination")

    assert calls == 3


def test_windows_reraises_after_budget(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = 0
    now = 0.0

    def denied(source: Path, destination: Path) -> None:
        nonlocal calls
        calls += 1
        raise PermissionError("still locked")

    def monotonic() -> float:
        return now

    def sleep(delay: float) -> None:
        nonlocal now
        now += delay

    monkeypatch.setattr(fsops, "IS_WINDOWS", True)
    monkeypatch.setattr(fsops.os, "replace", denied)
    monkeypatch.setattr(fsops.time, "monotonic", monotonic)
    monkeypatch.setattr(fsops.time, "sleep", sleep)

    with pytest.raises(PermissionError, match="still locked"):
        fsops.replace(tmp_path / "source", tmp_path / "destination")
    assert calls > 10
    assert now == pytest.approx(fsops._RETRY_BUDGET_S)


# -- read_text -----------------------------------------------------------------
#
# The mirror of the rename/unlink cases above. Windows refuses to open a file
# another process is atomically replacing (ERROR_SHARING_VIOLATION, surfaced as
# PermissionError), so a reader racing a writer's os.replace fails even though
# the file is present and intact a millisecond later.


def test_read_text_returns_content(tmp_path: Path) -> None:
    path = tmp_path / "meta.yaml"
    path.write_text("hello: world\n", encoding="utf-8")

    assert fsops.read_text(path) == "hello: world\n"


def test_read_text_propagates_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        fsops.read_text(tmp_path / "missing")


def test_read_text_posix_never_retries(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "meta.yaml"
    path.write_text("x", encoding="utf-8")
    calls = 0

    def denied(*args: object, **kwargs: object) -> str:
        nonlocal calls
        calls += 1
        raise PermissionError("denied")

    monkeypatch.setattr(fsops, "IS_WINDOWS", False)
    monkeypatch.setattr(fsops.Path, "read_text", denied)

    with pytest.raises(PermissionError, match="denied"):
        fsops.read_text(path)
    assert calls == 1


def test_read_text_windows_retries_then_succeeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "meta.yaml"
    path.write_text("x", encoding="utf-8")
    calls = 0

    def flaky(*args: object, **kwargs: object) -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise PermissionError("locked by a concurrent replace")
        return "recovered"

    monkeypatch.setattr(fsops, "IS_WINDOWS", True)
    monkeypatch.setattr(fsops.Path, "read_text", flaky)
    monkeypatch.setattr(fsops.time, "monotonic", lambda: 0.0)
    monkeypatch.setattr(fsops.time, "sleep", lambda delay: None)

    assert fsops.read_text(path) == "recovered"
    assert calls == 3


def test_read_text_windows_reraises_after_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "meta.yaml"
    path.write_text("x", encoding="utf-8")
    now = 0.0

    def denied(*args: object, **kwargs: object) -> str:
        raise PermissionError("still locked")

    def sleep(delay: float) -> None:
        nonlocal now
        now += delay

    monkeypatch.setattr(fsops, "IS_WINDOWS", True)
    monkeypatch.setattr(fsops.Path, "read_text", denied)
    monkeypatch.setattr(fsops.time, "monotonic", lambda: now)
    monkeypatch.setattr(fsops.time, "sleep", sleep)

    with pytest.raises(PermissionError, match="still locked"):
        fsops.read_text(path)
    assert now == pytest.approx(fsops._RETRY_BUDGET_S)


# -- atomic_write_text ---------------------------------------------------------


def _record_steps(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record the durability steps of a write, in order, while still doing them."""
    steps: list[str] = []
    real_fsync, real_replace = fsops.os.fsync, fsops.replace

    def fsync(fd: int) -> None:
        steps.append("fsync")
        real_fsync(fd)

    def replace(source: Path, destination: Path) -> None:
        steps.append(f"replace {Path(source).name}")
        real_replace(source, destination)

    monkeypatch.setattr(fsops.os, "fsync", fsync)
    monkeypatch.setattr(fsops, "replace", replace)
    monkeypatch.setattr(fsops, "sync_directory", lambda path: steps.append(f"sync {path.name}"))
    return steps


def test_atomic_write_text_creates_parents_and_replaces(tmp_path: Path) -> None:
    path = tmp_path / "a" / "b" / "state.json"

    fsops.atomic_write_text(path, "old\n")
    fsops.atomic_write_text(str(path), "n\u00e9w\n")

    assert path.read_bytes() == "n\u00e9w\n".encode()
    assert list(path.parent.iterdir()) == [path]


def test_atomic_write_text_newline(tmp_path: Path) -> None:
    path = tmp_path / "run.cmd"
    fsops.atomic_write_text(path, "a\nb\n", newline="\r\n")
    assert path.read_bytes() == b"a\r\nb\r\n"


def test_atomic_write_text_default_steps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    steps = _record_steps(monkeypatch)
    fsops.atomic_write_text(tmp_path / "f.json", "x")
    assert steps[0] == "fsync"
    assert steps[1].startswith("replace .f.json.") and steps[1].endswith(".tmp")
    assert len(steps) == 2


def test_atomic_write_text_optional_steps(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    steps = _record_steps(monkeypatch)
    fsops.atomic_write_text(tmp_path / "f.json", "x", prefix="f.json.", fsync=False, sync_dir=True)
    assert steps[0].startswith("replace f.json.")
    assert steps[1:] == [f"sync {tmp_path.name}"]


@pytest.mark.skipif(IS_WINDOWS, reason="POSIX permission bits")
def test_atomic_write_text_mode(tmp_path: Path) -> None:
    fsops.atomic_write_text(tmp_path / "private", "x")
    fsops.atomic_write_text(tmp_path / "script", "x", mode=0o755)
    assert (tmp_path / "private").stat().st_mode & 0o777 == 0o600
    assert (tmp_path / "script").stat().st_mode & 0o777 == 0o755


def test_atomic_write_text_mode_is_best_effort(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[int] = []

    def denied(path: Path, mode: int) -> None:
        calls.append(mode)
        raise PermissionError("chmod")

    monkeypatch.setattr(fsops, "IS_WINDOWS", False)
    monkeypatch.setattr(fsops.os, "chmod", denied)
    fsops.atomic_write_text(tmp_path / "f", "x", mode=0o644)
    assert calls == [0o644]
    assert (tmp_path / "f").read_text(encoding="utf-8") == "x"


def test_atomic_write_text_mode_ignored_on_windows(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[int] = []
    monkeypatch.setattr(fsops, "IS_WINDOWS", True)
    monkeypatch.setattr(fsops.os, "chmod", lambda path, mode: calls.append(mode))
    fsops.atomic_write_text(tmp_path / "f", "x", mode=0o644)
    assert calls == []


def test_atomic_write_text_failure_keeps_old_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "dir" / "f"
    path.parent.mkdir()
    path.write_text("old", encoding="utf-8")

    with pytest.raises(UnicodeEncodeError):
        fsops.atomic_write_text(path, "\ud800")

    def broken(source: Path, destination: Path) -> None:
        raise OSError("replace")

    monkeypatch.setattr(fsops, "replace", broken)
    with pytest.raises(OSError, match="replace"):
        fsops.atomic_write_text(path, "new")

    assert path.read_text(encoding="utf-8") == "old"
    assert list(path.parent.iterdir()) == [path]
