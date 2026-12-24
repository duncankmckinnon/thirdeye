"""A cloud session captured by the hooks, shipped, and replayed on another store."""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from thirdeye._compat import proc
from thirdeye.config import Config
from thirdeye.meta import SessionMeta, read_meta
from thirdeye.paths import meta_path, otel_jobs_dir, session_dir
from thirdeye.platforms.claude import cloud_ship, hooks
from thirdeye.platforms.claude.cloud_records import CHUNK_CHARS, Fetched, RawRecord
from thirdeye.platforms.claude.cloud_sync import SyncResult, sync_once
from thirdeye.reader import SessionReader
from thirdeye.tags import TagStore
from thirdeye.usage.store import UsageStore

_SID = "cloud-e2e-session"


class MemoryTransport:
    """Keeps what was sent as the attributes a log backend would hold."""

    def __init__(self) -> None:
        self.stored: list[tuple[str, datetime]] = []
        self.last_fetch: list[Fetched] = []

    def send(self, records: Sequence[RawRecord]) -> None:
        received_at = datetime.now(UTC)
        self.stored += [(json.dumps(r.attributes()), received_at) for r in records]

    def fetch(
        self,
        *,
        after: datetime,
        before: datetime | None = None,
        owner: str | None = None,
        limit: int = 10_000,
    ) -> list[Fetched]:
        found = []
        for text, received_at in self.stored:
            record = RawRecord.from_attributes(json.loads(text))
            assert record is not None
            in_window = received_at >= after and (before is None or received_at < before)
            if in_window and owner in (None, record.owner):
                found.append(Fetched(record, received_at))
        self.last_fetch = found
        return found


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Export workers asked for. None of them runs, so their jobs stay queued."""
    calls: list[list[str]] = []
    monkeypatch.setattr(proc, "spawn_detached", lambda argv, **kwargs: calls.append(argv))
    monkeypatch.setattr(proc, "spawn_and_wait", lambda argv, **kwargs: not calls.append(argv))
    return calls


def _run(monkeypatch: pytest.MonkeyPatch, hook: Any, payload: dict[str, Any]) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(payload)))
    hook()


def _drive_session(monkeypatch: pytest.MonkeyPatch, project: Path, transcript: Path) -> None:
    common = {"session_id": _SID, "cwd": str(project), "transcript_path": str(transcript)}
    tool = {"tool_name": "Bash", "tool_use_id": "toolu_1", "tool_input": {"command": "ls"}}

    _run(monkeypatch, hooks.session_start, {**common, "source": "startup"})
    _run(monkeypatch, hooks.user_prompt_submit, {**common, "prompt": "list the files #demo é"})
    _run(monkeypatch, hooks.pre_tool_use, {**common, **tool})
    # Too big for one record, so it travels in parts.
    response = {"stdout": "x" * (CHUNK_CHARS + 1)}
    _run(monkeypatch, hooks.post_tool_use, {**common, **tool, "tool_response": response})
    frame = {
        "type": "assistant",
        "uuid": "frame-1",
        "timestamp": "2026-12-23T11:00:00.000Z",
        "message": {
            "id": "msg_1",
            "model": "claude-sonnet-5",
            "role": "assistant",
            "content": [{"type": "text", "text": "done"}],
            "usage": {"input_tokens": 3, "output_tokens": 5, "cache_read_input_tokens": 7},
        },
    }
    transcript.write_text(json.dumps(frame) + "\n", encoding="utf-8", newline="\n")
    _run(monkeypatch, hooks.stop, {**common, "last_assistant_message": "done"})
    _run(monkeypatch, hooks.session_end, {**common, "reason": "other"})


def _snapshot(
    root: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], SessionMeta, set[str]]:
    sd = session_dir(root, "claude", _SID)
    meta = read_meta(meta_path(sd))
    assert meta is not None
    events = list(SessionReader(sd).iter_events())
    usage = [row.to_dict() for row in UsageStore(sd).iter_rows()]
    return events, usage, meta, TagStore(sd).unique_tags()


def test_cloud_session_ships_and_replays_into_a_local_store(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, spawned: list[list[str]]
) -> None:
    transport = MemoryTransport()
    monkeypatch.setattr(cloud_ship, "LogfireTransport", lambda config, **kwargs: transport)
    # Export stays on for both stores, so that replay could queue a job if it tried.
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "fake-token")
    vm_home, local_home = tmp_path / "vm", tmp_path / "local"

    monkeypatch.setenv("THIRDEYE_HOME", str(vm_home))
    monkeypatch.setenv("CLAUDE_CODE_REMOTE", "true")
    monkeypatch.setenv("CLAUDE_CODE_REMOTE_SESSION_ID", "cse_abc")
    _drive_session(monkeypatch, tmp_path / "project", tmp_path / "transcript.jsonl")
    vm_events, vm_usage, vm_meta, vm_tags = _snapshot(vm_home)

    assert [e["t"] for e in vm_events] == [
        "session_start",
        "user_message",
        "tool_call",
        "tool_result",
        "assistant_message",
        "session_end",
    ]
    assert vm_usage
    assert vm_meta.status == "closed"
    assert any(RawRecord.from_attributes(json.loads(a)).parts > 1 for a, _ in transport.stored)
    assert spawned  # the VM did try to export, so the isolation is doing its job

    monkeypatch.setenv("THIRDEYE_HOME", str(local_home))
    monkeypatch.delenv("CLAUDE_CODE_REMOTE")
    monkeypatch.delenv("CLAUDE_CODE_REMOTE_SESSION_ID")
    spawned.clear()

    result = sync_once(Config.load(), transport)

    assert result == SyncResult(sessions=1, events=len(vm_events), usage_rows=len(vm_usage))
    events, usage, meta, tags = _snapshot(local_home)
    assert events == vm_events
    assert usage == vm_usage
    assert meta.cwd == vm_meta.cwd == str(tmp_path / "project")
    assert "cloud" in tags
    assert tags == vm_tags
    assert meta.extra["remote_session_id"] == "cse_abc"
    assert meta.extra["remote_url"] == "https://claude.ai/code/session_abc"
    assert meta.status == vm_meta.status
    assert meta.ended_at == vm_events[-1]["ts"]

    assert sync_once(Config.load(), transport) == SyncResult()
    assert transport.last_fetch  # the same records came back and were recognised
    assert _snapshot(local_home)[:2] == (events, usage)
    assert not list(otel_jobs_dir(local_home).glob("*"))
    assert spawned == []
