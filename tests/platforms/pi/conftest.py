from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from thirdeye.platforms.pi.constants import sessions_dir


def iso(ms: int) -> str:
    moment = datetime.fromtimestamp(ms / 1000, UTC)
    return moment.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def usage(total_cost: float = 0.01, **tokens: int) -> dict[str, Any]:
    counts = {"input": 60, "output": 20, "cacheRead": 40, "cacheWrite": 0, "reasoning": 5}
    return {**counts, **tokens, "cost": {"total": total_cost}}


class FakeSession:
    """Writes a Pi session file the way Pi does, with synthetic content."""

    def __init__(self, path: Path, session_id: str, *, at: int, **header: Any) -> None:
        self.path, self.session_id, self.leaf = path, session_id, None
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
        self.raw({"type": "session", "version": 3, "id": session_id, "timestamp": iso(at)} | header)

    def raw(self, value: dict[str, Any]) -> None:
        with open(self.path, "ab") as f:
            f.write(json.dumps(value, ensure_ascii=False).encode() + b"\n")

    def entry(self, entry_id: str, entry_type: str, at: int, /, **fields: Any) -> None:
        fields.setdefault("parentId", self.leaf)
        self.raw({"type": entry_type, "id": entry_id, "timestamp": iso(at), **fields})
        self.leaf = entry_id

    def message(self, entry_id: str, role: str, at: int, **fields: Any) -> None:
        outer = {"parentId": fields.pop("parentId")} if "parentId" in fields else {}
        self.entry(entry_id, "message", at, message={"role": role, **fields}, **outer)

    def user(self, entry_id: str, text: str, at: int, **fields: Any) -> None:
        content = [{"type": "text", "text": text}]
        self.message(entry_id, "user", at, content=content, timestamp=at, **fields)

    def assistant(
        self,
        entry_id: str,
        at: int,
        text: str = "",
        *,
        tools: tuple[str, ...] = (),
        stop: str | None = None,
        took: int = 10,
        **fields: Any,
    ) -> None:
        content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
        content += [
            {"type": "toolCall", "id": tool, "name": "bash", "arguments": {"command": tool}}
            for tool in tools
        ]
        defaults = {"provider": "anthropic", "model": "claude-test", "usage": usage()}
        self.message(
            entry_id,
            "assistant",
            at,
            content=content,
            stopReason=stop or ("toolUse" if tools else "stop"),
            timestamp=at - took,
            **{**defaults, **fields},
        )

    def result(self, entry_id: str, tool: str, at: int, text: str = "ok", **fields: Any) -> None:
        self.message(
            entry_id,
            "toolResult",
            at,
            toolCallId=tool,
            toolName="bash",
            content=[{"type": "text", "text": text}],
            **{"isError": False, "timestamp": at, **fields},
        )


@pytest.fixture
def new_session():
    def create(session_id: str = "s1", *, at: int = 1_000, **header: Any) -> FakeSession:
        stamp = iso(at).replace(":", "-").replace(".", "-")
        path = sessions_dir() / "--repo--" / f"{stamp}_{session_id}.jsonl"
        return FakeSession(path, session_id, at=at, **{"cwd": "/repo", **header})

    return create
