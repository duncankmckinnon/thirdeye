"""Synthetic OpenCode databases.

The tables hold the columns the reader uses, with JSON shaped like what
OpenCode 1.19 and 2.5 write. No real session is involved.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

TOKENS = {"input": 60, "output": 15, "reasoning": 5, "cache": {"read": 40, "write": 0}}


class FakeDatabase:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.run(
            "CREATE TABLE IF NOT EXISTS session (id TEXT PRIMARY KEY, parent_id TEXT, "
            "directory TEXT, title TEXT, version TEXT, time_created INT, time_updated INT)"
        )
        self.run(
            "CREATE TABLE IF NOT EXISTS message "
            "(id TEXT PRIMARY KEY, session_id TEXT, time_created INT, data TEXT)"
        )
        self.run(
            "CREATE TABLE IF NOT EXISTS part "
            "(id TEXT PRIMARY KEY, message_id TEXT, session_id TEXT, data TEXT)"
        )

    def add_v2_tables(self) -> None:
        self.run(
            "CREATE TABLE session_v2 (id TEXT PRIMARY KEY, parent_id TEXT, directory TEXT, "
            "title TEXT, version TEXT, time_created INT, time_updated INT)"
        )
        self.run(
            "CREATE TABLE session_message (id TEXT PRIMARY KEY, session_id TEXT, type TEXT, "
            "seq INT, time_created INT, data TEXT)"
        )
        self.run(
            "CREATE TABLE session_part (message_id TEXT, session_id TEXT, ordinal INT, data TEXT)"
        )

    def run(self, sql: str, *args: Any) -> None:
        db = sqlite3.connect(self.path)
        try:
            with db:
                db.execute(sql, args)
        finally:
            db.close()

    def session(
        self, sid: str, *, at: int, v2: bool = False, parent: str | None = None, updated: int = 0
    ) -> None:
        table = "session_v2" if v2 else "session"
        self.run(
            f"INSERT INTO {table} VALUES (?,?,?,?,?,?,?)",
            *(sid, parent, "/repo", f"title {sid}", "2.5.1" if v2 else "1.19.6"),
            *(at, updated or at),
        )

    # --- OpenCode 1 ---

    def v1_user(self, sid: str, mid: str, text: str, *, at: int, **part: Any) -> None:
        data = {"role": "user", "time": {"created": at}}
        self.run("INSERT INTO message VALUES (?,?,?,?)", mid, sid, at, json.dumps(data))
        self.v1_part(sid, mid, "0", {"type": "text", "text": text, **part})

    def v1_part(self, sid: str, mid: str, suffix: str, data: dict[str, Any]) -> None:
        self.run(
            "INSERT INTO part VALUES (?,?,?,?)", f"prt_{mid}_{suffix}", mid, sid, json.dumps(data)
        )

    def v1_assistant(
        self,
        sid: str,
        mid: str,
        *,
        parent: str,
        at: int,
        done: int | None,
        text: str = "",
        finish: str | None = "stop",
        tools: list[dict[str, Any]] | None = None,
        **extra: Any,
    ) -> None:
        time = {"created": at, **({"completed": done} if done else {})}
        data = {
            "role": "assistant",
            "parentID": parent,
            "agent": "build",
            "providerID": "anthropic",
            "modelID": "claude-test",
            "time": time,
            "tokens": TOKENS,
            "cost": 0.25,
            **({"finish": finish} if finish else {}),
            **extra,
        }
        self.run("INSERT INTO message VALUES (?,?,?,?)", mid, sid, at, json.dumps(data))
        if text:
            self.v1_part(sid, mid, "a", {"type": "text", "text": text})
        for index, tool in enumerate(tools or []):
            self.v1_part(sid, mid, f"t{index}", {"type": "tool", **tool})

    # --- OpenCode 2 ---

    def v2_row(self, sid: str, mid: str, kind: str, *, seq: int, at: int, **data: Any) -> None:
        payload = {"time": {"created": at}, **data}
        self.run(
            "INSERT INTO session_message VALUES (?,?,?,?,?,?)",
            *(mid, sid, kind, seq, at, json.dumps(payload)),
        )

    def v2_assistant(
        self,
        sid: str,
        mid: str,
        *,
        seq: int,
        at: int,
        done: int | None,
        content: list[dict[str, Any]],
        finish: str = "stop",
        inline: bool = False,
    ) -> None:
        self.v2_row(
            sid,
            mid,
            "assistant",
            seq=seq,
            at=at,
            time={"created": at, **({"completed": done} if done else {})},
            agent="build",
            model={"id": "claude-test", "providerID": "anthropic"},
            content=content if inline else [],
            finish=finish,
            tokens=TOKENS,
            cost=0.25,
        )
        for ordinal, part in enumerate([] if inline else content):
            self.run(
                "INSERT INTO session_part VALUES (?,?,?,?)", mid, sid, ordinal, json.dumps(part)
            )


def v1_tool(call_id: str, name: str = "bash", **state: Any) -> dict[str, Any]:
    return {
        "callID": call_id,
        "tool": name,
        "state": {
            "status": "completed",
            "input": {"command": "ls"},
            "output": "README.md",
            "time": {"start": 1_200, "end": 1_300},
            **state,
        },
    }


def v2_tool(call_id: str, name: str = "shell", **state: Any) -> dict[str, Any]:
    return {
        "type": "tool",
        "id": call_id,
        "name": name,
        "state": {
            "status": "completed",
            "input": {"command": "ls"},
            "content": [{"type": "text", "text": "README.md"}],
            **state,
        },
        "time": {"created": 1_100, "ran": 1_200, "completed": 1_300},
    }


@pytest.fixture
def fake_db(tmp_path: Path) -> FakeDatabase:
    return FakeDatabase(tmp_path / "opencode" / "opencode.db")


@pytest.fixture
def fake_v2_db(fake_db: FakeDatabase) -> FakeDatabase:
    fake_db.add_v2_tables()
    return fake_db
