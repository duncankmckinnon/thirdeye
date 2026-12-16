from __future__ import annotations

from thirdeye.platforms.opencode.database import OpenCodeDatabase, Session

from .conftest import FakeDatabase, v1_tool, v2_tool


def _read(db: FakeDatabase, sid: str = "ses_a") -> Session:
    session = OpenCodeDatabase(db.path).read(sid)
    assert session is not None
    return session


def test_v1_groups_assistant_messages_under_the_prompt_they_answer(fake_db: FakeDatabase) -> None:
    fake_db.session("ses_a", at=1_000)
    fake_db.v1_user("ses_a", "msg_1", "first", at=1_000)
    fake_db.v1_assistant(
        "ses_a",
        "msg_2",
        parent="msg_1",
        at=1_100,
        done=1_400,
        text="looking",
        finish="tool-calls",
        tools=[v1_tool("call_1")],
    )
    fake_db.v1_assistant("ses_a", "msg_3", parent="msg_1", at=1_500, done=1_600, text="done")
    fake_db.v1_user("ses_a", "msg_4", "second", at=2_000)
    fake_db.v1_assistant("ses_a", "msg_5", parent="msg_4", at=2_100, done=2_200, text="again")

    first, second = _read(fake_db).turns
    assert [call.id for call in first.calls] == ["msg_2", "msg_3"]
    assert first.status == "completed" and first.end_ms == 1_600
    tool = first.calls[0].tools[0]
    assert (tool.id, tool.name, tool.output, tool.error) == ("call_1", "bash", "README.md", None)
    # Only OpenCode going idle settles the newest turn.
    assert second.status is None


def test_token_counts_become_inclusive_of_cache_and_reasoning(fake_db: FakeDatabase) -> None:
    fake_db.session("ses_a", at=1_000)
    fake_db.v1_user("ses_a", "msg_1", "hi", at=1_000)
    fake_db.v1_assistant("ses_a", "msg_2", parent="msg_1", at=1_100, done=1_200)

    call = _read(fake_db).turns[0].calls[0]
    assert call.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 40,
        "cache_creation_input_tokens": 0,
        "reasoning_output_tokens": 5,
    }
    assert call.cost_usd == 0.25


def test_v1_prompt_queued_behind_a_running_turn_does_not_end_it(fake_db: FakeDatabase) -> None:
    fake_db.session("ses_a", at=1_000)
    fake_db.v1_user("ses_a", "msg_1", "first", at=1_000)
    fake_db.v1_assistant("ses_a", "msg_2", parent="msg_1", at=1_100, done=None, finish=None)
    fake_db.v1_user("ses_a", "msg_3", "queued", at=1_200)

    assert [turn.status for turn in _read(fake_db).turns] == [None, None]


def test_v1_abort_is_interrupted_and_other_errors_are_errored(fake_db: FakeDatabase) -> None:
    fake_db.session("ses_a", at=1_000)
    for index, name in enumerate(("MessageAbortedError", "APIError")):
        at = 1_000 * (index + 1)
        fake_db.v1_user("ses_a", f"msg_{index}u", "go", at=at)
        fake_db.v1_assistant(
            "ses_a",
            f"msg_{index}v",
            parent=f"msg_{index}u",
            at=at + 1,
            done=at + 2,
            finish=None,
            error={"name": name, "data": {"message": "boom"}},
        )
    turns = _read(fake_db).turns
    turns[-1].close()
    assert [(turn.status, turn.error) for turn in turns] == [
        ("interrupted", "boom"),
        ("errored", "boom"),
    ]


def test_v1_prompt_ignores_synthetic_text_added_around_it(fake_db: FakeDatabase) -> None:
    fake_db.session("ses_a", at=1_000)
    fake_db.v1_user("ses_a", "msg_1", "explain this", at=1_000)
    fake_db.v1_part("ses_a", "msg_1", "1", {"type": "text", "text": "<file>", "synthetic": True})
    fake_db.v1_part("ses_a", "msg_1", "2", {"type": "file", "filename": "a.py"})
    fake_db.v1_user("ses_a", "msg_2", "Continue if you have next steps", at=2_000, synthetic=True)

    typed, synthetic = (turn.prompts[0] for turn in _read(fake_db).turns)
    assert (typed.text, typed.source, typed.files) == ("explain this", "user", ["a.py"])
    assert synthetic.source == "synthetic"


def test_v2_idle_rows_close_turns_and_steered_prompts_join_them(fake_v2_db: FakeDatabase) -> None:
    db = fake_v2_db
    db.session("ses_a", at=1_000, v2=True)
    db.v2_row("ses_a", "msg_1", "user", seq=1, at=1_000, text="start")
    db.v2_assistant(
        "ses_a",
        "msg_2",
        seq=2,
        at=1_100,
        done=1_400,
        finish="tool-calls",
        content=[{"type": "text", "text": "looking"}, v2_tool("call_1")],
    )
    db.v2_row("ses_a", "msg_3", "user", seq=3, at=1_450, text="also this")
    db.v2_assistant(
        "ses_a", "msg_4", seq=4, at=1_500, done=1_600, content=[{"type": "text", "text": "ok"}]
    )
    db.v2_row("ses_a", "msg_5", "idle", seq=5, at=1_610, outcome="succeeded")
    db.v2_row("ses_a", "msg_6", "user", seq=6, at=2_000, text="bad model")
    db.v2_row(
        "ses_a", "msg_7", "idle", seq=7, at=2_010, outcome="failed", error={"message": "no route"}
    )

    first, second = _read(db).turns
    assert [prompt.text for prompt in first.prompts] == ["start", "also this"]
    assert (first.status, first.end_ms) == ("completed", 1_610)
    assert first.calls[0].text == "looking"
    assert first.calls[0].tools[0].output == "README.md"
    assert (second.status, second.error, second.calls) == ("errored", "no route", [])


def test_v2_turn_started_by_a_subagent_result(fake_v2_db: FakeDatabase) -> None:
    db = fake_v2_db
    db.session("ses_a", at=1_000, v2=True)
    db.v2_row(
        "ses_a",
        "msg_1",
        "synthetic",
        seq=1,
        at=1_000,
        text="<background-result>",
        metadata={"source": "subagent", "childID": "ses_b"},
    )
    db.v2_assistant("ses_a", "msg_2", seq=2, at=1_100, done=1_200, content=[])
    assert _read(db).turns[0].prompts[0].source == "subagent"


def test_migrated_v1_session_keeps_its_turns_without_idle_rows(fake_v2_db: FakeDatabase) -> None:
    """Upgrading copies V1 rows under the same ids, inline and with no idle."""
    db = fake_v2_db
    db.session("ses_a", at=1_000)
    db.v1_user("ses_a", "msg_1", "stale V1 copy", at=1_000)
    db.session("ses_a", at=1_000, v2=True)
    for index, at in enumerate((1_000, 2_000)):
        db.v2_row("ses_a", f"msg_{index}u", "user", seq=index * 2, at=at, text=f"prompt {index}")
        db.v2_assistant(
            "ses_a",
            f"msg_{index}v",
            seq=index * 2 + 1,
            at=at + 1,
            done=at + 2,
            content=[{"type": "text", "text": f"answer {index}"}],
            inline=True,
        )
    turns = _read(db).turns
    assert [turn.prompts[0].text for turn in turns] == ["prompt 0", "prompt 1"]
    assert [turn.calls[0].text for turn in turns] == ["answer 0", "answer 1"]
    assert [turn.status for turn in turns] == ["completed", None]


def test_sessions_lists_each_id_once_across_schemas(fake_v2_db: FakeDatabase) -> None:
    db = fake_v2_db
    db.session("ses_old", at=1_000)
    db.session("ses_both", at=2_000)
    db.session("ses_both", at=2_000, v2=True, updated=9_000)
    database = OpenCodeDatabase(db.path)
    assert database.sessions() == ["ses_old", "ses_both"]
    assert database.sessions(since_ms=5_000) == ["ses_both"]
    assert database.read("ses_missing") is None
