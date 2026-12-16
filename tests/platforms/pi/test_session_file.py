from __future__ import annotations

from pathlib import Path

import pytest

from thirdeye.platforms.pi.session_file import UnreadableSession, read_session, session_files

from .conftest import FakeSession, usage

HOUR = 3_600_000


def _one_turn(s: FakeSession, *, at: int = 2_000) -> None:
    s.user("u1", "fix it", at)
    s.assistant("a1", at + 100, "looking", tools=("t1", "t2"))
    s.result("r1", "t1", at + 200, durationMs=50)
    s.result("r2", "t2", at + 210, "no such file", isError=True)
    s.assistant("a2", at + 300, "fixed", took=40)


def test_turn_has_calls_tools_usage_and_times(new_session) -> None:
    s = new_session()
    _one_turn(s)
    session = read_session(s.path)
    assert (session.id, session.cwd, session.created_ms) == ("s1", "/repo", 1_000)
    (turn,) = session.turns
    assert (turn.id, [p.text for p in turn.prompts]) == ("u1", ["fix it"])
    first, last = turn.calls
    assert (first.provider, first.model, first.cost_usd) == ("anthropic", "claude-test", 0.01)
    assert first.usage == {
        "input_tokens": 100,
        "output_tokens": 20,
        "cache_read_input_tokens": 40,
        "cache_creation_input_tokens": 0,
        "reasoning_output_tokens": 5,
    }
    assert (last.start_ms, last.end_ms, last.is_final) == (2_260, 2_300, True)
    ok, failed = first.tools
    assert (ok.start_ms, ok.end_ms, ok.output, ok.error) == (2_150, 2_200, "ok", None)
    # No duration recorded: it ran from the reply that asked for it.
    assert (failed.start_ms, failed.end_ms, failed.error) == (2_100, 2_210, "no such file")
    assert turn.status is None


def test_steering_joins_the_running_turn_but_a_follow_up_starts_one(new_session) -> None:
    s = new_session()
    s.user("u1", "go", 2_000)
    s.assistant("a1", 2_100, tools=("t1",))
    s.result("r1", "t1", 2_200)
    s.user("u2", "also this", 2_210)
    s.assistant("a2", 2_300, "done")
    s.user("u3", "next", 2_310)
    s.assistant("a3", 2_400, "done too")
    first, second = read_session(s.path).turns
    assert [p.text for p in first.prompts] == ["go", "also this"]
    assert (first.status, second.id, second.status) == ("completed", "u3", None)


def test_going_back_mid_turn_starts_a_new_turn(new_session) -> None:
    s = new_session()
    _one_turn(s)
    s.user("u2", "try another way", 5_000, parentId="r1")
    s.assistant("a3", 5_100, "other")
    first, branch = read_session(s.path).turns
    assert [call.id for call in first.calls] == ["a1", "a2"]
    assert (branch.id, [call.id for call in branch.calls]) == ("u2", ["a3"])


def test_prompt_long_after_a_killed_turn_starts_a_new_turn(new_session) -> None:
    s = new_session()
    s.user("u1", "go", 2_000)
    s.assistant("a1", 2_100, tools=("t1",))
    s.user("u2", "where were we", 2_100 + HOUR + 1)
    killed, resumed = read_session(s.path).turns
    assert (killed.status, resumed.id) == ("interrupted", "u2")
    assert not killed.calls[0].tools[0].settled


@pytest.mark.parametrize(
    ("stop", "fields", "status", "error"),
    [
        ("aborted", {"errorMessage": "Request was aborted"}, "interrupted", "Request was aborted"),
        ("error", {"errorMessage": "400: no"}, "errored", "400: no"),
        ("error", {}, "errored", "error"),
        ("length", {}, "completed", None),
    ],
)
def test_turn_outcomes(new_session, stop: str, fields: dict, status: str, error: str) -> None:
    s = new_session()
    s.user("u1", "go", 2_000)
    s.assistant("a1", 2_100, stop=stop, **fields)
    (turn,) = read_session(s.path).turns
    turn.close()
    assert (turn.status, turn.error) == (status, error)


def test_retry_after_an_error_stays_in_the_turn(new_session) -> None:
    s = new_session()
    s.user("u1", "go", 2_000)
    s.assistant("a1", 2_100, stop="error", errorMessage="too long")
    s.entry("c1", "compaction", 2_200, summary="so far", usage=usage())
    s.assistant("a2", 2_300, "done")
    (turn,) = read_session(s.path).turns
    turn.close()
    assert [(call.id, call.kind) for call in turn.calls] == [
        ("a1", "chat"),
        ("c1", "compaction"),
        ("a2", "chat"),
    ]
    assert (turn.status, turn.error) == ("completed", None)


def test_work_outside_turns_is_kept_as_notes(new_session) -> None:
    s = new_session()
    s.entry("m1", "model_change", 1_500, provider="openai", modelId="gpt-test")
    _one_turn(s)
    s.entry("c1", "compaction", 3_000, summary="short", usage=usage())
    s.entry("b1", "branch_summary", 3_100, summary="left", fromId="a2", usage=usage())
    s.entry("w1", "usage", 3_200, kind="cache_warm", provider="p", model="m", usage=usage())
    s.message("x1", "bashExecution", 3_300, command="ls", output="a", exitCode=0)
    s.message("x2", "bashExecution", 3_400, command="env", output="s", excludeFromContext=True)
    session = read_session(s.path)
    assert len(session.turns) == 1
    assert [(note.id, note.type) for note in session.notes] == [
        ("c1", "compaction"),
        ("b1", "branch_summary"),
        ("w1", "usage"),
        ("x1", "user_bash"),
    ]
    assert session.notes[0].call.model == "gpt-test"
    assert session.notes[3].data == {"command": "ls", "output": "a", "exit_code": 0}


def test_extension_messages_open_a_turn_only_when_answered(new_session) -> None:
    s = new_session()
    s.entry("x0", "custom", 1_500, customType="state", data={})
    _one_turn(s)
    s.entry("x1", "custom_message", 3_000, customType="ci", content="build broke", display=True)
    assert len(read_session(s.path).turns) == 1
    s.assistant("a3", 3_100, "on it")
    turn = read_session(s.path).turns[1]
    assert (turn.id, turn.prompts[0].text, turn.prompts[0].source) == (
        "x1",
        "build broke",
        "extension",
    )


def test_fork_holds_only_its_own_work(new_session) -> None:
    original = new_session("orig")
    _one_turn(original)
    fork = new_session("fork", at=9_000, parentSession=str(original.path))
    _one_turn(fork)
    fork.user("u2", "differently", 9_100)
    fork.assistant("a3", 9_200, "ok")
    session = read_session(fork.path)
    assert session.forked_from == "orig"
    assert [(turn.id, len(turn.calls)) for turn in session.turns] == [("u2", 1)]


def test_costs_follow_pi_including_zero(new_session) -> None:
    s = new_session()
    s.user("u1", "go", 2_000)
    s.assistant("a1", 2_100, tools=("t1",), usage=usage(0))
    s.result("r1", "t1", 2_200, usage=usage(0.5))
    nothing = usage(0, input=0, output=0, cacheRead=0, reasoning=0)
    s.assistant("a2", 2_300, stop="error", usage=nothing)
    free, failed = read_session(s.path).turns[0].calls
    assert (free.cost_usd, failed.cost_usd) == (0.0, None)
    assert free.tools[0].nested.cost_usd == 0.5


def test_partial_lines_and_unicode_separators(new_session) -> None:
    s = new_session()
    s.user("u1", "line separator", 2_000)
    with open(s.path, "ab") as f:
        f.write(b'{"type":"message","id":"a1","mess')
    (turn,) = read_session(s.path).turns
    assert turn.prompts[0].text == "line separator"


def test_images_are_not_copied(new_session) -> None:
    s = new_session()
    image = {"type": "image", "data": "QUJD", "mimeType": "image/png"}
    s.message("u1", "user", 2_000, content=[{"type": "text", "text": "see"}, image])
    assert read_session(s.path).turns[0].prompts[0].text == "see\n[image: image/png]"


def test_unreadable_files_say_why(tmp_path: Path, new_session) -> None:
    other = tmp_path / "notes.jsonl"
    other.write_text('{"hello": 1}\n', encoding="utf-8")
    with pytest.raises(UnreadableSession, match="not a Pi session"):
        read_session(other)
    with pytest.raises(UnreadableSession, match="not a Pi session"):
        read_session(FakeSession(tmp_path / "x.jsonl", "../up", at=1_000).path)
    with pytest.raises(UnreadableSession, match="open it in Pi once"):
        read_session(new_session("old", version=1).path)


def test_files_are_found_in_default_and_custom_layouts(tmp_path: Path) -> None:
    for name in ("--b--/2_b.jsonl", "1_a.jsonl", "--a--/3_c.jsonl", "--a--/deep/4_d.jsonl"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    assert [path.name for path in session_files(tmp_path)] == [
        "1_a.jsonl",
        "2_b.jsonl",
        "3_c.jsonl",
    ]
