from __future__ import annotations

import dataclasses
import json
import re
import time
from typing import Any

import pytest

from thirdeye.commands.add import PLATFORMS
from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.otlp.constants import BUILTIN_PLATFORMS
from thirdeye.platforms.otlp.decode import ReceivedSpan
from thirdeye.platforms.otlp.translate import drafts_from_trace, platform_name, safe_session_id
from thirdeye.platforms.snapshot_store import store_session
from thirdeye.reader import SessionReader

from .conftest import TRACE, genai_trace, make_span, text_message, wrapped_agent_trace


def _agent(span: str, parent: str | None = None, **kwargs: Any) -> ReceivedSpan:
    return _operation("invoke_agent", span, parent, **kwargs)


def _chat(span: str, parent: str | None = None, **kwargs: Any) -> ReceivedSpan:
    return _operation("chat", span, parent, **kwargs)


def _tool(span: str, parent: str | None = None, **kwargs: Any) -> ReceivedSpan:
    return _operation("execute_tool", span, parent, **kwargs)


def _operation(
    operation: str,
    span: str,
    parent: str | None,
    *,
    at: tuple[int, int] = (1_000, 9_000),
    attrs: dict[str, Any] | None = None,
    error: str | None = None,
) -> ReceivedSpan:
    """A GenAI span; ``span`` and ``parent`` are single hex digits."""
    return make_span(
        operation,
        span=span * 16,
        parent=parent * 16 if parent else None,
        start_ms=at[0],
        end_ms=at[1],
        attrs={
            "gen_ai.operation.name": operation,
            **{f"gen_ai.{key}": value for key, value in (attrs or {}).items()},
        },
        error=error,
    )


def test_builtin_platforms_are_the_installable_ones() -> None:
    assert set(PLATFORMS) == BUILTIN_PLATFORMS


def _usage(input_tokens: int, output_tokens: int) -> dict[str, int]:
    return {"usage.input_tokens": input_tokens, "usage.output_tokens": output_tokens}


def _without_turn_span() -> list[ReceivedSpan]:
    return [s for s in genai_trace() if s.name != "invoke_agent helper"]


# --- names and ids ---


@pytest.mark.parametrize(
    "name,expected",
    [
        ("My SDK Agent!", "my-sdk-agent"),
        (None, "otlp"),
        ("", "otlp"),
        ("unknown_service", "otlp"),
        ("unknown_service:python", "otlp"),
        ("x" * 60, "x" * 40),
        ("///", "otlp"),
        ("CON", "con-otlp"),
        ("lpt1", "lpt1-otlp"),
        ("console", "console"),
    ],
)
def test_platform_name(name, expected):
    assert platform_name(name) == expected


def test_builtin_platform_name_gets_suffix():
    assert platform_name("claude") == "claude-otlp"
    assert platform_name("Pi") == "pi-otlp"


def test_safe_session_id():
    assert safe_session_id("conv-1", "a" * 32) == "conv-1"
    assert safe_session_id(None, "a" * 32) == "a" * 32
    assert safe_session_id("", "a" * 32) == "a" * 32
    for bad in ("../x", "a/b", "claude:1", "..", ".", "x" * 129, "conv-1\n"):
        got = safe_session_id(bad, "a" * 32)
        assert re.fullmatch(r"[0-9a-f]{32}", got) and got != "a" * 32
        assert got == safe_session_id(bad, "b" * 32)  # depends on the id, not the trace


@pytest.mark.parametrize(
    "name", ["con", "NUL", "Aux.log", "com1", "LPT9.a.b", "conv-1.", "conv-1 "]
)
def test_session_id_windows_cannot_use_as_a_directory(name):
    assert re.fullmatch(r"[0-9a-f]{32}", safe_session_id(name, "t"))


@pytest.mark.parametrize("name", ["console", "com0", "com10", "my.con", ".hidden"])
def test_session_id_that_only_resembles_a_reserved_name(name):
    assert safe_session_id(name, "t") == name


# --- whole traces ---


def test_genai_trace_becomes_one_session():
    [d] = drafts_from_trace(genai_trace())
    assert (d.platform, d.session.id, d.session.title, d.conversation_id) == (
        "my-sdk-agent",
        "conv-1",
        "helper",
        "conv-1",
    )
    assert (d.service_name, d.trace_id) == ("my-sdk-agent", TRACE)
    assert (d.session.created_ms, d.session.updated_ms) == (1_000, 9_000)
    [turn] = d.session.turns
    assert (turn.id, turn.start_ms, turn.end_ms) == ("1" * 16, 1_000, 9_000)
    assert turn.status == "completed" and turn.prompts[0].text == "fix the build #ci"
    assert turn.prompts[0].source == "user"
    assert [c.model for c in turn.calls] == ["model-x", "model-x"]
    assert [c.id for c in turn.calls] == ["2" * 16, "5" * 16]
    assert [t.id for t in turn.calls[0].tools] == ["3" * 16] and turn.calls[1].tools == []
    assert turn.calls[0].tools[0].input == {"cmd": "make"}
    assert turn.calls[0].tools[0].output == "built"
    assert turn.calls[0].usage == {"input_tokens": 10, "output_tokens": 5}
    assert turn.calls[1].text == "fixed" and turn.calls[1].is_final
    assert [(e.type, e.data["name"]) for e in turn.extras] == [("span", "GET /x")]
    assert turn.extras[0].data == {
        "name": "GET /x",
        "duration_ms": 100,
        "attributes": {"http.request.method": "GET"},
    }


def test_result_does_not_depend_on_arrival_order():
    assert drafts_from_trace(genai_trace()[::-1]) == drafts_from_trace(genai_trace())


def test_genai_trace_can_end_now():
    before = time.time_ns() // 1_000_000
    spans = genai_trace(now=True)
    assert before <= spans[0].end_ms <= time.time_ns() // 1_000_000
    [shift] = {now.start_ms - then.start_ms for now, then in zip(spans, genai_trace(), strict=True)}
    assert shift == spans[0].end_ms - 9_000


def test_genai_trace_is_stored_like_any_session(tmp_path):
    config = Config(root=tmp_path / "store")
    [d] = drafts_from_trace(genai_trace())
    store_session(config, d.platform, d.session, extra={})
    events = list(SessionReader(session_dir(config.root, d.platform, "conv-1")).iter_events())
    assert [event["t"] for event in events] == [
        "user_message",
        "assistant_step",
        "tool_result",
        "span",
        "assistant_step",
        "assistant_message",
    ]
    assert events[-1]["data"]["response"] == "fixed"
    assert events[-1]["data"]["status"] == "completed"


def test_tool_call_id_reused_in_a_later_trace_is_stored_again(tmp_path):
    config = Config(root=tmp_path / "store")
    for trace, first in (("a" * 32, "1"), ("b" * 32, "3")):
        second = str(int(first) + 1)
        spans = [
            _agent(first, attrs={"conversation.id": "c"}),
            _tool(second, first, attrs={"tool.call.id": "call_1"}),
        ]
        spans = [dataclasses.replace(span, trace_id=trace) for span in spans]
        [d] = drafts_from_trace(spans)
        store_session(config, d.platform, d.session, extra={})
    events = SessionReader(session_dir(config.root, d.platform, "c")).iter_events()
    tools = [event["data"]["tool_use_id"] for event in events if event["t"] == "tool_result"]
    assert tools == ["2" * 16, "4" * 16]


def test_nothing_until_the_turn_span_arrives():
    assert drafts_from_trace(_without_turn_span()) == []
    assert drafts_from_trace([]) == [] and drafts_from_trace([], abandoned=True) == []


def test_wrapped_shape_uses_agent_span_as_the_call():
    [d] = drafts_from_trace(wrapped_agent_trace())
    [turn] = d.session.turns
    [call] = turn.calls
    assert call.id == f"agent:{turn.id}" and call.text == "one was missing"
    assert (call.provider, call.model) == ("unknown", "")
    assert call.usage == {"input_tokens": 100, "output_tokens": 20} and len(call.tools) == 2
    assert call.tools[0].status == "completed"
    assert call.tools[1].status == "error" and call.tools[1].error == "no such file"
    assert call.is_final and turn.extras == []
    assert d.session.id == wrapped_agent_trace()[0].trace_id
    assert d.conversation_id is None


def test_session_reads_its_directory_and_version_from_the_resource():
    resource = {
        "service.name": "svc",
        "service.version": "1.2",
        "process.working_directory": "/repo",
    }
    [d] = drafts_from_trace([make_span("job", span="1" * 16, resource=resource)])
    assert (d.session.cwd, d.session.version, d.session.title) == ("/repo", "1.2", "job")


def test_errored_turn():
    [d] = drafts_from_trace([_agent("1", error="boom")])
    [turn] = d.session.turns
    assert (turn.status, turn.error, turn.end_ms) == ("errored", "boom", 9_000)


# --- model calls and usage ---


def test_model_call_fields():
    parts = [
        {"type": "reasoning", "content": "hmm"},
        {"type": "text", "content": "a"},
        {"type": "text", "content": "b"},
    ]
    attrs = {
        "system": "old-name",
        "request.model": "asked",
        "response.model": "answered",
        "output.messages": [{"role": "assistant", "parts": parts}],
        "usage.input_tokens": 9,
        "usage.cache_read.input_tokens": 4,
        "usage.cache_creation.input_tokens": 3,
    }
    [d] = drafts_from_trace([_agent("1"), _chat("2", "1", attrs=attrs)])
    [call] = d.session.turns[0].calls
    assert (call.provider, call.model, call.finish) == ("old-name", "answered", "stop")
    assert (call.text, call.reasoning) == ("ab", "hmm")
    assert call.usage == {
        "input_tokens": 9,
        "cache_read_input_tokens": 4,
        "cache_creation_input_tokens": 3,
    }


def test_last_call_reads_as_final_whatever_its_finish_reason():
    attrs = {"response.finish_reasons": ["tool-calls"]}
    spans = [
        _agent("1"),
        _chat("2", "1", at=(1_100, 2_000), attrs=attrs),
        _chat("3", "1", at=(3_000, 4_000), attrs=attrs),
    ]
    [d] = drafts_from_trace(spans)
    first, last = d.session.turns[0].calls
    assert first.finish == "tool-calls" and last.is_final


def test_failed_model_call():
    [d] = drafts_from_trace([_agent("1"), _chat("2", "1", error="overloaded")])
    [call] = d.session.turns[0].calls
    assert (call.error, call.finish) == ("overloaded", "")
    assert call.is_final and d.session.turns[0].status == "completed"


def test_usage_on_agent_and_model_spans_counts_once():
    spans = [
        _agent("1", attrs=_usage(30, 10)),
        _chat("2", "1", at=(1_100, 2_000), attrs=_usage(10, 5)),
        _chat("3", "1", at=(3_000, 4_000), attrs=_usage(20, 5)),
    ]
    [d] = drafts_from_trace(spans)
    calls = d.session.turns[0].calls
    assert [c.id for c in calls] == ["2" * 16, "3" * 16]
    assert sum(c.usage["input_tokens"] for c in calls) == 30
    assert sum(c.usage["output_tokens"] for c in calls) == 10


def test_agent_usage_is_kept_when_its_model_calls_report_none():
    answer = {"output.messages": [text_message("assistant", "done")]}
    spans = [
        _agent("1", attrs={**_usage(30, 10), **answer}),
        _chat("2", "1", at=(1_100, 2_000), attrs=answer),
    ]
    [d] = drafts_from_trace(spans)
    calls = d.session.turns[0].calls
    assert [c.usage for c in calls if c.usage] == [{"input_tokens": 30, "output_tokens": 10}]
    assert [c.text for c in calls if c.text] == ["done"]


def test_usage_on_a_span_that_is_no_model_call_does_not_hide_the_agents():
    spans = [
        _agent("1", attrs=_usage(100, 20)),
        _operation("embeddings", "2", "1", attrs={"usage.input_tokens": 7}),
    ]
    [d] = drafts_from_trace(spans)
    [turn] = d.session.turns
    assert [c.usage for c in turn.calls] == [{"input_tokens": 100, "output_tokens": 20}]
    assert [e.data["name"] for e in turn.extras] == ["embeddings"]


def test_agent_answer_is_kept_when_its_model_calls_have_no_text():
    answer = {"output.messages": [text_message("assistant", "done")]}
    spans = [
        _agent("1", attrs=answer),
        _chat("2", "1", at=(1_100, 2_000)),
        _chat("3", "1", at=(3_000, 4_000)),
    ]
    [d] = drafts_from_trace(spans)
    assert [(c.id[0], c.text) for c in d.session.turns[0].calls] == [("2", ""), ("3", "done")]


# --- tools ---


def test_tool_without_call_id_attaches_by_time():
    spans = [
        _agent("1"),
        _chat("2", "1", at=(1_100, 2_000)),
        _chat("3", "1", at=(2_500, 3_000)),
        _tool("4", "1", at=(3_100, 3_200)),
        _chat("5", "1", at=(3_300, 4_000)),
    ]
    [d] = drafts_from_trace(spans)
    calls = d.session.turns[0].calls
    assert [[t.id for t in c.tools] for c in calls] == [[], ["4" * 16], []]
    assert calls[1].tools[0].name == "execute_tool"


def test_tool_call_id_wins_over_time():
    requested = [{"role": "assistant", "parts": [{"type": "tool_call", "id": "t1", "name": "x"}]}]
    spans = [
        _agent("1"),
        _chat("2", "1", at=(1_100, 2_000), attrs={"output.messages": requested}),
        _chat("3", "1", at=(2_100, 3_000)),
        _tool("4", "1", at=(3_100, 3_200), attrs={"tool.call.id": "t1"}),
    ]
    [d] = drafts_from_trace(spans)
    assert [len(c.tools) for c in d.session.turns[0].calls] == [1, 0]


def test_tools_with_no_model_call_get_a_holder_call():
    spans = [
        _agent("1"),
        _tool("2", "1", at=(2_000, 3_000), attrs={"tool.name": "ls"}),
        _tool("3", "1", at=(4_000, 5_000), attrs={"tool.name": "cat"}),
    ]
    [d] = drafts_from_trace(spans)
    [call] = d.session.turns[0].calls
    assert (call.id, call.provider, call.model) == ("agent:" + "1" * 16, "unknown", "")
    assert [t.name for t in call.tools] == ["ls", "cat"]
    assert call.usage == {} and call.is_final


def test_tool_before_the_first_model_call_gets_a_holder_call():
    spans = [
        _agent("1"),
        _tool("2", "1", at=(1_100, 1_200)),
        _chat("3", "1", at=(2_000, 3_000)),
    ]
    [d] = drafts_from_trace(spans)
    holder, chat = d.session.turns[0].calls
    assert holder.id == "agent:" + "1" * 16 and len(holder.tools) == 1
    assert chat.id == "3" * 16 and chat.tools == []


# --- turns ---


def test_nested_agent_stays_in_the_outer_turn():
    spans = [
        _agent("1", attrs={"agent.name": "outer"}),
        _chat("2", "1", at=(1_100, 2_000)),
        _tool("3", "1", at=(2_100, 6_000)),
        _agent("4", "3", at=(2_200, 5_900), attrs={"agent.name": "inner"}),
        _chat("5", "4", at=(2_300, 5_800)),
        _chat("6", "1", at=(6_100, 8_000)),
    ]
    [d] = drafts_from_trace(spans)
    [turn] = d.session.turns
    assert turn.id == "1" * 16 and d.session.title == "outer"
    assert [(c.id[0], c.agent) for c in turn.calls] == [("2", ""), ("5", "inner"), ("6", "")]
    assert turn.extras == []


def test_nested_agent_without_model_calls_stands_in_for_itself():
    inner = {**_usage(30, 5), "agent.name": "inner"}
    said = {"output.messages": [text_message("assistant", "inner answer")]}
    answer = {"output.messages": [text_message("assistant", "outer answer")]}
    spans = [
        _agent("1", attrs={**_usage(100, 20), **answer}),
        _agent("2", "1", at=(2_000, 3_000), attrs={**inner, **said}),
    ]
    [d] = drafts_from_trace(spans)
    calls = d.session.turns[0].calls
    # Usage counts where it is reported lowest; the turn's own answer comes last.
    assert [(c.agent, c.text, c.usage) for c in calls] == [
        ("inner", "inner answer", {"input_tokens": 30, "output_tokens": 5}),
        ("", "outer answer", {}),
    ]


def test_trace_without_genai_spans_is_one_turn_of_extras():
    spans = [
        make_span("job", span="1" * 16, start_ms=1_000, end_ms=5_000),
        make_span("SELECT", span="2" * 16, parent="1" * 16, start_ms=2_000, error="locked"),
        make_span("GET", span="3" * 16, parent="2" * 16, start_ms=3_000, end_ms=4_000),
    ]
    [d] = drafts_from_trace(spans)
    [turn] = d.session.turns
    assert turn.id == "1" * 16 and turn.calls == [] and turn.status == "completed"
    assert [e.id for e in turn.extras] == ["2" * 16, "3" * 16]
    assert turn.extras[0].data["error"] == "locked" and "error" not in turn.extras[1].data
    assert (turn.prompts[0].text, turn.prompts[0].source) == ("", "otlp")
    assert drafts_from_trace(spans[1:]) == []


def test_root_span_waits_for_the_agent_between_it_and_a_model_call():
    root = make_span("POST", span="1" * 16)
    chat = _chat("3", "2", at=(1_200, 1_300))
    assert drafts_from_trace([root, chat]) == []
    [d] = drafts_from_trace([root, chat, _agent("2", "1")])
    assert [t.id for t in d.session.turns] == ["2" * 16]


def test_trace_without_an_agent_waits_until_it_is_settled():
    spans = [make_span("POST", span="1" * 16), _chat("2", "1")]
    assert drafts_from_trace(spans, settled=False) == []
    [d] = drafts_from_trace(spans)
    assert [t.id for t in d.session.turns] == ["1" * 16]


def test_agent_turn_does_not_wait_until_the_trace_is_settled():
    assert drafts_from_trace(genai_trace(), settled=False) == drafts_from_trace(genai_trace())


def test_abandoned_root_span_is_a_turn_despite_missing_spans():
    spans = [make_span("POST", span="1" * 16), _chat("3", "2")]
    [d] = drafts_from_trace(spans, abandoned=True, settled=False)
    [turn] = d.session.turns
    assert (turn.id, turn.status, len(turn.calls)) == ("1" * 16, "completed", 1)


def test_lone_model_call_is_a_turn():
    attrs = {
        **_usage(3, 2),
        "conversation.id": "c",
        "input.messages": [text_message("user", "hi")],
        "output.messages": [text_message("assistant", "hello")],
    }
    [d] = drafts_from_trace([_chat("1", attrs=attrs)])
    [turn] = d.session.turns
    assert d.session.id == "c" and turn.prompts[0].text == "hi"
    assert [(c.id, c.text, c.usage) for c in turn.calls] == [
        ("1" * 16, "hello", {"input_tokens": 3, "output_tokens": 2})
    ]


def test_two_turns_in_one_trace():
    spans = [
        make_span("agent.session", span="1" * 16, start_ms=1_000, end_ms=9_000),
        _agent("3", "1", at=(5_000, 8_000)),
        _agent("2", "1", at=(1_100, 4_000)),
        _chat("4", "3", at=(5_100, 6_000)),
    ]
    [d] = drafts_from_trace(spans)
    assert [t.id for t in d.session.turns] == ["2" * 16, "3" * 16]
    assert [len(t.calls) for t in d.session.turns] == [0, 1]
    assert (d.session.created_ms, d.session.updated_ms) == (1_100, 8_000)


def test_conversation_id_only_on_child_is_ignored():
    [d] = drafts_from_trace([_agent("1"), _chat("2", "1", attrs={"conversation.id": "c"})])
    assert d.session.id == "a" * 32 and d.conversation_id is None


def test_two_conversation_ids_make_two_drafts():
    spans = [
        make_span("server", span="1" * 16),
        _agent("2", "1", at=(1_000, 2_000), attrs={"conversation.id": "one"}),
        _agent("3", "1", at=(3_000, 4_000), attrs={"conversation.id": "a/b"}),
    ]
    first, second = drafts_from_trace(spans)
    assert (first.session.id, [t.id[0] for t in first.session.turns]) == ("one", ["2"])
    assert (second.conversation_id, [t.id[0] for t in second.session.turns]) == ("a/b", ["3"])
    assert second.session.id == safe_session_id("a/b", "")


# --- prompts ---


def test_prompt_is_the_last_user_message_with_text():
    tool_result = {"role": "user", "parts": [{"type": "tool_call_response", "id": "t"}]}
    messages = [
        text_message("user", "old"),
        text_message("assistant", "ok"),
        text_message("user", "new"),
        tool_result,
        text_message("assistant", "sure"),
    ]
    [d] = drafts_from_trace([_agent("1", attrs={"input.messages": messages})])
    assert d.session.turns[0].prompts[0].text == "new"


def test_prompt_falls_back_to_the_first_model_call():
    spans = [
        _agent("1"),
        _chat("3", "1", at=(3_000, 4_000), attrs={"input.messages": [text_message("user", "2nd")]}),
        _chat("2", "1", at=(1_100, 2_000), attrs={"input.messages": [text_message("user", "1st")]}),
    ]
    [d] = drafts_from_trace(spans)
    [prompt] = d.session.turns[0].prompts
    assert (prompt.id, prompt.text, prompt.source) == ("1" * 16, "1st", "user")


def test_messages_given_as_json_string_or_list():
    messages = [text_message("user", "hi")]
    drafts = [
        drafts_from_trace([_agent("1", attrs={"input.messages": value})])
        for value in (messages, json.dumps(messages))
    ]
    assert drafts[0] == drafts[1]
    assert drafts[0][0].session.turns[0].prompts[0].text == "hi"


# --- abandoned traces ---


def test_abandoned_trace_yields_interrupted_turn():
    spans = _without_turn_span()
    [d] = drafts_from_trace(spans, abandoned=True)
    [turn] = d.session.turns
    assert turn.id == "abandoned:" + spans[0].trace_id and turn.status == "interrupted"
    assert (turn.start_ms, turn.end_ms) == (1_100, 8_000)
    assert (d.platform, d.session.id, d.conversation_id) == ("my-sdk-agent", TRACE, None)
    assert [[t.id for t in c.tools] for c in turn.calls] == [["3" * 16], []]
    assert [e.data["name"] for e in turn.extras] == ["GET /x"]


def test_abandoned_adds_nothing_when_every_span_has_its_turn():
    assert drafts_from_trace(genai_trace(), abandoned=True) == drafts_from_trace(genai_trace())


def test_abandoned_leftovers_come_beside_the_finished_turn():
    turn_span = _agent("1", "f", at=(1_000, 9_000), attrs={"conversation.id": "c"})
    lost = _tool("9", "8", at=(9_500, 9_600))
    done, rest = drafts_from_trace([turn_span, lost], abandoned=True)
    assert (done.session.id, [t.status for t in done.session.turns]) == ("c", ["completed"])
    [turn] = rest.session.turns
    assert rest.session.id == TRACE and turn.status == "interrupted"
    [holder] = turn.calls
    assert holder.id == f"agent:abandoned:{TRACE}" and len(holder.tools) == 1


def test_finished_wrapped_agent_trace_is_never_abandoned():
    spans = wrapped_agent_trace()
    assert drafts_from_trace(spans, abandoned=True) == drafts_from_trace(spans)


def test_finished_agent_under_a_server_span_is_never_abandoned():
    spans = [
        make_span("POST /ask", span="1" * 16, start_ms=1_000, end_ms=9_000),
        make_span("SELECT", span="2" * 16, parent="1" * 16),
        _agent("3", "1", at=(2_000, 8_000)),
    ]
    [d] = drafts_from_trace(spans, abandoned=True)
    assert [(t.id, t.status) for t in d.session.turns] == [("3" * 16, "completed")]
    assert drafts_from_trace(spans) == [d]


def test_span_around_a_turn_is_not_abandoned_work():
    # The server span continues a trace whose root is in another process.
    spans = [make_span("POST /ask", span="1" * 16, parent="f" * 16), _agent("2", "1")]
    [d] = drafts_from_trace(spans, abandoned=True)
    assert [(t.id, t.status) for t in d.session.turns] == [("2" * 16, "completed")]


# --- agents whose parent has not arrived ---


def test_nested_agent_waits_for_the_outer_one():
    outer = _agent("1", attrs=_usage(30, 10))
    inner = [
        _agent("2", "1", at=(2_000, 5_000), attrs={**_usage(30, 10), "agent.name": "inner"}),
        _chat("3", "2", at=(2_100, 4_000), attrs=_usage(30, 10)),
    ]
    assert drafts_from_trace(inner) == []
    [d] = drafts_from_trace([*inner, outer])
    [turn] = d.session.turns
    assert turn.id == "1" * 16
    assert [(c.agent, c.usage) for c in turn.calls] == [
        ("inner", {"input_tokens": 30, "output_tokens": 10})
    ]


def test_agent_waits_when_a_span_further_up_is_missing():
    spans = [_tool("2", "1"), _agent("3", "2")]
    assert drafts_from_trace(spans) == []
    [d] = drafts_from_trace([_agent("1"), *spans])
    assert [t.id for t in d.session.turns] == ["1" * 16]


@pytest.mark.parametrize("error,status", [(None, "completed"), ("boom", "errored")])
def test_agent_with_a_remote_parent_is_a_turn_once_abandoned(error, status):
    spans = [
        _agent("1", "f", attrs={"conversation.id": "c"}, error=error),
        _agent("2", "1", at=(2_000, 3_000), attrs={"agent.name": "inner"}),
        _chat("3", "2", at=(2_100, 2_900)),
    ]
    assert drafts_from_trace(spans) == []
    [d] = drafts_from_trace(spans, abandoned=True)
    [turn] = d.session.turns
    assert (d.session.id, turn.id, turn.status) == ("c", "1" * 16, status)
    assert [c.agent for c in turn.calls] == ["inner"]


def test_wrapped_turn_waits_for_its_session_span():
    assert drafts_from_trace(wrapped_agent_trace()[1:]) == []
    [d] = drafts_from_trace(wrapped_agent_trace()[1:], abandoned=True)
    assert [t.status for t in d.session.turns] == ["completed"]


# --- odd input ---


def test_odd_attribute_values_do_not_crash():
    odd = {
        "conversation.id": 5,
        "agent.name": ["x"],
        "input.messages": 123,
        "output.messages": [7, {"parts": 3}, {"parts": ["not a part", {"type": "text"}]}],
        "response.finish_reasons": 4,
        "provider.name": True,
        "request.model": {"a": 1},
        "usage.input_tokens": "12",
        "usage.output_tokens": True,
    }
    spans = [
        _agent("1", attrs=odd),
        _chat("2", "1", attrs={**odd, "operation.name": "chat"}),
        _tool("3", "1", attrs={"tool.call.arguments": b"\xff\x00", "tool.name": 1}),
        _operation("chat", "4", "1", attrs={"operation.name": ["chat"]}),
    ]
    [d] = drafts_from_trace(spans)
    [turn] = d.session.turns
    assert d.session.id == "a" * 32 and d.session.title == "invoke_agent"
    assert turn.prompts[0].source == "otlp"
    chat = next(c for c in turn.calls if c.id == "2" * 16)
    assert (chat.provider, chat.model, chat.text, chat.usage) == ("unknown", "", "", {})
    [tool] = [t for c in turn.calls for t in c.tools]
    assert (tool.name, tool.input) == ("execute_tool", "ff00")
    assert [e.id for e in turn.extras] == ["4" * 16]


@pytest.mark.parametrize(
    "payload",
    ["{not json", "9" * 30, '"\\ud800"', "[" * 100_000, "[" * 600 + "]" * 600, "NaN", "1e999"],
)
def test_tool_payload_the_store_cannot_hold_stays_text(tmp_path, payload):
    [d] = drafts_from_trace([_agent("1"), _tool("2", "1", attrs={"tool.call.result": payload})])
    assert d.session.turns[0].calls[0].tools[0].output == payload
    assert store_session(Config(root=tmp_path), d.platform, d.session, extra={})[0] == 4


def test_tool_payload_nesting_limit_is_fixed():
    def output(depth):
        payload = "[" * depth + "]" * depth
        [d] = drafts_from_trace([_agent("1"), _tool("2", "1", attrs={"tool.call.result": payload})])
        return d.session.turns[0].calls[0].tools[0].output

    assert output(64) == json.loads("[" * 64 + "]" * 64)
    assert output(65) == "[" * 65 + "]" * 65
    nested = json.dumps({"a": [{"b": {"c": [1, 2]}}]})
    [d] = drafts_from_trace([_agent("1"), _tool("2", "1", attrs={"tool.call.result": nested})])
    assert d.session.turns[0].calls[0].tools[0].output == {"a": [{"b": {"c": [1, 2]}}]}


def test_text_with_a_lone_surrogate_can_be_stored(tmp_path):
    messages = '[{"role": "user", "parts": [{"type": "text", "content": "hi \\ud800"}]}]'
    [d] = drafts_from_trace([_agent("1", attrs={"input.messages": messages})])
    assert d.session.turns[0].prompts[0].text == "hi ?"
    store_session(Config(root=tmp_path), d.platform, d.session, extra={})


def test_spans_that_are_their_own_ancestors():
    loop = [_agent("1", "2"), _agent("2", "1"), _chat("3", "3")]
    assert drafts_from_trace(loop) == []
    [d] = drafts_from_trace(loop, abandoned=True)
    assert [c.id for c in d.session.turns[0].calls] == ["3" * 16]


def test_span_that_ends_before_it_starts():
    [d] = drafts_from_trace([_agent("1", at=(5_000, 0)), _chat("2", "1", at=(6_000, 0))])
    [turn] = d.session.turns
    assert (turn.end_ms, turn.calls[0].end_ms) == (5_000, 6_000)
