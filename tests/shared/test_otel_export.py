from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from thirdeye import otel_export
from thirdeye.config import Config, LogfireSettings
from thirdeye.span_ids import (
    chat_span_id,
    interaction_span_id,
    root_span_id_for_session,
    tool_span_id,
    trace_id_for_session,
    turn_span_id,
)

pytest.importorskip("logfire")

from logfire.testing import TestExporter  # noqa: E402
from opentelemetry.sdk.trace.export import SimpleSpanProcessor  # noqa: E402


@pytest.fixture(autouse=True)
def _reset_state():
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None
    otel_export._state["id_generator"] = None
    yield
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None
    otel_export._state["id_generator"] = None


@pytest.fixture
def exporter():
    return TestExporter()


@pytest.fixture
def wired_instance(exporter, monkeypatch: pytest.MonkeyPatch):
    """A real Logfire instance wired to an in-memory exporter, network-free.

    Wired to the same generator `_get_instance` would hand a real one, so the
    ids the export path pre-allocates are actually the ids spans come out
    with — otherwise every id assertion here would pass against the SDK's own
    random generator and prove nothing.
    """
    import logfire

    instance = logfire.configure(
        send_to_logfire=False,
        console=False,
        additional_span_processors=[SimpleSpanProcessor(exporter)],
        advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
    )
    monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)
    return instance


@pytest.fixture
def enabled_config(tmp_path: Path) -> Config:
    return Config(
        root=tmp_path,
        logfire=LogfireSettings(enabled=True, token="fake-token"),
    )


def _turn(**overrides: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = dict(
        turn_id="turn_1",
        start_ts="2026-01-01T00:00:00.000Z",
        end_ts="2026-01-01T00:00:05.000Z",
        input_message="",
        output_message="",
        status="completed",
        llm_calls=[],
        permission_requests=[],
        subagents=[],
        attributes={},
    )
    defaults.update(overrides)
    return defaults


def _llm_call(**overrides: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = dict(
        call_id="call_1",
        provider="anthropic",
        model="claude-sonnet-5",
        start_ts="2026-01-01T00:00:01.000Z",
        end_ts="2026-01-01T00:00:02.000Z",
        input_messages=[{"role": "user", "parts": [{"type": "text", "content": "hi"}]}],
        output_messages=[{"role": "assistant", "parts": [{"type": "text", "content": "hello"}]}],
        usage={"input_tokens": 100, "output_tokens": 50},
        tool_calls=[],
    )
    defaults.update(overrides)
    return defaults


def _tool_call(**overrides: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = dict(
        tool_call_id="tu_1",
        name="Bash",
        start_ts="2026-01-01T00:00:01.100Z",
        end_ts="2026-01-01T00:00:01.900Z",
        attributes={"command": "ls"},
    )
    defaults.update(overrides)
    return defaults


def test_codex_child_rollout_exports_messages_and_chat_under_subagent(
    tmp_path, enabled_config, wired_instance, exporter, monkeypatch
):
    from thirdeye.platforms.codex.tracing import _subagent_turn

    root = tmp_path / "rollouts"
    root.mkdir()
    monkeypatch.setattr("thirdeye.platforms.codex.rollout.CODEX_SESSIONS_ROOT", root)
    frames = [
        ("01", "session_meta", {"id": "child"}),
        ("01", "turn_context", {"turn_id": "t1", "model": "gpt-test"}),
        ("02", "event_msg", {"type": "user_message", "message": "inspect"}),
        (
            "03",
            "response_item",
            {
                "type": "message",
                "role": "assistant",
                "phase": "final_answer",
                "content": [{"type": "output_text", "text": "found it"}],
            },
        ),
        ("04", "event_msg", {"type": "task_complete", "turn_id": "t1"}),
    ]
    (root / "rollout-test-child.jsonl").write_text(
        "".join(
            json.dumps({"timestamp": f"2026-01-01T00:00:{s}Z", "type": kind, "payload": p}) + "\n"
            for s, kind, p in frames
        )
    )
    child = _subagent_turn(
        "s1",
        {"seq": 1, "ts": "2026-01-01T00:00:01Z", "data": {"agent_id": "child"}},
        {"ts": "2026-01-01T00:00:04Z", "data": {}},
    )
    otel_export._export_turn_inner(
        config=enabled_config,
        session_dir_=tmp_path / "traces" / "codex" / "s1",
        session_id="s1",
        platform="codex",
        cwd="/proj",
        turn=_turn(subagents=[child]),
    )
    spans = exporter.exported_spans_as_dict()
    assert len(spans) == 4
    parent, subagent, chat = spans[1:]
    assert subagent["parent"]["span_id"] == parent["context"]["span_id"]
    assert chat["parent"]["span_id"] == subagent["context"]["span_id"]
    for span in (subagent, chat):
        assert (
            json.loads(span["attributes"]["gen_ai.output.messages"])[0]["parts"][0]["content"]
            == "found it"
        )


def _interaction(**overrides: Any) -> dict[str, Any]:
    defaults: dict[str, Any] = dict(
        interaction_id="int_1",
        kind="user_message",
        span_id="100",
        parent_span_id="200",
        start_ts="2026-01-01T00:00:01.000Z",
        end_ts="2026-01-01T00:00:01.500Z",
        attributes={
            "thirdeye.interaction.kind": "user_message",
            "thirdeye.interaction.payload": {"prompt": "hello"},
            "thirdeye.interaction.generation_id": "gen-1",
            "thirdeye.interaction.correlation_id": "corr-1",
        },
    )
    defaults.update(overrides)
    return defaults


class TestFlattenAttrs:
    def test_primitives_pass_through(self):
        assert otel_export._flatten_attrs({"a": 1, "b": "x", "c": True, "d": 1.5}) == {
            "a": 1,
            "b": "x",
            "c": True,
            "d": 1.5,
        }

    def test_homogeneous_list_passes_through(self):
        assert otel_export._flatten_attrs({"tags": ["a", "b"]}) == {"tags": ["a", "b"]}

    def test_nested_dict_is_json_encoded(self):
        out = otel_export._flatten_attrs({"tool_input": {"path": "x.py"}})
        assert out["tool_input"] == '{"path": "x.py"}'

    def test_none_values_dropped(self):
        assert otel_export._flatten_attrs({"a": None, "b": 1}) == {"b": 1}

    def test_non_dict_input_yields_empty(self):
        assert otel_export._flatten_attrs("not a dict") == {}

    def test_primitives_and_homogeneous_lists_get_no_json_schema(self):
        # Without a JSON-encoded key, there's nothing to tell the backend to
        # parse back into structured data.
        out = otel_export._flatten_attrs({"a": 1, "tags": ["a", "b"]})
        assert "logfire.json_schema" not in out

    def test_nested_dict_marked_as_object_in_json_schema(self):
        out = otel_export._flatten_attrs({"tool_input": {"path": "x.py"}})
        schema = json.loads(out["logfire.json_schema"])
        assert schema == {"type": "object", "properties": {"tool_input": {"type": "object"}}}

    def test_list_of_dicts_marked_as_array_in_json_schema(self):
        out = otel_export._flatten_attrs({"gen_ai.input.messages": [{"role": "user", "parts": []}]})
        schema = json.loads(out["logfire.json_schema"])
        assert schema == {
            "type": "object",
            "properties": {"gen_ai.input.messages": {"type": "array"}},
        }

    def test_merge_raw_combines_before_flattening_so_schema_covers_both(self):
        merged = otel_export._merge_raw({"a": {"x": 1}}, {"b": ["y", "z"], "c": [{"n": 1}]})
        out = otel_export._flatten_attrs(merged)
        schema = json.loads(out["logfire.json_schema"])
        assert schema["properties"] == {"a": {"type": "object"}, "c": {"type": "array"}}


class TestScrubbingDisabled:
    """thirdeye exports a coding agent's own tool calls and messages, which are
    routinely full of words Logfire's default scrubbing patterns match ("auth"
    in git's `Author:` lines, "api_key" in a config file being edited), and a
    match redacts the whole value. `_get_instance` turns scrubbing off so that
    content reaches Logfire exactly as captured.
    """

    def test_sensitive_looking_content_exports_verbatim(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, exporter
    ):
        import logfire

        real_configure = logfire.configure

        def _configure(**kwargs):
            # Everything `_get_instance` chose, kept off the network.
            return real_configure(
                **{
                    **kwargs,
                    "token": None,
                    "send_to_logfire": False,
                    "additional_span_processors": [SimpleSpanProcessor(exporter)],
                }
            )

        monkeypatch.setattr(logfire, "configure", _configure)
        config = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="bad-token"))
        instance = otel_export._get_instance(config, "claude")

        result = "Author: A. Developer\napi_key = abc123\npassword: hunter2"
        with instance.span("tool", **{"gen_ai.tool.call.result": result}):
            pass

        [span] = exporter.exported_spans_as_dict()
        assert span["attributes"]["gen_ai.tool.call.result"] == result
        assert "logfire.scrubbed" not in span["attributes"]


class TestToolErrorStatus:
    """A tool call the adapter marks as failed (`error` on the tool call)
    exports with OTel status ERROR, so Logfire files it at error level
    instead of info. Calls without `error` keep an unset status.
    """

    @staticmethod
    def _tool_spans(exporter) -> dict[str, Any]:
        return {
            span.attributes["gen_ai.tool.call.id"]: span
            for span in exporter.exported_spans
            if span.name.startswith("tool:")
        }

    def test_turn_export_marks_failed_tool_calls(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        from opentelemetry.trace import StatusCode

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(
                llm_calls=[
                    _llm_call(
                        tool_calls=[
                            _tool_call(tool_call_id="tu_ok"),
                            _tool_call(tool_call_id="tu_bad", error="Exit code 1\nno such file"),
                        ]
                    )
                ],
                orphan_tool_calls=[
                    {
                        "parent_call_id": "call_0",
                        "tool_call": _tool_call(tool_call_id="tu_orphan", error="denied"),
                    }
                ],
            ),
        )

        spans = self._tool_spans(exporter)
        assert spans["tu_ok"].status.status_code is StatusCode.UNSET
        assert spans["tu_bad"].status.status_code is StatusCode.ERROR
        assert spans["tu_bad"].status.description == "Exit code 1\nno such file"
        assert spans["tu_bad"].attributes["logfire.level_num"] == 17
        assert spans["tu_orphan"].status.status_code is StatusCode.ERROR
        assert spans["tu_orphan"].status.description == "denied"

    def test_live_span_batch_marks_failed_tool_calls(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        from opentelemetry.trace import StatusCode

        def _live_tool(tool_call_id: str, span_id: int, **extra: Any) -> dict[str, Any]:
            return {
                "name": "tool: Bash",
                "tool_name": "Bash",
                "tool_call_id": tool_call_id,
                "span_id": str(span_id),
                "parent_span_id": str(0x123456789ABCDEF0),
                "start_ts": "2026-01-01T00:00:01.000Z",
                "end_ts": "2026-01-01T00:00:02.000Z",
                "attributes": {"command": "ls"},
                **extra,
            }

        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            trace_id=str(0xABCDEF),
            spans=[
                _live_tool("tu_ok", 0x1001),
                _live_tool("tu_bad", 0x1002, error="Exit code 2"),
            ],
        )

        spans = self._tool_spans(exporter)
        assert spans["tu_ok"].status.status_code is StatusCode.UNSET
        assert spans["tu_bad"].status.status_code is StatusCode.ERROR
        assert spans["tu_bad"].status.description == "Exit code 2"


class TestEmptyToolPayloadKeys:
    def test_empty_result_is_not_left_as_a_raw_key(self):
        """Codex records an empty output for fire-and-forget tools such as
        `send_message`; an empty payload says nothing, so it is not exported
        as a raw `result` attribute either."""
        attributes = otel_export._tool_attributes(
            {"arguments": "{}", "result": ""},
            session_id="s1",
            platform="codex",
            cwd="/proj",
            tool_name="send_message",
        )
        assert attributes["gen_ai.tool.call.arguments"] == "{}"
        assert "result" not in attributes
        assert "gen_ai.tool.call.result" not in attributes


class TestTurnUsageTotals:
    """A turn's `usage` totals export on its `invoke_agent` span as
    `gen_ai.aggregated_usage.*`, pydantic-ai's names for a run's cumulative
    usage, so a backend summing `gen_ai.usage.*` across spans doesn't count
    the turn's tokens a second time on top of its chat spans."""

    def test_turn_span_carries_aggregated_usage(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(
                llm_calls=[_llm_call()],
                usage={
                    "input_tokens": 300,
                    "output_tokens": 70,
                    "cache_read_input_tokens": 1000,
                },
            ),
        )
        turn_span = next(
            s for s in exporter.exported_spans_as_dict() if s["name"] == "invoke_agent"
        )
        attributes = turn_span["attributes"]
        assert attributes["gen_ai.aggregated_usage.input_tokens"] == 300
        assert attributes["gen_ai.aggregated_usage.output_tokens"] == 70
        assert attributes["gen_ai.aggregated_usage.cache_read.input_tokens"] == 1000
        assert not any(key.startswith("gen_ai.usage.") for key in attributes)

    def test_turn_without_usage_has_no_aggregated_usage(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(llm_calls=[_llm_call()]),
        )
        turn_span = next(
            s for s in exporter.exported_spans_as_dict() if s["name"] == "invoke_agent"
        )
        assert not any(k.startswith("gen_ai.aggregated_usage.") for k in turn_span["attributes"])


def test_codex_chat_spans_name_their_turn_span(
    tmp_path: Path, enabled_config: Config, wired_instance, exporter
):
    span_id = turn_span_id("codex", "s1", "t1")
    otel_export._export_turn_inner(
        config=enabled_config,
        session_dir_=tmp_path / "traces" / "codex" / "s1",
        session_id="s1",
        platform="codex",
        cwd="/proj",
        turn=_turn(turn_id="t1", turn_span_id=str(span_id), llm_calls=[_llm_call()]),
    )
    spans = exporter.exported_spans_as_dict()
    turn_span = next(s for s in spans if s["name"] == "invoke_agent")
    chat = next(s for s in spans if s["name"].startswith("chat"))
    assert turn_span["context"]["span_id"] == span_id
    assert chat["attributes"]["thirdeye.turn.span_id"] == str(span_id)


def test_nested_tool_calls_export_under_their_parent_tool_span(
    tmp_path: Path, enabled_config: Config, wired_instance, exporter
):
    """A tool call's `children` (the calls a Codex code-mode script made)
    export as tool spans parented to it, with their own failures."""
    from opentelemetry.trace import StatusCode

    parent = _tool_call(
        tool_call_id="c1",
        name="exec",
        children=[
            _tool_call(tool_call_id="exec-ok", name="exec_command"),
            _tool_call(tool_call_id="exec-bad", name="exec_command", error="Exit code 1"),
        ],
    )
    otel_export._export_turn_inner(
        config=enabled_config,
        session_dir_=tmp_path / "traces" / "codex" / "s1",
        session_id="s1",
        platform="codex",
        cwd="/proj",
        turn=_turn(llm_calls=[_llm_call(tool_calls=[parent])]),
    )
    spans = {span.context.span_id: span for span in exporter.exported_spans}
    exec_span = spans[tool_span_id("codex", "s1", "c1")]
    ok = spans[tool_span_id("codex", "s1", "exec-ok")]
    bad = spans[tool_span_id("codex", "s1", "exec-bad")]
    assert ok.parent.span_id == exec_span.context.span_id
    assert bad.parent.span_id == exec_span.context.span_id
    assert ok.name == "tool: exec_command"
    assert ok.attributes["gen_ai.tool.call.id"] == "exec-ok"
    assert bad.status.status_code is StatusCode.ERROR


class TestBackgroundNoiseSuppression:
    """Logfire's token-check runs in a background thread and warns straight to
    stderr on a bad/unreachable token; that thread can outlive our own call
    into logfire, so scoping suppression to a `with` block around configure()
    does not reliably catch it (confirmed by hand: `catch_warnings()` +
    `redirect_stderr` around configure() let the warning through anyway, since
    it fires after that block already exited). _get_instance calls
    _silence_background_noise() to set a permanent, process-global filter
    instead. Exercised directly, not through a real configure() call, so this
    test doesn't make a real network request against a fake token.
    """

    def test_silences_opentelemetry_logger(self):
        import logging

        logging.getLogger("opentelemetry").setLevel(logging.NOTSET)
        otel_export._silence_background_noise()
        assert logging.getLogger("opentelemetry").level > logging.CRITICAL

    def test_adds_a_permanent_warnings_filter_for_logfire_module(self):
        import warnings

        before = list(warnings.filters)
        otel_export._silence_background_noise()
        after = list(warnings.filters)
        assert after != before  # a filter was added and, unlike catch_warnings(), kept

    def test_get_instance_calls_silence_before_configuring(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        calls = []
        configured_with = {}

        def _configure(**kwargs):
            configured_with.update(kwargs)
            return object()

        monkeypatch.setattr(otel_export, "_silence_background_noise", lambda: calls.append(1))
        monkeypatch.setattr(logfire, "configure", _configure)
        config = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="bad-token"))
        otel_export._get_instance(config, "claude")
        assert calls == [1]
        assert configured_with["advanced"].id_generator is otel_export._state["id_generator"]


class TestConfigurationSpanSuppressed:
    """Each export is a short-lived worker that calls `logfire.configure()`.

    `LOGFIRE_EMIT_CONFIGURATION_SPAN` (soon the SDK default) would then emit a
    `Logfire configured` span on every hook. `_get_instance` must opt out so
    the Agents page is not flooded, and so configure() still draws no ids.
    """

    def test_get_instance_opts_out_even_when_env_requests_the_span(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        import logfire

        monkeypatch.setenv("LOGFIRE_EMIT_CONFIGURATION_SPAN", "1")
        configured_with: dict[str, Any] = {}

        def _configure(**kwargs):
            configured_with.update(kwargs)
            return object()

        monkeypatch.setattr(logfire, "configure", _configure)
        config = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="bad-token"))
        otel_export._get_instance(config, "claude")
        assert configured_with["advanced"].emit_configuration_span is False


class TestPreallocatedIdGenerator:
    """Span ids for this tree are derived rather than minted, so that a span
    emitted while a turn is still running can name a parent that hasn't been
    exported yet. `_start_span_with_id` is how a derived id actually reaches
    the SDK: it sets a one-shot slot on the generator handed to
    `logfire.configure`, and the next id drawn is the one we chose.
    """

    def _tracer(self, instance):
        return instance.config.get_tracer_provider().get_tracer("thirdeye")

    def test_preset_span_id_is_used_verbatim(self, wired_instance):
        chosen = 0x0123456789ABCDEF
        span = otel_export._start_span_with_id(
            self._tracer(wired_instance), "chosen", chosen, start_time=1, attributes={}
        )
        span.end(end_time=2)
        assert span.get_span_context().span_id == chosen

    def test_preset_trace_id_is_used_for_a_parentless_span(self, wired_instance):
        span = otel_export._start_span_with_id(
            self._tracer(wired_instance),
            "chosen",
            0xAA,
            trace_id=0xBB,
            start_time=1,
            attributes={},
        )
        span.end(end_time=2)
        context = span.get_span_context()
        assert (context.trace_id, context.span_id) == (0xBB, 0xAA)

    def test_slot_clears_after_one_use(self, wired_instance):
        tracer = self._tracer(wired_instance)
        chosen = 0x0123456789ABCDEF
        first = otel_export._start_span_with_id(
            tracer, "first", chosen, start_time=1, attributes={}
        )
        first.end(end_time=2)
        second = tracer.start_span("second", start_time=3)
        second.end(end_time=4)
        second_id = second.get_span_context().span_id
        assert second_id != chosen  # the slot is consumed, not sticky
        assert second_id != 0

    def test_unset_slot_yields_valid_random_ids(self):
        generator = otel_export._id_generator()
        span_ids = {generator.generate_span_id() for _ in range(5)}
        trace_ids = {generator.generate_trace_id() for _ in range(5)}
        assert len(span_ids) == 5
        assert all(0 < value < 2**64 for value in span_ids)
        assert len(trace_ids) == 5
        assert all(0 < value < 2**128 for value in trace_ids)

    def test_configure_draws_no_ids(self, exporter, monkeypatch: pytest.MonkeyPatch):
        """A canary on a third-party assumption the whole scheme rests on.

        Slots are set immediately before a `start_span` call, so anything else
        drawing an id in between would steal one and silently misparent a
        span. `logfire.configure` is the one thing that runs between our own
        spans without us asking; with `LOGFIRE_EMIT_CONFIGURATION_SPAN` it
        would emit a span unless `_advanced_options` opts out.
        """
        import logfire

        monkeypatch.setenv("LOGFIRE_EMIT_CONFIGURATION_SPAN", "1")
        probe = otel_export._build_id_generator()
        drawn: list[str] = []
        probe.generate_span_id = lambda: drawn.append("span") or 1
        probe.generate_trace_id = lambda: drawn.append("trace") or 1
        otel_export._state["id_generator"] = probe

        logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=otel_export._advanced_options(),
        )
        assert drawn == []


class TestRootOwnership:
    def test_root_creation_is_exclusive(self, tmp_path: Path):
        root_path = tmp_path / "otel.json"
        root, first_lock = otel_export._root_or_ownership(root_path)
        assert root is None
        assert first_lock is not None
        assert otel_export._create_root_atomic(root_path, 0xAA, 0xBB) == ((0xAA, 0xBB), True)
        first_lock.unlink()
        root, second_lock = otel_export._root_or_ownership(root_path)
        assert root == (0xAA, 0xBB)
        assert second_lock is None


class TestClaimTurnExport:
    def test_first_claim_succeeds_second_fails(self, tmp_path: Path):
        assert otel_export._claim_turn_export(tmp_path, "turn_1") is True
        assert otel_export._claim_turn_export(tmp_path, "turn_1") is False

    def test_distinct_turn_ids_each_claim_independently(self, tmp_path: Path):
        assert otel_export._claim_turn_export(tmp_path, "turn_1") is True
        assert otel_export._claim_turn_export(tmp_path, "turn_2") is True

    def test_turn_id_with_colon_is_a_safe_filename(self, tmp_path: Path):
        assert otel_export._claim_turn_export(tmp_path, "cum:12345") is True


class TestExportTurnDispatch:
    """`export_turn` (called synchronously from inside a hook process) must
    never itself touch the network: it should only ever write a job file and
    spawn a detached, unwaited-for worker process. `subprocess.Popen` is
    mocked so these tests don't actually spawn a Python interpreter per case.
    """

    def test_disabled_spawns_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        spawned = []
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda *a, **k: spawned.append(a))
        config = Config(root=tmp_path)
        otel_export.export_turn(config, tmp_path, "s1", "claude", "/p", _turn())
        assert spawned == []

    def test_no_token_spawns_nothing(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        spawned = []
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda *a, **k: spawned.append(a))
        config = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token=None))
        otel_export.export_turn(config, tmp_path, "s1", "claude", "/p", _turn())
        assert spawned == []

    def test_enabled_spawns_a_detached_worker(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        calls = []

        class _FakePopen:
            def __init__(self, argv, **kwargs):
                calls.append((argv, kwargs))

        monkeypatch.setattr(otel_export.subprocess, "Popen", _FakePopen)
        otel_export.export_turn(enabled_config, tmp_path, "s1", "claude", "/proj", _turn())
        assert len(calls) == 1
        argv, kwargs = calls[0]
        assert argv[0] == otel_export.sys.executable
        assert argv[1:3] == ["-m", "thirdeye.otel_worker"]
        if sys.platform == "win32":
            assert kwargs.get("creationflags", 0) & subprocess.DETACHED_PROCESS
        else:
            assert kwargs["start_new_session"] is True
        assert kwargs["stdin"] is otel_export.subprocess.DEVNULL

    def test_otel_spawn_delegates_to_spawn_detached(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        job_path = otel_export._write_job(tmp_path, {"kind": "turn"})
        calls = []

        def fake_spawn_detached(argv, **kwargs):
            assert job_path.exists()
            calls.append((argv, kwargs))

        monkeypatch.setattr(otel_export.proc, "spawn_detached", fake_spawn_detached)

        otel_export._spawn(job_path)

        assert calls == [
            (
                [otel_export.sys.executable, "-m", "thirdeye.otel_worker", str(job_path)],
                {},
            )
        ]

    def test_job_file_carries_the_full_turn(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        calls = []
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda argv, **k: calls.append(argv))
        turn = _turn(turn_id="turn_42")
        otel_export.export_turn(enabled_config, tmp_path, "s1", "claude", "/proj", turn)
        job_path = Path(calls[0][3])
        assert job_path.parent == otel_export.otel_jobs_dir(tmp_path)
        payload = json.loads(job_path.read_text(encoding="utf-8"))
        assert payload["kind"] == "turn"
        assert payload["session_id"] == "s1"
        assert payload["platform"] == "claude"
        assert payload["cwd"] == "/proj"
        assert payload["turn"]["turn_id"] == "turn_42"

    def test_spawn_failure_is_logged_not_raised(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        def _boom(*a, **k):
            raise OSError("no more processes")

        monkeypatch.setattr(otel_export.subprocess, "Popen", _boom)
        # Must not raise, even though spawning fails outright.
        otel_export.export_turn(enabled_config, tmp_path, "s1", "claude", "/p", _turn())


class TestExportSubagentTurnDispatch:
    def test_cursor_subagent_job_uses_deterministic_task_span_id(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        spawned = []
        monkeypatch.setattr(otel_export, "_spawn", spawned.append)
        session_id = "cursor-session-1"
        turn = _turn(turn_id="12")

        otel_export.export_subagent_turn(
            enabled_config,
            tmp_path / "traces" / "cursor" / session_id,
            session_id,
            "cursor",
            "/proj",
            turn,
            tool_use_id="call-123",
        )

        assert len(spawned) == 1
        job = json.loads(spawned[0].read_text())
        assert job["kind"] == "subagent_turn"
        assert int(job["parent_span_id"]) == tool_span_id("cursor", session_id, "call-123")
        assert job["turn"]["turn_id"] == "12"

    def test_fallback_trace_and_subagent_parent_are_scoped_by_platform(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        spawned = []
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda argv, **k: spawned.append(argv))
        session_id = "shared-session"
        tool_use_id = "dispatch-tool"
        session_dir = tmp_path / "traces" / "cursor" / session_id

        otel_export.export_subagent_turn(
            enabled_config,
            session_dir,
            session_id,
            "cursor",
            "/proj",
            _turn(turn_id="subagent-1"),
            tool_use_id,
        )

        job_path = Path(spawned[0][3])
        payload = json.loads(job_path.read_text(encoding="utf-8"))
        assert payload["trace_id"] == str(trace_id_for_session("cursor", session_id))
        assert payload["parent_span_id"] == str(tool_span_id("cursor", session_id, tool_use_id))

    def test_subagent_worker_claim_is_first_wins(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_dir = tmp_path / "traces" / "cursor" / "s1"
        turn = _turn(turn_id="12")
        kwargs = {
            "config": enabled_config,
            "session_dir_": session_dir,
            "session_id": "s1",
            "platform": "cursor",
            "cwd": "/proj",
            "trace_id": trace_id_for_session("cursor", "s1"),
            "parent_span_id": tool_span_id("cursor", "s1", "call-123"),
            "turn": turn,
        }

        otel_export._export_subagent_turn_inner(**kwargs)
        first_export = exporter.exported_spans_as_dict()
        otel_export._export_subagent_turn_inner(**kwargs)

        assert len(first_export) == 1
        assert exporter.exported_spans_as_dict() == first_export
        assert otel_export._turn_claim_path(session_dir, "subagent:12").read_text() == "sent"


class TestExportSpansDispatch:
    """Live spans use the same detached job transport as completed turns."""

    @staticmethod
    def _span(**overrides: Any) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "name": "chat claude-sonnet-5",
            "span_id": 2**64 - 1,
            "parent_span_id": 2**63 + 17,
            "start_ts": "2026-01-01T00:00:01.000Z",
            "end_ts": "2026-01-01T00:00:02.000Z",
            "attributes": {"gen_ai.operation.name": "chat"},
        }
        defaults.update(overrides)
        return defaults

    @pytest.mark.parametrize(
        "settings",
        [
            LogfireSettings(enabled=False, token="fake-token"),
            LogfireSettings(enabled=True, token=None),
        ],
    )
    def test_disabled_or_tokenless_config_spawns_nothing(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        settings: LogfireSettings,
    ):
        spawned = []
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda *a, **k: spawned.append(a))
        config = Config(root=tmp_path, logfire=settings)

        otel_export.export_spans(
            config, tmp_path / "session", "s1", "claude", "/proj", 1, [self._span()]
        )

        assert spawned == []

    def test_writes_decimal_id_job_and_spawns_once(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        calls = []
        monkeypatch.setattr(
            otel_export.subprocess,
            "Popen",
            lambda argv, **kwargs: calls.append((argv, kwargs)),
        )
        trace_id = 2**128 - 1
        source_span = self._span(attributes={"nested": {"safe": True}})

        otel_export.export_spans(
            enabled_config,
            tmp_path / "traces" / "claude" / "s1",
            "s1",
            "claude",
            "/proj",
            trace_id,
            [source_span],
        )

        assert len(calls) == 1
        argv, kwargs = calls[0]
        assert argv[:3] == [otel_export.sys.executable, "-m", "thirdeye.otel_worker"]
        if sys.platform == "win32":
            assert kwargs.get("creationflags", 0) & subprocess.DETACHED_PROCESS
        else:
            assert kwargs["start_new_session"] is True
        job_path = Path(argv[3])
        payload = json.loads(job_path.read_text(encoding="utf-8"))
        assert payload == {
            "captured_attributes": {},
            "kind": "spans",
            "session_dir": str(tmp_path / "traces" / "claude" / "s1"),
            "session_id": "s1",
            "platform": "claude",
            "cwd": "/proj",
            "trace_id": str(trace_id),
            "spans": [
                {
                    **source_span,
                    "span_id": str(source_span["span_id"]),
                    "parent_span_id": str(source_span["parent_span_id"]),
                }
            ],
        }
        # Serialization must not mutate the caller's already-built span.
        assert isinstance(source_span["span_id"], int)
        assert isinstance(source_span["parent_span_id"], int)

    def test_malformed_span_is_swallowed_before_spawn(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        spawned = []
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda *a, **k: spawned.append(a))

        otel_export.export_spans(
            enabled_config,
            tmp_path / "session",
            "s1",
            "claude",
            "/proj",
            1,
            [{"name": "missing ids"}],
        )

        assert spawned == []

    def test_unwritable_jobs_directory_is_swallowed(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        def _permission_denied(*args, **kwargs):
            raise PermissionError("jobs directory is read-only")

        spawned = []
        monkeypatch.setattr(otel_export, "_write_job", _permission_denied)
        monkeypatch.setattr(otel_export.subprocess, "Popen", lambda *a, **k: spawned.append(a))

        otel_export.export_spans(
            enabled_config, tmp_path / "session", "s1", "claude", "/proj", 1, [self._span()]
        )

        assert spawned == []


class TestExportSpansBatch:
    @staticmethod
    def _batch_span(**overrides: Any) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            "name": "chat claude-sonnet-5",
            "span_id": str(0xFEDCBA9876543210),
            "parent_span_id": str(0x123456789ABCDEF0),
            "start_ts": "2026-01-01T00:00:01.000Z",
            "end_ts": "2026-01-01T00:00:02.000Z",
            "attributes": {"gen_ai.operation.name": "chat"},
        }
        defaults.update(overrides)
        return defaults

    def _export(self, tmp_path: Path, enabled_config: Config, spans, *, trace_id=0xABCDEF):
        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            trace_id=str(trace_id),
            spans=spans,
        )

    def test_honours_trace_span_and_parent_ids(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        trace_id = 0xABCDEF0123456789ABCDEF0123456789
        span_id = 0xFEDCBA9876543210
        parent_span_id = 0x123456789ABCDEF0

        self._export(
            tmp_path,
            enabled_config,
            [
                self._batch_span(
                    span_id=str(span_id),
                    parent_span_id=str(parent_span_id),
                )
            ],
            trace_id=trace_id,
        )

        [span] = exporter.exported_spans_as_dict()
        assert span["context"]["trace_id"] == trace_id
        assert span["context"]["span_id"] == span_id
        assert span["parent"]["trace_id"] == trace_id
        assert span["parent"]["span_id"] == parent_span_id

    def test_child_is_emitted_when_parent_is_absent_from_batch(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        absent_parent_id = 0x1111222233334444

        self._export(
            tmp_path,
            enabled_config,
            [self._batch_span(name="tool: Bash", parent_span_id=str(absent_parent_id))],
        )

        [child] = exporter.exported_spans_as_dict()
        assert child["name"] == "tool: Bash"
        assert child["parent"]["span_id"] == absent_parent_id
        assert all(span["context"]["span_id"] != absent_parent_id for span in [child])

    def test_force_flushes_exactly_once_after_multiple_spans(
        self,
        tmp_path: Path,
        enabled_config: Config,
        wired_instance,
        exporter,
        monkeypatch: pytest.MonkeyPatch,
    ):
        calls = []
        real_force_flush = wired_instance.force_flush

        def _force_flush(*args, **kwargs):
            calls.append((args, kwargs))
            return real_force_flush(*args, **kwargs)

        monkeypatch.setattr(wired_instance, "force_flush", _force_flush)
        self._export(
            tmp_path,
            enabled_config,
            [
                self._batch_span(span_id="101"),
                self._batch_span(name="tool: Read", span_id="102", parent_span_id="101"),
            ],
        )

        assert len(exporter.exported_spans_as_dict()) == 2
        assert calls == [((), {"timeout_millis": otel_export._FLUSH_TIMEOUT_MS})]

    def test_live_span_names_the_turn_it_belongs_to(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """A live span outruns its `agent-turn` parent, so until the turn ends
        there is no parent row to attribute it by. It has to say so itself."""
        self._export(
            tmp_path,
            enabled_config,
            [
                self._batch_span(name=name, span_id=str(span_id), turn_seq=7, turn_span_id="4242")
                for name, span_id in (("chat claude-sonnet-5", 111), ("tool: Read", 222))
            ],
        )

        exported = exporter.exported_spans_as_dict()
        assert len(exported) == 2
        for span in exported:
            assert span["attributes"]["thirdeye.turn.id"] == "7"
            assert span["attributes"]["thirdeye.turn.span_id"] == "4242"
            assert span["attributes"]["gen_ai.conversation.id"] == "s1"

    def test_chat_span_prices_cached_tokens_into_operation_cost(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """Logfire reads cost off `operation.cost`; with it absent the UI prices
        `gen_ai.usage.input_tokens` at the full input rate. That count is
        cache-inclusive, so a cache-heavy call would be billed ~9x over. These
        are real numbers from one claude-opus-5 call: 238,321 input of which
        237,889 was a cache read and 2 genuinely fresh.
        """
        pytest.importorskip("genai_prices")

        call = _llm_call(
            model="claude-opus-5",
            usage={
                "input_tokens": 238321,
                "output_tokens": 722,
                "cache_read_input_tokens": 237889,
                "cache_creation_input_tokens": 430,
            },
        )
        attributes = otel_export._chat_attributes(
            call, session_id="s1", platform="claude", cwd="/proj"
        )

        # $5/MTok input, $25/MTok output, cache read 0.1x, cache write 1.25x.
        assert attributes["operation.cost"] == pytest.approx(0.139692, abs=5e-7)
        # Priced without the cache discount this call reads as ~$1.21.
        assert attributes["gen_ai.usage.input_tokens"] == 238321

    @pytest.mark.parametrize(
        ("provider", "model"),
        [
            ("openai", "gpt-6.1-sol"),
            ("openai", "gpt-6-sol"),
            ("openai", "gpt-6-astra"),
            ("openai", "gpt-6-luna"),
            ("anthropic", "claude-haiku-5-5"),
            # Unpriced through genai-prices 0.1.13: 119 and 172 chat spans
            # in agent-tracing over 2026-11-10..23 had no operation.cost.
            ("anthropic", "claude-fable-5-2"),
            ("openai", "gpt-6.2-astra"),
        ],
    )
    def test_chat_span_prices_current_models(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter, provider, model
    ):
        """genai-prices 0.1.4 had none of these, so their spans shipped with no
        `operation.cost` and dropped out of every cost panel. Guards the floor.
        """
        pytest.importorskip("genai_prices")

        call = _llm_call(
            provider=provider, model=model, usage={"input_tokens": 1000, "output_tokens": 100}
        )
        attributes = otel_export._chat_attributes(
            call, session_id="s1", platform="codex", cwd="/proj"
        )

        assert attributes["operation.cost"] > 0

    def test_chat_attributes_survive_an_unpriceable_model(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """Cost is best-effort: an unknown model must not cost us the span."""
        call = _llm_call(model="not-a-real-model-9", usage={"input_tokens": 10, "output_tokens": 5})

        attributes = otel_export._chat_attributes(
            call, session_id="s1", platform="claude", cwd="/proj"
        )

        assert "operation.cost" not in attributes
        assert attributes["gen_ai.usage.input_tokens"] == 10

    @pytest.mark.parametrize(
        ("provider", "model", "expected_base_model", "expected_base_provider"),
        [
            ("google", "gemini-4-neon-high", "gemini-4-neon", "google"),
            ("google", "gemini-4-neon-xhigh", "gemini-4-neon", "google"),
            ("google", "gemini-4-hydrogen-high", "gemini-4-hydrogen", "google"),
            ("google", "gemini-4-hydrogen-xhigh", "gemini-4-hydrogen", "google"),
            ("google", "gemini-4-carbon-high", "gemini-4-carbon", "google"),
            ("google", "gemini-4-argon-high", "gemini-4-argon", "google"),
            ("google", "gemini-3.1-pro-high", "gemini-3.1-pro-preview", "google"),
            ("google", "gemini-3-pro-high", "gemini-3-pro-preview", "google"),
            ("google", "gemini-3-flash", "gemini-3-flash-preview", "google"),
            ("google", "gpt-oss-120b-medium", "gpt-oss-120b", None),
        ],
    )
    def test_chat_attributes_price_effort_and_preview_variants_preserving_raw_model(
        self,
        tmp_path: Path,
        enabled_config: Config,
        wired_instance,
        exporter,
        provider: str,
        model: str,
        expected_base_model: str,
        expected_base_provider: str | None,
    ):
        genai_prices = pytest.importorskip("genai_prices")
        from genai_prices.types import Usage

        usage_dict = {
            "input_tokens": 20000,
            "output_tokens": 1000,
            "cache_read_input_tokens": 15000,
        }
        call = _llm_call(provider=provider, model=model, usage=usage_dict)
        attributes = otel_export._chat_attributes(
            call, session_id="s1", platform="antigravity", cwd="/proj"
        )

        expected = genai_prices.calc_price(
            Usage(input_tokens=20000, output_tokens=1000, cache_read_tokens=15000),
            model_ref=expected_base_model,
            provider_id=expected_base_provider,
        )
        assert attributes["gen_ai.request.model"] == model
        assert attributes["gen_ai.response.model"] == model
        assert attributes["operation.cost"] == pytest.approx(float(expected.total_price))

    @pytest.mark.parametrize(
        ("provider", "model"),
        [
            ("anthropic", "claude-opus-4-8-fast"),
            (None, "mistral-medium"),
        ],
    )
    def test_chat_attributes_price_exact_cataloged_suffix_models_verbatim(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter, provider, model
    ):
        genai_prices = pytest.importorskip("genai_prices")
        from genai_prices.types import Usage

        call = _llm_call(
            provider=provider or "google",
            model=model,
            usage={"input_tokens": 10000, "output_tokens": 500},
        )
        attributes = otel_export._chat_attributes(
            call, session_id="s1", platform="antigravity", cwd="/proj"
        )
        expected = genai_prices.calc_price(
            Usage(input_tokens=10000, output_tokens=500),
            model_ref=model,
            provider_id=provider,
        )
        assert attributes["operation.cost"] == pytest.approx(float(expected.total_price))

    def test_chat_attribute_keys_match_completed_turn_export(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        call = _llm_call()
        turn = _turn(llm_calls=[call])
        session_dir = tmp_path / "traces" / "claude" / "s1"
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=session_dir,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        completed_chat = next(
            span for span in exporter.exported_spans_as_dict() if span["name"].startswith("chat")
        )

        live_attributes = otel_export._chat_attributes(
            call,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn_id=turn["turn_id"],
            turn_span_id=turn.get("turn_span_id"),
        )
        self._export(
            tmp_path,
            enabled_config,
            [self._batch_span(span_id="999", attributes=live_attributes)],
        )
        live_chat = next(
            span for span in exporter.exported_spans_as_dict() if span["context"]["span_id"] == 999
        )

        assert set(live_chat["attributes"]) == set(completed_chat["attributes"])

    def test_tool_attributes_include_common_thirdeye_vocabulary(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        self._export(
            tmp_path,
            enabled_config,
            [
                self._batch_span(
                    name="tool: Bash",
                    attributes={"command": "pwd"},
                )
            ],
        )

        [tool_span] = exporter.exported_spans_as_dict()
        assert tool_span["attributes"]["gen_ai.tool.call.arguments"] == "pwd"
        assert tool_span["attributes"]["gen_ai.conversation.id"] == "s1"
        assert tool_span["attributes"]["thirdeye.platform"] == "claude"
        assert tool_span["attributes"]["thirdeye.cwd"] == "/proj"

    def test_live_tool_attribute_named_attributes_is_preserved(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        self._export(
            tmp_path,
            enabled_config,
            [
                self._batch_span(
                    name="tool: Bash",
                    attributes={"command": "x", "attributes": {"mode": "safe"}},
                )
            ],
        )

        [tool_span] = exporter.exported_spans_as_dict()
        assert tool_span["attributes"]["gen_ai.tool.call.arguments"] == "x"
        assert json.loads(tool_span["attributes"]["attributes"]) == {"mode": "safe"}

    def test_live_reasoning_child_parents_to_absent_turn_span(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """Reasoning can arrive before its deterministic turn parent exists."""
        session_id = "cursor-reasoning-child-first"
        expected_turn_id = turn_span_id("cursor", session_id, 1)
        reasoning_id = interaction_span_id("cursor", session_id, "reasoning-1")
        session_dir = tmp_path / "traces" / "cursor" / session_id

        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=session_dir,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            trace_id=trace_id_for_session("cursor", session_id),
            spans=[
                {
                    "name": "reasoning",
                    "span_id": str(reasoning_id),
                    "parent_span_id": str(expected_turn_id),
                    "start_ts": "2026-01-01T00:00:01.000Z",
                    "end_ts": "2026-01-01T00:00:01.100Z",
                    "turn_seq": 1,
                    "turn_span_id": str(expected_turn_id),
                    "attributes": {
                        "thirdeye.interaction.kind": "reasoning",
                        "thirdeye.interaction.payload": {"text": "consider options"},
                    },
                }
            ],
        )

        [reasoning_span] = exporter.exported_spans_as_dict()
        assert reasoning_span["name"] == "reasoning"
        assert reasoning_span["context"]["span_id"] == reasoning_id
        assert reasoning_span["parent"]["span_id"] == expected_turn_id
        assert reasoning_span["attributes"]["thirdeye.turn.id"] == "1"
        assert reasoning_span["attributes"]["thirdeye.turn.span_id"] == str(expected_turn_id)
        assert reasoning_span["attributes"]["gen_ai.conversation.id"] == session_id
        assert (
            json.loads(reasoning_span["attributes"]["thirdeye.interaction.payload"])["text"]
            == "consider options"
        )

    def test_live_interaction_span_carries_identity_and_nested_payload(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "cursor-interaction-batch"
        turn_id = turn_span_id("cursor", session_id, 1)
        span_id = interaction_span_id("cursor", session_id, "assistant-1")
        nested_payload = {"text": "done", "parts": [{"type": "text", "content": "done"}]}

        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / session_id,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            trace_id=trace_id_for_session("cursor", session_id),
            spans=[
                {
                    "name": "interaction: assistant_message",
                    "span_id": str(span_id),
                    "parent_span_id": str(turn_id),
                    "start_ts": "2026-01-01T00:00:02.000Z",
                    "end_ts": "2026-01-01T00:00:02.500Z",
                    "turn_seq": 1,
                    "turn_span_id": str(turn_id),
                    "attributes": {
                        "thirdeye.interaction.kind": "assistant_message",
                        "thirdeye.interaction.payload": nested_payload,
                    },
                }
            ],
        )

        [span] = exporter.exported_spans_as_dict()
        assert span["name"] == "interaction: assistant_message"
        assert span["attributes"]["thirdeye.platform"] == "cursor"
        assert span["attributes"]["gen_ai.agent.name"] == "cursor"
        assert json.loads(span["attributes"]["thirdeye.interaction.payload"]) == nested_payload
        schema = json.loads(span["attributes"]["logfire.json_schema"])
        assert schema["properties"]["thirdeye.interaction.payload"] == {"type": "object"}


class TestInteractionAttributes:
    def test_merges_raw_attributes_with_identity_and_flattens_once(self):
        raw = {
            "thirdeye.interaction.kind": "reasoning",
            "thirdeye.interaction.payload": {"nested": {"key": "value"}},
        }
        result = otel_export._interaction_attributes(
            raw,
            session_id="s1",
            platform="cursor",
            cwd="/proj",
            turn_id="turn_1",
            turn_span_id="4242",
        )

        assert result["gen_ai.conversation.id"] == "s1"
        assert result["gen_ai.agent.name"] == "cursor"
        assert result["thirdeye.platform"] == "cursor"
        assert result["thirdeye.cwd"] == "/proj"
        assert result["thirdeye.turn.id"] == "turn_1"
        assert result["thirdeye.turn.span_id"] == "4242"
        assert result["thirdeye.interaction.kind"] == "reasoning"
        assert json.loads(result["thirdeye.interaction.payload"]) == {"nested": {"key": "value"}}

    def test_omits_turn_fields_when_not_supplied(self):
        result = otel_export._interaction_attributes(
            {"thirdeye.interaction.kind": "user_message"},
            session_id="s1",
            platform="cursor",
            cwd="/proj",
        )

        assert "thirdeye.turn.id" not in result
        assert "thirdeye.turn.span_id" not in result
        assert result["gen_ai.conversation.id"] == "s1"


class TestInteractionTurnRecovery:
    """Completed turns can carry pre-built interaction records for stop-time
    recovery. The exporter must emit them under the turn span using the
    supplied ids and raw attributes — no record generation here.
    """

    def test_completed_turn_exports_supplied_recovery_children(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "recovery-session"
        turn_id = turn_span_id("cursor", session_id, 1)
        user_id = interaction_span_id("cursor", session_id, "user-1")
        reasoning_id = interaction_span_id("cursor", session_id, "reasoning-1")
        payload = {"prompt": "fix the bug", "metadata": {"source": "hook"}}

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / session_id,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            turn=_turn(
                turn_span_id=str(turn_id),
                interactions=[
                    _interaction(
                        interaction_id="user-1",
                        kind="user_message",
                        span_id=str(user_id),
                        parent_span_id=str(turn_id),
                        attributes={
                            "thirdeye.interaction.kind": "user_message",
                            "thirdeye.interaction.payload": payload,
                            "thirdeye.interaction.generation_id": "gen-1",
                        },
                    ),
                    _interaction(
                        interaction_id="reasoning-1",
                        kind="reasoning",
                        span_id=str(reasoning_id),
                        parent_span_id=str(turn_id),
                        start_ts="2026-01-01T00:00:02.000Z",
                        end_ts="2026-01-01T00:00:02.500Z",
                        attributes={
                            "thirdeye.interaction.kind": "reasoning",
                            "thirdeye.interaction.payload": {"text": "plan"},
                        },
                    ),
                ],
            ),
        )

        spans = exporter.exported_spans_as_dict()
        user_span = next(span for span in spans if span["context"]["span_id"] == user_id)
        reasoning_span = next(span for span in spans if span["context"]["span_id"] == reasoning_id)
        turn_span = next(span for span in spans if span["name"] == "invoke_agent")

        assert user_span["name"] == "interaction: user_message"
        assert reasoning_span["name"] == "reasoning"
        assert user_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert reasoning_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert json.loads(user_span["attributes"]["thirdeye.interaction.payload"]) == payload
        assert json.loads(reasoning_span["attributes"]["thirdeye.interaction.payload"]) == {
            "text": "plan"
        }

    def test_recovery_interactions_parent_under_turn_not_chat(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "recovery-parent-session"
        turn_id = turn_span_id("cursor", session_id, 1)
        interaction_id = interaction_span_id("cursor", session_id, "user-1")
        call = _llm_call(call_id="call_live")

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / session_id,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            turn=_turn(
                turn_span_id=str(turn_id),
                llm_calls=[call],
                interactions=[
                    _interaction(
                        span_id=str(interaction_id),
                        parent_span_id=str(turn_id),
                    )
                ],
            ),
        )

        spans = exporter.exported_spans_as_dict()
        interaction_span = next(
            span for span in spans if span["context"]["span_id"] == interaction_id
        )
        turn_span = next(span for span in spans if span["name"] == "invoke_agent")
        chat_span = next(span for span in spans if span["name"].startswith("chat"))

        assert interaction_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert chat_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert interaction_span["parent"]["span_id"] != chat_span["context"]["span_id"]

    def test_recovery_interaction_uses_its_supplied_parent_span_id(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """A record's own `parent_span_id` is authoritative, not the turn span.

        Cursor can attach an interaction under a deeper parent (a chat span,
        say) than the turn itself, so the exporter must honor the id the
        producer supplied rather than re-parenting everything to the turn.
        """
        session_id = "recovery-supplied-parent-session"
        turn_id = turn_span_id("cursor", session_id, 1)
        interaction_id = interaction_span_id("cursor", session_id, "reasoning-1")
        call = _llm_call(call_id="call_live")
        supplied_parent = chat_span_id("cursor", session_id, "call_live")

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / session_id,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            turn=_turn(
                turn_span_id=str(turn_id),
                llm_calls=[call],
                interactions=[
                    _interaction(
                        interaction_id="reasoning-1",
                        kind="reasoning",
                        span_id=str(interaction_id),
                        parent_span_id=str(supplied_parent),
                    )
                ],
            ),
        )

        spans = exporter.exported_spans_as_dict()
        interaction_span = next(
            span for span in spans if span["context"]["span_id"] == interaction_id
        )
        turn_span = next(span for span in spans if span["name"] == "invoke_agent")
        chat_span = next(span for span in spans if span["name"].startswith("chat"))

        assert interaction_span["parent"]["span_id"] == supplied_parent
        assert interaction_span["parent"]["span_id"] == chat_span["context"]["span_id"]
        assert interaction_span["parent"]["span_id"] != turn_span["context"]["span_id"]
        assert interaction_span["context"]["trace_id"] == turn_span["context"]["trace_id"]

    def test_turn_without_interactions_exports_no_interaction_spans(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / "s1",
            session_id="s1",
            platform="cursor",
            cwd="/proj",
            turn=_turn(),
        )

        spans = exporter.exported_spans_as_dict()
        assert not any(
            span["name"] == "reasoning" or span["name"].startswith("interaction:") for span in spans
        )

    def test_later_turn_export_resolves_reasoning_child_parent(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """A live reasoning child exported before the turn span still joins the
        tree once the turn parent arrives."""
        session_id = "reasoning-hierarchy-session"
        expected_turn_id = turn_span_id("cursor", session_id, 1)
        reasoning_id = interaction_span_id("cursor", session_id, "reasoning-1")
        session_dir = tmp_path / "traces" / "cursor" / session_id

        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=session_dir,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            trace_id=trace_id_for_session("cursor", session_id),
            spans=[
                {
                    "name": "reasoning",
                    "span_id": str(reasoning_id),
                    "parent_span_id": str(expected_turn_id),
                    "start_ts": "2026-01-01T00:00:01.000Z",
                    "end_ts": "2026-01-01T00:00:01.100Z",
                    "turn_seq": 1,
                    "turn_span_id": str(expected_turn_id),
                    "attributes": {
                        "thirdeye.interaction.kind": "reasoning",
                        "thirdeye.interaction.payload": {"text": "think"},
                    },
                }
            ],
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=session_dir,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            turn=_turn(turn_span_id=str(expected_turn_id)),
        )

        spans = exporter.exported_spans_as_dict()
        reasoning_span = next(span for span in spans if span["context"]["span_id"] == reasoning_id)
        turn_span = next(span for span in spans if span["name"] == "invoke_agent")
        assert reasoning_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert turn_span["context"]["span_id"] == expected_turn_id
        assert reasoning_span["attributes"]["gen_ai.conversation.id"] == session_id
        assert reasoning_span["attributes"]["thirdeye.turn.id"] == "1"

    def test_supplied_recovery_children_export_once(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "recovery-once-session"
        turn_id = turn_span_id("cursor", session_id, 1)
        interaction_id = interaction_span_id("cursor", session_id, "user-1")
        session_dir = tmp_path / "traces" / "cursor" / session_id
        turn = _turn(
            turn_span_id=str(turn_id),
            interactions=[
                _interaction(
                    span_id=str(interaction_id),
                    parent_span_id=str(turn_id),
                )
            ],
        )
        kwargs = {
            "config": enabled_config,
            "session_dir_": session_dir,
            "session_id": session_id,
            "platform": "cursor",
            "cwd": "/proj",
            "turn": turn,
        }

        otel_export._export_turn_inner(**kwargs)
        first_count = len(exporter.exported_spans_as_dict())
        interaction_count = sum(
            1
            for span in exporter.exported_spans_as_dict()
            if span["context"]["span_id"] == interaction_id
        )
        assert interaction_count == 1

        otel_export._export_turn_inner(**kwargs)
        assert len(exporter.exported_spans_as_dict()) == first_count
        assert (
            sum(
                1
                for span in exporter.exported_spans_as_dict()
                if span["context"]["span_id"] == interaction_id
            )
            == 1
        )


class TestExportTurnInner:
    """The actual span-building logic, exercised directly and synchronously —
    this is what `thirdeye.otel_worker` calls once it's read a job file back
    off disk in its own detached process.
    """

    def test_minimal_turn_produces_one_span_with_no_messages(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(),
        )
        spans = exporter.exported_spans_as_dict()
        # The root (session) span plus the turn span.
        assert len(spans) == 2
        turn_span = spans[-1]
        assert turn_span["name"] == "invoke_agent"
        assert "gen_ai.input.messages" not in turn_span["attributes"]
        assert "gen_ai.output.messages" not in turn_span["attributes"]
        assert turn_span["attributes"]["thirdeye.turn.status"] == "completed"
        assert turn_span["attributes"]["thirdeye.turn.id"] == "turn_1"

    def test_live_chat_parent_matches_completed_turn_span_id(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "live-parent-session"
        expected_turn_id = turn_span_id("claude", session_id, 1)
        live_chat_id = chat_span_id("claude", session_id, "call_live")
        session_dir = tmp_path / "traces" / "claude" / session_id

        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=session_dir,
            session_id=session_id,
            platform="claude",
            cwd="/proj",
            trace_id=trace_id_for_session("claude", session_id),
            spans=[
                {
                    "name": "chat claude-sonnet-5",
                    "span_id": str(live_chat_id),
                    "parent_span_id": str(expected_turn_id),
                    "start_ts": "2026-01-01T00:00:01.000Z",
                    "end_ts": "2026-01-01T00:00:02.000Z",
                    "attributes": _llm_call(call_id="call_live"),
                }
            ],
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=session_dir,
            session_id=session_id,
            platform="claude",
            cwd="/proj",
            turn=_turn(turn_span_id=str(expected_turn_id)),
        )

        spans = exporter.exported_spans_as_dict()
        live_chat = next(span for span in spans if span["context"]["span_id"] == live_chat_id)
        completed_turn = next(span for span in spans if span["name"] == "invoke_agent")
        assert live_chat["parent"]["span_id"] == completed_turn["context"]["span_id"]
        assert completed_turn["context"]["span_id"] == expected_turn_id

    def test_orphan_tool_call_parents_to_call_id_without_rebuilding_its_chat_span(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """Stop-time reconstruction can recover a tool_use_id whose parent
        chat call was already committed live, without re-exporting that
        chat span (which would double-count its tokens). It's parented
        purely by the deterministic id, same as a live tool span parenting
        to a chat span exported in an earlier, separate call.
        """
        session_id = "orphan-session"
        sd = tmp_path / "traces" / "cursor" / session_id
        live_chat_id = chat_span_id("cursor", session_id, "msg_parallel")

        # The group's chat span, exported earlier and separately -- exactly
        # as live_spans.py already does for any chat span.
        otel_export._export_spans_batch(
            config=enabled_config,
            session_dir_=sd,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            trace_id=trace_id_for_session("cursor", session_id),
            spans=[
                {
                    "name": "chat claude-sonnet-5",
                    "span_id": str(live_chat_id),
                    "parent_span_id": str(turn_span_id("cursor", session_id, 1)),
                    "start_ts": "2026-01-01T00:00:01.000Z",
                    "end_ts": "2026-01-01T00:00:02.000Z",
                    "attributes": _llm_call(call_id="msg_parallel"),
                }
            ],
        )
        exporter.clear()

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id=session_id,
            platform="cursor",
            cwd="/proj",
            turn=_turn(
                turn_span_id=str(turn_span_id("cursor", session_id, 1)),
                orphan_tool_calls=[
                    {"parent_call_id": "msg_parallel", "tool_call": _tool_call(tool_call_id="tu_2")}
                ],
            ),
        )

        spans = exporter.exported_spans_as_dict()
        # No second "chat" span for msg_parallel in this export -- only the
        # turn span and the orphaned tool span.
        assert [s["name"] for s in spans if s["name"].startswith("chat")] == []
        tool_span = next(s for s in spans if s["name"] == "tool: Bash")
        assert tool_span["context"]["span_id"] == tool_span_id("cursor", session_id, "tu_2")
        assert tool_span["parent"]["span_id"] == live_chat_id

    def test_turn_with_messages_carries_them(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(input_message="fix the bug", output_message="fixed it"),
        )
        turn_span = exporter.exported_spans_as_dict()[-1]
        attrs = turn_span["attributes"]
        input_messages = json.loads(attrs["gen_ai.input.messages"])
        output_messages = json.loads(attrs["gen_ai.output.messages"])
        assert input_messages[0]["parts"][0]["content"] == "fix the bug"
        assert output_messages[0]["parts"][0]["content"] == "fixed it"

    def test_root_span_carries_no_input_output(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(input_message="hi", output_message="hello"),
        )
        root_span = exporter.exported_spans_as_dict()[0]
        assert "gen_ai.input.messages" not in root_span["attributes"]
        assert "gen_ai.output.messages" not in root_span["attributes"]
        assert root_span["attributes"]["gen_ai.conversation.id"] == "s1"
        assert root_span["attributes"]["thirdeye.platform"] == "claude"
        assert root_span["attributes"]["thirdeye.cwd"] == "/proj"

    def test_new_session_persists_and_emits_derived_root_ids(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "session-with-derived-root"
        sd = tmp_path / "traces" / "claude" / session_id

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id=session_id,
            platform="claude",
            cwd="/proj",
            turn=_turn(),
        )

        expected_trace_id = trace_id_for_session("claude", session_id)
        expected_span_id = root_span_id_for_session("claude", session_id)
        persisted = json.loads(otel_export.otel_state_path(sd).read_text())
        assert persisted == {
            "trace_id": f"{expected_trace_id:032x}",
            "span_id": f"{expected_span_id:016x}",
        }

        root_span, turn_span = exporter.exported_spans_as_dict()
        assert root_span["name"] == "session"
        assert root_span["context"]["trace_id"] == expected_trace_id
        assert root_span["context"]["span_id"] == expected_span_id
        assert turn_span["context"]["trace_id"] == expected_trace_id
        assert turn_span["parent"]["span_id"] == expected_span_id

    def test_same_session_different_platforms_create_distinct_roots(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "shared-session"

        for platform in ("claude", "cursor"):
            otel_export._export_turn_inner(
                config=enabled_config,
                session_dir_=tmp_path / "traces" / platform / session_id,
                session_id=session_id,
                platform=platform,
                cwd="/proj",
                turn=_turn(),
            )

        roots = {
            span["attributes"]["thirdeye.platform"]: span
            for span in exporter.exported_spans_as_dict()
            if span["name"] == "session"
        }
        assert set(roots) == {"claude", "cursor"}
        assert roots["claude"]["context"]["trace_id"] == trace_id_for_session("claude", session_id)
        assert roots["cursor"]["context"]["trace_id"] == trace_id_for_session("cursor", session_id)
        assert roots["claude"]["context"]["span_id"] == root_span_id_for_session(
            "claude", session_id
        )
        assert roots["cursor"]["context"]["span_id"] == root_span_id_for_session(
            "cursor", session_id
        )
        assert roots["claude"]["context"]["trace_id"] != roots["cursor"]["context"]["trace_id"]
        assert roots["claude"]["context"]["span_id"] != roots["cursor"]["context"]["span_id"]

    def test_existing_root_ids_take_precedence_and_are_not_reemitted(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "session-with-legacy-root"
        sd = tmp_path / "traces" / "claude" / session_id
        root_path = otel_export.otel_state_path(sd)
        legacy_trace_id = 0x123456789ABCDEF0123456789ABCDEF0
        legacy_span_id = 0x123456789ABCDEF0
        assert legacy_trace_id != trace_id_for_session("claude", session_id)
        assert legacy_span_id != root_span_id_for_session("claude", session_id)
        assert otel_export._create_root_atomic(root_path, legacy_trace_id, legacy_span_id) == (
            (legacy_trace_id, legacy_span_id),
            True,
        )
        original_payload = root_path.read_text()

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id=session_id,
            platform="claude",
            cwd="/proj",
            turn=_turn(),
        )

        spans = exporter.exported_spans_as_dict()
        assert [span["name"] for span in spans] == ["invoke_agent"]
        turn_span = spans[0]
        assert turn_span["context"]["trace_id"] == legacy_trace_id
        assert turn_span["parent"]["span_id"] == legacy_span_id
        assert root_path.read_text() == original_payload

    def test_same_derived_root_race_does_not_reemit_session_span(
        self,
        tmp_path: Path,
        enabled_config: Config,
        wired_instance,
        exporter,
        monkeypatch: pytest.MonkeyPatch,
    ):
        session_id = "session-with-concurrent-derived-root"
        sd = tmp_path / "traces" / "claude" / session_id
        root_path = otel_export.otel_state_path(sd)
        expected = (
            trace_id_for_session("claude", session_id),
            root_span_id_for_session("claude", session_id),
        )
        real_atomic_create = otel_export._atomic_create

        def _competing_create(path: Path, payload: str) -> bool:
            if path == root_path:
                # Simulate another worker winning between our lock recovery
                # and root persistence with the same deterministic ids.
                assert real_atomic_create(path, payload) is True
                return False
            return real_atomic_create(path, payload)

        monkeypatch.setattr(otel_export, "_atomic_create", _competing_create)
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id=session_id,
            platform="claude",
            cwd="/proj",
            turn=_turn(),
        )

        spans = exporter.exported_spans_as_dict()
        assert [span["name"] for span in spans] == ["invoke_agent"]
        assert spans[0]["context"]["trace_id"] == expected[0]
        assert spans[0]["parent"]["span_id"] == expected[1]

    def test_llm_call_and_tool_call_nest_correctly(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "cursor" / "s1"
        turn = _turn(
            llm_calls=[_llm_call(tool_calls=[_tool_call()])],
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="cursor",
            cwd="/proj",
            turn=turn,
        )
        spans = exporter.exported_spans_as_dict()
        # root, turn, chat, tool
        assert len(spans) == 4
        root_span, turn_span, chat_span, tool_span = spans
        assert turn_span["name"] == "invoke_agent"
        assert chat_span["name"] == "chat claude-sonnet-5"
        assert tool_span["name"] == "tool: Bash"
        assert chat_span["context"]["span_id"] == chat_span_id("cursor", "s1", "call_1")
        assert tool_span["context"]["span_id"] == tool_span_id("cursor", "s1", "tu_1")
        assert chat_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert tool_span["parent"]["span_id"] == chat_span["context"]["span_id"]
        assert chat_span["attributes"]["gen_ai.usage.input_tokens"] == 100
        assert chat_span["attributes"]["gen_ai.usage.output_tokens"] == 50
        assert tool_span["attributes"]["gen_ai.tool.call.arguments"] == "ls"
        assert tool_span["attributes"]["gen_ai.conversation.id"] == "s1"

    def test_permission_request_is_a_point_in_time_span_under_the_turn(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        turn = _turn(
            permission_requests=[
                {
                    "ts": "2026-01-01T00:00:02.000Z",
                    "tool_name": "Bash",
                    "attributes": {"command": "rm -rf /"},
                }
            ]
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        spans = exporter.exported_spans_as_dict()
        pr_span = spans[-1]
        turn_span = spans[-2]
        assert pr_span["name"] == "permission_request: Bash"
        assert pr_span["start_time"] == pr_span["end_time"]
        assert pr_span["parent"]["span_id"] == turn_span["context"]["span_id"]
        assert pr_span["attributes"]["command"] == "rm -rf /"

    def test_subagent_nests_under_the_parent_turn_with_its_own_children(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        session_id = "s1"
        subagent_turn_seq = 7
        expected_subagent_span_id = turn_span_id("claude", session_id, subagent_turn_seq)
        sd = tmp_path / "traces" / "claude" / "s1"
        subagent = _turn(
            turn_id=str(subagent_turn_seq),
            turn_span_id=str(expected_subagent_span_id),
            llm_calls=[_llm_call(tool_calls=[_tool_call()])],
        )
        turn = _turn(subagents=[subagent])
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        spans = exporter.exported_spans_as_dict()
        # root, top turn, subagent turn, chat, tool
        assert len(spans) == 5
        top_turn_span = spans[1]
        subagent_span = spans[2]
        chat_span = spans[3]
        tool_span = spans[4]
        assert subagent_span["name"] == "invoke_agent"
        assert subagent_span["context"]["span_id"] == expected_subagent_span_id
        assert subagent_span["parent"]["span_id"] == top_turn_span["context"]["span_id"]
        assert chat_span["parent"]["span_id"] == subagent_span["context"]["span_id"]
        assert tool_span["parent"]["span_id"] == chat_span["context"]["span_id"]

    def test_calling_twice_with_same_turn_id_exports_only_once(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        turn = _turn()
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        first_count = len(exporter.exported_spans_as_dict())
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        assert len(exporter.exported_spans_as_dict()) == first_count

    def test_events_in_one_session_share_a_trace(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/p",
            turn=_turn(turn_id="turn_1"),
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/p",
            turn=_turn(turn_id="turn_2"),
        )
        spans = exporter.exported_spans_as_dict()
        trace_ids = {s["context"]["trace_id"] for s in spans}
        assert len(trace_ids) == 1

    def test_different_sessions_get_different_traces(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/p",
            turn=_turn(),
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s2",
            session_id="s2",
            platform="claude",
            cwd="/p",
            turn=_turn(),
        )
        spans = exporter.exported_spans_as_dict()
        assert spans[0]["context"]["trace_id"] != spans[-1]["context"]["trace_id"]


class TestExportTurnInnerFailureRecovery:
    """A turn's claim must only become permanent ("sent") once its whole
    subtree has actually been built and flushed — not the moment export is
    attempted. Otherwise a transient failure (root ownership never resolves,
    or the flush itself fails) would permanently suppress every future retry
    of that turn, silently losing it for good.
    """

    def test_root_ownership_failure_releases_claim_so_a_retry_can_succeed(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        turn = _turn()
        real_root_or_ownership = otel_export._root_or_ownership
        attempt = {"n": 0}

        def _fails_once(root_path):
            attempt["n"] += 1
            if attempt["n"] == 1:
                return None, None  # simulates _root_or_ownership timing out
            return real_root_or_ownership(root_path)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(otel_export, "_root_or_ownership", _fails_once)
            with pytest.raises(RuntimeError):
                otel_export._export_turn_inner(
                    config=enabled_config,
                    session_dir_=sd,
                    session_id="s1",
                    platform="claude",
                    cwd="/proj",
                    turn=turn,
                )
        assert exporter.exported_spans_as_dict() == []
        claim_path = otel_export._turn_claim_path(sd, turn["turn_id"])
        assert not claim_path.exists()

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        assert claim_path.read_text() == "sent"
        spans = exporter.exported_spans_as_dict()
        assert len(spans) == 2  # session root + turn span
        assert spans[-1]["name"] == "invoke_agent"

    def test_flush_failure_releases_claim_so_a_retry_can_succeed(
        self,
        tmp_path: Path,
        enabled_config: Config,
        wired_instance,
        exporter,
        monkeypatch: pytest.MonkeyPatch,
    ):
        sd = tmp_path / "traces" / "claude" / "s1"
        turn = _turn()
        real_force_flush = wired_instance.force_flush
        attempt = {"n": 0}

        def _flush_fails_once(*args, **kwargs):
            attempt["n"] += 1
            if attempt["n"] == 1:
                return False
            return real_force_flush(*args, **kwargs)

        monkeypatch.setattr(wired_instance, "force_flush", _flush_fails_once)

        with pytest.raises(RuntimeError):
            otel_export._export_turn_inner(
                config=enabled_config,
                session_dir_=sd,
                session_id="s1",
                platform="claude",
                cwd="/proj",
                turn=turn,
            )
        claim_path = otel_export._turn_claim_path(sd, turn["turn_id"])
        assert not claim_path.exists()
        spans_after_failure = len(exporter.exported_spans_as_dict())

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=sd,
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )
        assert claim_path.read_text() == "sent"
        assert len(exporter.exported_spans_as_dict()) > spans_after_failure


class TestGenAiAgentSemantics:
    """Logfire's Agents page matches on the OTel GenAI agent conventions, and
    its LLM views read the model off `gen_ai.request.model`. Hand-built spans
    get none of that for free the way a pydantic-ai agent does, so the
    vocabulary has to be spelled out here.
    """

    def test_turn_span_declares_itself_an_agent_invocation(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(),
        )

        [turn_span] = [
            span for span in exporter.exported_spans_as_dict() if span["name"] == "invoke_agent"
        ]
        assert turn_span["attributes"]["gen_ai.operation.name"] == "invoke_agent"
        # `_turn()` makes no model call, so there is no model to qualify with.
        assert turn_span["attributes"]["gen_ai.agent.name"] == "claude-code"

    def test_subagent_turn_is_an_agent_invocation_too(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        turn = _turn(subagents=[_turn(turn_id="turn_1.1")])

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "codex" / "s1",
            session_id="s1",
            platform="codex",
            cwd="/proj",
            turn=turn,
        )

        [subagent_span] = [
            span
            for span in exporter.exported_spans_as_dict()
            if span["attributes"].get("thirdeye.turn.id") == "turn_1.1"
        ]
        assert subagent_span["name"] == "invoke_agent"
        assert subagent_span["attributes"]["gen_ai.operation.name"] == "invoke_agent"
        # A platform whose CLI name needs no translating is used verbatim, and
        # this subagent makes no model call, so nothing qualifies it either.
        assert subagent_span["attributes"]["gen_ai.agent.name"] == "codex"

    def test_chat_span_names_the_requested_model_and_provider(self):
        attributes = otel_export._chat_attributes(
            _llm_call(model="claude-sonnet-5", provider="anthropic"),
            session_id="s1",
            platform="claude",
            cwd="/proj",
        )

        # `gen_ai.request.model` is the conditionally-required one the span
        # name is built from; `response.model` alone is merely Recommended and
        # leaves the LLM views with no model to group by.
        assert attributes["gen_ai.request.model"] == "claude-sonnet-5"
        assert attributes["gen_ai.response.model"] == "claude-sonnet-5"
        assert attributes["gen_ai.provider.name"] == "anthropic"
        # The superseded spelling, still what pydantic-ai emits alongside.
        assert attributes["gen_ai.system"] == "anthropic"

    def test_cursor_turn_uses_otel_gen_ai_agent_chat_and_tool_attributes(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        tool = _tool_call(
            name="shell",
            attributes={
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "shell",
                "gen_ai.tool.call.id": "cursor-call-1",
                "gen_ai.tool.call.arguments": {"command": "pytest"},
                "gen_ai.tool.call.result": {"exit_code": 0},
            },
        )
        call = _llm_call(provider="openai", model="gpt-5", tool_calls=[tool])
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / "s1",
            session_id="s1",
            platform="cursor",
            cwd="/proj",
            turn=_turn(llm_calls=[call]),
        )

        spans = {span["name"]: span for span in exporter.exported_spans_as_dict()}
        assert spans["invoke_agent"]["attributes"]["gen_ai.operation.name"] == "invoke_agent"
        assert spans["invoke_agent"]["attributes"]["gen_ai.agent.name"] == "cursor[gpt-5]"
        assert spans["chat gpt-5"]["attributes"]["gen_ai.operation.name"] == "chat"
        tool_attrs = spans["tool: shell"]["attributes"]
        assert tool_attrs["gen_ai.operation.name"] == "execute_tool"
        assert tool_attrs["gen_ai.tool.name"] == "shell"
        assert tool_attrs["gen_ai.tool.call.id"] == "cursor-call-1"
        assert not any(key.startswith("openinference") for key in tool_attrs)

    def test_turn_agent_name_is_qualified_by_the_model_it_ran_on(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """The Agents page groups on this attribute alone, so the model has to be in it."""
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(llm_calls=[_llm_call(model="claude-opus-4-5")]),
        )

        [turn_span] = [
            span for span in exporter.exported_spans_as_dict() if span["name"] == "invoke_agent"
        ]
        assert turn_span["attributes"]["gen_ai.agent.name"] == "claude-code[claude-opus-4-5]"

    def test_two_models_yield_two_agent_names_for_the_same_platform(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """The whole point: one CLI on two LLMs must not collapse into one agent."""
        for session_id, model in (("s1", "claude-opus-4-5"), ("s2", "claude-sonnet-5")):
            otel_export._export_turn_inner(
                config=enabled_config,
                session_dir_=tmp_path / "traces" / "claude" / session_id,
                session_id=session_id,
                platform="claude",
                cwd="/proj",
                turn=_turn(llm_calls=[_llm_call(model=model)]),
            )

        names = {
            span["attributes"]["gen_ai.agent.name"]
            for span in exporter.exported_spans_as_dict()
            if span["name"] == "invoke_agent"
        }
        assert names == {"claude-code[claude-opus-4-5]", "claude-code[claude-sonnet-5]"}

    def test_subagent_turn_is_named_after_its_own_model(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """A subagent on a different model is a different agent, not its parent's."""
        turn = _turn(
            llm_calls=[_llm_call(model="claude-opus-4-5")],
            subagents=[
                _turn(
                    turn_id="turn_1.1",
                    llm_calls=[_llm_call(call_id="call_2", model="claude-haiku-4-5")],
                )
            ],
        )

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )

        by_turn = {
            span["attributes"]["thirdeye.turn.id"]: span["attributes"]["gen_ai.agent.name"]
            for span in exporter.exported_spans_as_dict()
            if span["name"] == "invoke_agent"
        }
        assert by_turn["turn_1"] == "claude-code[claude-opus-4-5]"
        assert by_turn["turn_1.1"] == "claude-code[claude-haiku-4-5]"

    def test_a_sidecall_does_not_relabel_the_turn_it_sits_in(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """A small-model summary call inside a large-model turn is not the turn's model."""
        turn = _turn(
            llm_calls=[
                _llm_call(call_id="call_1", model="claude-haiku-4-5"),
                _llm_call(call_id="call_2", model="claude-opus-4-5"),
                _llm_call(call_id="call_3", model="claude-opus-4-5"),
            ]
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=turn,
        )

        [turn_span] = [
            span for span in exporter.exported_spans_as_dict() if span["name"] == "invoke_agent"
        ]
        assert turn_span["attributes"]["gen_ai.agent.name"] == "claude-code[claude-opus-4-5]"

    def test_evenly_split_turn_is_named_after_the_model_that_opened_it(self):
        """With no majority there is no better answer than the first call's model."""
        turn = _turn(
            llm_calls=[
                _llm_call(call_id="call_1", model="claude-opus-4-5"),
                _llm_call(call_id="call_2", model="claude-sonnet-5"),
            ]
        )
        assert otel_export._turn_model(turn) == "claude-opus-4-5"

    def test_modelless_turn_has_no_qualifier(self):
        assert otel_export._turn_model(_turn()) is None
        assert otel_export._turn_model(_turn(llm_calls=[_llm_call(model="")])) is None

    def test_hook_reconstructed_subagent_falls_back_to_its_attributes(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """A subagent invocation with no captured calls still knows its model.

        Cursor reconstructs one from a start/stop hook pair, so it records no
        individual calls -- but the payload names the model it dispatched, and
        that copy lands in the free-form attributes bag.
        """
        subagent = _turn(
            turn_id="turn_1.1",
            attributes={"cursor.subagent.model": "claude-sonnet-4"},
        )
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "cursor" / "s1",
            session_id="s1",
            platform="cursor",
            cwd="/proj",
            turn=_turn(llm_calls=[_llm_call(model="gpt-5")], subagents=[subagent]),
        )

        by_turn = {
            span["attributes"]["thirdeye.turn.id"]: span["attributes"]["gen_ai.agent.name"]
            for span in exporter.exported_spans_as_dict()
            if span["name"] == "invoke_agent"
        }
        assert by_turn["turn_1"] == "cursor[gpt-5]"
        assert by_turn["turn_1.1"] == "cursor[claude-sonnet-4]"

    def test_actual_calls_outrank_the_attribute_copy(self):
        """The attribute is what the dispatcher asked for; calls are what was spent."""
        turn = _turn(
            llm_calls=[_llm_call(model="claude-opus-4-5")],
            attributes={"cursor.subagent.model": "claude-sonnet-4"},
        )
        assert otel_export._turn_model(turn) == "claude-opus-4-5"

    def test_descendant_spans_keep_the_unqualified_agent_name(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """Only the turn span is qualified.

        A chat span exported live cannot know what the rest of its turn will
        call, so qualifying descendants would name the same turn's spans
        differently depending on which export path emitted them.
        """
        call = _llm_call(model="claude-opus-4-5", tool_calls=[_tool_call()])
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(llm_calls=[call]),
        )

        spans = {span["name"]: span for span in exporter.exported_spans_as_dict()}
        assert spans["chat claude-opus-4-5"]["attributes"]["gen_ai.agent.name"] == "claude-code"
        assert spans["tool: Bash"]["attributes"]["gen_ai.agent.name"] == "claude-code"

    def test_chat_span_is_attributed_to_the_agent_that_made_the_call(self):
        attributes = otel_export._chat_attributes(
            _llm_call(),
            session_id="s1",
            platform="claude",
            cwd="/proj",
        )

        assert attributes["gen_ai.agent.name"] == "claude-code"

    def test_modelless_chat_call_omits_the_model_attributes(self):
        attributes = otel_export._chat_attributes(
            _llm_call(model=""),
            session_id="s1",
            platform="claude",
            cwd="/proj",
        )

        assert "gen_ai.request.model" not in attributes
        assert "gen_ai.response.model" not in attributes


class TestRepoAttribution:
    """`thirdeye.cwd` says which directory a session ran in; `thirdeye.repo`
    says which project that was, so sessions group by codebase rather than by
    whichever subdirectory the agent happened to be started from.
    """

    def test_repo_root_is_named_by_its_directory(self, tmp_path: Path):
        repo = tmp_path / "my-project"
        (repo / ".git").mkdir(parents=True)

        assert otel_export._repo_name(str(repo)) == "my-project"

    def test_subdirectory_resolves_to_the_repo_root(self, tmp_path: Path):
        repo = tmp_path / "my-project"
        (repo / ".git").mkdir(parents=True)
        deep = repo / "src" / "thirdeye"
        deep.mkdir(parents=True)

        assert otel_export._repo_name(str(deep)) == "my-project"

    def test_worktree_dot_git_file_still_counts(self, tmp_path: Path):
        """A worktree or submodule has `.git` as a file, not a directory."""
        repo = tmp_path / "linked-worktree"
        repo.mkdir()
        (repo / ".git").write_text("gitdir: /elsewhere/.git/worktrees/x\n")

        assert otel_export._repo_name(str(repo)) == "linked-worktree"

    def test_directory_outside_any_repo_has_no_repo(self, tmp_path: Path):
        loose = tmp_path / "not-a-repo"
        loose.mkdir()

        assert otel_export._repo_name(str(loose)) is None

    def test_missing_or_empty_cwd_is_not_an_error(self, tmp_path: Path):
        """Export can run long after the session's directory is gone."""
        assert otel_export._repo_name("") is None
        assert otel_export._repo_name(str(tmp_path / "deleted-since")) is None

    def test_chat_and_tool_spans_carry_the_repo(self, tmp_path: Path):
        repo = tmp_path / "thirdeye"
        (repo / ".git").mkdir(parents=True)

        attributes = otel_export._chat_attributes(
            _llm_call(), session_id="s1", platform="claude", cwd=str(repo)
        )

        assert attributes["thirdeye.repo"] == "thirdeye"
        assert attributes["thirdeye.cwd"] == str(repo)

    def test_span_outside_a_repo_omits_the_attribute_entirely(self, tmp_path: Path):
        loose = tmp_path / "scratch"
        loose.mkdir()

        attributes = otel_export._chat_attributes(
            _llm_call(), session_id="s1", platform="claude", cwd=str(loose)
        )

        assert "thirdeye.repo" not in attributes
        assert attributes["thirdeye.cwd"] == str(loose)

    def test_turn_and_permission_spans_carry_the_repo_too(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        repo = tmp_path / "some-repo"
        (repo / ".git").mkdir(parents=True)
        turn = _turn(
            permission_requests=[
                {
                    "ts": "2026-01-01T00:00:03.000Z",
                    "tool_name": "Bash",
                    "attributes": {"decision": "allow"},
                }
            ]
        )

        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd=str(repo),
            turn=turn,
        )

        exported = {span["name"]: span for span in exporter.exported_spans_as_dict()}
        assert exported["invoke_agent"]["attributes"]["thirdeye.repo"] == "some-repo"
        assert exported["permission_request: Bash"]["attributes"]["thirdeye.repo"] == "some-repo"


class TestSessionRootAttributes:
    """The session root is the span a whole session is read at, so the
    vocabulary that identifies one has to be on it — it has no parent to
    inherit any of it from.

    Test names here deliberately avoid the word "session": pytest builds
    `tmp_path` from the test name, and the fixture's Logfire instance runs
    default scrubbing (unlike `_get_instance`, which turns scrubbing off),
    so the word would be redacted back out of
    `thirdeye.cwd`.
    """

    def _export_root(self, tmp_path: Path, enabled_config: Config, exporter) -> dict[str, Any]:
        repo = tmp_path / "some-project"
        (repo / ".git").mkdir(parents=True)
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd=str(repo),
            turn=_turn(),
        )
        [root] = [s for s in exporter.exported_spans_as_dict() if s["name"] == "session"]
        return {"root": root, "cwd": str(repo)}

    def test_root_span_names_the_agent_and_project(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        exported = self._export_root(tmp_path, enabled_config, exporter)
        attributes = exported["root"]["attributes"]

        assert attributes["gen_ai.agent.name"] == "claude-code"
        assert attributes["thirdeye.repo"] == "some-project"
        assert attributes["gen_ai.conversation.id"] == "s1"
        assert attributes["thirdeye.platform"] == "claude"
        assert attributes["thirdeye.cwd"] == exported["cwd"]

    def test_root_span_shares_the_common_vocabulary(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        """The root drifted from the rest once already: `thirdeye.repo` landed
        on chat, tool and turn spans but not here. Pinning the two together is
        what stops the next attribute added to the vocabulary from missing it.
        """
        exported = self._export_root(tmp_path, enabled_config, exporter)
        # `logfire.*` keys are the SDK's own and are not part of the vocabulary.
        actual = {
            k: v for k, v in exported["root"]["attributes"].items() if not k.startswith("logfire.")
        }

        assert actual == otel_export._flatten_attrs(
            otel_export._identity_attributes(
                session_id="s1", platform="claude", cwd=exported["cwd"]
            )
        )


class TestProviderAttribution:
    """A chat span learns its provider from the call it describes. Every other
    span has no call to read, so it derives one from the platform — otherwise
    the session and turn levels say which agent ran but not who served it.
    """

    def test_root_and_turn_spans_derive_the_provider_from_the_platform(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "claude" / "s1",
            session_id="s1",
            platform="claude",
            cwd="/proj",
            turn=_turn(),
        )

        exported = {s["name"]: s for s in exporter.exported_spans_as_dict()}
        assert exported["session"]["attributes"]["gen_ai.provider.name"] == "anthropic"
        assert exported["invoke_agent"]["attributes"]["gen_ai.provider.name"] == "anthropic"

    def test_codex_derives_its_own_provider(
        self, tmp_path: Path, enabled_config: Config, wired_instance, exporter
    ):
        otel_export._export_turn_inner(
            config=enabled_config,
            session_dir_=tmp_path / "traces" / "codex" / "s1",
            session_id="s1",
            platform="codex",
            cwd="/proj",
            turn=_turn(),
        )

        exported = {s["name"]: s for s in exporter.exported_spans_as_dict()}
        assert exported["session"]["attributes"]["gen_ai.provider.name"] == "openai"
        assert exported["invoke_agent"]["attributes"]["gen_ai.provider.name"] == "openai"

    def test_tool_spans_carry_the_provider_too(self):
        attributes = otel_export._tool_attributes(
            {"command": "ls"}, session_id="s1", platform="claude", cwd="/proj"
        )

        assert attributes["gen_ai.provider.name"] == "anthropic"

    def test_the_calls_own_provider_wins_over_the_platform_default(self):
        """The platform is only a fallback. A call that reports its own
        provider is authoritative — a Claude Code session served through a
        different provider must not be relabelled as Anthropic."""
        attributes = otel_export._chat_attributes(
            _llm_call(provider="bedrock"),
            session_id="s1",
            platform="claude",
            cwd="/proj",
        )

        assert attributes["gen_ai.provider.name"] == "bedrock"

    def test_unknown_platform_omits_the_provider_rather_than_guessing(self):
        attributes = otel_export._tool_attributes(
            {"command": "ls"}, session_id="s1", platform="some-new-cli", cwd="/proj"
        )

        assert "gen_ai.provider.name" not in attributes

    def test_projected_tool_payload_is_moved_not_copied(self):
        """The GenAI projection must not ship the same body twice.

        `command`/`output` are projected onto `gen_ai.tool.call.*`; leaving the
        source key on the span doubles every tool span's wire size.
        """
        attributes = otel_export._tool_attributes(
            {"command": "ls -la", "output": "README.md", "exit_code": 0},
            session_id="s1",
            platform="claude",
            cwd="/proj",
        )

        assert attributes["gen_ai.tool.call.arguments"] == "ls -la"
        assert attributes["gen_ai.tool.call.result"] == "README.md"
        assert "command" not in attributes
        assert "output" not in attributes
        # Unprojected raw fields still ride along for local fidelity.
        assert attributes["exit_code"] == 0

    def test_adapter_supplied_tool_payload_keeps_its_raw_fields(self):
        """Nothing is consumed when the adapter already set the semantic keys,
        so the raw payload is left exactly as the adapter built it."""
        attributes = otel_export._tool_attributes(
            {"gen_ai.tool.call.arguments": "already-set", "command": "ls"},
            session_id="s1",
            platform="claude",
            cwd="/proj",
        )

        assert attributes["gen_ai.tool.call.arguments"] == "already-set"
        assert attributes["command"] == "ls"


@pytest.mark.parametrize("platform", ["claude", "codex", "cursor"])
@pytest.mark.parametrize("job_kind", ["turn", "spans", "subagent_turn"])
def test_captured_env_survives_job_boundary(
    platform, job_kind, enabled_config, wired_instance, exporter, monkeypatch, tmp_path
):
    from dataclasses import replace

    from thirdeye.otel_worker import main

    config = replace(enabled_config, capture_env_patterns=("WB_*", "BUILD_LABEL"))
    monkeypatch.setenv("WB_PLAN", "Plan with spaces,=Unicode-é")
    monkeypatch.setenv("BUILD_LABEL", "Release A")
    monkeypatch.delenv("OTEL_RESOURCE_ATTRIBUTES", raising=False)
    jobs = []
    monkeypatch.setattr(otel_export, "_spawn", jobs.append)
    monkeypatch.setattr(Config, "load", lambda: config)
    for sid, task in [("session-a", "task-a"), ("session-b", "task-b")]:
        monkeypatch.setenv("WB_TASK", task)
        args = (config, tmp_path / sid, sid, platform, "/repo")
        turn = _turn(llm_calls=[_llm_call(tool_calls=[_tool_call()])])
        if job_kind == "turn":
            otel_export.export_turn(*args, turn)
        elif job_kind == "subagent_turn":
            otel_export.export_subagent_turn(*args, turn, parent_span_id="123")
        else:
            otel_export.export_spans(
                *args,
                123,
                [
                    {
                        "name": "chat",
                        "kind": "chat",
                        "span_id": 456,
                        "parent_span_id": 789,
                        "start_ts": turn["start_ts"],
                        "end_ts": turn["end_ts"],
                        "attributes": {"gen_ai.conversation.id": sid},
                    }
                ],
            )
    monkeypatch.setenv("WB_TASK", "wrong-worker-context")
    for job in reversed(jobs):
        main([str(job)])
    spans = exporter.exported_spans
    assert spans
    for span in spans:
        attrs = span.attributes
        assert attrs["wb.plan"] == "Plan with spaces,=Unicode-é"
        assert attrs["build.label"] == "Release A"
        if span.name == "session":
            assert set(attrs["logfire.tags"]) == {
                "Release A",
                "Plan with spaces,=Unicode-é",
                attrs["wb.task"],
            }
        else:
            assert "logfire.tags" not in attrs
        assert (
            attrs["wb.task"]
            == {"session-a": "task-a", "session-b": "task-b"}[attrs["gen_ai.conversation.id"]]
        )


class TestShapeCapturedEnv:
    def test_uniform_dotted_transform_for_every_name(self):
        out = otel_export.shape_captured_env(
            {"WB_PLAN": "p", "WB_STEP": "test#1", "BUILD_LABEL": "Release A"}
        )
        assert out["wb.plan"] == "p"
        assert out["wb.step"] == "test#1"
        assert out["build.label"] == "Release A"

    def test_nonempty_values_become_deduped_session_tags(self):
        out = otel_export.shape_captured_env({"A_X": "same", "B_Y": "same", "C_Z": ""})
        assert out["logfire.tags"] == ["same"]

    def test_empty_input_yields_empty_dict(self):
        assert otel_export.shape_captured_env({}) == {}


class TestExplicitCapturedEnv:
    """A caller whose own environment is unreliable passes the raw dict in."""

    def test_export_turn_shapes_and_forwards_supplied_env(
        self, enabled_config, monkeypatch, tmp_path
    ):
        monkeypatch.delenv("WB_PLAN", raising=False)
        jobs: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", jobs.append)

        otel_export.export_turn(
            enabled_config,
            tmp_path,
            "s1",
            "codex",
            "/repo",
            _turn(),
            captured_env={"WB_PLAN": "auth", "WB_STEP": "test#1"},
        )

        attrs = json.loads(jobs[0].read_text())["captured_attributes"]
        assert attrs["wb.plan"] == "auth"
        assert attrs["wb.step"] == "test#1"
        assert set(attrs["logfire.tags"]) == {"auth", "test#1"}

    def test_supplied_empty_env_overrides_os_environ(self, enabled_config, monkeypatch, tmp_path):
        from dataclasses import replace

        config = replace(enabled_config, capture_env_patterns=("WB_*",))
        monkeypatch.setenv("WB_PLAN", "from-os-environ")
        jobs: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", jobs.append)

        otel_export.export_turn(config, tmp_path, "s1", "codex", "/repo", _turn(), captured_env={})

        assert json.loads(jobs[0].read_text())["captured_attributes"] == {}

    def test_omitted_env_is_read_from_os_environ(self, enabled_config, monkeypatch, tmp_path):
        from dataclasses import replace

        config = replace(enabled_config, capture_env_patterns=("WB_*",))
        monkeypatch.setenv("WB_PLAN", "from-os-environ")
        jobs: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", jobs.append)

        otel_export.export_turn(config, tmp_path, "s1", "claude", "/repo", _turn())

        attrs = json.loads(jobs[0].read_text())["captured_attributes"]
        assert attrs["wb.plan"] == "from-os-environ"


class TestBoundedSyncWorkerDrain:
    @pytest.mark.parametrize("truthy", ["1", "true", "yes", "TRUE", " Yes "])
    def test_terminal_exports_use_spawn_and_wait_with_drain_when_sync_enabled(
        self,
        tmp_path: Path,
        enabled_config: Config,
        monkeypatch: pytest.MonkeyPatch,
        truthy: str,
    ):
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC", truthy)
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "1500")
        wait_calls: list[tuple[list[str], float]] = []
        detached_calls: list[list[str]] = []

        def fake_wait(argv, **kwargs):
            wait_calls.append((argv, kwargs["timeout_s"]))
            return True

        monkeypatch.setattr(otel_export.proc, "spawn_and_wait", fake_wait)
        monkeypatch.setattr(
            otel_export.proc, "spawn_detached", lambda argv, **kw: detached_calls.append(argv)
        )

        sd = tmp_path / "traces" / "claude" / "s1"
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())
        otel_export.export_subagent_turn(
            enabled_config, sd, "s1", "claude", "/proj", _turn(turn_id="sub1"), parent_span_id="99"
        )
        assert (
            otel_export.export_session_accounting(
                enabled_config,
                sd,
                "s1",
                "copilot",
                "/proj",
                {
                    "accounting_id": "a1",
                    "usage": {"input_tokens": 1},
                    "attribution_status": "attributed",
                },
            )
            is True
        )
        assert (
            otel_export.export_turn_accounting(
                enabled_config,
                sd,
                "s1",
                "copilot",
                "/proj",
                "t1",
                {
                    "accounting_id": "a2",
                    "usage": {"input_tokens": 2},
                    "attribution_status": "attributed",
                },
            )
            is True
        )

        assert detached_calls == []
        assert len(wait_calls) == 4
        for argv, timeout_s in wait_calls:
            assert argv[:3] == [otel_export.sys.executable, "-m", "thirdeye.otel_worker"]
            assert argv[4:] == ["--drain"]
            assert timeout_s == pytest.approx(1.5)

    def test_mid_turn_export_spans_stays_detached_even_in_sync_mode(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC", "1")
        wait_calls = []
        detached_calls = []
        monkeypatch.setattr(
            otel_export.proc, "spawn_and_wait", lambda *a, **kw: wait_calls.append(a) or True
        )
        monkeypatch.setattr(
            otel_export.proc, "spawn_detached", lambda argv, **kw: detached_calls.append(argv)
        )

        assert (
            otel_export.export_spans(
                enabled_config,
                tmp_path / "traces" / "claude" / "s1",
                "s1",
                "claude",
                "/proj",
                123,
                [
                    {
                        "name": "chat",
                        "span_id": 456,
                        "parent_span_id": 789,
                        "start_ts": "2026-01-01T00:00:00.000Z",
                        "end_ts": "2026-01-01T00:00:01.000Z",
                        "attributes": {},
                    }
                ],
            )
            is True
        )

        assert wait_calls == []
        assert len(detached_calls) == 1
        assert "--drain" not in detached_calls[0]

    def test_default_sync_timeout_is_3000ms_and_invalid_values_fall_back(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC", "1")
        seen_timeouts: list[float] = []
        monkeypatch.setattr(
            otel_export.proc,
            "spawn_and_wait",
            lambda argv, **kw: seen_timeouts.append(kw["timeout_s"]) or True,
        )

        sd = tmp_path / "traces" / "claude" / "s1"
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "not-a-number")
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "-5")
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())

        assert seen_timeouts == [pytest.approx(3.0), pytest.approx(3.0), pytest.approx(3.0)]

    def test_sync_errors_and_timeouts_fail_open_log_and_never_write_stdout(
        self,
        tmp_path: Path,
        enabled_config: Config,
        monkeypatch: pytest.MonkeyPatch,
        capfd: pytest.CaptureFixture[str],
    ):
        from thirdeye.paths import usage_log_path

        monkeypatch.setenv("THIRDEYE_OTEL_SYNC", "1")
        sd = tmp_path / "traces" / "claude" / "s1"

        monkeypatch.setattr(otel_export.proc, "spawn_and_wait", lambda *a, **kw: False)
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())

        def _boom(*a, **kw):
            raise OSError("spawn failed")

        monkeypatch.setattr(otel_export.proc, "spawn_and_wait", _boom)
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())

        monkeypatch.setattr(
            otel_export, "_sync_mode_enabled", lambda: (_ for _ in ()).throw(RuntimeError("bad"))
        )
        otel_export.export_turn(enabled_config, sd, "s1", "claude", "/proj", _turn())

        captured = capfd.readouterr()
        assert captured.out == ""
        entries = [
            json.loads(line)
            for line in usage_log_path(enabled_config.root).read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(entries) == 3
        assert all(entry["phase"] == "logfire_turn_export_spawn" for entry in entries)

    def test_sync_timeout_is_capped_at_300_seconds(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "999999999")
        assert otel_export._sync_timeout_s() == pytest.approx(300.0)

    def test_spawn_terminal_logs_clean_failure_message(
        self, tmp_path: Path, enabled_config: Config, monkeypatch: pytest.MonkeyPatch
    ):
        from thirdeye.paths import usage_log_path

        monkeypatch.setenv("THIRDEYE_OTEL_SYNC", "1")
        monkeypatch.setattr(otel_export.proc, "spawn_and_wait", lambda *a, **kw: False)
        job_path = otel_export._write_job(enabled_config.root, {"kind": "turn"})

        otel_export._spawn_terminal(
            job_path,
            config=enabled_config,
            phase="logfire_turn_export_spawn",
            platform="claude",
            session_id="s1",
        )

        entries = [
            json.loads(line)
            for line in usage_log_path(enabled_config.root).read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(entries) == 1
        assert "sync worker drain did not finish cleanly within" in entries[0]["message"]


class TestAtomicJobWrites:
    def test_write_job_publishes_via_temp_replace_without_leftovers(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from thirdeye.paths import otel_jobs_dir

        replaces: list[tuple[Path, Path]] = []
        real_replace = otel_export.fsops.replace

        def _spy_replace(src, dst):
            replaces.append((Path(src), Path(dst)))
            return real_replace(src, dst)

        monkeypatch.setattr(otel_export.fsops, "replace", _spy_replace)
        job_path = otel_export._write_job(tmp_path, {"kind": "turn", "session_id": "s1"})

        assert job_path.is_file()
        assert len(replaces) == 1
        assert replaces[0][0].name.startswith(f".{job_path.name}.")
        assert replaces[0][0].name.endswith(".tmp")
        assert replaces[0][1] == job_path
        assert list(otel_jobs_dir(tmp_path).glob("*.tmp")) == []
        assert b"\r" not in job_path.read_bytes()
        assert json.loads(job_path.read_text(encoding="utf-8"))["session_id"] == "s1"

    def test_write_accounting_job_uses_hardlink_and_falls_back_on_oserror(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ):
        from thirdeye.paths import otel_jobs_dir

        payload = {"job_id": "acct-link-1", "kind": "session_accounting", "usage": {}}
        first = otel_export._write_accounting_job(tmp_path, payload)
        assert first.is_file()
        assert list(otel_jobs_dir(tmp_path).glob("*.tmp")) == []

        # Second write for same job_id hits FileExistsError on os.link and is a no-op.
        second = otel_export._write_accounting_job(tmp_path, {**payload, "attempt": 99})
        assert second == first
        assert json.loads(first.read_text(encoding="utf-8"))["attempt"] == 0
        assert list(otel_jobs_dir(tmp_path).glob("*.tmp")) == []

        # Non-FileExistsError OSError falls back to _atomic_create.
        monkeypatch.setattr(
            otel_export.os,
            "link",
            lambda _src, _dst: (_ for _ in ()).throw(OSError("cross-device or unsupported")),
        )
        fallback = otel_export._write_accounting_job(
            tmp_path, {"job_id": "acct-fallback-2", "kind": "session_accounting", "usage": {}}
        )
        assert fallback.is_file()
        assert list(otel_jobs_dir(tmp_path).glob("*.tmp")) == []
        assert json.loads(fallback.read_text(encoding="utf-8"))["job_id"] == "acct-fallback-2"
