from __future__ import annotations

import json
from pathlib import Path

import pytest

from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.antigravity.tracing import build_turn, termination_to_status
from thirdeye.store import Store


@pytest.mark.parametrize(
    ("reason", "error", "expected"),
    [
        ("NO_TOOL_CALL", None, "completed"),
        ("TERMINAL_STEP_TYPE", None, "completed"),
        ("INJECTED_RESPONSE", None, "completed"),
        ("USER_CANCELED", None, "interrupted"),
        ("ERROR", "boom", "errored"),
        ("MAX_INVOCATIONS", None, "errored"),
        ("MAX_FORCED_INVOCATIONS", None, "errored"),
        ("MAX_TOKEN_BUDGET_EXCEEDED", None, "errored"),
        ("TERMINAL_CUSTOM_HOOK", None, "errored"),
        ("", "unexpected error", "errored"),
        ("", None, "completed"),
    ],
)
def test_termination_to_status(reason: str, error: str | None, expected: str) -> None:
    assert termination_to_status(reason, error) == expected


@pytest.mark.parametrize(
    ("raw_model", "expected_model", "expected_effort"),
    [
        ("gemini-4-neon-high", "gemini-4-neon", "high"),
        ("gemini-4-neon-xhigh", "gemini-4-neon", "xhigh"),
        ("gemini-4-hydrogen-high", "gemini-4-hydrogen", "high"),
        ("gemini-4-carbon-high", "gemini-4-carbon", "high"),
        ("gemini-3.1-pro-low", "gemini-3.1-pro", "low"),
        ("gemini-3-flash-minimal", "gemini-3-flash", "minimal"),
        ("gpt-oss-120b-medium", "gpt-oss-120b", "medium"),
        ("claude-opus-4-6-thinking-high", "claude-opus-4-6-thinking", "high"),
        ("GEMINI-4-NEON-HIGH", "GEMINI-4-NEON", "high"),
        ("claude-opus-4-6-thinking", "claude-opus-4-6-thinking", None),
        ("claude-opus-4-8-fast", "claude-opus-4-8-fast", None),
        ("gemini-2.5-pro", "gemini-2.5-pro", None),
        ("mistral-medium", "mistral-medium", None),
        ("mistralai/mistral-medium", "mistralai/mistral-medium", None),
        ("qwen3-max", "qwen3-max", None),
        ("sakana/fugu-max", "sakana/fugu-max", None),
        ("-high", "-high", None),
        ("", "", None),
    ],
)
def test_split_model_reasoning_effort(
    raw_model: str, expected_model: str, expected_effort: str | None
) -> None:
    from thirdeye.platforms.antigravity.transcript import split_model_reasoning_effort

    assert split_model_reasoning_effort(raw_model) == (expected_model, expected_effort)


def test_build_turn_joins_parallel_tools_errors_and_messages(tmp_path: Path) -> None:
    cfg = Config.load()
    store = Store(cfg)
    sid = "conv-trace"
    cwd = str(tmp_path)

    turn_seq = store.append_event(
        session_id=sid,
        platform="antigravity",
        cwd=cwd,
        t="user_message",
        data={"prompt": "Check tests"},
    )
    assert turn_seq is not None
    store.append_event(
        session_id=sid,
        platform="antigravity",
        cwd=cwd,
        t="tool_result",
        data={
            "tool_name": "read_file",
            "tool_use_id": "call_read_1",
            "tool_input": {"Path": "/repo/app.py"},
            "step_idx": 2,
        },
    )
    store.append_event(
        session_id=sid,
        platform="antigravity",
        cwd=cwd,
        t="tool_result",
        data={
            "tool_name": "run_command",
            "tool_use_id": "call_cmd_2",
            "tool_input": {"CommandLine": "pytest"},
            "step_idx": 3,
            "error": "exit status 1",
        },
    )
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    steps = [
        {
            "step_index": 0,
            "source": "USER_EXPLICIT",
            "type": "USER_INPUT",
            "status": "DONE",
            "created_at": "2026-12-07T22:24:42Z",
            "content": "<USER_REQUEST>\nCheck tests\n</USER_REQUEST>",
        },
        {
            "step_index": 1,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-07T22:24:43Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 500,
            "cache_read_tokens": 100,
            "output_tokens": 80,
            "thinking": "Let me read the file and run pytest.",
            "tool_calls": [
                {"name": "read_file", "args": {"Path": "/repo/app.py"}},
                {"name": "run_command", "args": {"CommandLine": "pytest"}},
            ],
        },
        {
            "step_index": 2,
            "source": "MODEL",
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-07T22:24:44Z",
            "content": "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:45Z\nprint('ok')",
        },
        {
            "step_index": 3,
            "source": "MODEL",
            "type": "GENERIC",
            "status": "ERROR",
            "created_at": "2026-12-07T22:24:44Z",
            "content": "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:46Z\nFAILED test_x",
        },
        {
            "step_index": 4,
            "source": "MODEL",
            "type": "PLANNER_RESPONSE",
            "status": "DONE",
            "created_at": "2026-12-07T22:24:47Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 150,
            "cache_read_tokens": 600,
            "output_tokens": 30,
            "content": "test_x failed.",
        },
    ]
    full.write_text("\n".join(json.dumps(s) for s in steps) + "\n", encoding="utf-8")

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:48.000Z",
        prompt="Check tests",
        transcript_path=str(tmp_path / "transcript.jsonl"),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
    )

    assert turn["input_message"] == "Check tests"
    assert turn["output_message"] == "test_x failed."
    assert len(turn["llm_calls"]) == 2

    call0, call1 = turn["llm_calls"]
    assert call0["provider"] == "google"
    assert call0["model"] == "gemini-2.5-pro"
    assert call0["usage"] == {
        "input_tokens": 600,
        "output_tokens": 80,
        "cache_read_input_tokens": 100,
    }
    assert call0["output_messages"][0]["parts"][0] == {
        "type": "reasoning",
        "content": "Let me read the file and run pytest.",
    }
    assert [tc["tool_call_id"] for tc in call0["tool_calls"]] == ["call_read_1", "call_cmd_2"]
    assert call0["tool_calls"][0]["attributes"]["gen_ai.tool.call.result"] == "print('ok')"
    assert "error" not in call0["tool_calls"][0]
    assert call0["tool_calls"][1]["error"] == "exit status 1"

    assert call1["input_messages"][0]["role"] == "tool"
    assert [p["id"] for p in call1["input_messages"][0]["parts"]] == ["call_read_1", "call_cmd_2"]
    assert turn["usage"] == {
        "input_tokens": 1350,
        "output_tokens": 110,
        "cache_read_input_tokens": 700,
    }


def test_build_turn_compact_fallback_without_post_tool_hooks(tmp_path: Path) -> None:
    cfg = Config.load()
    store = Store(cfg)
    sid = "conv-compact"
    cwd = str(tmp_path)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={}
    )
    assert turn_seq is not None
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    compact = tmp_path / "transcript.jsonl"
    compact.write_text(
        "\n".join(
            json.dumps(s)
            for s in [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:24:42Z",
                    "content": "run",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:43Z",
                    "model": "gemini-2.5-flash",
                    "input_tokens": 100,
                    "output_tokens": 20,
                    "tool_calls": [
                        {
                            "name": "run_command",
                            "args": {"CommandLine": '"ls"', "WaitMsBeforeAsync": "5000"},
                        }
                    ],
                },
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "status": "DONE",
                    "created_at": "2026-12-07T22:24:44Z",
                    "content": "Created At: 2026-12-07T22:24:44Z\nCompleted At: 2026-12-07T22:24:45Z\nok",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:46.000Z",
        prompt="",
        transcript_path=str(compact),
    )
    assert turn["input_message"] == "run"
    tc = turn["llm_calls"][0]["tool_calls"][0]
    assert tc["tool_call_id"] == "conv-compact:step:2"
    assert tc["attributes"]["gen_ai.tool.call.arguments"] == {
        "CommandLine": "ls",
        "WaitMsBeforeAsync": 5000,
    }


def test_build_turn_exports_otel_spans_with_google_provider_and_cost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logfire = pytest.importorskip("logfire")
    from logfire.testing import TestExporter
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from thirdeye import otel_export
    from thirdeye.config import LogfireSettings

    exporter = TestExporter()
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None
    otel_export._state["id_generator"] = None
    instance = logfire.configure(
        send_to_logfire=False,
        console=False,
        additional_span_processors=[SimpleSpanProcessor(exporter)],
        advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
    )
    monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-otel"
    cwd = str(tmp_path)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    full.write_text(
        "\n".join(
            json.dumps(s)
            for s in [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:24:42Z",
                    "content": "<USER_REQUEST>\nhi\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:43Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 500,
                    "cache_read_tokens": 1500,
                    "output_tokens": 100,
                    "content": "hello!",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:44.000Z",
        prompt="hi",
        transcript_path=str(tmp_path / "transcript.jsonl"),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
    )
    try:
        otel_export._export_turn_inner(
            config=cfg,
            session_dir_=sd,
            session_id=sid,
            platform="antigravity",
            cwd=cwd,
            turn=turn,
        )
    finally:
        otel_export._state["attempted"] = False
        otel_export._state["instance"] = None
        otel_export._state["id_generator"] = None

    chat_spans = [
        s
        for s in exporter.exported_spans
        if s.attributes.get("gen_ai.operation.name") == "chat"
        and s.attributes.get("logfire.span_type") != "pending_span"
    ]
    assert len(chat_spans) == 1
    attrs = chat_spans[0].attributes
    assert attrs["gen_ai.provider.name"] == "google"
    assert attrs["gen_ai.response.model"] == "gemini-2.5-pro"
    assert attrs["gen_ai.usage.input_tokens"] == 2000
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 1500
    assert attrs["gen_ai.usage.output_tokens"] == 100
    assert attrs["operation.cost"] > 0


def test_build_turn_and_live_chat_price_effort_suffixed_antigravity_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logfire = pytest.importorskip("logfire")
    genai_prices = pytest.importorskip("genai_prices")
    from genai_prices.types import Usage
    from logfire.testing import TestExporter
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from thirdeye import otel_export
    from thirdeye.config import LogfireSettings

    exporter = TestExporter()
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None
    otel_export._state["id_generator"] = None
    instance = logfire.configure(
        send_to_logfire=False,
        console=False,
        additional_span_processors=[SimpleSpanProcessor(exporter)],
        advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
    )
    monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-effort-otel"
    cwd = str(tmp_path)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    full.write_text(
        "\n".join(
            json.dumps(s)
            for s in [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:24:42Z",
                    "content": "<USER_REQUEST>\nhi\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:43Z",
                    "model": "gemini-4-neon-high",
                    "input_tokens": 500,
                    "cache_read_tokens": 1500,
                    "output_tokens": 100,
                    "content": "hello!",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:44.000Z",
        prompt="hi",
        transcript_path=str(tmp_path / "transcript.jsonl"),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
    )

    expected = genai_prices.calc_price(
        Usage(input_tokens=2000, output_tokens=100, cache_read_tokens=1500),
        model_ref="gemini-4-neon",
        provider_id="google",
    )
    expected_cost = float(expected.total_price)
    assert expected_cost > 0

    assert turn["llm_calls"][0]["model"] == "gemini-4-neon"
    assert turn["llm_calls"][0]["attributes"]["thirdeye.reasoning_effort"] == "high"
    assert turn["attributes"]["thirdeye.reasoning_effort"] == "high"

    live_attrs = otel_export._chat_attributes(
        turn["llm_calls"][0],
        session_id=sid,
        platform="antigravity",
        cwd=cwd,
        turn_id=turn_seq,
        turn_span_id=turn["turn_span_id"],
    )
    assert live_attrs["gen_ai.request.model"] == "gemini-4-neon"
    assert live_attrs["gen_ai.response.model"] == "gemini-4-neon"
    assert live_attrs["thirdeye.reasoning_effort"] == "high"
    assert live_attrs["operation.cost"] == pytest.approx(expected_cost)

    try:
        otel_export._export_turn_inner(
            config=cfg,
            session_dir_=sd,
            session_id=sid,
            platform="antigravity",
            cwd=cwd,
            turn=turn,
        )
    finally:
        otel_export._state["attempted"] = False
        otel_export._state["instance"] = None
        otel_export._state["id_generator"] = None

    chat_spans = [
        s
        for s in exporter.exported_spans
        if s.attributes.get("gen_ai.operation.name") == "chat"
        and s.attributes.get("logfire.span_type") != "pending_span"
    ]
    assert len(chat_spans) == 1
    assert chat_spans[0].name == "chat gemini-4-neon"
    attrs = chat_spans[0].attributes
    assert attrs["gen_ai.provider.name"] == "google"
    assert attrs["gen_ai.request.model"] == "gemini-4-neon"
    assert attrs["gen_ai.response.model"] == "gemini-4-neon"
    assert attrs["thirdeye.reasoning_effort"] == "high"
    assert attrs["gen_ai.usage.input_tokens"] == 2000
    assert attrs["gen_ai.usage.cache_read.input_tokens"] == 1500
    assert attrs["gen_ai.usage.output_tokens"] == 100
    assert attrs["operation.cost"] == pytest.approx(expected_cost)

    invoke_spans = [
        s
        for s in exporter.exported_spans
        if s.attributes.get("gen_ai.operation.name") == "invoke_agent"
        and s.attributes.get("logfire.span_type") != "pending_span"
    ]
    assert len(invoke_spans) == 1
    assert invoke_spans[0].attributes["gen_ai.agent.name"] == "antigravity[gemini-4-neon]"
    assert invoke_spans[0].attributes["thirdeye.reasoning_effort"] == "high"


def test_build_turn_dominant_reasoning_effort_and_fallback_subagent(tmp_path: Path) -> None:
    cfg = Config.load()
    store = Store(cfg)
    sid = "conv-multi-effort"
    cwd = str(tmp_path)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    parent_tx_dir = tmp_path / "brain" / sid / ".system_generated" / "logs"
    parent_tx_dir.mkdir(parents=True)
    parent_full = parent_tx_dir / "transcript_full.jsonl"
    child_sid = "11111111-2222-3333-4444-555555555555"
    child_tx_dir = tmp_path / "brain" / child_sid / ".system_generated" / "logs"
    child_tx_dir.mkdir(parents=True)
    (child_tx_dir / "transcript_full.jsonl").write_text(
        "\n".join(
            json.dumps(s)
            for s in [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:24:43Z",
                    "content": "subtask",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:44Z",
                    "model": "gemini-4-hydrogen-medium",
                    "input_tokens": 200,
                    "output_tokens": 20,
                    "content": "sub-done",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    parent_full.write_text(
        "\n".join(
            json.dumps(s)
            for s in [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:24:42Z",
                    "content": "<USER_REQUEST>\nhi\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:43Z",
                    "model": "gemini-4-neon-xhigh",
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "tool_calls": [
                        {
                            "name": "invoke_subagent",
                            "args": {"Role": "Helper", "TypeName": "research"},
                        }
                    ],
                },
                {
                    "step_index": 2,
                    "type": "GENERIC",
                    "status": "DONE",
                    "created_at": "2026-12-07T22:24:45Z",
                    "content": f"Subagent conversationId={child_sid}",
                },
                {
                    "step_index": 3,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:24:46Z",
                    "model": "gemini-4-neon-low",
                    "input_tokens": 100,
                    "output_tokens": 10,
                    "content": "done",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:47.000Z",
        prompt="hi",
        transcript_path=str(parent_tx_dir / "transcript.jsonl"),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
        thirdeye_home=cfg.root,
    )

    # Even 1-vs-1 tie picks the earliest call's effort ("xhigh").
    assert turn["attributes"]["thirdeye.reasoning_effort"] == "xhigh"
    assert [c["attributes"]["thirdeye.reasoning_effort"] for c in turn["llm_calls"]] == [
        "xhigh",
        "low",
    ]
    assert len(turn["subagents"]) == 1
    assert turn["subagents"][0]["attributes"]["thirdeye.reasoning_effort"] == "medium"
    assert turn["subagents"][0]["llm_calls"][0]["model"] == "gemini-4-hydrogen"


def test_build_turn_clamps_chat_bounds_and_extends_final_response(tmp_path: Path) -> None:
    cfg = Config.load()
    store = Store(cfg)
    sid = "conv-bounds"
    cwd = str(tmp_path)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={"prompt": "hi"}
    )
    assert turn_seq is not None
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    full = tmp_path / "transcript_full.jsonl"
    full.write_text(
        "\n".join(
            json.dumps(s)
            for s in [
                {
                    "step_index": 0,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:55:45Z",
                    "content": "<USER_REQUEST>\nhi\n</USER_REQUEST>",
                },
                {
                    "step_index": 1,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:55:45Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 100,
                    "output_tokens": 50,
                    "content": "hello!",
                },
                # Subsequent turn already appended before interrupted/delayed read:
                {
                    "step_index": 2,
                    "type": "USER_INPUT",
                    "created_at": "2026-12-07T22:56:10Z",
                    "content": "<USER_REQUEST>\nnext turn\n</USER_REQUEST>",
                },
                {
                    "step_index": 3,
                    "type": "PLANNER_RESPONSE",
                    "created_at": "2026-12-07T22:56:11Z",
                    "model": "gemini-2.5-pro",
                    "input_tokens": 999,
                    "output_tokens": 999,
                    "content": "must not be swallowed",
                },
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:55:45.560Z",
        end_ts="2026-12-07T22:55:56.661Z",
        prompt="hi",
        transcript_path=str(tmp_path / "transcript.jsonl"),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
    )

    assert len(turn["llm_calls"]) == 1
    assert turn["output_message"] == "hello!"
    call = turn["llm_calls"][0]
    assert call["start_ts"] == "2026-12-07T22:55:45.560Z"
    assert call["end_ts"] == "2026-12-07T22:55:56.661Z"


def test_build_turn_populates_mcp_metadata_and_precise_tool_end_ts() -> None:
    from thirdeye.platforms.antigravity.tracing import extract_llm_calls

    steps = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-07T22:58:04Z",
            "content": "query",
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-07T22:58:04Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 100,
            "output_tokens": 20,
            "tool_calls": [
                {
                    "name": "call_mcp_tool",
                    "args": {
                        "ServerName": "logfire",
                        "ToolName": "query_run",
                        "Arguments": {"query": "SELECT 1"},
                    },
                }
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-07T22:58:05Z",
            "content": (
                'Created At: 2026-12-07T22:58:05Z\nCompleted At: 2026-12-07T22:58:05Z\n{"rows": []}'
            ),
        },
    ]
    tool_events = [
        {
            "t": "tool_result",
            "ts": "2026-12-07T22:58:05.842Z",
            "data": {
                "tool_name": "call_mcp_tool",
                "tool_use_id": "call_mcp_1",
                "tool_input": {
                    "ServerName": "logfire",
                    "ToolName": "query_run",
                    "Arguments": {"query": "SELECT 1"},
                },
                "step_idx": 2,
            },
        }
    ]

    calls, _ = extract_llm_calls(
        steps,
        session_id="conv-mcp",
        tool_events=tool_events,
        is_full=True,
        fallback_start_ts="2026-12-07T22:58:04.100Z",
        fallback_end_ts="2026-12-07T22:58:06.000Z",
    )

    tc = calls[0]["tool_calls"][0]
    assert tc["start_ts"] == "2026-12-07T22:58:05.000Z"
    assert tc["end_ts"] == "2026-12-07T22:58:05.842Z"
    assert tc["attributes"]["thirdeye.tool.mcp_server"] == "logfire"
    assert tc["attributes"]["thirdeye.tool.mcp_tool"] == "query_run"


def test_extract_turn_details_detects_exit_codes_media_and_permissions() -> None:
    from thirdeye.platforms.antigravity.tracing import extract_turn_details

    steps = [
        {
            "step_index": 0,
            "type": "USER_INPUT",
            "created_at": "2026-12-07T22:58:00Z",
            "content": "<USER_REQUEST>\nInspect screenshot and push\n</USER_REQUEST>",
            "media": [{"mime_type": "image/png", "uri": "file:///tmp/screen.png"}],
        },
        {
            "step_index": 1,
            "type": "PLANNER_RESPONSE",
            "created_at": "2026-12-07T22:58:01Z",
            "model": "gemini-2.5-pro",
            "input_tokens": 200,
            "output_tokens": 50,
            "tool_calls": [
                {"name": "run_command", "args": {"CommandLine": "false"}},
                {
                    "name": "run_command",
                    "args": {"CommandLine": "git push", "BypassSandbox": True},
                },
                {"name": "edit_file", "args": {"Path": "/x.py"}},
                {"name": "run_command", "args": {"CommandLine": "sleep 60"}},
            ],
        },
        {
            "step_index": 2,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-07T22:58:02Z",
            "content": (
                "Created At: 2026-12-07T22:58:02Z\n"
                "Completed At: 2026-12-07T22:58:03Z\n"
                "Command exited with code 2.\nfailure output"
            ),
        },
        {
            "step_index": 3,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-07T22:58:04Z",
            "content": (
                "Created At: 2026-12-07T22:58:04Z\n"
                "Completed At: 2026-12-07T22:58:05Z\n"
                "Command exited with code 0.\npushed"
            ),
        },
        {
            "step_index": 4,
            "type": "GENERIC",
            "status": "DONE",
            "created_at": "2026-12-07T22:58:05Z",
            "content": (
                "Created At: 2026-12-07T22:58:05Z\n"
                "Completed At: 2026-12-07T22:58:05Z\n"
                "Encountered error in tool execution: target content not found"
            ),
        },
        {
            "step_index": 5,
            "type": "GENERIC",
            "status": "RUNNING",
            "created_at": "2026-12-07T22:58:06Z",
            "content": "Created At: 2026-12-07T22:58:06Z\nTool is running as a background task",
        },
    ]

    calls, user_text, perms = extract_turn_details(
        steps,
        session_id="conv-cov",
        tool_events=[],
        is_full=True,
        fallback_start_ts="2026-12-07T22:58:00.000Z",
        fallback_end_ts="2026-12-07T22:58:07.000Z",
    )

    assert user_text == "Inspect screenshot and push"
    input_parts = calls[0]["input_messages"][0]["parts"]
    assert input_parts[1] == {
        "type": "uri",
        "modality": "image",
        "mime_type": "image/png",
        "uri": "file:///tmp/screen.png",
    }

    tc_fail, tc_bypass, tc_edit_err, tc_bg = calls[0]["tool_calls"]
    assert tc_fail["error"] == "Command exited with code 2"
    assert tc_fail["attributes"]["thirdeye.tool.exit_code"] == 2

    assert "error" not in tc_bypass
    assert tc_bypass["attributes"]["thirdeye.tool.exit_code"] == 0
    assert tc_bypass["attributes"]["antigravity.bypass_sandbox"] is True

    assert tc_edit_err["error"] == "Encountered error in tool execution: target content not found"
    assert tc_bg["attributes"]["antigravity.tool.backgrounded"] is True

    assert len(perms) == 1
    assert perms[0]["tool_name"] == "run_command"
    assert perms[0]["attributes"]["thirdeye.permission.decision"] == "approved"
    assert perms[0]["attributes"]["antigravity.bypass_sandbox"] is True


def _system_step(step_index: int, body: str) -> dict:
    return {
        "step_index": step_index,
        "type": "SYSTEM_MESSAGE",
        "created_at": "2026-12-07T22:24:42Z",
        "content": (
            "The following is a <SYSTEM_MESSAGE> not actually sent by the user. It is "
            "provided by the system as important information to pay attention to.\n\n"
            f"<SYSTEM_MESSAGE>\n{body}\n</SYSTEM_MESSAGE>"
        ),
    }


def _planner_step(step_index: int, content: str) -> dict:
    return {
        "step_index": step_index,
        "type": "PLANNER_RESPONSE",
        "created_at": "2026-12-07T22:24:43Z",
        "model": "gemini-2.5-pro",
        "input_tokens": 100,
        "output_tokens": 10,
        "content": content,
    }


def test_extract_turn_details_input_text_prefers_user_then_opening_system_message() -> None:
    from thirdeye.platforms.antigravity.tracing import extract_turn_details

    def input_text(steps: list[dict]) -> str:
        return extract_turn_details(steps, session_id="s", tool_events=[], is_full=True)[1]

    user_step = {
        "step_index": 1,
        "type": "USER_INPUT",
        "created_at": "2026-12-07T22:24:42Z",
        "content": "<USER_REQUEST>\ntyped prompt\n</USER_REQUEST>",
    }
    # A turn a system message starts has no typed prompt; the message is its input.
    assert input_text([_system_step(0, "do the task"), _planner_step(1, "ok")]) == "do the task"
    # What the user typed wins over a system note delivered alongside it.
    assert (
        input_text([_system_step(0, "plan mode is off"), user_step, _planner_step(2, "ok")])
        == "typed prompt"
    )
    # A system message that arrives after the model has answered is not the turn's input.
    assert input_text([_planner_step(0, "working"), _system_step(1, "reminder")]) == ""


def test_system_message_turn_exports_input_on_invoke_agent_span(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    logfire = pytest.importorskip("logfire")
    from logfire.testing import TestExporter
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor

    from thirdeye import otel_export
    from thirdeye.config import LogfireSettings

    exporter = TestExporter()
    otel_export._state["attempted"] = False
    otel_export._state["instance"] = None
    otel_export._state["id_generator"] = None
    instance = logfire.configure(
        send_to_logfire=False,
        console=False,
        additional_span_processors=[SimpleSpanProcessor(exporter)],
        advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
    )
    monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

    cfg = Config(root=tmp_path / "te", logfire=LogfireSettings(enabled=True, token="fake"))
    store = Store(cfg)
    sid = "conv-system-otel"
    cwd = str(tmp_path)
    turn_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="user_message", data={}
    )
    assert turn_seq is not None
    stop_seq = store.append_event(
        session_id=sid, platform="antigravity", cwd=cwd, t="assistant_message", data={}
    )
    assert stop_seq is not None

    (tmp_path / "transcript_full.jsonl").write_text(
        "\n".join(
            json.dumps(s)
            for s in [_system_step(0, "Verify the build"), _planner_step(1, "Build verified.")]
        )
        + "\n",
        encoding="utf-8",
    )

    sd = session_dir(cfg.root, "antigravity", sid)
    turn = build_turn(
        session_dir_=sd,
        session_id=sid,
        turn_seq=turn_seq,
        stop_seq=stop_seq,
        start_ts="2026-12-07T22:24:42.000Z",
        end_ts="2026-12-07T22:24:44.000Z",
        prompt="",
        transcript_path=str(tmp_path / "transcript.jsonl"),
        transcript_offset=0,
        transcript_source="transcript_full.jsonl",
    )
    try:
        otel_export._export_turn_inner(
            config=cfg,
            session_dir_=sd,
            session_id=sid,
            platform="antigravity",
            cwd=cwd,
            turn=turn,
        )
    finally:
        otel_export._state["attempted"] = False
        otel_export._state["instance"] = None
        otel_export._state["id_generator"] = None

    turn_spans = [
        s
        for s in exporter.exported_spans
        if s.attributes.get("gen_ai.operation.name") == "invoke_agent"
        and s.attributes.get("logfire.span_type") != "pending_span"
    ]
    assert len(turn_spans) == 1
    attrs = turn_spans[0].attributes
    assert json.loads(attrs["gen_ai.input.messages"]) == [
        {"role": "user", "parts": [{"type": "text", "content": "Verify the build"}]}
    ]
    assert json.loads(attrs["gen_ai.output.messages"]) == [
        {"role": "assistant", "parts": [{"type": "text", "content": "Build verified."}]}
    ]


def test_fallback_subagent_turn_takes_input_from_system_message(tmp_path: Path) -> None:
    from thirdeye.platforms.antigravity.tracing import _reconstruct_child_turn_from_transcript

    child_tx = tmp_path / "transcript_full.jsonl"
    child_tx.write_text(
        "\n".join(
            json.dumps(s) for s in [_system_step(0, "subtask brief"), _planner_step(1, "sub-done")]
        )
        + "\n",
        encoding="utf-8",
    )
    child = _reconstruct_child_turn_from_transcript(
        child_transcript=child_tx,
        child_session_id="child",
        parent_tool_call_id="call-1",
        subagent_role="",
        subagent_type="",
        thirdeye_home=None,
        parent_session_dir=tmp_path,
        depth=0,
    )
    assert child is not None
    assert child["input_message"] == "subtask brief"
    assert child["output_message"] == "sub-done"
