"""A real OpenTelemetry SDK exporter, over a real socket, into the session store."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import uvicorn

from thirdeye.config import Config
from thirdeye.paths import session_dir, usage_log_path
from thirdeye.platforms.otlp.app import create_receiver_app
from thirdeye.platforms.otlp.spanlog import read_state
from thirdeye.reader import SessionReader
from thirdeye.usage.read import iter_calls

try:
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
except ImportError:  # pragma: no cover
    OTLPSpanExporter = None

pytestmark = pytest.mark.skipif(
    OTLPSpanExporter is None, reason="OTLP/HTTP span exporter is not installed"
)

SERVICE = "e2e-agent"
CONVERSATION = "conv-e2e"


def _wait_for(condition: Callable[[], bool], *, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


@pytest.fixture(autouse=True)
def _isolated_exporter_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Nothing inherited may redirect the exporter, add headers or disable the SDK."""
    for key in [key for key in os.environ if key.startswith("OTEL_")]:
        monkeypatch.delenv(key)
    for key in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(key, "127.0.0.1")


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(root=tmp_path / "store")


@pytest.fixture
def endpoint(cfg: Config) -> Iterator[str]:
    """The receiver, served by uvicorn on a port the system picks."""
    server = uvicorn.Server(
        uvicorn.Config(create_receiver_app(cfg), lifespan="on", log_config=None)
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
        thread.start()
        try:
            _wait_for(lambda: server.started)
            yield f"http://127.0.0.1:{listener.getsockname()[1]}/v1/traces"
        finally:
            server.should_exit = True
            thread.join(15)
            assert not thread.is_alive()
            assert "otlp-receiver" not in {each.name for each in threading.enumerate()}


def _emit_turn(endpoint: str) -> str:
    """One agent turn: a model call that asks for a tool, the tool, the answer.

    Each span is posted as it ends, so the agent span arrives last. Returns the
    trace id in hex.
    """
    provider = TracerProvider(resource=Resource.create({"service.name": SERVICE}))
    provider.add_span_processor(SimpleSpanProcessor(OTLPSpanExporter(endpoint=endpoint)))
    tracer = provider.get_tracer("e2e.sdk")
    # SDK attributes cannot nest, so messages and tool payloads travel as JSON text.
    prompt = [{"role": "user", "parts": [{"type": "text", "content": "fix the build"}]}]
    request = [
        {
            "role": "assistant",
            "parts": [
                {"type": "tool_call", "id": "call_1", "name": "run", "arguments": {"cmd": "make"}}
            ],
        }
    ]
    answer = [{"role": "assistant", "parts": [{"type": "text", "content": "fixed"}]}]
    try:
        with tracer.start_as_current_span(
            "invoke_agent helper",
            attributes={
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.conversation.id": CONVERSATION,
                "gen_ai.agent.name": "helper",
                "gen_ai.input.messages": json.dumps(prompt),
            },
        ) as turn:
            with tracer.start_as_current_span(
                "chat model-x",
                attributes={
                    "gen_ai.operation.name": "chat",
                    "gen_ai.provider.name": "acme",
                    "gen_ai.request.model": "model-x",
                    "gen_ai.usage.input_tokens": 10,
                    "gen_ai.usage.output_tokens": 5,
                    "gen_ai.output.messages": json.dumps(request),
                    "gen_ai.response.finish_reasons": ["tool_call"],
                },
            ):
                pass
            with tracer.start_as_current_span(
                "execute_tool run",
                attributes={
                    "gen_ai.operation.name": "execute_tool",
                    "gen_ai.tool.name": "run",
                    "gen_ai.tool.call.id": "call_1",
                    "gen_ai.tool.call.arguments": json.dumps({"cmd": "make"}),
                    "gen_ai.tool.call.result": "built",
                },
            ):
                pass
            turn.set_attribute("gen_ai.output.messages", json.dumps(answer))
        return format(turn.get_span_context().trace_id, "032x")
    finally:
        provider.shutdown()


def test_real_exporter_produces_a_stored_session(cfg: Config, endpoint: str) -> None:
    trace_id = _emit_turn(endpoint)

    # Recorded only once the turn's events and usage are all stored.
    _wait_for(lambda: bool(read_state(cfg.root, trace_id).written_turn_ids))

    sd = session_dir(cfg.root, SERVICE, CONVERSATION)
    events = list(SessionReader(sd).iter_events())
    assert [event["t"] for event in events] == [
        "user_message",
        "assistant_step",
        "tool_result",
        "assistant_message",
    ]
    prompt, step, tool, end = (event["data"] for event in events)
    assert prompt["prompt"] == "fix the build"
    assert (step["provider"], step["model"]) == ("acme", "model-x")
    assert (tool["tool_name"], tool["tool_input"]) == ("run", {"cmd": "make"})
    assert (end["response"], end["status"]) == ("fixed", "completed")
    (row,) = iter_calls(sd)
    assert (row.input_tokens, row.output_tokens) == (10, 5)
    assert not usage_log_path(cfg.root).exists(), "the receiver logged a capture error"
