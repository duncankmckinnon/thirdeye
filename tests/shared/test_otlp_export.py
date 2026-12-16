from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import logfire
import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from tests.shared.otlp_collector import Collector, running_collector
from thirdeye import otel_export, otel_worker, otlp
from thirdeye.config import Config, LogfireSettings, OtelSettings
from thirdeye.otlp import OtlpDestination, OtlpExportError, display_url, send_test_span
from thirdeye.paths import otel_jobs_dir, otel_state_path, usage_log_path
from thirdeye.span_ids import root_span_id_for_session, trace_id_for_session

SECRET = "the prompt text"


@pytest.fixture(autouse=True)
def _fresh_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    clean = {"attempted": False, "instance": None, "id_generator": None}
    monkeypatch.setattr(otel_export, "_state", dict(clean))
    monkeypatch.setattr(otel_export, "_otlp_destinations", {})
    monkeypatch.setattr(otel_export, "_otlp_id_generators", {})
    monkeypatch.setattr(otlp, "_RETRY_DELAYS_S", (0.0, 0.0))
    for name in ("NETRC", "OTEL_SDK_DISABLED"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("NO_PROXY", "*")
    yield


@pytest.fixture
def collector() -> Iterator[Collector]:
    with running_collector() as running:
        yield running


def _turn(turn_id: str = "t1", **changes: Any) -> dict[str, Any]:
    ts = "2026-01-01T00:00:0{}.000Z"
    return {
        "turn_id": turn_id,
        "turn_span_id": str(int.from_bytes(turn_id.encode(), "big")),
        "start_ts": ts.format(0),
        "end_ts": ts.format(5),
        "status": "completed",
        "input_message": SECRET,
        "output_message": f"reply to {SECRET}",
        "llm_calls": [
            {
                "call_id": f"{turn_id}-c1",
                "model": "some-model",
                "provider": "some-provider",
                "start_ts": ts.format(1),
                "end_ts": ts.format(2),
                "input_messages": [{"role": "user", "parts": [{"content": SECRET}]}],
                "output_messages": [{"role": "assistant", "parts": [{"content": SECRET}]}],
                "usage": {"input_tokens": 10, "output_tokens": 3},
                "attributes": {"operation.cost": 0.25},
                "tool_calls": [
                    {
                        "tool_call_id": f"{turn_id}-tool",
                        "name": "Bash",
                        "start_ts": ts.format(2),
                        "end_ts": ts.format(3),
                        "error": f"failed on {SECRET}",
                        "attributes": {"tool_input": {"command": SECRET}, "unlisted": SECRET},
                    }
                ],
            }
        ],
        "permission_requests": [],
        "subagents": [],
        **changes,
    }


def _config(root: Path, collector: Collector, *, with_logfire: bool = False, **otel: Any) -> Config:
    return Config(
        root=root,
        logfire=LogfireSettings(enabled=with_logfire, token="fake" if with_logfire else None),
        otel=(OtelSettings(enabled=True, endpoint=collector.url, **otel),),
    )


def _export(config: Config, turn: dict[str, Any] | None = None, platform: str = "claude") -> None:
    otel_export._export_turn_inner(
        config=config,
        session_dir_=config.root / "session",
        session_id="s1",
        platform=platform,
        cwd="/work",
        turn=turn or _turn(),
    )


@pytest.fixture
def logfire_spans(monkeypatch: pytest.MonkeyPatch) -> InMemorySpanExporter:
    """Stand in for Logfire, keeping its spans in memory."""
    exporter = InMemorySpanExporter()
    instance = logfire.configure(
        send_to_logfire=False,
        console=False,
        local=True,
        additional_span_processors=[SimpleSpanProcessor(exporter)],
        advanced=otel_export._advanced_options(),
    )
    otel_export._state.update(attempted=True, instance=instance)
    return exporter


class TestDelivery:
    def test_turn_arrives_as_one_tree_with_the_shared_ids(self, tmp_path, collector):
        _export(_config(tmp_path, collector, headers=(("x-api-key", "k1"),)))

        assert collector.names == ["session", "invoke_agent", "chat some-model", "tool: Bash"]
        session, turn, chat, tool = collector.spans
        assert session["trace_id"] == f"{trace_id_for_session('claude', 's1'):032x}"
        assert session["span_id"] == f"{root_span_id_for_session('claude', 's1'):016x}"
        assert [turn["parent_id"], chat["parent_id"], tool["parent_id"]] == [
            session["span_id"],
            turn["span_id"],
            chat["span_id"],
        ]
        assert SECRET in chat["attributes"]["gen_ai.input.messages"]
        assert tool["status"] == (2, f"failed on {SECRET}")
        assert session["resource"] == {"service.name": "claude"}
        request = collector.requests[0]
        assert request["path"] == "/v1/traces"
        assert request["headers"]["x-api-key"] == "k1"
        # Hints for Logfire's backend mean nothing anywhere else.
        assert not [k for s in collector.spans for k in s["attributes"] if k.startswith("logfire.")]

    def test_second_turn_reuses_the_root_and_a_replay_sends_nothing(self, tmp_path, collector):
        config = _config(tmp_path, collector)
        _export(config)
        _export(config, _turn("t2"))
        _export(config, _turn("t2"))

        assert collector.names.count("session") == 1
        assert collector.names.count("invoke_agent") == 2
        assert not otel_state_path(tmp_path / "session").exists()

    def test_rejected_turn_is_not_marked_sent_and_its_root_is_sent_next_time(
        self, tmp_path, collector
    ):
        config = _config(tmp_path, collector)
        collector.replies = [(401, {"Content-Type": "text/plain"}, b"bad key")]
        with pytest.raises(RuntimeError, match="^otel:default: .*HTTP 401 Unauthorized: bad key"):
            _export(config)
        assert not otel_export.turn_export_sent(tmp_path / "session", "t1")

        _export(config)
        assert otel_export.turn_export_sent(tmp_path / "session", "t1")
        assert collector.names.count("session") == 1

    def test_legacy_session_keeps_the_trace_logfire_already_has(self, tmp_path, collector):
        state = otel_state_path(tmp_path / "session")
        state.parent.mkdir(parents=True)
        state.write_text(json.dumps({"trace_id": f"{5:032x}", "span_id": f"{6:016x}"}))
        _export(_config(tmp_path, collector))

        assert {s["trace_id"] for s in collector.spans} == {f"{5:032x}"}
        assert collector.spans[0]["span_id"] == f"{6:016x}"

    def test_spans_from_an_export_that_broke_midway_are_not_sent_later(self, tmp_path, collector):
        config = _config(tmp_path, collector)
        with pytest.raises(RuntimeError):
            _export(config, _turn("broken", permission_requests=[{}]))
        _export(config, _turn("t2"))
        turns = [s for s in collector.spans if s["name"] == "invoke_agent"]
        assert [s["attributes"]["thirdeye.turn.id"] for s in turns] == ["t2"]
        assert collector.names.count("session") == 1


class TestSeveralEndpoints:
    @pytest.fixture
    def second(self) -> Iterator[Collector]:
        with running_collector() as running:
            yield running

    def _config(self, root: Path, first: Collector, second: Collector, **other: Any) -> Config:
        return Config(
            root=root,
            otel=(
                OtelSettings(enabled=True, endpoint=first.url, headers=(("key", "one"),)),
                OtelSettings(name="team", enabled=True, endpoint=second.url, **other),
            ),
        )

    def test_each_gets_the_turn_under_its_own_settings(self, tmp_path, collector, second):
        config = self._config(
            tmp_path, collector, second, headers=(("key", "two"),), content="metadata"
        )
        _export(config)
        _export(config, _turn("t2"))

        for received, key in ((collector, "one"), (second, "two")):
            assert {r["headers"]["key"] for r in received.requests} == {key}
            assert received.names.count("session") == 1
            assert received.names.count("invoke_agent") == 2
        ids = [{(s["span_id"], s["parent_id"]) for s in c.spans} for c in (collector, second)]
        assert ids[0] == ids[1] and len(ids[0]) == 7
        assert any(SECRET.encode() in r["body"] for r in collector.requests)
        assert not any(SECRET.encode() in r["body"] for r in second.requests)

    def test_ids_stay_correct_under_repeated_parallel_exports(self, tmp_path, collector, second):
        config = self._config(tmp_path, collector, second)
        for n in range(25):
            _export(config, _turn(f"turn{n}"))
        ids = [sorted(s["span_id"] for s in c.spans) for c in (collector, second)]
        assert ids[0] == ids[1] and len(set(ids[0])) == len(ids[0]) == 1 + 25 * 3

    def test_agents_are_chosen_per_endpoint(self, tmp_path, collector, second):
        _export(self._config(tmp_path, collector, second, platforms=("codex",)))
        assert collector.spans and not second.spans

    def test_only_the_endpoint_that_failed_is_sent_to_again(self, tmp_path, collector, second):
        config = self._config(tmp_path, collector, second)
        second.replies = [(401, {}, b"")]
        with pytest.raises(RuntimeError, match="^otel:team: .*HTTP 401"):
            _export(config)
        _export(config)
        assert len(collector.spans) == len(second.spans) == 4

    def test_endpoints_are_sent_to_at_the_same_time(self, tmp_path, collector, second):
        # Each collector answers only once the other has been contacted too.
        together = threading.Barrier(2, timeout=10)
        collector.before_reply = second.before_reply = together.wait
        _export(self._config(tmp_path, collector, second))
        assert len(collector.spans) == len(second.spans) == 4


class TestLogfireAndAnEndpoint:
    def test_both_receive_the_same_spans(self, tmp_path, collector, logfire_spans):
        _export(_config(tmp_path, collector, with_logfire=True))
        mine = {(s["name"], s["span_id"]) for s in collector.spans}
        theirs = {(s.name, f"{s.context.span_id:016x}") for s in logfire_spans.get_finished_spans()}
        assert mine == theirs and len(mine) == 4

    def test_one_failing_does_not_stop_or_repeat_the_other(
        self, tmp_path, collector, logfire_spans
    ):
        config = _config(tmp_path, collector, with_logfire=True)
        collector.replies = [(401, {}, b"")]
        with pytest.raises(RuntimeError, match="^otel:default: .*HTTP 401"):
            _export(config)
        assert len(logfire_spans.get_finished_spans()) == 4

        _export(config)
        assert len(collector.spans) == 4
        assert len(logfire_spans.get_finished_spans()) == 4

    def test_logfire_failing_does_not_stop_the_endpoint(self, tmp_path, collector, monkeypatch):
        def _broken(**_: Any) -> bool:
            return False

        provider = logfire.configure(send_to_logfire=False, console=False, local=True).config
        otel_export._state.update(
            attempted=True, instance=SimpleNamespace(config=provider, force_flush=_broken)
        )
        with pytest.raises(RuntimeError, match="logfire: .*not flushed"):
            _export(_config(tmp_path, collector, with_logfire=True))
        assert len(collector.spans) == 4

    def test_retried_accounting_skips_the_destination_that_has_it(
        self, tmp_path, collector, logfire_spans
    ):
        config = _config(tmp_path, collector, with_logfire=True)
        job = {
            "config": config,
            "session_dir_": tmp_path / "session",
            "session_id": "s1",
            "platform": "copilot",
            "cwd": "/work",
            "accounting": {
                "accounting_id": "a1",
                "usage": {"input_tokens": 1},
                "attribution_status": "unmatched",
            },
        }
        collector.replies = [(400, {}, b"")]
        with pytest.raises(RuntimeError, match="otel:default: "):
            otel_export._export_session_accounting_inner(**job)
        otel_export._export_session_accounting_inner(**job)

        sent = [s.name for s in logfire_spans.get_finished_spans()]
        assert sent.count("accounting") == 1
        assert collector.names.count("accounting") == 1


class TestMetadataOnly:
    def test_nothing_from_the_conversation_is_sent(self, tmp_path, collector):
        token = otel_export._captured_attributes.set({"team.name": "core"})
        try:
            _export(_config(tmp_path, collector, content="metadata"))
        finally:
            otel_export._captured_attributes.reset(token)

        assert SECRET.encode() not in collector.requests[0]["body"]
        assert b"/work" not in collector.requests[0]["body"]
        _, turn, chat, tool = collector.spans
        assert chat["attributes"]["gen_ai.usage.input_tokens"] == 10
        assert chat["attributes"]["operation.cost"] == 0.25
        assert chat["attributes"]["gen_ai.request.model"] == "some-model"
        assert tool["attributes"]["gen_ai.tool.name"] == "Bash"
        assert tool["status"] == (2, "")
        assert turn["attributes"]["thirdeye.turn.status"] == "completed"
        assert turn["attributes"]["team.name"] == "core"


class TestTransport:
    def _send(self, collector: Collector, **settings: Any) -> None:
        send_test_span(OtelSettings(endpoint=collector.url, **settings))

    def _flush(self, collector: Collector, spans: int = 1) -> None:
        destination = OtlpDestination(OtelSettings(endpoint=collector.url), "claude")
        for n in range(spans):
            destination.get_tracer().start_span(f"s{n}").end()
        destination.flush()

    def test_project_otel_variables_are_ignored(self, collector, monkeypatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_HEADERS", "x-project-key=secret")
        monkeypatch.setenv("OTEL_RESOURCE_ATTRIBUTES", "project=theirs")
        monkeypatch.setenv("OTEL_SERVICE_NAME", "theirs")
        monkeypatch.setenv("OTEL_TRACES_SAMPLER", "always_off")
        monkeypatch.setenv("OTEL_ATTRIBUTE_COUNT_LIMIT", "1")
        monkeypatch.setenv("OTEL_ATTRIBUTE_VALUE_LENGTH_LIMIT", "1")
        destination = OtlpDestination(OtelSettings(endpoint=collector.url), "claude")
        attributes = {"a": "long value", "b": "other"}
        destination.get_tracer().start_span("s", attributes=attributes).end()
        destination.flush()

        assert collector.spans[0]["attributes"] == attributes
        assert collector.spans[0]["resource"] == {"service.name": "claude"}
        assert "x-project-key" not in collector.requests[0]["headers"]

    def test_disabled_sdk_is_an_error_not_a_silent_success(self, collector, monkeypatch):
        monkeypatch.setenv("OTEL_SDK_DISABLED", "true")
        with pytest.raises(OtlpExportError, match="no spans were recorded"):
            self._send(collector)

    def test_netrc_does_not_replace_the_authorization_header(
        self, collector, monkeypatch, tmp_path
    ):
        netrc = tmp_path / "netrc"
        netrc.write_text("machine 127.0.0.1 login someone password else\n")
        netrc.chmod(0o600)
        monkeypatch.setenv("NETRC", str(netrc))
        self._send(collector, headers=(("Authorization", "Bearer mine"),))
        assert collector.requests[0]["headers"]["Authorization"] == "Bearer mine"

    def test_resource_attributes_are_added_and_can_rename_the_service(self, collector):
        self._send(collector, resource_attributes=(("service.name", "x"), ("env", "dev")))
        assert collector.spans[0]["resource"] == {"service.name": "x", "env": "dev"}

    def test_busy_endpoint_is_retried(self, collector):
        collector.replies = [(503, {}, b""), (429, {"Retry-After": "0"}, b"")]
        self._flush(collector)
        assert [len(collector.requests), collector.names] == [3, ["s0"]]

    def test_long_retry_after_is_not_waited_for(self, collector):
        collector.replies = [(429, {"Retry-After": "3600"}, b"")]
        with pytest.raises(OtlpExportError, match="HTTP 429"):
            self._flush(collector)
        assert len(collector.requests) == 1

    def test_redirect_is_not_followed(self, collector):
        collector.replies = [(307, {"Location": f"{collector.url}/elsewhere"}, b"")]
        with pytest.raises(OtlpExportError, match="redirects elsewhere"):
            self._flush(collector)
        assert len(collector.requests) == 1

    def test_oversized_batch_is_split(self, collector):
        collector.replies = [(413, {}, b"")]
        self._flush(collector, spans=5)
        assert collector.names == ["s0", "s1", "s2", "s3", "s4"]
        assert len(collector.requests) == 3

    def test_partly_rejected_batch_is_an_error(self, collector):
        reply = ExportTraceServiceResponse()
        reply.partial_success.rejected_spans = 1
        reply.partial_success.error_message = "too old"
        content_type = {"Content-Type": "application/x-protobuf"}
        collector.replies = [(200, content_type, reply.SerializeToString())]
        with pytest.raises(OtlpExportError, match="rejected 1 spans: too old"):
            self._flush(collector)

    def test_unreachable_endpoint_error_hides_the_query(self):
        settings = OtelSettings(endpoint="http://127.0.0.1:1/in?key=hunter2")
        with pytest.raises(OtlpExportError) as caught:
            send_test_span(settings)
        assert "could not reach http://127.0.0.1:1/in/v1/traces?..." in str(caught.value)
        assert "hunter2" not in str(caught.value)

    def test_display_url_hides_credentials(self):
        assert display_url("https://u:p@host:1/v1/traces?k=v") == "https://host:1/v1/traces?..."


class TestJobs:
    def test_turn_is_queued_without_logfire_and_only_for_chosen_agents(
        self, tmp_path, collector, monkeypatch
    ):
        jobs: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", jobs.append)
        config = _config(tmp_path, collector, platforms=("claude",))
        for platform in ("claude", "codex"):
            otel_export.export_turn(config, tmp_path / "s", "s1", platform, "/work", _turn())
        assert len(jobs) == 1

    def test_worker_delivers_live_spans_and_logs_a_failure(self, tmp_path, collector, monkeypatch):
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.setattr(otel_export, "_spawn", lambda path: otel_worker.main([str(path)]))
        config = _config(tmp_path, collector)
        config.write_otel_endpoints(config.otel)
        span = {
            "name": "tool: Read",
            "span_id": 7,
            "parent_span_id": 8,
            "start_ts": "2026-01-01T00:00:00Z",
            "end_ts": "2026-01-01T00:00:01Z",
            "attributes": {},
        }
        args = (config, tmp_path / "s", "s1", "claude", "/work", 9, [span])
        assert otel_export.export_spans(*args)
        assert collector.names == ["tool: Read"]
        assert not list(otel_jobs_dir(tmp_path).glob("*.json"))
        assert not list((tmp_path / "s").glob("otel*"))

        collector.replies = [(403, {}, b"")]
        otel_export.export_spans(*args)
        entry = json.loads(usage_log_path(tmp_path).read_text().splitlines()[-1])
        assert "HTTP 403" in entry["traceback"]
