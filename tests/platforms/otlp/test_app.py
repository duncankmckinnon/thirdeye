from __future__ import annotations

import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import events_path, session_dir, usage_log_path
from thirdeye.platforms.otlp import app as receiver
from thirdeye.platforms.otlp.app import create_receiver_app, read_stats
from thirdeye.platforms.otlp.spanlog import append_spans, read_spans, read_state

from .conftest import TRACE, genai_trace, make_span, otlp_body

PROTO = {"content-type": "application/x-protobuf"}
JSON = {"content-type": "application/json"}
NOTHING = {"spans": 0, "dropped_own": 0, "requests": 0}


@pytest.fixture
def cfg(tmp_path: Path) -> Config:
    return Config(root=tmp_path / "store")


@pytest.fixture
def client(cfg: Config) -> TestClient:
    return TestClient(create_receiver_app(cfg, background=False))


def _wait_for(condition: Callable[[], bool], *, timeout: float = 5) -> None:
    deadline = time.monotonic() + timeout
    while not condition():
        assert time.monotonic() < deadline, "condition not met in time"
        time.sleep(0.01)


def _session_written(cfg: Config) -> bool:
    return events_path(session_dir(cfg.root, "my-sdk-agent", "conv-1")).exists()


def _errors(cfg: Config) -> str:
    path = usage_log_path(cfg.root)
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _nothing_written(cfg: Config) -> bool:
    return not (cfg.root / "received").exists() and read_stats(cfg) == NOTHING


def _raise(error: BaseException) -> Callable[..., None]:
    def fail(*args: object, **kwargs: object) -> None:
        raise error

    return fail


def test_protobuf_post_is_stored(cfg: Config, client: TestClient) -> None:
    response = client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/x-protobuf"
    assert len(read_spans(cfg.root, TRACE)) == len(genai_trace())


def test_json_post_gets_json_back(cfg: Config, client: TestClient) -> None:
    body = otlp_body(genai_trace(), as_json=True)
    response = client.post("/v1/traces", content=body, headers=JSON)
    assert response.status_code == 200
    assert response.content == b"{}"
    assert response.headers["content-type"] == "application/json"
    assert len(read_spans(cfg.root, TRACE)) == len(genai_trace())


def test_gzip_post(cfg: Config, client: TestClient) -> None:
    body = otlp_body(genai_trace(), gzip=True)
    response = client.post("/v1/traces", content=body, headers=PROTO | {"content-encoding": "gzip"})
    assert response.status_code == 200
    assert len(read_spans(cfg.root, TRACE)) == len(genai_trace())


def test_own_spans_are_dropped(cfg: Config, client: TestClient) -> None:
    spans = [
        make_span("turn", span="1" * 16, scope="thirdeye"),
        make_span("x", span="2" * 16),
    ]
    client.post("/v1/traces", content=otlp_body(spans), headers=PROTO)
    assert [span.name for span in read_spans(cfg.root, "a" * 32)] == ["x"]
    assert read_stats(cfg) == {"spans": 1, "dropped_own": 1, "requests": 1}


def test_stats_accumulate_across_requests(cfg: Config, client: TestClient) -> None:
    for _ in range(2):
        client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
    assert read_stats(cfg) == {"spans": 10, "dropped_own": 0, "requests": 2}
    assert (cfg.root / "state" / "receiver-stats.json").is_file()


def test_concurrent_requests_do_not_lose_counts(
    cfg: Config, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    load = receiver._load_stats

    def slow_load(config: Config) -> dict[str, int]:
        stats = load(config)
        time.sleep(0.02)
        return stats

    monkeypatch.setattr(receiver, "_load_stats", slow_load)
    body = otlp_body([make_span("x", span="2" * 16)])
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: client.post("/v1/traces", content=body, headers=PROTO), range(8)))
    assert read_stats(cfg) == {"spans": 8, "dropped_own": 0, "requests": 8}


def test_unreadable_stats_do_not_fail_the_request(cfg: Config, client: TestClient) -> None:
    (cfg.root / "state" / "receiver-stats.json").mkdir(parents=True)
    response = client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
    assert response.status_code == 200
    assert len(read_spans(cfg.root, TRACE)) == len(genai_trace())
    assert read_stats(cfg) == NOTHING
    assert "otlp_stats" in _errors(cfg)


@pytest.mark.parametrize("content", ["not json", "[1]", '{"spans": "many"}'])
def test_invalid_stats_read_as_zero(cfg: Config, content: str) -> None:
    path = cfg.root / "state" / "receiver-stats.json"
    path.parent.mkdir(parents=True)
    path.write_text(content, encoding="utf-8")
    assert read_stats(cfg) == NOTHING


def test_too_large_is_413_and_writes_nothing(
    cfg: Config, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("thirdeye.platforms.otlp.decode.MAX_BODY_BYTES", 10)
    response = client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
    assert response.status_code == 413
    assert _nothing_written(cfg)


def test_declared_length_is_rejected_before_decoding(
    cfg: Config, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("thirdeye.platforms.otlp.decode.MAX_BODY_BYTES", 10)
    monkeypatch.setattr(receiver, "decode_request", _raise(AssertionError("decoded")))
    response = client.post("/v1/traces", content=b"x" * 11, headers=PROTO)
    assert response.status_code == 413
    assert _errors(cfg) == ""


def test_too_large_after_decompression_is_413(
    cfg: Config, client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    spans = [make_span("x" * 5_000, span="2" * 16)]
    body = otlp_body(spans, gzip=True)
    monkeypatch.setattr("thirdeye.platforms.otlp.decode.MAX_BODY_BYTES", 1_000)
    assert len(body) < 1_000
    response = client.post("/v1/traces", content=body, headers=PROTO | {"content-encoding": "gzip"})
    assert response.status_code == 413
    assert _nothing_written(cfg)


def test_garbage_is_400_and_writes_nothing(cfg: Config, client: TestClient) -> None:
    response = client.post("/v1/traces", content=b"\xff\xff\xff", headers=PROTO)
    assert response.status_code == 400
    assert _nothing_written(cfg)


def test_unsupported_content_type_is_400(cfg: Config, client: TestClient) -> None:
    headers = {"content-type": "text/plain"}
    response = client.post("/v1/traces", content=otlp_body(genai_trace()), headers=headers)
    assert response.status_code == 400
    assert _nothing_written(cfg)


@pytest.mark.parametrize(
    ("error", "status"), [(OSError("trace state unreadable"), 503), (RuntimeError("boom"), 500)]
)
def test_failure_to_store_is_an_empty_error(
    cfg: Config,
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    status: int,
) -> None:
    monkeypatch.setattr(receiver, "append_spans", _raise(error))
    response = client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
    assert response.status_code == status
    assert response.content == b""
    assert str(error) in _errors(cfg)
    assert capsys.readouterr().out == ""
    assert read_stats(cfg) == NOTHING


@pytest.mark.parametrize("path", ["/v1/logs", "/v1/metrics", "/"])
def test_other_paths_are_404(client: TestClient, path: str) -> None:
    assert client.post(path, content=b"", headers=PROTO).status_code == 404


def test_get_traces_is_405(client: TestClient) -> None:
    assert client.get("/v1/traces").status_code == 405


def test_handler_does_not_build_sessions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "thirdeye.platforms.otlp.app.sync_trace", lambda *a, **k: pytest.fail("called in request")
    )
    response = client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
    assert response.status_code == 200


def test_background_worker_writes_the_session(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    # Without the sweep, only the queued trace id can produce the session.
    monkeypatch.setattr(receiver, "sync_due", lambda *a, **k: 0)
    with TestClient(create_receiver_app(cfg, background=True)) as client:
        client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
        _wait_for(lambda: _session_written(cfg))


def test_worker_picks_up_spans_logged_before_it_started(cfg: Config) -> None:
    append_spans(cfg.root, genai_trace(), received_ms=time.time_ns() // 1_000_000)
    with TestClient(create_receiver_app(cfg, background=True)):
        _wait_for(lambda: _session_written(cfg))


@pytest.mark.parametrize("by_sweep", [False, True])
def test_export_enabled_while_running_applies_to_the_next_turn(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, by_sweep: bool
) -> None:
    exported: list[str] = []
    monkeypatch.setattr(
        "thirdeye.otel_export.export_turn", lambda *args, **_: exported.append(args[5]["turn_id"])
    )
    if by_sweep:
        monkeypatch.setattr(receiver, "SWEEP_INTERVAL_S", 0.01)
        monkeypatch.setattr(receiver, "sync_trace", lambda *a, **k: 0)
    else:
        monkeypatch.setattr(receiver, "sync_due", lambda *a, **k: 0)
    attrs = {"gen_ai.operation.name": "invoke_agent", "gen_ai.conversation.id": "conv-2"}
    second = make_span("invoke_agent", trace="b" * 32, span="6" * 16, attrs=attrs)

    with TestClient(create_receiver_app(cfg, background=True)) as client:
        client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
        _wait_for(lambda: bool(read_state(cfg.root, TRACE).written_turn_ids))
        cfg.write_logfire_settings(LogfireSettings(enabled=True, token="test"))
        client.post("/v1/traces", content=otlp_body([second]), headers=PROTO)
        _wait_for(lambda: bool(read_state(cfg.root, "b" * 32).written_turn_ids))
    # The worker has stopped, so whatever it exports is here.
    assert exported == ["6" * 16]


def test_worker_sweeps_repeatedly(cfg: Config, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[Config] = []
    monkeypatch.setattr(receiver, "SWEEP_INTERVAL_S", 0.01)
    monkeypatch.setattr(receiver, "sync_due", calls.append)
    with TestClient(create_receiver_app(cfg, background=True)):
        _wait_for(lambda: len(calls) >= 3)


@pytest.mark.parametrize("name", ["sync_trace", "sync_due"])
def test_worker_survives_a_failing_sync(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    calls: list[tuple[object, ...]] = []

    def fail_first(*args: object) -> int:
        calls.append(args)
        if len(calls) == 1:
            raise RuntimeError("first sync fails")
        return 0

    monkeypatch.setattr(receiver, name, fail_first)
    if name == "sync_due":
        monkeypatch.setattr(receiver, "SWEEP_INTERVAL_S", 0.01)
    with TestClient(create_receiver_app(cfg, background=True)) as client:
        for _ in range(2):
            client.post("/v1/traces", content=otlp_body(genai_trace()), headers=PROTO)
        _wait_for(lambda: len(calls) >= 2)
    assert "first sync fails" in _errors(cfg)


def test_shutdown_stops_the_waiting_worker(cfg: Config) -> None:
    def workers() -> list[threading.Thread]:
        return [t for t in threading.enumerate() if t.name == "otlp-receiver"]

    started = time.monotonic()
    with TestClient(create_receiver_app(cfg, background=True)):
        assert len(workers()) == 1
    assert time.monotonic() - started < 5
    assert workers() == []
