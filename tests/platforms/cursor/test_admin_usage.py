from __future__ import annotations

import base64
import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from thirdeye import otel_export
from thirdeye.config import Config, LogfireSettings
from thirdeye.meta import SessionMeta, write_meta
from thirdeye.paths import meta_path, otel_jobs_dir, session_dir, usage_log_path
from thirdeye.platforms.cursor.cloud import admin_usage
from thirdeye.platforms.cursor.cloud.admin_usage import (
    AdminUsageAPIError,
    AdminUsageClient,
    SettlementScheduler,
    enqueue_usage_sync_for_hook,
    infer_provider_name,
    resolve_admin_api_key,
    resolve_api_base,
    run_usage_sync_job,
    should_poll_mid_run,
    sync_usage_window,
)
from thirdeye.span_ids import root_span_id_for_session, trace_id_for_session, turn_span_id
from thirdeye.store import Store
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow


def _usage_event(
    *,
    event_id: str = "evt-1",
    timestamp: str | int = "2026-01-15T10:00:05.000Z",
    model: str = "claude-sonnet-4-20250514",
    input_tokens: int = 1420,
    output_tokens: int = 250,
    cache_read_tokens: int | None = 12450,
    cache_write_tokens: int | None = 820,
    total_cents: float | None = 4.25,
    charged_cents: float | None = 4.25,
    kind: str | None = "USAGE_BASED",
    cloud_agent_id: str | None = None,
    conversation_id: str | None = None,
    generation_id: str | None = None,
) -> dict[str, Any]:
    token_usage: dict[str, Any] = {
        "inputTokens": input_tokens,
        "outputTokens": output_tokens,
    }
    if cache_read_tokens is not None:
        token_usage["cacheReadTokens"] = cache_read_tokens
    if cache_write_tokens is not None:
        token_usage["cacheWriteTokens"] = cache_write_tokens
    if total_cents is not None:
        token_usage["totalCents"] = total_cents

    event: dict[str, Any] = {
        "eventId": event_id,
        "timestamp": timestamp,
        "model": model,
        "tokenUsage": token_usage,
    }
    if charged_cents is not None:
        event["chargedCents"] = charged_cents
    if kind is not None:
        event["kind"] = kind
    if cloud_agent_id is not None:
        event["cloudAgentId"] = cloud_agent_id
    if conversation_id is not None:
        event["conversationId"] = conversation_id
    if generation_id is not None:
        event["generationId"] = generation_id
    return event


def _make_session(
    config: Config,
    session_id: str,
    *,
    cwd: str = "/repo/project",
    cloud_agent_id: str | None = None,
    with_turn_stop: bool = False,
    generation_id: str | None = None,
    turn_id: str | None = None,
    explicit_turn_span_id: str | None = None,
    turn_ts: str = "2026-01-15T10:00:10.000Z",
) -> Path:
    store = Store(config)
    with store.open_session(session_id, platform="cursor", cwd=cwd) as writer:
        writer.append("session_start", {"cursor_hosting": "cloud"}, ts="2026-01-15T10:00:00.000Z")
        user_data: dict[str, Any] = {"prompt": "fix the bug"}
        if generation_id:
            user_data["generation_id"] = generation_id
        writer.append("user_message", user_data, ts="2026-01-15T10:00:01.000Z")
        if with_turn_stop:
            stop_data: dict[str, Any] = {"status": "completed"}
            if generation_id:
                stop_data["generation_id"] = generation_id
            if turn_id is not None:
                stop_data["turn_id"] = turn_id
            if explicit_turn_span_id is not None:
                stop_data["turn_span_id"] = explicit_turn_span_id
            writer.append("turn_stop", stop_data, ts=turn_ts)

    sd = session_dir(config.root, "cursor", session_id)
    if cloud_agent_id is not None:
        (sd / "cursor-cloud-state.json").write_text(
            json.dumps({"cloud_agent_id": cloud_agent_id}),
            encoding="utf-8",
        )
    return sd


class TestConfigResolution:
    def test_admin_api_key_precedence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("THIRDEYE_CURSOR_ADMIN_API_KEY", raising=False)
        monkeypatch.delenv("CURSOR_ADMIN_API_KEY", raising=False)
        (tmp_path / "config.yaml").write_text(
            "cursor:\n  admin_api_key: yaml-key\n  api_base: https://yaml.example.com/\n",
            encoding="utf-8",
        )
        cfg = Config(root=tmp_path)
        assert resolve_admin_api_key(cfg) == "yaml-key"
        assert resolve_api_base(cfg) == "https://yaml.example.com"

        cfg_attr = SimpleNamespace(
            root=tmp_path,
            config_file=tmp_path / "config.yaml",
            cursor=SimpleNamespace(admin_api_key="attr-key", api_base="https://attr.example.com/"),
        )
        assert resolve_admin_api_key(cfg_attr) == "attr-key"  # type: ignore[arg-type]
        assert resolve_api_base(cfg_attr) == "https://attr.example.com"  # type: ignore[arg-type]

        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "cursor-env-key")
        assert resolve_admin_api_key(cfg_attr) == "cursor-env-key"  # type: ignore[arg-type]

        monkeypatch.setenv("THIRDEYE_CURSOR_ADMIN_API_KEY", "thirdeye-env-key")
        monkeypatch.setenv("THIRDEYE_CURSOR_API_BASE", "https://env.example.com/")
        assert resolve_admin_api_key(cfg_attr) == "thirdeye-env-key"  # type: ignore[arg-type]
        assert resolve_api_base(cfg_attr) == "https://env.example.com"  # type: ignore[arg-type]
        assert resolve_admin_api_key(cfg_attr, "explicit-key") == "explicit-key"  # type: ignore[arg-type]

    def test_missing_admin_key_graceful_noop(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("THIRDEYE_CURSOR_ADMIN_API_KEY", raising=False)
        monkeypatch.delenv("CURSOR_ADMIN_API_KEY", raising=False)
        cfg = Config(root=tmp_path)
        assert resolve_admin_api_key(cfg) is None
        assert resolve_api_base(cfg) == "https://api.cursor.com"

        result = sync_usage_window(cfg)
        assert result.fetched == 0
        assert result.appended == 0

        sd = session_dir(cfg.root, "cursor", "sess-1")
        assert enqueue_usage_sync_for_hook(cfg, sd, "sess-1", "/proj") is False
        assert not otel_jobs_dir(cfg.root).exists()


class TestAdminUsageClient:
    def test_basic_auth_pagination_and_no_secret_exposure(self) -> None:
        calls: list[tuple[str, dict[str, Any], dict[str, str]]] = []
        secret = "secret-admin-key-xyz"

        def transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            payload = json.loads(body.decode("utf-8"))
            calls.append((url, payload, headers))
            page = payload["page"]
            if page == 1:
                resp = {
                    "usageEvents": [_usage_event(event_id="e1")],
                    "pagination": {"numPages": 2, "currentPage": 1, "hasNextPage": True},
                }
            else:
                resp = {
                    "usageEvents": [_usage_event(event_id="e2")],
                    "pagination": {"numPages": 2, "currentPage": 2, "hasNextPage": False},
                }
            return 200, {"content-type": "application/json"}, json.dumps(resp).encode("utf-8")

        client = AdminUsageClient(
            secret,
            api_base="https://api.cursor.test/",
            transport=transport,
        )
        assert secret not in repr(client)

        events = list(
            client.iter_filtered_usage_events(
                start_date="2026-01-15T00:00:00Z",
                end_date="2026-01-15T23:59:59Z",
                cloud_agent_id="bc-agent-1",
                hosting_type="cloud",
                page_size=1,
            )
        )
        assert [ev["eventId"] for ev in events] == ["e1", "e2"]
        assert len(calls) == 2
        assert calls[0][0] == "https://api.cursor.test/teams/filtered-usage-events"
        expected_auth = "Basic " + base64.b64encode(f"{secret}:".encode()).decode("ascii")
        assert calls[0][2]["Authorization"] == expected_auth
        assert calls[0][1]["cloudAgentId"] == "bc-agent-1"
        assert calls[0][1]["hostingType"] == "cloud"
        assert calls[0][1]["startDate"] == 1768435200000
        assert calls[0][1]["endDate"] == 1768521599000
        assert isinstance(calls[0][1]["startDate"], int)
        assert isinstance(calls[0][1]["endDate"], int)

    def test_429_retry_with_retry_after_and_5xx_backoff(self) -> None:
        attempts = 0
        sleeps: list[float] = []

        def transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                return 429, {"Retry-After": "2.5"}, b"rate limited"
            if attempts == 2:
                return 503, {}, b"upstream unavailable"
            return (
                200,
                {},
                json.dumps({"usageEvents": [_usage_event(event_id="ok-after-retry")]}).encode(
                    "utf-8"
                ),
            )

        client = AdminUsageClient(
            "key-123",
            transport=transport,
            sleep=sleeps.append,
            base_backoff_s=1.0,
            max_retries=3,
        )
        resp = client.fetch_filtered_usage_events(page=1, page_size=10)
        assert resp["usageEvents"][0]["eventId"] == "ok-after-retry"
        assert attempts == 3
        assert sleeps == [2.5, 2.0]

    def test_401_raises_without_leaking_key(self) -> None:
        secret = "super-secret-cursor-key"

        def transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            raise urllib.error.HTTPError(url, 401, "Unauthorized", {}, None)  # type: ignore[arg-type]

        client = AdminUsageClient(secret, transport=transport, max_retries=0)
        with pytest.raises(AdminUsageAPIError) as exc_info:
            client.fetch_filtered_usage_events()
        assert exc_info.value.status == 401
        assert secret not in str(exc_info.value)


class TestTokenMathAndCorrelation:
    def test_cache_exclusive_to_cache_inclusive_math_and_providers(self, tmp_path: Path) -> None:
        assert infer_provider_name("claude-sonnet-4-20250514") == "anthropic"
        assert infer_provider_name("gpt-5") == "openai"
        assert infer_provider_name("o3-mini") == "openai"
        assert infer_provider_name("gemini-2.5-pro") == "google"
        assert infer_provider_name("grok-3") == "xai"
        assert infer_provider_name("cursor-small") == "cursor"

        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-math")
        events = [
            _usage_event(
                event_id="evt-math",
                model="claude-sonnet-4-20250514",
                input_tokens=1420,
                cache_read_tokens=12450,
                cache_write_tokens=820,
                output_tokens=310,
                cloud_agent_id="bc-math",
            )
        ]
        client = AdminUsageClient(
            "key",
            transport=lambda *_: (200, {}, json.dumps({"usageEvents": events}).encode("utf-8")),
        )

        result = sync_usage_window(cfg, export=False, client=client)
        assert result.appended == 1
        rows = list(UsageStore(sd).iter_rows())
        assert len(rows) == 1
        row = rows[0]
        assert row.call_id == "cursor-admin:evt-math"
        assert row.provider_name == "anthropic"
        assert row.input_tokens == 14690
        assert row.output_tokens == 310
        assert row.cache_read_input_tokens == 12450
        assert row.cache_creation_input_tokens == 820

    def test_correlation_cloud_agent_id_first_then_conversation_id(self, tmp_path: Path) -> None:
        cfg = Config(root=tmp_path)
        sd_agent = _make_session(cfg, "bc-primary")
        sd_conv_only = _make_session(cfg, "conv-fallback")
        sd_mapped = _make_session(cfg, "sess-mapped", cloud_agent_id="bc-mapped")
        # Also test meta.extra.cloud_agent_id mapping
        sd_meta = _make_session(cfg, "sess-meta")
        write_meta(
            meta_path(sd_meta),
            SessionMeta(
                session_id="sess-meta",
                platform="cursor",
                cwd="/repo",
                started_at="2026-01-15T10:00:00.000Z",
                ended_at=None,
                status="open",
                event_count=2,
                last_seq=1,
                last_ts="2026-01-15T10:00:01.000Z",
                extra={"cloud_agent_id": "bc-from-meta"},
            ),
        )

        events = [
            _usage_event(
                event_id="e-agent-wins",
                cloud_agent_id="bc-primary",
                conversation_id="conv-fallback",
            ),
            _usage_event(
                event_id="e-conv-fallback",
                cloud_agent_id="bc-unknown",
                conversation_id="conv-fallback",
            ),
            _usage_event(
                event_id="e-cloud-state",
                cloud_agent_id="bc-mapped",
            ),
            _usage_event(
                event_id="e-meta-extra",
                cloud_agent_id="bc-from-meta",
            ),
            _usage_event(
                event_id="e-unmatched",
                cloud_agent_id="bc-missing",
                conversation_id="conv-missing",
            ),
        ]
        client = AdminUsageClient(
            "key",
            transport=lambda *_: (200, {}, json.dumps({"usageEvents": events}).encode("utf-8")),
        )
        result = sync_usage_window(cfg, export=False, client=client)
        assert result.fetched == 5
        assert result.matched == 4
        assert result.unmatched == 1
        assert [r.call_id for r in UsageStore(sd_agent).iter_rows()] == [
            "cursor-admin:e-agent-wins"
        ]
        assert [r.call_id for r in UsageStore(sd_conv_only).iter_rows()] == [
            "cursor-admin:e-conv-fallback"
        ]
        assert [r.call_id for r in UsageStore(sd_mapped).iter_rows()] == [
            "cursor-admin:e-cloud-state"
        ]
        assert [r.call_id for r in UsageStore(sd_meta).iter_rows()] == ["cursor-admin:e-meta-extra"]

    def test_inline_hook_dedup_and_cross_surface_idempotency(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="tok"))
        sd = _make_session(cfg, "bc-dedup", with_turn_stop=True, generation_id="gen-inline")
        store = UsageStore(sd)
        store.append(
            [
                UsageRow(
                    session_id="bc-dedup",
                    seq=2,
                    call_id="gen-inline",
                    ts="2026-01-15T10:00:05.000Z",
                    platform="cursor",
                    provider_name="anthropic",
                    response_model="claude-sonnet-4-20250514",
                    input_tokens=5000,
                    output_tokens=100,
                )
            ]
        )
        store.write_state(last_cursor_generation_id="gen-inline", last_seq=2)

        spawned: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", spawned.append)

        events = [
            _usage_event(
                event_id="evt-inline-dup",
                cloud_agent_id="bc-dedup",
                generation_id="gen-inline",
            ),
            _usage_event(
                event_id="evt-new",
                cloud_agent_id="bc-dedup",
                generation_id="gen-admin-only",
            ),
        ]
        client = AdminUsageClient(
            "key",
            transport=lambda *_: (200, {}, json.dumps({"usageEvents": events}).encode("utf-8")),
        )

        first = sync_usage_window(cfg, export=True, client=client)
        assert first.skipped_inline == 1
        assert first.appended == 1
        assert first.exported == 1

        # Second sync with same events must not duplicate UsageStore rows or exports
        second = sync_usage_window(cfg, export=True, client=client)
        assert second.skipped_duplicate == 1
        assert second.skipped_inline == 1
        assert second.appended == 0
        assert second.exported == 0

        rows = list(store.iter_rows())
        assert [r.call_id for r in rows] == ["gen-inline", "cursor-admin:evt-new"]
        state = json.loads((sd / "cursor-admin-usage-state.json").read_text(encoding="utf-8"))
        assert state["seen_event_ids"] == ["evt-new"]
        assert state["last_sync_ts"] is not None
        assert len(spawned) == 1


class TestDebounceHooksAndRetries:
    def test_mid_run_debounce_and_force_bypass(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-debounce")
        monkeypatch.setenv("THIRDEYE_CURSOR_ADMIN_API_KEY", "test-key")
        monkeypatch.setenv("THIRDEYE_CURSOR_USAGE_DEBOUNCE_S", "30")

        assert should_poll_mid_run(sd, now=1000.0) is True
        assert should_poll_mid_run(sd, now=1010.0) is False
        assert should_poll_mid_run(sd, now=1029.9) is False
        assert should_poll_mid_run(sd, now=1030.0) is True

        spawned: list[list[str]] = []
        waited: list[list[str]] = []
        monkeypatch.setattr(
            admin_usage.proc, "spawn_detached", lambda argv, **_: spawned.append(argv)
        )
        monkeypatch.setattr(
            admin_usage.proc,
            "spawn_and_wait",
            lambda argv, **_: waited.append(argv) or True,
        )
        monkeypatch.setattr(admin_usage.time, "time", lambda: 2000.0)

        assert enqueue_usage_sync_for_hook(cfg, sd, "bc-debounce", "/repo") is True
        # Immediate second mid-run hook is debounced
        assert enqueue_usage_sync_for_hook(cfg, sd, "bc-debounce", "/repo") is False
        assert len(spawned) == 1

        # force=True bypasses debounce; wait=True uses spawn_and_wait
        assert (
            enqueue_usage_sync_for_hook(
                cfg,
                sd,
                "bc-debounce",
                "/repo",
                force=True,
                wait=True,
                cloud_agent_id="bc-debounce",
                turn_end_ts="2026-01-15T10:00:10.000Z",
                retry_delays=(5.0, 15.0),
            )
            is True
        )
        assert len(waited) == 1
        job_files = sorted(otel_jobs_dir(cfg.root).glob("*.json"))
        assert len(job_files) == 2
        forced_job = json.loads(Path(waited[0][-1]).read_text(encoding="utf-8"))
        assert forced_job["kind"] == "cursor_usage_sync"
        assert forced_job["force"] is True
        assert forced_job["retry_delays"] == [5.0, 15.0]
        assert forced_job["turn_end_ts"] == "2026-01-15T10:00:10.000Z"

    def test_run_usage_sync_job_retries_until_event_lands_or_stops_immediately(
        self, tmp_path: Path
    ) -> None:
        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-retry")
        # Pre-seed evt-old so attempt 1 returns 0 new rows and no event >= cutoff_dt.
        UsageStore(sd).append(
            [
                UsageRow(
                    session_id="bc-retry",
                    seq=1,
                    call_id="cursor-admin:evt-old",
                    ts="2026-01-15T09:59:50.000Z",
                    platform="cursor",
                    provider_name="anthropic",
                    response_model="claude-sonnet-4-20250514",
                    input_tokens=100,
                    output_tokens=10,
                )
            ]
        )

        # Case 1: no new event >= cutoff_dt initially, then event >= cutoff_dt lands on retry 2
        call_count = 0

        def delayed_transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                events = [
                    _usage_event(
                        event_id="evt-old",
                        timestamp="2026-01-15T09:59:50.000Z",
                        cloud_agent_id="bc-retry",
                    )
                ]
            elif call_count == 2:
                events = [
                    _usage_event(
                        event_id="evt-old",
                        timestamp="2026-01-15T09:59:50.000Z",
                        cloud_agent_id="bc-retry",
                    ),
                    _usage_event(
                        event_id="evt-settled",
                        timestamp="2026-01-15T10:00:12.000Z",
                        cloud_agent_id="bc-retry",
                    ),
                ]
            else:
                raise AssertionError(
                    "should stop retrying once turn_start_ts/turn_end_ts event lands"
                )
            return 200, {}, json.dumps({"usageEvents": events}).encode("utf-8")

        sleeps: list[float] = []
        client = AdminUsageClient("key", transport=delayed_transport)
        appended = run_usage_sync_job(
            cfg,
            {
                "session_id": "bc-retry",
                "session_dir": str(sd),
                "cloud_agent_id": "bc-retry",
                "turn_start_ts": "2026-01-15T10:00:00.000Z",
                "retry_delays": [5.0, 15.0, 30.0],
                "export": False,
            },
            client=client,
            sleep=sleeps.append,
        )
        assert appended == 1
        assert call_count == 2
        assert sleeps == [5.0]

        # Case 2: immediate visibility >= cutoff_dt OR result.appended > 0 -> zero sleeps
        sleeps_immediate: list[float] = []
        sd2 = _make_session(cfg, "bc-fast")
        fast_client = AdminUsageClient(
            "key",
            transport=lambda *_: (
                200,
                {},
                json.dumps(
                    {
                        "usageEvents": [
                            _usage_event(
                                event_id="evt-fast",
                                timestamp="2026-01-15T10:00:08.500Z",
                                cloud_agent_id="bc-fast",
                            )
                        ]
                    }
                ).encode("utf-8"),
            ),
        )
        appended_fast = run_usage_sync_job(
            cfg,
            {
                "session_id": "bc-fast",
                "session_dir": str(sd2),
                "cloud_agent_id": "bc-fast",
                "turn_end_ts": "2026-01-15T10:00:10.000Z",
                "retry_delays": [5.0, 15.0],
                "export": False,
            },
            client=fast_client,
            sleep=sleeps_immediate.append,
        )
        assert appended_fast == 1
        assert sleeps_immediate == []

    def test_run_usage_sync_job_fail_open_logs_error(self, tmp_path: Path) -> None:
        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-fail")

        def broken_transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            return 403, {}, b"forbidden"

        sleeps: list[float] = []
        client = AdminUsageClient("secret-key", transport=broken_transport, max_retries=0)
        appended = run_usage_sync_job(
            cfg,
            {
                "session_id": "bc-fail",
                "session_dir": str(sd),
                "cloud_agent_id": "bc-fail",
                "turn_end_ts": "2026-01-15T10:00:10.000Z",
                "retry_delays": [2.0],
                "export": False,
            },
            client=client,
            sleep=sleeps.append,
        )
        assert appended == 0
        assert sleeps == [2.0]
        log_entries = [
            json.loads(line)
            for line in usage_log_path(cfg.root).read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert len(log_entries) == 2
        assert log_entries[0]["phase"] == "cursor_admin_usage_sync"
        assert "secret-key" not in log_entries[0]["message"]


class TestSettlementScheduler:
    def test_offsets_and_mark_settled(self) -> None:
        scheduler = SettlementScheduler()
        assert scheduler.offsets == (15.0, 60.0, 300.0)

        scheduler.schedule("bc-1", "run-1", completed_at=1000.0)
        # Idempotent re-schedule for the same run does not reset progress
        assert scheduler.due_agents(1014.9) == []
        assert scheduler.due_agents(1015.0) == ["bc-1"]
        scheduler.schedule("bc-1", "run-1", completed_at=1000.0)
        assert scheduler.due_agents(1030.0) == []
        assert scheduler.due_agents(1060.0) == ["bc-1"]
        assert scheduler.due_agents(1299.9) == []
        assert scheduler.due_agents(1300.0) == ["bc-1"]
        assert scheduler.due_agents(1500.0) == []

        # mark_settled cancels remaining retries
        scheduler.schedule("bc-2", "run-2", completed_at=2000.0)
        assert scheduler.due_agents(2015.0) == ["bc-2"]
        assert scheduler.run_id_for("bc-2") == "run-2"
        scheduler.mark_settled("bc-2")
        assert scheduler.run_id_for("bc-2") is None
        assert scheduler.due_agents(2060.0) == []
        assert scheduler.due_agents(2300.0) == []

        # A subsequent new run on the same agent schedules cleanly
        scheduler.schedule("bc-2", "run-3", completed_at=3000.0)
        assert scheduler.due_agents(3015.0) == ["bc-2"]


class TestAccountingSpanIntegration:
    @pytest.fixture(autouse=True)
    def _reset_otel_state(self):
        otel_export._state["attempted"] = False
        otel_export._state["instance"] = None
        otel_export._state["id_generator"] = None
        yield
        otel_export._state["attempted"] = False
        otel_export._state["instance"] = None
        otel_export._state["id_generator"] = None

    def test_mid_run_session_accounting_and_post_turn_accounting_spans(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        logfire = pytest.importorskip("logfire")
        from logfire.testing import TestExporter
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        exporter = TestExporter()
        instance = logfire.configure(
            send_to_logfire=False,
            console=False,
            additional_span_processors=[SimpleSpanProcessor(exporter)],
            advanced=logfire.AdvancedOptions(id_generator=otel_export._id_generator()),
        )
        monkeypatch.setattr(otel_export, "_get_instance", lambda config, platform: instance)

        cfg = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="fake-token"))
        monkeypatch.setattr(Config, "load", lambda: cfg)

        # 1. Mid-run session (no turn_stop yet) -> export_session_accounting
        sd_mid = _make_session(cfg, "bc-mid", with_turn_stop=False)
        mid_spawned: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", mid_spawned.append)

        mid_client = AdminUsageClient(
            "key",
            transport=lambda *_: (
                200,
                {},
                json.dumps(
                    {
                        "usageEvents": [
                            _usage_event(
                                event_id="evt-mid",
                                cloud_agent_id="bc-mid",
                                charged_cents=3.5,
                                total_cents=4.0,
                                kind="INCLUDED_IN_PRO",
                            )
                        ]
                    }
                ).encode("utf-8"),
            ),
        )
        mid_res = sync_usage_window(cfg, export=True, client=mid_client)
        assert mid_res.exported == 1
        assert len(mid_spawned) == 1
        mid_job = json.loads(mid_spawned[0].read_text(encoding="utf-8"))
        assert mid_job["kind"] == "session_accounting"
        otel_export._export_session_accounting_inner(
            config=cfg,
            session_dir_=Path(mid_job["session_dir"]),
            session_id=mid_job["session_id"],
            platform=mid_job["platform"],
            cwd=mid_job["cwd"],
            accounting={
                "accounting_id": mid_job["accounting_id"],
                "usage": mid_job["usage"],
                "attribution_status": mid_job["attribution_status"],
                "agent_id": mid_job["agent_id"],
                "attributes": mid_job["attributes"],
            },
        )

        # 2. Post-turn session (has turn_stop) -> export_turn_accounting
        sd_turn = _make_session(
            cfg,
            "bc-turn",
            with_turn_stop=True,
            generation_id="gen-turn-1",
            turn_ts="2026-01-15T10:00:10.000Z",
        )
        turn_spawned: list[Path] = []
        monkeypatch.setattr(otel_export, "_spawn", turn_spawned.append)

        turn_client = AdminUsageClient(
            "key",
            transport=lambda *_: (
                200,
                {},
                json.dumps(
                    {
                        "usageEvents": [
                            _usage_event(
                                event_id="evt-turn",
                                timestamp="2026-01-15T10:00:08.000Z",
                                cloud_agent_id="bc-turn",
                                charged_cents=7.25,
                                total_cents=8.5,
                                kind="USAGE_BASED",
                            )
                        ]
                    }
                ).encode("utf-8"),
            ),
        )
        turn_res = sync_usage_window(cfg, export=True, client=turn_client)
        assert turn_res.exported == 1
        assert len(turn_spawned) == 1
        turn_job = json.loads(turn_spawned[0].read_text(encoding="utf-8"))
        assert turn_job["kind"] == "turn_accounting"
        # user_message is at seq=1, so turn_id="1"
        assert turn_job["turn_id"] == "1"
        expected_turn_span_id = turn_span_id("cursor", "bc-turn", 1)
        assert turn_job["turn_span_id"] == str(expected_turn_span_id)

        otel_export._export_turn_accounting_inner(
            config=cfg,
            session_dir_=Path(turn_job["session_dir"]),
            session_id=turn_job["session_id"],
            platform=turn_job["platform"],
            cwd=turn_job["cwd"],
            turn_id=turn_job["turn_id"],
            turn_span_id=turn_job["turn_span_id"],
            accounting={
                "accounting_id": turn_job["accounting_id"],
                "usage": turn_job["usage"],
                "attribution_status": turn_job["attribution_status"],
                "agent_id": turn_job["agent_id"],
                "attributes": turn_job["attributes"],
            },
        )

        spans = exporter.exported_spans_as_dict()
        accounting_spans = [s for s in spans if s["name"] == "accounting"]
        assert len(accounting_spans) == 2

        by_sid = {s["attributes"]["gen_ai.conversation.id"]: s for s in accounting_spans}
        mid_span = by_sid["bc-mid"]
        assert mid_span["context"]["trace_id"] == trace_id_for_session("cursor", "bc-mid")
        assert mid_span["parent"]["span_id"] == root_span_id_for_session("cursor", "bc-mid")
        assert mid_span["attributes"]["cursor.billing.charged_cents"] == 3.5
        assert mid_span["attributes"]["cursor.billing.total_cents"] == 4.0
        assert mid_span["attributes"]["cursor.billing.kind"] == "INCLUDED_IN_PRO"
        assert mid_span["attributes"]["cursor.cloud_agent_id"] == "bc-mid"
        assert mid_span["attributes"]["gen_ai.usage.input_tokens"] == 14690

        turn_span = by_sid["bc-turn"]
        assert turn_span["context"]["trace_id"] == trace_id_for_session("cursor", "bc-turn")
        assert turn_span["parent"]["span_id"] == expected_turn_span_id
        assert turn_span["attributes"]["thirdeye.turn.id"] == "1"
        assert turn_span["attributes"]["cursor.billing.charged_cents"] == 7.25
        assert turn_span["attributes"]["cursor.billing.total_cents"] == 8.5
        assert turn_span["attributes"]["cursor.billing.kind"] == "USAGE_BASED"
        assert turn_span["attributes"]["cursor.cloud_agent_id"] == "bc-turn"
        assert turn_span["attributes"]["gen_ai.usage.input_tokens"] == 14690
        assert sd_mid.is_dir() and sd_turn.is_dir()


class TestAutomaticUsageWiringIntegration:
    def test_otel_worker_dispatches_cursor_usage_sync_job(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye import otel_worker

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        jobs_dir = otel_jobs_dir(tmp_path)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_path = jobs_dir / "usage-sync-1.json"
        payload = {
            "kind": "cursor_usage_sync",
            "session_dir": str(tmp_path / "sessions" / "cursor" / "bc-1"),
            "session_id": "bc-1",
            "cwd": "/proj",
            "cloud_agent_id": "bc-1",
            "retry_delays": [],
        }
        job_path.write_text(json.dumps(payload), encoding="utf-8")

        called: list[tuple[Path, dict[str, Any]]] = []
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.admin_usage.run_usage_sync_job",
            lambda cfg, job_payload: called.append((cfg.root, job_payload)) or 1,
        )

        otel_worker._process_job(job_path)
        assert not job_path.exists()
        assert len(called) == 1
        assert called[0][0] == tmp_path
        assert called[0][1]["kind"] == "cursor_usage_sync"
        assert called[0][1]["cloud_agent_id"] == "bc-1"

    def test_cursor_hook_enqueues_mid_run_and_end_of_run_only_with_admin_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye.platforms.cursor import hook

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        spawned: list[Path] = []
        monkeypatch.setattr(admin_usage, "_spawn_worker", lambda p, wait=False: spawned.append(p))

        base_payload: dict[str, Any] = {
            "conversation_id": "bc-hook-1",
            "generation_id": "gen-1",
            "cwd": "/proj",
            "cloud_agent_id": "bc-hook-1",
        }
        # Without CURSOR_ADMIN_API_KEY, hook enqueueing is a no-op.
        hook._after_response(dict(base_payload, hook_event_name="afterAgentResponse", text="hi"))
        assert spawned == []

        # With CURSOR_ADMIN_API_KEY, afterAgentResponse enqueues mid-run job and stop forces end-of-run.
        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "adm-key")
        hook._after_response(dict(base_payload, hook_event_name="afterAgentResponse", text="hi"))
        assert len(spawned) == 1
        mid_job = json.loads(spawned[0].read_text(encoding="utf-8"))
        assert mid_job["kind"] == "cursor_usage_sync"
        assert mid_job["force"] is False
        assert mid_job["cloud_agent_id"] == "bc-hook-1"

        hook._stop(dict(base_payload, hook_event_name="stop", status="completed"))
        assert len(spawned) == 2
        end_job = json.loads(spawned[1].read_text(encoding="utf-8"))
        assert end_job["kind"] == "cursor_usage_sync"
        assert end_job["force"] is True
        assert end_job["retry_delays"] == [5.0, 20.0]

    def test_watch_cloud_agents_schedules_settlement_and_polls_due_usage(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye.platforms.cursor.cloud import watch
        from thirdeye.platforms.cursor.cloud.admin_usage import AdminUsageSyncResult
        from thirdeye.platforms.cursor.cloud.stream import RunSyncOutcome

        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "adm-key")
        monkeypatch.setattr(watch, "_SLEEP", lambda _: None)
        monkeypatch.setattr(
            watch,
            "SettlementScheduler",
            lambda: SettlementScheduler(offsets=(0.0,), now_fn=lambda: 1000.0),
        )

        outcome = RunSyncOutcome(
            agent_id="bc-watch",
            run_id="run-1",
            status="COMPLETED",
            finalized=True,
            events_written=1,
            events_processed=1,
            last_event_id=None,
            turn_stop_seq=1,
            exported=False,
            cwd="/repo",
        )

        def fake_sync(cfg, client, **kwargs):
            on_done = kwargs.get("on_run_completed")
            if on_done is not None:
                on_done("bc-watch", "run-1", outcome)
            return SimpleNamespace(
                agents_seen=1,
                runs_seen=1,
                runs_synced=1,
                runs_skipped=0,
                runs_active=0,
                runs_errored=0,
                high_water_ts=None,
                last_sync_ts="2026-01-15T10:00:00.000Z",
                outcomes=(outcome,),
            )

        monkeypatch.setattr(watch, "sync_cloud_agents", fake_sync)
        monkeypatch.setattr(watch, "_stream_active_runs", lambda *a, **kw: None)

        usage_calls: list[dict[str, Any]] = []

        def fake_usage_sync(cfg, **kwargs):
            usage_calls.append(kwargs)
            return AdminUsageSyncResult(fetched=1, matched=1, appended=1)

        monkeypatch.setattr(watch, "sync_usage_window", fake_usage_sync)

        cfg = Config(root=tmp_path)
        fake_client = SimpleNamespace()
        watch.watch_cloud_agents(cfg, client=fake_client, interval=0.1, max_cycles=1)  # type: ignore[arg-type]

        assert len(usage_calls) == 1
        assert usage_calls[0]["agent_id"] == "bc-watch"

    def test_cursor_cli_sync_usage_and_no_usage_flags(self) -> None:
        from click.testing import CliRunner

        from thirdeye.cli import main

        runner = CliRunner()
        res_usage = runner.invoke(main, ["cursor", "sync-usage", "--help"])
        assert res_usage.exit_code == 0
        for flag in ("--since", "--until", "--agent-id", "--no-export"):
            assert flag in res_usage.output

        for sub in ("sync", "watch"):
            res = runner.invoke(main, ["cursor", sub, "--help"])
            assert res.exit_code == 0
            assert "--no-usage" in res.output


class TestRemediationCoverage:
    def test_epoch_ms_date_conversion_and_validation(self) -> None:
        from datetime import UTC, datetime

        captured: list[dict[str, Any]] = []

        def transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            captured.append(json.loads(body.decode("utf-8")))
            return 200, {}, json.dumps({"usageEvents": []}).encode("utf-8")

        client = AdminUsageClient("key", transport=transport)
        dt_start = datetime(2026, 1, 15, 0, 0, 0, tzinfo=UTC)
        dt_end = datetime(2026, 1, 15, 1, 0, 0, tzinfo=UTC)
        client.fetch_filtered_usage_events(start_date=dt_start, end_date=dt_end)
        client.fetch_filtered_usage_events(start_date=1768435200, end_date=1768438800.5)
        client.fetch_filtered_usage_events(start_date=1768435200123, end_date="1768438800456")
        assert captured[0]["startDate"] == 1768435200000
        assert captured[0]["endDate"] == 1768438800000
        assert captured[1]["startDate"] == 1768435200000
        assert captured[1]["endDate"] == 1768438800500
        assert captured[2]["startDate"] == 1768435200123
        assert captured[2]["endDate"] == 1768438800456

        for bad in ("not-a-date", "", True, -5, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                client.fetch_filtered_usage_events(start_date=bad)  # type: ignore[arg-type]

    def test_bounded_defaults_job_cli_and_watch(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from thirdeye.cli import main
        from thirdeye.platforms.cursor.cloud import cli_helpers, watch
        from thirdeye.platforms.cursor.cloud.admin_usage import AdminUsageSyncResult
        from thirdeye.platforms.cursor.cloud.stream import RunSyncOutcome

        # 1. run_usage_sync_job defaults since from meta.started_at - 60s and until to now
        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-bounds")
        write_meta(
            meta_path(sd),
            SessionMeta(
                session_id="bc-bounds",
                platform="cursor",
                cwd="/repo/project",
                started_at="2026-01-15T10:00:00.000Z",
                ended_at=None,
                status="open",
                event_count=2,
                last_seq=1,
                last_ts="2026-01-15T10:00:01.000Z",
            ),
        )
        job_payloads: list[dict[str, Any]] = []

        def job_transport(
            url: str, body: bytes, headers: dict[str, str], timeout: float
        ) -> tuple[int, dict[str, str], bytes]:
            job_payloads.append(json.loads(body.decode("utf-8")))
            return 200, {}, json.dumps({"usageEvents": []}).encode("utf-8")

        run_usage_sync_job(
            cfg,
            {"session_id": "bc-bounds", "session_dir": str(sd), "export": False},
            client=AdminUsageClient("key", transport=job_transport),
        )
        assert len(job_payloads) == 1
        # _make_session starts at 2026-01-15T10:00:00.000Z -> -60s = 09:59:00.000Z (1768471140000)
        assert job_payloads[0]["startDate"] == 1768471140000
        assert isinstance(job_payloads[0]["endDate"], int)
        assert job_payloads[0]["endDate"] > job_payloads[0]["startDate"]

        # Without meta.started_at, falls back to trailing 6h
        sd_nometa = tmp_path / "sessions" / "cursor" / "bc-nometa"
        sd_nometa.mkdir(parents=True)
        run_usage_sync_job(
            cfg,
            {"session_id": "bc-nometa", "session_dir": str(sd_nometa), "export": False},
            client=AdminUsageClient("key", transport=job_transport),
        )
        delta_ms = job_payloads[1]["endDate"] - job_payloads[1]["startDate"]
        assert 5.9 * 3600 * 1000 <= delta_ms <= 6.1 * 3600 * 1000

        # 2. cli_helpers:sync_usage_cmd defaults since to trailing 24h when omitted (with or without --agent-id)
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        cli_calls: list[dict[str, Any]] = []

        def fake_cli_sync(config: Config, **kwargs: Any) -> AdminUsageSyncResult:
            cli_calls.append(kwargs)
            return AdminUsageSyncResult()

        monkeypatch.setattr(cli_helpers, "sync_usage_window", fake_cli_sync)
        runner = CliRunner()
        res1 = runner.invoke(main, ["cursor", "sync-usage"])
        res2 = runner.invoke(main, ["cursor", "sync-usage", "--agent-id", "bc-only"])
        assert res1.exit_code == 0
        assert res2.exit_code == 0
        assert len(cli_calls) == 2
        for call in cli_calls:
            since_dt = admin_usage._parse_ts(call["since"])
            until_dt = admin_usage._parse_ts(call["until"])
            assert since_dt is not None and until_dt is not None
            hours = (until_dt - since_dt).total_seconds() / 3600.0
            assert 23.9 <= hours <= 24.1

        # 3. watch_cloud_agents passes bounded since (meta.started_at - 60s) to sync_usage_window
        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "adm-key")
        monkeypatch.setattr(watch, "_SLEEP", lambda _: None)
        monkeypatch.setattr(
            watch,
            "SettlementScheduler",
            lambda: SettlementScheduler(offsets=(0.0,), now_fn=lambda: 1000.0),
        )
        outcome = RunSyncOutcome(
            agent_id="bc-bounds",
            run_id="run-1",
            status="COMPLETED",
            finalized=True,
            events_written=1,
            events_processed=1,
            last_event_id=None,
            turn_stop_seq=1,
            exported=False,
            cwd="/repo",
        )
        monkeypatch.setattr(
            watch,
            "sync_cloud_agents",
            lambda cfg, client, **kw: (
                (
                    kw["on_run_completed"]("bc-bounds", "run-1", outcome)
                    if kw.get("on_run_completed")
                    else None
                )
                or SimpleNamespace(
                    agents_seen=1,
                    runs_seen=1,
                    runs_synced=1,
                    runs_skipped=0,
                    runs_active=0,
                    runs_errored=0,
                    high_water_ts=None,
                    last_sync_ts="2026-01-15T10:00:00.000Z",
                    outcomes=(outcome,),
                )
            ),
        )
        monkeypatch.setattr(watch, "_stream_active_runs", lambda *a, **kw: None)
        watch_calls: list[dict[str, Any]] = []
        monkeypatch.setattr(
            watch,
            "sync_usage_window",
            lambda cfg, **kw: watch_calls.append(kw) or AdminUsageSyncResult(appended=1),
        )
        watch.watch_cloud_agents(cfg, client=SimpleNamespace(), interval=0.1, max_cycles=1)  # type: ignore[arg-type]
        assert len(watch_calls) == 1
        assert watch_calls[0]["since"] == "2026-01-15T09:59:00.000Z"

    def test_hook_turn_start_ts_and_session_end_dedupe(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye.platforms.cursor import hook

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "adm-key")
        spawned: list[Path] = []
        monkeypatch.setattr(
            admin_usage, "_spawn_worker", lambda p, wait=False: spawned.append(p) or True
        )

        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-hook-ts", with_turn_stop=False, generation_id="gen-h1")
        assert sd.is_dir()

        base = {
            "conversation_id": "bc-hook-ts",
            "generation_id": "gen-h1",
            "cwd": "/repo/project",
            "cloud_agent_id": "bc-hook-ts",
        }
        hook._stop(dict(base, hook_event_name="stop", status="completed"))
        assert len(spawned) == 1
        stop_job = json.loads(spawned[0].read_text(encoding="utf-8"))
        assert stop_job["platform"] == "cursor"
        # user_message in _make_session is at 2026-01-15T10:00:01.000Z -> -5s = 09:59:56.000Z
        assert stop_job["turn_start_ts"] == "2026-01-15T09:59:56.000Z"

        # Immediate sessionEnd within 10s must skip duplicate forced sync
        hook._session_end(dict(base, hook_event_name="sessionEnd"))
        assert len(spawned) == 1

    def test_in_process_export_and_spawn_timeout_warning(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="tok"))
        sd = _make_session(cfg, "bc-inproc", with_turn_stop=True, generation_id="gen-inproc")

        # Fail if out-of-process export wrappers are called
        monkeypatch.setattr(
            admin_usage,
            "export_turn_accounting",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should export in-process")),
        )
        monkeypatch.setattr(
            admin_usage,
            "export_session_accounting",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should export in-process")),
        )
        inproc_calls: list[str] = []
        monkeypatch.setattr(
            otel_export,
            "_export_turn_accounting_inner",
            lambda **kw: inproc_calls.append(f"turn:{kw['turn_id']}"),
        )
        monkeypatch.setattr(
            otel_export,
            "_export_session_accounting_inner",
            lambda **kw: inproc_calls.append("session"),
        )

        events = [
            _usage_event(
                event_id="evt-inproc-turn",
                timestamp="2026-01-15T10:00:05.000Z",
                cloud_agent_id="bc-inproc",
            ),
            _usage_event(
                event_id="evt-inproc-sess",
                timestamp="2026-01-15T10:05:00.000Z",
                cloud_agent_id="bc-inproc",
            ),
        ]
        client = AdminUsageClient(
            "key",
            transport=lambda *_: (200, {}, json.dumps({"usageEvents": events}).encode("utf-8")),
        )
        appended = run_usage_sync_job(
            cfg,
            {
                "session_id": "bc-inproc",
                "session_dir": str(sd),
                "cloud_agent_id": "bc-inproc",
                "export": True,
            },
            client=client,
        )
        assert appended == 2
        assert inproc_calls == ["turn:1", "session"]

        # Timeout warning when wait=True and spawn_and_wait returns False
        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "adm-key")
        monkeypatch.setattr(admin_usage.proc, "spawn_and_wait", lambda argv, timeout_s=3.0: False)
        assert (
            enqueue_usage_sync_for_hook(cfg, sd, "bc-inproc", "/repo", force=True, wait=True)
            is True
        )
        entries = [
            json.loads(line)
            for line in usage_log_path(cfg.root).read_text(encoding="utf-8").splitlines()
            if line
        ]
        assert any(
            e["phase"] == "cursor_admin_usage_spawn" and e["level"] == "warn" for e in entries
        )

    def test_generationless_inline_dedupe_and_zero_token_placeholder(self, tmp_path: Path) -> None:
        cfg = Config(root=tmp_path)
        sd_real = _make_session(
            cfg, "bc-genless-real", with_turn_stop=True, generation_id="gen-real"
        )
        store_real = UsageStore(sd_real)
        store_real.append(
            [
                UsageRow(
                    session_id="bc-genless-real",
                    seq=2,
                    call_id="gen-real",
                    ts="2026-01-15T10:00:05.000Z",
                    platform="cursor",
                    provider_name="anthropic",
                    response_model="claude-sonnet-4-20250514",
                    input_tokens=100,
                    output_tokens=20,
                )
            ]
        )

        sd_zero = _make_session(
            cfg, "bc-genless-zero", with_turn_stop=True, generation_id="gen-zero"
        )
        store_zero = UsageStore(sd_zero)
        store_zero.append(
            [
                UsageRow(
                    session_id="bc-genless-zero",
                    seq=2,
                    call_id="gen-zero",
                    ts="2026-01-15T10:00:05.000Z",
                    platform="cursor",
                    provider_name="anthropic",
                    response_model="claude-sonnet-4-20250514",
                    input_tokens=0,
                    output_tokens=0,
                )
            ]
        )
        store_zero.write_state(last_cursor_generation_id="gen-zero", last_seq=2)

        events = [
            # No generationId -> matches gen-real via turn window -> skipped_inline
            _usage_event(
                event_id="evt-omits-gen-real",
                timestamp="2026-01-15T10:00:05.000Z",
                cloud_agent_id="bc-genless-real",
            ),
            # Zero-token placeholder must NOT block Admin usage
            _usage_event(
                event_id="evt-zero-ok",
                timestamp="2026-01-15T10:00:05.000Z",
                cloud_agent_id="bc-genless-zero",
                generation_id="gen-zero",
            ),
        ]
        client = AdminUsageClient(
            "key",
            transport=lambda *_: (200, {}, json.dumps({"usageEvents": events}).encode("utf-8")),
        )
        res = sync_usage_window(cfg, export=False, client=client)
        assert res.skipped_inline == 1
        assert res.appended == 1
        assert [r.call_id for r in store_zero.iter_rows()] == [
            "gen-zero",
            "cursor-admin:evt-zero-ok",
        ]

    def test_path_traversal_rejection_filter_isolation_and_state_persistence(
        self, tmp_path: Path
    ) -> None:
        cfg = Config(root=tmp_path)
        sd_target = _make_session(cfg, "conv-target")
        sd_other = _make_session(cfg, "conv-other")
        outside = tmp_path / "outside"
        outside.mkdir()

        # 1. Path traversal values never match outside directories
        traversal_events = [
            _usage_event(event_id="e-trav-1", cloud_agent_id="../../outside"),
            _usage_event(event_id="e-trav-2", conversation_id="../outside"),
        ]
        res_trav = sync_usage_window(
            cfg,
            export=False,
            client=AdminUsageClient(
                "key",
                transport=lambda *_: (
                    200,
                    {},
                    json.dumps({"usageEvents": traversal_events}).encode("utf-8"),
                ),
            ),
        )
        assert res_trav.unmatched == 2
        assert res_trav.matched == 0

        # 2. _event_matches_filter isolation + cloud_agent_id persistence across calls
        events_filter = [
            # Event has no cloudAgentId, belongs to conv-target
            _usage_event(event_id="e-target-no-agent", conversation_id="conv-target"),
            # Event has no cloudAgentId, belongs to unrelated conv-other
            _usage_event(event_id="e-unrelated-no-agent", conversation_id="conv-other"),
        ]
        res_scoped = sync_usage_window(
            cfg,
            agent_id="bc-persisted-agent",
            conversation_id="conv-target",
            export=False,
            client=AdminUsageClient(
                "key",
                transport=lambda *_: (
                    200,
                    {},
                    json.dumps({"usageEvents": events_filter}).encode("utf-8"),
                ),
            ),
        )
        assert res_scoped.matched == 1
        assert res_scoped.appended == 1
        assert [r.call_id for r in UsageStore(sd_target).iter_rows()] == [
            "cursor-admin:e-target-no-agent"
        ]
        assert list(UsageStore(sd_other).iter_rows()) == []

        # Future CLI-style sync without conversation_id correlates via persisted cloud_agent_id
        res_cli_followup = sync_usage_window(
            cfg,
            export=False,
            client=AdminUsageClient(
                "key",
                transport=lambda *_: (
                    200,
                    {},
                    json.dumps(
                        {
                            "usageEvents": [
                                _usage_event(
                                    event_id="e-followup",
                                    cloud_agent_id="bc-persisted-agent",
                                )
                            ]
                        }
                    ).encode("utf-8"),
                ),
            ),
        )
        assert res_cli_followup.matched == 1
        assert res_cli_followup.appended == 1
        assert [r.call_id for r in UsageStore(sd_target).iter_rows()] == [
            "cursor-admin:e-target-no-agent",
            "cursor-admin:e-followup",
        ]

    def test_watch_settlement_does_not_mark_settled_on_matched_duplicate_only(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye.platforms.cursor.cloud import watch
        from thirdeye.platforms.cursor.cloud.admin_usage import AdminUsageSyncResult
        from thirdeye.platforms.cursor.cloud.stream import RunSyncOutcome

        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "adm-key")
        monkeypatch.setattr(watch, "_SLEEP", lambda _: None)
        now_box = [1000.0]
        monkeypatch.setattr(
            watch,
            "SettlementScheduler",
            lambda: SettlementScheduler(offsets=(15.0, 60.0), now_fn=lambda: now_box[0]),
        )
        outcome = RunSyncOutcome(
            agent_id="bc-wset",
            run_id="run-1",
            status="COMPLETED",
            finalized=True,
            events_written=1,
            events_processed=1,
            last_event_id=None,
            turn_stop_seq=1,
            exported=False,
            cwd="/repo",
        )

        def fake_sync(cfg, client, **kwargs):
            if kwargs.get("on_run_completed"):
                kwargs["on_run_completed"]("bc-wset", "run-1", outcome)
            return SimpleNamespace(
                agents_seen=1,
                runs_seen=1,
                runs_synced=1,
                runs_skipped=0,
                runs_active=0,
                runs_errored=0,
                high_water_ts=None,
                last_sync_ts="2026-01-15T10:00:00.000Z",
                outcomes=(outcome,),
            )

        monkeypatch.setattr(watch, "sync_cloud_agents", fake_sync)
        monkeypatch.setattr(watch, "_stream_active_runs", lambda *a, **kw: None)

        call_num = 0

        def fake_usage_sync(cfg, **kwargs):
            nonlocal call_num
            call_num += 1
            if call_num == 1:
                # Immediate poll sees old matched duplicate (appended=0) -> must NOT mark_settled!
                now_box[0] = 1015.0
                return AdminUsageSyncResult(fetched=1, matched=1, skipped_duplicate=1, appended=0)
            # Offset 15s fires because it was NOT settled early
            return AdminUsageSyncResult(fetched=1, matched=1, appended=1)

        monkeypatch.setattr(watch, "sync_usage_window", fake_usage_sync)
        watch.watch_cloud_agents(
            Config(root=tmp_path), client=SimpleNamespace(), interval=0.1, max_cycles=2
        )  # type: ignore[arg-type]
        assert call_num == 2

    def test_billing_attributes_cached_only_and_window_broadening(self, tmp_path: Path) -> None:
        cfg = Config(root=tmp_path)
        # Historical meta timestamps while events.alog has wall-clock "now" timestamps
        sd = _make_session(
            cfg,
            "bc-hist",
            with_turn_stop=True,
            generation_id="gen-hist",
            turn_ts="2026-12-07T18:00:05.000Z",
        )
        write_meta(
            meta_path(sd),
            SessionMeta(
                session_id="bc-hist",
                platform="cursor",
                cwd="/repo",
                started_at="2026-01-15T10:00:00.000Z",
                ended_at="2026-01-15T10:05:00.000Z",
                status="closed",
                event_count=3,
                last_seq=2,
                last_ts="2026-12-07T18:00:05.000Z",
            ),
        )
        event = {
            "eventId": "evt-cached-only",
            "timestamp": "2026-01-15T10:02:00.000Z",
            "model": "claude-sonnet-4-20250514",
            "cloudAgentId": "bc-hist",
            "cursorTokenFee": 1.25,
            "requestsCosts": 0.5,
            "tokenUsage": {
                # inputTokens omitted, cacheReadTokens present alongside outputTokens
                "cacheReadTokens": 2000,
                "cacheWriteTokens": 500,
                "outputTokens": 150,
                "totalCents": 3.0,
            },
            "chargedCents": 0.0,
            "kind": "INCLUDED_IN_PRO",
        }
        row, attrs = admin_usage._normalize_usage_event(
            event,
            session_id="bc-hist",
            seq=2,
            event_id="evt-cached-only",
            event_ts="2026-01-15T10:02:00.000Z",
        ) or (None, None)
        assert row is not None and attrs is not None
        assert row.input_tokens == 2500
        assert row.output_tokens == 150
        # chargedCents is 0.0, so operation.cost falls back to totalCents / 100.0
        assert attrs["operation.cost"] == pytest.approx(0.03)
        assert attrs["cursor.billing.token_fee_cents"] == 1.25
        assert attrs["cursor.billing.requests_costs"] == 0.5

        windows = admin_usage._build_turn_windows(sd, "bc-hist")
        matched_window = admin_usage._match_turn_window(
            windows, event=event, event_ts="2026-01-15T10:02:00.000Z"
        )
        assert matched_window is not None
        assert matched_window.turn_id == "1"

        # _optional_int guards negative/NaN/overflow
        assert admin_usage._optional_int(-1) is None
        assert admin_usage._optional_int(float("nan")) is None
        assert admin_usage._optional_int("inf") is None
        assert admin_usage._optional_int("bad") is None

    def test_http_resilience_redirect_socket_retry_and_windows_ts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import http.client

        # 1. api_base validation
        for bad_base in (
            "http://api.cursor.com",
            "https://user:pass@api.cursor.com",
            "https://api.cursor.com?foo=bar",
            "https://api.cursor.com#frag",
            "ftp://api.cursor.com",
        ):
            with pytest.raises(ValueError):
                AdminUsageClient("key", api_base=bad_base)
        AdminUsageClient("key", api_base="http://127.0.0.1:8080")
        AdminUsageClient("key", api_base="http://localhost:9000")

        # 2. _NoRedirectHandler rejects redirects
        req = admin_usage.urllib.request.Request(
            "https://api.cursor.com/teams/filtered-usage-events"
        )
        with pytest.raises(urllib.error.HTTPError) as redir_exc:
            admin_usage._NoRedirectHandler().redirect_request(
                req,
                None,
                302,
                "Found",
                {},
                "https://evil.example/steal",  # type: ignore[arg-type]
            )
        assert redir_exc.value.code == 302

        # 3. Retry-After capped at 60s
        assert admin_usage._parse_retry_after({"Retry-After": "999"}) == 60.0

        # 4. Retry on HTTPException / TimeoutError / OSError without leaking key
        secret = "super-secret-socket-key"
        attempts = 0
        sleeps: list[float] = []

        def flaky_transport(url, body, headers, timeout):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise TimeoutError(f"timed out with {secret}")
            if attempts == 2:
                raise http.client.RemoteDisconnected("closed")
            return 200, {}, json.dumps({"usageEvents": []}).encode("utf-8")

        client = AdminUsageClient(
            secret,
            transport=flaky_transport,
            sleep=sleeps.append,
            base_backoff_s=0.5,
            max_retries=3,
        )
        assert client.fetch_filtered_usage_events() == {"usageEvents": []}
        assert attempts == 3
        assert sleeps == [0.5, 1.0]

        with pytest.raises(AdminUsageAPIError) as err:
            AdminUsageClient(
                secret,
                transport=lambda *a: (_ for _ in ()).throw(OSError(f"boom {secret}")),
                max_retries=0,
            ).fetch_filtered_usage_events()
        assert secret not in str(err.value)

        # 5. _normalize_timestamp Windows safety
        assert admin_usage._normalize_timestamp("1768435205123.5") == "2026-01-15T00:00:05.123Z"
        for edge in (float("nan"), float("inf"), -1, 10**20):
            normalized = admin_usage._normalize_timestamp(edge)
            assert normalized.endswith("Z")

    def test_usage_reset_cleans_admin_state_and_allows_resync(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from thirdeye.commands.usage import usage

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        cfg = Config(root=tmp_path)
        sd = _make_session(cfg, "bc-reset")
        events = [_usage_event(event_id="evt-r1", cloud_agent_id="bc-reset")]
        client = AdminUsageClient(
            "key",
            transport=lambda *_: (200, {}, json.dumps({"usageEvents": events}).encode("utf-8")),
        )
        assert sync_usage_window(cfg, export=False, client=client).appended == 1
        state_file = sd / "cursor-admin-usage-state.json"
        lock_file = sd / "cursor-admin-usage-state.lock"
        assert state_file.exists()

        # Deleting usage.jsonl alone still allows re-append (seen_event_ids doesn't block)
        (sd / "usage.jsonl").unlink()
        assert sync_usage_window(cfg, export=False, client=client).appended == 1

        # usage reset --yes removes usage.jsonl + cursor-admin-usage-state.json + .lock
        monkeypatch.setattr("thirdeye.commands.usage.find_orphaned_hooks", lambda: [])
        res = CliRunner().invoke(usage, ["reset", "--yes"])
        assert res.exit_code == 0
        assert not (sd / "usage.jsonl").exists()
        assert not state_file.exists()
        assert not lock_file.exists()

        # Re-sync after full reset repopulates cleanly
        assert sync_usage_window(cfg, export=False, client=client).appended == 1
