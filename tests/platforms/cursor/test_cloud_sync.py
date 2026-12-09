"""Hermetic tests for Cursor Cloud sync, watch, and CLI helpers."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import click
import pytest
from click.testing import CliRunner

from thirdeye.config import Config, LogfireSettings
from thirdeye.paths import session_dir
from thirdeye.platforms.cursor import install as cursor_install
from thirdeye.platforms.cursor.cloud import watch as watch_mod
from thirdeye.platforms.cursor.cloud.cli_helpers import status_cmd, sync_cmd, watch_cmd
from thirdeye.platforms.cursor.cloud.client import (
    CursorCloudApiError,
    CursorCloudClient,
    SSEEvent,
)
from thirdeye.platforms.cursor.cloud.config import CursorCloudConfig
from thirdeye.platforms.cursor.cloud.state import read_cloud_state, read_sync_state
from thirdeye.platforms.cursor.cloud.stream import stream_run_to_store
from thirdeye.platforms.cursor.cloud.sync import sync_cloud_agents
from thirdeye.platforms.cursor.cloud.watch import watch_cloud_agents
from thirdeye.reader import SessionReader


class _FakeJsonResponse:
    def __init__(self, payload: dict[str, Any], status: int = 200) -> None:
        self.status = status
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))
        self.headers: dict[str, str] = {}

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def getcode(self) -> int:
        return self.status

    def close(self) -> None:
        pass


class TestSyncCloudAgents:
    def test_paginates_reconstructs_and_is_idempotent(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        exported: list[dict[str, Any]] = []
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda config, sd, sid, platform, cwd, turn: exported.append(turn),
        )

        def _transport(req: Any, timeout: float) -> _FakeJsonResponse:
            url = req.full_url
            if url.endswith("/v1/agents?limit=2"):
                return _FakeJsonResponse(
                    {
                        "agents": [
                            {
                                "id": "bc_old",
                                "status": "COMPLETED",
                                "updatedAt": "2026-05-01T00:00:00Z",
                            }
                        ],
                        "nextCursor": "page2",
                    }
                )
            if url.endswith("/v1/agents?limit=2&cursor=page2"):
                return _FakeJsonResponse(
                    {
                        "agents": [
                            {
                                "id": "bc_new",
                                "status": "COMPLETED",
                                "source": {"repository": "https://github.com/acme/app"},
                                "target": {
                                    "branchName": "fix/login",
                                    "prUrl": "https://github.com/acme/app/pull/7",
                                },
                                "updatedAt": "2026-06-10T10:00:00Z",
                            }
                        ]
                    }
                )
            if "/bc_old/runs" in url:
                return _FakeJsonResponse(
                    {
                        "runs": [
                            {
                                "id": "run_old",
                                "status": "COMPLETED",
                                "updatedAt": "2026-05-01T00:00:00Z",
                                "prompt": "old",
                                "result": "old",
                            }
                        ]
                    }
                )
            if "/bc_new/runs" in url:
                return _FakeJsonResponse(
                    {
                        "runs": [
                            {
                                "id": "run_new_1",
                                "status": "COMPLETED",
                                "updatedAt": "2026-06-10T10:00:00Z",
                                "prompt": "Fix login #auth",
                                "result": "Patched token check.",
                                "durationMs": 4200,
                                "model": "claude-4-sonnet",
                            }
                        ]
                    }
                )
            raise AssertionError(f"unexpected URL: {url}")

        cfg = Config(
            root=tmp_path,
            logfire=LogfireSettings(enabled=True, token="lf-tok"),
        )
        client = CursorCloudClient(
            CursorCloudConfig(api_key="key_123", api_base="https://api.example.test"),
            transport=_transport,
        )

        summary = sync_cloud_agents(
            cfg,
            client,
            since="2026-06-01T00:00:00Z",
            limit=2,
            export=True,
        )
        assert summary.agents_seen == 2
        assert summary.runs_seen == 2
        assert summary.runs_synced == 1
        assert summary.runs_skipped == 1
        assert summary.high_water_ts == "2026-06-10T10:00:00Z"

        assert len(exported) == 1
        attrs = exported[0]["attributes"]
        assert attrs["thirdeye.cursor.hosting"] == "cloud"
        assert attrs["cursor.cloud.pr_url"] == "https://github.com/acme/app/pull/7"
        assert attrs["cursor.cloud.branch"] == "fix/login"
        assert attrs["cursor.cloud.repo_url"] == "https://github.com/acme/app"

        sd = session_dir(tmp_path, "cursor", "bc_new")
        events = list(SessionReader(sd).iter_events())
        assert [ev["t"] for ev in events] == ["user_message", "assistant_message", "turn_stop"]

        # Second sync is idempotent and skips already-finalized run_new_1.
        second = sync_cloud_agents(cfg, client, since="2026-06-01T00:00:00Z", limit=2, export=True)
        assert second.runs_synced == 0
        assert second.runs_skipped == 2
        assert len(exported) == 1

    def test_v0_conversation_fallback_and_no_export(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("export disabled")),
        )

        def _transport(req: Any, timeout: float) -> _FakeJsonResponse:
            url = req.full_url
            if url.endswith("/v1/agents/bc_v0"):
                return _FakeJsonResponse(
                    {
                        "id": "bc_v0",
                        "status": "FINISHED",
                        "updatedAt": "2026-06-11T00:00:00Z",
                    }
                )
            if "/v1/agents/bc_v0/runs" in url:
                return _FakeJsonResponse({"runs": []})
            if url.endswith("/v0/agents/bc_v0/conversation"):
                return _FakeJsonResponse(
                    {
                        "id": "bc_v0",
                        "messages": [
                            {"type": "user_message", "text": "Summarize repo"},
                            {"type": "assistant_message", "text": "Repo uses Click + Starlette."},
                        ],
                    }
                )
            raise AssertionError(f"unexpected URL: {url}")

        cfg = Config(root=tmp_path, logfire=LogfireSettings(enabled=True, token="lf-tok"))
        client = CursorCloudClient(
            CursorCloudConfig(api_key="key_v0", api_base="https://api.example.test"),
            transport=_transport,
        )

        summary = sync_cloud_agents(cfg, client, agent_id="bc_v0", export=False)
        assert summary.runs_synced == 1
        assert summary.outcomes[0].exported is False
        assert summary.outcomes[0].run_id == "bc_v0:v0"

        state = read_cloud_state(tmp_path, "bc_v0")
        assert state["runs"]["bc_v0:v0"]["finalized"] is True
        assert read_sync_state(tmp_path)["high_water_ts"] == "2026-06-11T00:00:00Z"

    def test_hydrates_sparse_v1_run_via_get_run_without_v0_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda *args, **kwargs: None,
        )
        seen_urls: list[str] = []

        def _transport(req: Any, timeout: float) -> _FakeJsonResponse:
            seen_urls.append(req.full_url)
            url = req.full_url
            if url.endswith("/v1/agents/bc_sparse"):
                return _FakeJsonResponse({"id": "bc_sparse", "status": "COMPLETED"})
            if "/v1/agents/bc_sparse/runs?" in url:
                return _FakeJsonResponse(
                    {
                        "runs": [
                            {
                                "id": "run_sparse",
                                "status": "COMPLETED",
                                "updatedAt": "2026-06-15T10:00:00Z",
                            }
                        ]
                    }
                )
            if url.endswith("/v1/agents/bc_sparse/runs/run_sparse"):
                return _FakeJsonResponse(
                    {
                        "id": "run_sparse",
                        "status": "COMPLETED",
                        "prompt": "Hydrated prompt",
                        "result": "Hydrated result",
                        "model": "claude-4-sonnet",
                    }
                )
            if "/v0/" in url:
                raise AssertionError("v1 run must never fall back to v0 conversation")
            raise AssertionError(f"unexpected URL: {url}")

        cfg = Config(root=tmp_path)
        client = CursorCloudClient(
            CursorCloudConfig(api_key="key_v1", api_base="https://api.example.test"),
            transport=_transport,
        )
        summary = sync_cloud_agents(cfg, client, agent_id="bc_sparse", export=False)
        assert summary.runs_synced == 1
        assert any(u.endswith("/v1/agents/bc_sparse/runs/run_sparse") for u in seen_urls)
        assert not any("/v0/" in u for u in seen_urls)

        sd = session_dir(tmp_path, "cursor", "bc_sparse")
        events = list(SessionReader(sd).iter_events())
        assert [ev["t"] for ev in events] == ["user_message", "assistant_message", "turn_stop"]
        assert events[0]["data"]["prompt"] == "Hydrated prompt"
        assert events[1]["data"]["text"] == "Hydrated result"

    def test_v0_multi_turn_segmentation_and_incremental_followup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda *args, **kwargs: None,
        )
        messages_state = [
            {
                "type": "user_message",
                "text": "Turn 1 prompt",
                "createdAt": "2026-06-15T09:00:00Z",
            },
            {
                "type": "assistant_thought",
                "text": "Thinking turn 1",
                "createdAt": "2026-06-15T09:00:05Z",
            },
            {
                "type": "assistant_message",
                "text": "Turn 1 answer",
                "createdAt": "2026-06-15T09:00:10Z",
            },
        ]

        def _transport(req: Any, timeout: float) -> _FakeJsonResponse:
            url = req.full_url
            if url.endswith("/v1/agents/bc_multi"):
                return _FakeJsonResponse(
                    {
                        "id": "bc_multi",
                        "status": "FINISHED",
                        "updatedAt": "2026-06-15T09:05:00Z",
                    }
                )
            if "/v1/agents/bc_multi/runs" in url:
                return _FakeJsonResponse({"runs": []})
            if url.endswith("/v0/agents/bc_multi/conversation"):
                return _FakeJsonResponse({"id": "bc_multi", "messages": list(messages_state)})
            raise AssertionError(f"unexpected URL: {url}")

        cfg = Config(root=tmp_path)
        client = CursorCloudClient(
            CursorCloudConfig(api_key="key_v0", api_base="https://api.example.test"),
            transport=_transport,
        )

        first = sync_cloud_agents(cfg, client, agent_id="bc_multi", export=False)
        assert first.runs_synced == 1
        assert [o.run_id for o in first.outcomes] == ["bc_multi:v0"]

        # Follow-up exchange appended to the same v0 conversation syncs incrementally.
        messages_state.extend(
            [
                {
                    "type": "user_message",
                    "text": "Turn 2 follow-up",
                    "createdAt": "2026-06-15T09:04:00Z",
                },
                {
                    "type": "assistant_message",
                    "text": "Turn 2 answer",
                    "createdAt": "2026-06-15T09:05:00Z",
                },
            ]
        )
        second = sync_cloud_agents(cfg, client, agent_id="bc_multi", export=False)
        assert second.runs_skipped == 1
        assert second.runs_synced == 1
        assert [o.run_id for o in second.outcomes] == ["bc_multi:v0:2"]

        sd = session_dir(tmp_path, "cursor", "bc_multi")
        events = list(SessionReader(sd).iter_events())
        assert [ev["data"]["generation_id"] for ev in events] == [
            "bc_multi:v0",
            "bc_multi:v0",
            "bc_multi:v0",
            "bc_multi:v0",
            "bc_multi:v0:2",
            "bc_multi:v0:2",
            "bc_multi:v0:2",
        ]

    def test_chronological_sort_lenient_ts_partial_sse_dedup_high_water_and_bool_limit(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda *args, **kwargs: None,
        )
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.emit_live_interactions",
            lambda *args, **kwargs: None,
        )

        cfg = Config(root=tmp_path)
        with pytest.raises(ValueError, match="limit"):
            sync_cloud_agents(cfg, limit=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            sync_cloud_agents(cfg, since="not-a-timestamp")

        # Partial SSE stream emits user_message + assistant_message for run_1, then disconnects.
        class _PartialStreamClient:
            def stream_run(self, agent_id: str, run_id: str, *, last_event_id: str | None = None):
                yield SSEEvent(id="1", event="assistant", data={"delta": "Streamed reply"})

        partial = stream_run_to_store(
            cfg,
            _PartialStreamClient(),  # type: ignore[arg-type]
            "bc_ord",
            "run_1",
            run_meta={"id": "run_1", "prompt": "Prompt 1"},
            export=False,
        )
        assert partial.finalized is False

        # API returns runs newest-first, with an invalid remote timestamp on an active run.
        def _transport(req: Any, timeout: float) -> _FakeJsonResponse:
            url = req.full_url
            if url.endswith("/v1/agents/bc_ord"):
                return _FakeJsonResponse(
                    {"id": "bc_ord", "status": "RUNNING", "updatedAt": "2026-06-20T12:00:00Z"}
                )
            if "/v1/agents/bc_ord/runs?" in url:
                return _FakeJsonResponse(
                    {
                        "runs": [
                            {
                                "id": "run_active",
                                "status": "RUNNING",
                                "updatedAt": "2026-06-20T12:00:00Z",
                            },
                            {
                                "id": "run_2",
                                "status": "COMPLETED",
                                "createdAt": "2026-06-20T11:00:00Z",
                                "updatedAt": "2026-06-20T11:05:00Z",
                                "prompt": "Prompt 2",
                                "result": "Result 2",
                            },
                            {
                                "id": "run_1",
                                "status": "COMPLETED",
                                "createdAt": "not-an-iso-ts",
                                "updatedAt": "2026-06-20T10:05:00Z",
                                "prompt": "Prompt 1",
                                "result": "Streamed reply",
                            },
                        ]
                    }
                )
            raise AssertionError(f"unexpected URL: {url}")

        client = CursorCloudClient(
            CursorCloudConfig(api_key="key_ord", api_base="https://api.example.test"),
            transport=_transport,
        )
        summary = sync_cloud_agents(cfg, client, agent_id="bc_ord", export=False)
        assert summary.runs_synced == 2
        assert summary.runs_active == 1
        # Chronological ascending: run_1 (10:05) before run_2 (11:05), and active run (12:00)
        # must NOT advance high_water_ts.
        assert [o.run_id for o in summary.outcomes] == ["run_1", "run_2"]
        assert summary.high_water_ts == "2026-06-20T11:05:00Z"

        # Partial SSE -> REST finalization for run_1 did not duplicate assistant_message or turn_stop.
        sd = session_dir(tmp_path, "cursor", "bc_ord")
        events = list(SessionReader(sd).iter_events())
        run1_events = [ev for ev in events if ev["data"].get("generation_id") == "run_1"]
        assert [ev["t"] for ev in run1_events] == ["user_message", "assistant_message", "turn_stop"]


class TestWatchCloudAgents:
    def test_watch_streams_active_run_and_fires_hooks(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(watch_mod, "_SLEEP", sleeps.append)
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda *args, **kwargs: None,
        )

        class _FakeWatchClient:
            def __init__(self) -> None:
                self.run_status = "RUNNING"

            def list_agents(self, *, cursor=None, limit=50) -> dict[str, Any]:
                return {"agents": [{"id": "bc_w1", "status": self.run_status}]}

            def list_runs(self, agent_id: str, *, cursor=None, limit=50) -> dict[str, Any]:
                return {
                    "runs": [
                        {
                            "id": "run_w1",
                            "status": self.run_status,
                            "prompt": "Run task",
                        }
                    ]
                }

            def stream_run(self, agent_id: str, run_id: str, *, last_event_id=None):
                self.run_status = "COMPLETED"
                yield SSEEvent(id="1", event="assistant", data={"delta": "All done."})
                yield SSEEvent(id="2", event="done", data={"status": "COMPLETED"})

        completed: list[tuple[str, str]] = []
        ticks_zero_arg: list[int] = []

        cfg = Config(root=tmp_path)
        watch_cloud_agents(
            cfg,
            _FakeWatchClient(),  # type: ignore[arg-type]
            interval=0.5,
            export=False,
            on_run_completed=lambda aid, rid, out: completed.append((aid, rid)),
            on_poll_tick=lambda: ticks_zero_arg.append(1),
            max_cycles=2,
        )

        assert sleeps == [0.5, 0.5]
        assert completed == [("bc_w1", "run_w1")]
        assert len(ticks_zero_arg) == 2

    def test_watch_concurrent_nonblocking_streams_and_resilient_poll(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(watch_mod, "_SLEEP", sleeps.append)
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.stream.export_turn",
            lambda *args, **kwargs: None,
        )

        barrier = threading.Barrier(2, timeout=2.0)
        stream_calls: list[tuple[str, str]] = []
        stream_lock = threading.Lock()
        poll_count = {"n": 0}

        class _ConcurrentWatchClient:
            def list_agents(self, *, cursor=None, limit=50) -> dict[str, Any]:
                poll_count["n"] += 1
                if poll_count["n"] == 4:
                    raise CursorCloudApiError("transient outage", status_code=503)
                return {
                    "agents": [
                        {"id": "bc_a", "status": "RUNNING"},
                        {"id": "bc_b", "status": "RUNNING"},
                    ]
                }

            def list_runs(self, agent_id: str, *, cursor=None, limit=50) -> dict[str, Any]:
                if agent_id == "bc_a":
                    return {
                        "runs": [
                            {"id": "../bad_run", "status": "RUNNING"},
                            {"id": "run_a", "status": "RUNNING", "prompt": "Task A"},
                        ]
                    }
                return {"runs": [{"id": "run_b", "status": "RUNNING", "prompt": "Task B"}]}

            def stream_run(self, agent_id: str, run_id: str, *, last_event_id=None):
                with stream_lock:
                    stream_calls.append((agent_id, run_id))
                # Both streams must execute concurrently or Barrier.wait() will time out.
                barrier.wait()
                yield SSEEvent(id="1", event="assistant", data={"delta": f"Done {run_id}"})
                yield SSEEvent(id="2", event="done", data={"status": "COMPLETED"})

        completed: list[tuple[str, str]] = []
        cfg = Config(root=tmp_path)
        watch_cloud_agents(
            cfg,
            _ConcurrentWatchClient(),  # type: ignore[arg-type]
            interval=0.25,
            export=False,
            on_run_completed=lambda aid, rid, out: completed.append((aid, rid)),
            max_cycles=1,
            include_usage=False,
        )

        # Streamed immediately before sleep, concurrently without blocking, and joined cleanly.
        assert sorted(completed) == [("bc_a", "run_a"), ("bc_b", "run_b")]
        assert sorted(stream_calls) == [("bc_a", "run_a"), ("bc_b", "run_b")]
        assert sleeps == [0.25]

    def test_watch_survives_initial_api_error_and_stops_on_event(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stop_event = threading.Event()
        calls = {"list_agents": 0}

        class _FlakyClient:
            def list_agents(self, *, cursor=None, limit=50) -> dict[str, Any]:
                calls["list_agents"] += 1
                if calls["list_agents"] == 1:
                    raise CursorCloudApiError("network offline at boot", status_code=503)
                stop_event.set()
                return {"agents": []}

        monkeypatch.setattr(watch_mod, "_SLEEP", lambda _s: None)
        cfg = Config(root=tmp_path)
        watch_cloud_agents(
            cfg,
            _FlakyClient(),  # type: ignore[arg-type]
            interval=0.1,
            export=False,
            include_usage=False,
            stop_event=stop_event,
        )
        assert calls["list_agents"] >= 2

        err_log = tmp_path / "logs" / "usage-errors.jsonl"
        assert err_log.is_file()
        assert "network offline at boot" in err_log.read_text(encoding="utf-8")

    def test_watch_reload_config_rotates_client_and_survives_missing_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye.config import CursorSettings

        seen_keys: list[str] = []
        created_clients: list[Any] = []

        class _FakeReloadClient:
            def __init__(self, cloud_cfg: Any) -> None:
                self.api_key = cloud_cfg.api_key
                created_clients.append(self)

            def list_agents(self, *, cursor=None, limit=50) -> dict[str, Any]:
                seen_keys.append(self.api_key)
                return {"agents": []}

        monkeypatch.setattr(watch_mod, "CursorCloudClient", _FakeReloadClient)
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        cfg = Config.load().write_cursor_settings(CursorSettings(api_key="key_first"))

        ticks = {"n": 0}

        def _fake_sleep(_s: float) -> None:
            ticks["n"] += 1
            if ticks["n"] == 1:
                cfg.write_cursor_settings(CursorSettings())  # Temporarily cleared
            elif ticks["n"] == 2:
                cfg.write_cursor_settings(CursorSettings(api_key="key_second"))

        monkeypatch.setattr(watch_mod, "_SLEEP", _fake_sleep)
        watch_cloud_agents(
            cfg,
            interval=0.1,
            export=False,
            include_usage=False,
            max_cycles=3,
            reload_config=True,
        )
        assert "key_first" in seen_keys
        assert "key_second" in seen_keys
        assert [c.api_key for c in created_clients] == ["key_first", "key_second"]


class TestCliHelpers:
    def test_sync_watch_and_status_commands(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.setenv("THIRDEYE_CURSOR_API_KEY", "secret-api-value-123")
        monkeypatch.setenv("THIRDEYE_CURSOR_ADMIN_API_KEY", "secret-admin-value-456")

        group = click.Group()
        group.add_command(sync_cmd)
        group.add_command(watch_cmd)
        group.add_command(status_cmd)

        # Fake sync & watch calls for CLI wiring test.
        called_sync: list[dict[str, Any]] = []
        called_watch: list[dict[str, Any]] = []

        def _fake_sync(config: Config, **kwargs: Any):
            called_sync.append(kwargs)
            from thirdeye.platforms.cursor.cloud.sync import CloudSyncSummary

            return CloudSyncSummary(
                agents_seen=1,
                runs_seen=1,
                runs_synced=1,
                runs_skipped=0,
                runs_active=0,
                runs_errored=0,
                high_water_ts="2026-06-12T00:00:00Z",
                last_sync_ts="2026-06-12T00:00:01Z",
            )

        def _fake_watch(config: Config, **kwargs: Any) -> None:
            called_watch.append(kwargs)

        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.cli_helpers.sync_cloud_agents", _fake_sync
        )
        monkeypatch.setattr(
            "thirdeye.platforms.cursor.cloud.cli_helpers.watch_cloud_agents", _fake_watch
        )

        runner = CliRunner()
        res_sync = runner.invoke(
            group,
            [
                "sync",
                "--agent-id",
                "bc_cli",
                "--since",
                "2026-06-01T00:00:00Z",
                "--limit",
                "10",
                "--no-export",
            ],
        )
        assert res_sync.exit_code == 0, res_sync.output
        assert "runs_synced=1" in res_sync.output
        assert called_sync == [
            {
                "agent_id": "bc_cli",
                "since": "2026-06-01T00:00:00Z",
                "limit": 10,
                "export": False,
                "include_usage": True,
            }
        ]

        res_watch = runner.invoke(
            group,
            ["watch", "--interval", "1.5", "--agent-id", "bc_cli", "--no-export"],
        )
        assert res_watch.exit_code == 0, res_watch.output
        assert called_watch == [
            {
                "interval": 1.5,
                "agent_id": "bc_cli",
                "export": False,
                "include_usage": True,
            }
        ]

        res_bad_interval = runner.invoke(group, ["watch", "--interval", "0.01"])
        assert res_bad_interval.exit_code != 0

        # Prepare global hooks and cwd .cursor/hooks.json for status output.
        cursor_install.CursorPlatform(hooks_file=cursor_install.HOOKS_FILE).install()
        cwd_dir = tmp_path / "repo"
        (cwd_dir / ".cursor").mkdir(parents=True)
        (cwd_dir / ".cursor" / "hooks.json").write_text(
            '{"version": 1, "hooks": {}}', encoding="utf-8"
        )
        monkeypatch.chdir(cwd_dir)

        res_status = runner.invoke(group, ["status"])
        assert res_status.exit_code == 0, res_status.output
        assert "installed=True" in res_status.output
        assert "present=True installed=False" in res_status.output
        assert "Cloud API key configured: True" in res_status.output
        assert "Cloud Admin API key configured: True" in res_status.output
        assert "secret-api-value-123" not in res_status.output
        assert "secret-admin-value-456" not in res_status.output

        # Installing project hooks via CursorProjectHooks reports installed=True in status.
        cursor_install.CursorProjectHooks(cwd_dir).install()
        res_proj_status = runner.invoke(group, ["status"])
        assert res_proj_status.exit_code == 0, res_proj_status.output
        assert "present=True installed=True" in res_proj_status.output

    def test_cloud_enable_disable_status_and_service_lock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye._compat import service as compat_service
        from thirdeye._compat.locking import LockTimeout
        from thirdeye._compat.service import ServiceStatus
        from thirdeye.cli import main
        from thirdeye.config import CursorSettings
        from thirdeye.platforms.cursor.cloud import service as cloud_service

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        installed_specs: list[Any] = []
        state = {"installed": False, "running": False, "pid": None}

        def _fake_install(spec: Any, *, backend: str | None = None) -> ServiceStatus:
            installed_specs.append(spec)
            state.update({"installed": True, "running": True, "pid": 5555})
            return ServiceStatus(
                backend="launchd",
                installed=True,
                running=True,
                pid=5555,
                unit_path=tmp_path / "unit.plist",
                log_path=spec.log_path,
            )

        def _fake_uninstall(spec: Any, *, backend: str | None = None) -> None:
            state.update({"installed": False, "running": False, "pid": None})

        def _fake_status(spec: Any, *, backend: str | None = None) -> ServiceStatus:
            return ServiceStatus(
                backend="launchd",
                installed=bool(state["installed"]),
                running=bool(state["running"]),
                pid=state["pid"],
                unit_path=tmp_path / "unit.plist",
                log_path=spec.log_path,
            )

        monkeypatch.setattr(compat_service, "install_service", _fake_install)
        monkeypatch.setattr(compat_service, "uninstall_service", _fake_uninstall)
        monkeypatch.setattr(compat_service, "service_status", _fake_status)

        runner = CliRunner()
        res_en = runner.invoke(
            main,
            [
                "grok",
                "cloud",
                "enable",
                "--api-key",
                "crsr_flag_secret",
                "--admin-api-key",
                "adm_flag_secret",
                "--interval",
                "20",
            ],
        )
        assert res_en.exit_code == 0, res_en.output
        assert "crsr_flag_secret" not in res_en.output
        assert "adm_flag_secret" not in res_en.output
        assert "running=True backend=launchd pid=5555" in res_en.output
        assert len(installed_specs) == 1
        spec_env_str = str(installed_specs[0].env)
        assert "crsr_flag_secret" not in spec_env_str
        assert "adm_flag_secret" not in spec_env_str

        cfg = Config.load()
        assert cfg.persisted_cursor_settings() == CursorSettings(
            api_key="crsr_flag_secret",
            admin_api_key="adm_flag_secret",
        )

        res_st = runner.invoke(main, ["cursor", "cloud", "status"])
        assert res_st.exit_code == 0, res_st.output
        assert "Cloud API key configured: True" in res_st.output
        assert "running=True backend=launchd pid=5555" in res_st.output

        res_dis = runner.invoke(main, ["grok", "cloud", "disable", "--clear-keys"])
        assert res_dis.exit_code == 0, res_dis.output
        assert "disabled" in res_dis.output
        assert Config.load().persisted_cursor_settings() == CursorSettings()

        # Verify acquire_watch_instance_lock writes and cleans PID, and rejects concurrent lock.
        with cloud_service.acquire_watch_instance_lock(cfg):
            pid_file = cloud_service.cloud_watch_pid_path(cfg)
            assert pid_file.is_file()
            with pytest.raises(LockTimeout):
                with cloud_service.acquire_watch_instance_lock(cfg):
                    pass
        assert not cloud_service.cloud_watch_pid_path(cfg).exists()
