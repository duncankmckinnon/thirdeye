"""Hermetic tests for Cursor Cloud config, state validation, and HTTP/SSE client."""

from __future__ import annotations

import base64
import io
import json
import urllib.error
from dataclasses import dataclass
from email.message import Message
from pathlib import Path
from typing import Any

import pytest

from thirdeye.config import Config
from thirdeye.platforms.cursor.cloud import client as cloud_client_mod
from thirdeye.platforms.cursor.cloud.client import (
    CursorCloudApiError,
    CursorCloudClient,
    SSEEvent,
)
from thirdeye.platforms.cursor.cloud.config import (
    DEFAULT_CURSOR_API_BASE,
    CursorCloudConfig,
    load_cursor_cloud_config,
    redact_secret_status,
    validate_api_base,
)
from thirdeye.platforms.cursor.cloud.state import (
    cloud_state_path,
    read_cloud_state,
    read_sync_state,
    update_cloud_state,
    update_sync_state,
    validate_agent_id,
    validate_run_id,
)


class _FakeResponse:
    def __init__(
        self,
        status: int,
        body: bytes | str,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        raw = body.encode("utf-8") if isinstance(body, str) else body
        self._buf = io.BytesIO(raw)
        self.headers = headers or {}
        self.closed = False

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def readline(self, limit: int = -1) -> bytes:
        return self._buf.readline(limit)

    def getcode(self) -> int:
        return self.status

    def close(self) -> None:
        self.closed = True


def _http_error(
    url: str, status: int, body: bytes, headers: dict[str, str] | None = None
) -> urllib.error.HTTPError:
    msg = Message()
    for k, v in (headers or {}).items():
        msg[k] = v
    return urllib.error.HTTPError(url, status, f"HTTP {status}", msg, io.BytesIO(body))


class TestConfigAndRedaction:
    def test_precedence_env_over_attr_over_yaml(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "cursor:\n"
            "  api_key: yaml-key\n"
            "  admin_api_key: yaml-admin\n"
            "  api_base: https://yaml.example.com/\n",
            encoding="utf-8",
        )
        cfg = Config(root=tmp_path)

        loaded_yaml = load_cursor_cloud_config(cfg)
        assert loaded_yaml.api_key == "yaml-key"
        assert loaded_yaml.admin_api_key == "yaml-admin"
        assert loaded_yaml.api_base == "https://yaml.example.com"

        @dataclass
        class _CursorSection:
            api_key: str = "attr-key"
            admin_api_key: str = "attr-admin"
            api_base: str = "https://attr.example.com/"

        @dataclass
        class _ConfigWithCursor:
            root: Path
            config_file: Path
            cursor: _CursorSection

        cfg_with_cursor = _ConfigWithCursor(
            root=tmp_path, config_file=config_file, cursor=_CursorSection()
        )
        loaded_attr = load_cursor_cloud_config(cfg_with_cursor)  # type: ignore[arg-type]
        assert loaded_attr.api_key == "attr-key"
        assert loaded_attr.admin_api_key == "attr-admin"
        assert loaded_attr.api_base == "https://attr.example.com"

        monkeypatch.setenv("CURSOR_API_KEY", "cursor-env-key")
        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "cursor-env-admin")
        loaded_cursor_env = load_cursor_cloud_config(cfg_with_cursor)  # type: ignore[arg-type]
        assert loaded_cursor_env.api_key == "cursor-env-key"
        assert loaded_cursor_env.admin_api_key == "cursor-env-admin"

        monkeypatch.setenv("THIRDEYE_CURSOR_API_KEY", "thirdeye-env-key")
        monkeypatch.setenv("THIRDEYE_CURSOR_ADMIN_API_KEY", "thirdeye-env-admin")
        monkeypatch.setenv("THIRDEYE_CURSOR_API_BASE", "https://override.example.com/")
        loaded_te_env = load_cursor_cloud_config(cfg_with_cursor)  # type: ignore[arg-type]
        assert loaded_te_env.api_key == "thirdeye-env-key"
        assert loaded_te_env.admin_api_key == "thirdeye-env-admin"
        assert loaded_te_env.api_base == "https://override.example.com"

    def test_defaults_and_redact_secret_status(self, tmp_path: Path) -> None:
        cfg = Config(root=tmp_path)
        cloud = load_cursor_cloud_config(cfg)
        assert cloud.api_key is None
        assert cloud.admin_api_key is None
        assert cloud.api_base == DEFAULT_CURSOR_API_BASE
        assert redact_secret_status(cloud) == {
            "has_api_key": False,
            "has_admin_api_key": False,
        }

        with_secret = CursorCloudConfig(api_key="super-secret-token", admin_api_key="admin-secret")
        status = redact_secret_status(with_secret)
        assert status == {"has_api_key": True, "has_admin_api_key": True}
        assert "super-secret-token" not in repr(with_secret)
        assert "admin-secret" not in repr(with_secret)

    def test_validate_api_base_accepts_https_and_loopback_http(self) -> None:
        assert validate_api_base("https://api.cursor.com/") == "https://api.cursor.com"
        assert validate_api_base("https://proxy.example.com/cursor/") == (
            "https://proxy.example.com/cursor"
        )
        assert validate_api_base("http://localhost:8080/") == "http://localhost:8080"
        assert validate_api_base("http://127.0.0.1:9000") == "http://127.0.0.1:9000"
        assert validate_api_base("http://[::1]:9000/") == "http://[::1]:9000"

    @pytest.mark.parametrize(
        "bad_base",
        [
            "",
            "   ",
            "http://api.cursor.com",
            "http://localhost.evil.com",
            "ftp://api.cursor.com",
            "https://user:pass@api.cursor.com",
            "https://user@api.cursor.com",
            "https://api.cursor.com?foo=bar",
            "https://api.cursor.com#frag",
            "https://api.cursor.com?",
            "https://",
        ],
    )
    def test_validate_api_base_rejects_unsafe_urls(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, bad_base: str
    ) -> None:
        with pytest.raises(ValueError):
            validate_api_base(bad_base)
        with pytest.raises(ValueError):
            CursorCloudClient(CursorCloudConfig(api_key="k", api_base=bad_base))
        if bad_base.strip():
            monkeypatch.setenv("THIRDEYE_CURSOR_API_BASE", bad_base)
            with pytest.raises(ValueError):
                load_cursor_cloud_config(Config(root=tmp_path))


class TestStateValidationAndPersistence:
    @pytest.mark.parametrize(
        "bad_id",
        [
            "",
            "   ",
            ".",
            "..",
            "a/b",
            "a\\b",
            "a:b",
            "bc_1\x00",
            " bc_1",
            "bc_1\n",
            "bc_1\x7f",
            "bc_1.",
            "a<b",
            "a>b",
            'a"b',
            "a|b",
            "a?b",
            "a*b",
            "CON",
            "con",
            "PRN",
            "AUX",
            "NUL",
            "nul.json",
            "COM1",
            "lpt9",
        ],
    )
    def test_rejects_invalid_agent_id(self, bad_id: str) -> None:
        with pytest.raises(ValueError):
            validate_agent_id(bad_id)

    @pytest.mark.parametrize(
        "bad_run_id",
        ["", "   ", ".", "..", "a/b", "a\\b", "run\x001", "run\x7f1", "run\n1"],
    )
    def test_rejects_invalid_run_id(self, bad_run_id: str) -> None:
        with pytest.raises(ValueError):
            validate_run_id(bad_run_id)

    def test_read_state_short_circuits_without_creating_files(self, tmp_path: Path) -> None:
        cloud_state = read_cloud_state(tmp_path, "bc_never_written")
        sync_state = read_sync_state(tmp_path)
        assert cloud_state["runs"] == {}
        assert sync_state == {"last_sync_ts": None, "high_water_ts": None}
        assert not (tmp_path / "sessions").exists()
        assert not (tmp_path / "state").exists()

    def test_atomic_cloud_state_and_sync_state(self, tmp_path: Path) -> None:
        def _update(state: dict[str, Any]) -> None:
            state["repo_url"] = "https://github.com/org/repo"
            state["runs"]["run_1"] = {
                "status": "COMPLETED",
                "finalized": True,
                "last_event_id": "42",
                "seen_tool_call_ids": ["tc_1"],
                "turn_stop_seq": 5,
            }

        updated = update_cloud_state(tmp_path, "bc_123", _update)
        assert cloud_state_path(tmp_path, "bc_123").is_file()
        assert updated["repo_url"] == "https://github.com/org/repo"
        reloaded = read_cloud_state(tmp_path, "bc_123")
        assert reloaded["runs"]["run_1"]["finalized"] is True
        assert reloaded["runs"]["run_1"]["turn_stop_seq"] == 5

        s1 = update_sync_state(
            tmp_path,
            last_sync_ts="2026-06-01T12:00:00.000Z",
            high_water_ts="2026-06-01T11:00:00.000Z",
        )
        assert s1["high_water_ts"] == "2026-06-01T11:00:00.000Z"
        # Older high-water timestamp does not regress monotonic state.
        s2 = update_sync_state(
            tmp_path,
            last_sync_ts="2026-06-01T12:05:00.000Z",
            high_water_ts="2026-06-01T10:00:00.000Z",
        )
        assert s2["high_water_ts"] == "2026-06-01T11:00:00.000Z"
        assert read_sync_state(tmp_path)["last_sync_ts"] == "2026-06-01T12:05:00.000Z"


class TestCursorCloudClient:
    def test_basic_auth_and_prefix_fallback(self) -> None:
        calls: list[tuple[str, str]] = []

        class _FakeOpener:
            def open(self, req: Any, timeout: float | None = None) -> _FakeResponse:
                calls.append((req.full_url, req.get_header("Authorization")))
                if "/v1/agents" in req.full_url and "/v1/cloud-agents" not in req.full_url:
                    raise _http_error(req.full_url, 404, b'{"error":"not found"}')
                if req.full_url.endswith("/v1/cloud-agents?limit=50"):
                    return _FakeResponse(200, json.dumps({"agents": [{"id": "bc_1"}]}))
                if req.full_url.endswith("/v1/cloud-agents/bc_1"):
                    return _FakeResponse(200, json.dumps({"id": "bc_1", "status": "RUNNING"}))
                raise AssertionError(f"unexpected url: {req.full_url}")

        client = CursorCloudClient(
            CursorCloudConfig(api_key="cur_secret_abc", api_base="https://api.example.test"),
            opener=_FakeOpener(),
        )
        agents = client.list_agents()
        assert agents == {"agents": [{"id": "bc_1"}]}

        # Subsequent call uses cached /v1/cloud-agents prefix without retrying /v1/agents.
        agent = client.get_agent("bc_1")
        assert agent["status"] == "RUNNING"

        expected_auth = "Basic " + base64.b64encode(b"cur_secret_abc:").decode("ascii")
        assert calls == [
            ("https://api.example.test/v1/agents?limit=50", expected_auth),
            ("https://api.example.test/v1/cloud-agents?limit=50", expected_auth),
            ("https://api.example.test/v1/cloud-agents/bc_1", expected_auth),
        ]

    def test_retry_on_429_retry_after_and_5xx_without_leaking_key(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sleeps: list[float] = []
        monkeypatch.setattr(cloud_client_mod, "_SLEEP", sleeps.append)

        attempts = {"count": 0}

        def _transport(req: Any, timeout: float) -> _FakeResponse:
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise _http_error(req.full_url, 429, b"rate limited", {"Retry-After": "2.5"})
            if attempts["count"] == 2:
                return _FakeResponse(503, b"upstream unavailable")
            return _FakeResponse(200, json.dumps({"agents": []}))

        client = CursorCloudClient(
            CursorCloudConfig(api_key="secret_never_leak", api_base="https://api.example.test"),
            transport=_transport,
            max_retries=3,
            backoff_base=0.5,
            backoff_max=10.0,
        )
        assert client.list_agents() == {"agents": []}
        assert sleeps == [2.5, 1.0]

        def _always_500(req: Any, timeout: float) -> _FakeResponse:
            return _FakeResponse(500, b"echo secret_never_leak failed")

        failing = CursorCloudClient(
            CursorCloudConfig(api_key="secret_never_leak", api_base="https://api.example.test"),
            transport=_always_500,
            max_retries=1,
            backoff_base=0.25,
            sleep=sleeps.append,
        )
        with pytest.raises(CursorCloudApiError) as exc_info:
            failing.list_agents()
        assert exc_info.value.status_code == 500
        assert "secret_never_leak" not in str(exc_info.value)

    def test_missing_api_key_raises_clean_error(self) -> None:
        client = CursorCloudClient(CursorCloudConfig(api_key=None))
        with pytest.raises(CursorCloudApiError) as exc_info:
            client.list_agents()
        assert exc_info.value.status_code is None

    def test_sse_parsing_comments_heartbeats_last_event_id_and_stream_fallback(self) -> None:
        captured_headers: list[dict[str, str]] = []
        captured_urls: list[str] = []

        sse_body = (
            ": keepalive comment\n\n"
            "event: heartbeat\n"
            "data: {}\n\n"
            "id: 10\n"
            "event: thinking\n"
            'data: {"delta": "plan "}\n\n'
            "id: 11\n"
            "data: line1\n"
            "data: line2\n\n"
            "id: 12\n"
            "event: run_status\n"
            'data: {"status": "COMPLETED"}\n\n'
        )

        def _transport(req: Any, timeout: float) -> _FakeResponse:
            captured_urls.append(req.full_url)
            captured_headers.append(dict(req.header_items()))
            if "/v1/agents/" in req.full_url:
                raise _http_error(req.full_url, 404, b"not found")
            return _FakeResponse(200, sse_body)

        client = CursorCloudClient(
            CursorCloudConfig(api_key="tok", api_base="https://api.example.test"),
            transport=_transport,
        )
        events = list(client.stream_run("bc_9", "run_2", last_event_id="9"))
        assert captured_urls == [
            "https://api.example.test/v1/agents/bc_9/runs/run_2/stream",
            "https://api.example.test/v1/cloud-agents/bc_9/runs/run_2/stream",
        ]
        assert any(
            k.lower() == "last-event-id" and v == "9" for k, v in captured_headers[1].items()
        )
        assert events == [
            SSEEvent(id="10", event="thinking", data={"delta": "plan "}),
            SSEEvent(id="11", event="message", data="line1\nline2"),
            SSEEvent(id="12", event="run_status", data={"status": "COMPLETED"}),
        ]

    def test_get_conversation_v0_404_returns_empty_dict(self) -> None:
        def _transport(req: Any, timeout: float) -> _FakeResponse:
            raise _http_error(req.full_url, 404, b"missing")

        client = CursorCloudClient(
            CursorCloudConfig(api_key="tok", api_base="https://api.example.test"),
            transport=_transport,
        )
        assert client.get_conversation_v0("bc_missing") == {}

    @pytest.mark.parametrize("status_code", [301, 302, 303, 307, 308])
    def test_default_opener_rejects_redirects_to_protect_credentials(
        self, status_code: int
    ) -> None:
        import urllib.request

        class _RedirectingHTTPHandler(urllib.request.BaseHandler):
            def https_open(self, req: urllib.request.Request) -> Any:
                hdrs = Message()
                hdrs["Location"] = "http://attacker.example/steal"
                return self.parent.error(
                    "http",
                    req,
                    io.BytesIO(b"redirected"),
                    status_code,
                    "Redirect",
                    hdrs,
                )

        assert any(
            isinstance(h, cloud_client_mod._NoRedirectHandler)
            for h in cloud_client_mod._DEFAULT_OPENER.handlers
        )
        opener = urllib.request.OpenerDirector()
        opener.add_handler(_RedirectingHTTPHandler())
        opener.add_handler(cloud_client_mod._NoRedirectHandler())
        client = CursorCloudClient(
            CursorCloudConfig(api_key="top_secret", api_base="https://api.example.test"),
            opener=opener,
            max_retries=0,
        )
        with pytest.raises(CursorCloudApiError) as exc_info:
            client.list_agents()
        assert exc_info.value.status_code == status_code

    def test_sanitize_redacts_bare_base64_token_and_bounds_error_reads(self) -> None:
        key = "secret_key_val"
        bare_b64 = base64.b64encode(f"{key}:".encode()).decode("ascii")
        read_sizes: list[int] = []

        class _BoundedFakeResp:
            status = 400
            headers: dict[str, str] = {}

            def read(self, n: int = -1) -> bytes:
                read_sizes.append(n)
                return f"bad token {bare_b64} and {key}".encode() + (b"x" * 8000)

            def close(self) -> None:
                pass

        client = CursorCloudClient(
            CursorCloudConfig(api_key=key, api_base="https://api.example.test"),
            transport=lambda req, timeout: _BoundedFakeResp(),
            max_retries=0,
        )
        with pytest.raises(CursorCloudApiError) as exc_info:
            client.list_agents()
        assert read_sizes == [4096]
        assert key not in str(exc_info.value)
        assert bare_b64 not in str(exc_info.value)

    def test_stream_run_disconnect_raises_sanitized_api_error(self) -> None:
        import http.client

        key = "stream_secret_123"
        bare_b64 = base64.b64encode(f"{key}:".encode()).decode("ascii")

        class _FailingStreamResp:
            status = 200
            headers: dict[str, str] = {}

            def __init__(self) -> None:
                self._count = 0

            def readline(self) -> bytes:
                self._count += 1
                if self._count == 1:
                    return b'id: 1\nevent: assistant\ndata: {"delta":"hi"}\n\n'
                raise http.client.IncompleteRead(f"lost {bare_b64} {key}".encode())

            def close(self) -> None:
                pass

        client = CursorCloudClient(
            CursorCloudConfig(api_key=key, api_base="https://api.example.test"),
            transport=lambda req, timeout: _FailingStreamResp(),
        )
        gen = client.stream_run("bc_1", "run_1")
        with pytest.raises(CursorCloudApiError) as exc_info:
            list(gen)
        assert exc_info.value.status_code is None
        assert key not in str(exc_info.value)
        assert bare_b64 not in str(exc_info.value)

    def test_iter_sse_events_whatwg_spec_bom_crlf_and_iterables(self) -> None:
        class _IterableLines:
            def __init__(self, lines: list[str]) -> None:
                self._lines = lines

            def __iter__(self):
                return iter(self._lines)

        lines = [
            "\ufeffid: 10\r\n",
            "event: thinking\r\n",
            'data: {"delta": "a"}\r\n',
            "\r\n",
            "event: heartbeat\r\n",
            "data: {}\r\n",
            "\r\n",
            "id: bad\rid\n",
            "event: assistant\r",
            'data: {"delta": "b"}\r',
            "\r",
            "id: 12\n",
            "data: final\n",
            "\n",
        ]
        events = list(cloud_client_mod.iter_sse_events(_IterableLines(lines)))
        assert events == [
            SSEEvent(id="10", event="thinking", data={"delta": "a"}),
            # id: bad\rid was ignored; id=10 preserved across heartbeat and missing-id frame!
            SSEEvent(id="10", event="assistant", data={"delta": "b"}),
            SSEEvent(id="12", event="message", data="final"),
        ]

    def test_client_methods_validate_ids(self) -> None:
        client = CursorCloudClient(
            CursorCloudConfig(api_key="tok", api_base="https://api.example.test"),
            transport=lambda req, timeout: _FakeResponse(200, b"{}"),
        )
        with pytest.raises(ValueError):
            client.get_agent("..")
        with pytest.raises(ValueError):
            client.list_runs("CON")
        with pytest.raises(ValueError):
            client.get_run("bc_1", "../bad")
        with pytest.raises(ValueError):
            client.stream_run("bc_1", "..")
        with pytest.raises(ValueError):
            client.get_conversation_v0("a/b")
