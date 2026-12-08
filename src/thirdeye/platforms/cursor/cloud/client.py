"""Stdlib HTTP + SSE client for Cursor Cloud Agents APIs."""

from __future__ import annotations

import base64
import email.utils
import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from thirdeye.platforms.cursor.cloud.config import (
    CursorCloudConfig,
    load_cursor_cloud_config,
    validate_api_base,
)
from thirdeye.platforms.cursor.cloud.state import validate_agent_id, validate_run_id

_SLEEP: Callable[[float], None] = time.sleep

_AGENT_PREFIXES: tuple[str, str] = ("/v1/agents", "/v1/cloud-agents")
_FALLBACK_STATUSES = frozenset({404, 405, 501})
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})
_ERROR_READ_MAX_BYTES = 4096


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so Basic auth credentials cannot leak cross-origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) rejected",
            headers,
            fp,
        )

    def http_error_302(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
    ) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) rejected",
            headers,
            fp,
        )

    http_error_301 = http_error_302
    http_error_303 = http_error_302
    http_error_307 = http_error_302
    http_error_308 = http_error_302


_DEFAULT_OPENER = urllib.request.build_opener(_NoRedirectHandler())


class CursorCloudApiError(RuntimeError):
    """Error raised when Cursor Cloud Agents API calls fail."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SSEEvent:
    """Single parsed Server-Sent Event."""

    id: str | None
    event: str
    data: dict[str, Any] | str


def _basic_auth_token(api_key: str) -> str:
    return base64.b64encode(f"{api_key}:".encode()).decode("ascii")


def _basic_auth_header(api_key: str) -> str:
    return f"Basic {_basic_auth_token(api_key)}"


def _get_header(headers: Any, name: str) -> str | None:
    if headers is None:
        return None
    if hasattr(headers, "get") and not isinstance(headers, dict):
        value = headers.get(name)
        if value is not None:
            return str(value)
    if isinstance(headers, Mapping):
        target = name.lower()
        for key, value in headers.items():
            if str(key).lower() == target and value is not None:
                return str(value)
    return None


def _parse_retry_after(headers: Any, *, max_backoff_s: float) -> float | None:
    raw = _get_header(headers, "Retry-After")
    if not raw:
        return None
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        seconds = float(stripped)
        if seconds != seconds:  # NaN
            return None
        return max(0.0, min(seconds, max_backoff_s))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(stripped)
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    delta = (dt.astimezone(UTC) - datetime.now(UTC)).total_seconds()
    return max(0.0, min(delta, max_backoff_s))


def _response_status(resp: Any) -> int:
    status = getattr(resp, "status", None)
    if isinstance(status, int):
        return status
    code = getattr(resp, "code", None)
    if isinstance(code, int):
        return code
    getcode = getattr(resp, "getcode", None)
    if callable(getcode):
        value = getcode()
        if isinstance(value, int):
            return value
    return 200


def _read_body_bytes(resp: Any, *, max_bytes: int | None = None) -> bytes:
    read = getattr(resp, "read", None)
    if callable(read):
        if max_bytes is not None:
            try:
                raw = read(max_bytes)
            except TypeError:
                raw = read()
        else:
            raw = read()
        if isinstance(raw, bytes):
            return raw[:max_bytes] if max_bytes is not None else raw
        if isinstance(raw, str):
            encoded = raw.encode("utf-8")
            return encoded[:max_bytes] if max_bytes is not None else encoded
    return b""


def _close_quietly(resp: Any) -> None:
    close = getattr(resp, "close", None)
    if callable(close):
        try:
            close()
        except Exception:
            pass


def _parse_sse_data(raw_data: str) -> dict[str, Any] | str:
    try:
        parsed = json.loads(raw_data)
    except (json.JSONDecodeError, TypeError):
        return raw_data
    return parsed if isinstance(parsed, dict) else raw_data


def _strip_single_eol(line: str) -> str:
    if line.endswith("\r\n"):
        return line[:-2]
    if line.endswith(("\n", "\r")):
        return line[:-1]
    return line


def iter_sse_events(stream: Any) -> Iterator[SSEEvent]:
    """Parse SSE frames from a byte or line stream, ignoring comments and heartbeats."""
    last_event_id: str | None = None
    event_type = "message"
    data_lines: list[str] = []
    is_first_line = True

    readline = getattr(stream, "readline", None)
    stream_iter: Iterator[Any] | None = None
    if not callable(readline):
        if callable(getattr(stream, "__iter__", None)):
            stream_iter = iter(stream)
        else:
            return

    def _next_raw_line() -> bytes | str | None:
        if callable(readline):
            chunk = readline()
            return chunk if chunk not in (b"", "") else None
        assert stream_iter is not None
        try:
            return next(stream_iter)
        except StopIteration:
            return None

    while True:
        raw_line = _next_raw_line()
        if raw_line is None:
            break
        if isinstance(raw_line, bytes):
            line = raw_line.decode("utf-8", errors="replace")
        else:
            line = str(raw_line)
        if is_first_line:
            is_first_line = False
            if line.startswith("\ufeff"):
                line = line[1:]
        line = _strip_single_eol(line)

        if line == "":
            if data_lines:
                resolved_event = event_type or "message"
                if resolved_event.lower() != "heartbeat":
                    yield SSEEvent(
                        id=last_event_id,
                        event=resolved_event,
                        data=_parse_sse_data("\n".join(data_lines)),
                    )
            event_type = "message"
            data_lines = []
            continue

        if line.startswith(":"):
            continue

        field, sep, value = line.partition(":")
        if not sep:
            field = line
            value = ""
        elif value.startswith(" "):
            value = value[1:]

        if field == "id":
            if "\x00" not in value and "\r" not in value and "\n" not in value:
                last_event_id = value or None
        elif field == "event":
            event_type = value or "message"
        elif field == "data":
            data_lines.append(value)


class CursorCloudClient:
    """HTTP + SSE client for Cursor Cloud Agents with injectable transport/opener."""

    def __init__(
        self,
        config: CursorCloudConfig | None = None,
        *,
        api_key: str | None = None,
        api_base: str | None = None,
        timeout: float = 30.0,
        stream_timeout: float = 60.0,
        max_retries: int = 3,
        backoff_base: float = 0.5,
        backoff_max: float = 30.0,
        opener: Any | None = None,
        transport: Callable[..., Any] | None = None,
        sleep: Callable[[float], None] | None = None,
    ) -> None:
        resolved_cfg = config if config is not None else load_cursor_cloud_config()
        resolved_key = api_key if api_key is not None else resolved_cfg.api_key
        raw_base = api_base if api_base is not None else resolved_cfg.api_base
        self._api_key = resolved_key.strip() if isinstance(resolved_key, str) else None
        self.api_base = validate_api_base(raw_base)
        self.timeout = float(timeout)
        self.stream_timeout = float(stream_timeout)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base = max(0.0, float(backoff_base))
        self.backoff_max = max(0.0, float(backoff_max))
        self._opener = opener
        self._transport = transport
        self._sleep = sleep
        self._preferred_prefix: str | None = None

    def _sleep_fn(self) -> Callable[[float], None]:
        return self._sleep if self._sleep is not None else _SLEEP

    def _sanitize_text(self, text: str) -> str:
        sanitized = text
        if self._api_key:
            token = _basic_auth_token(self._api_key)
            sanitized = sanitized.replace(f"Basic {token}", "Basic [REDACTED]")
            sanitized = sanitized.replace(token, "[REDACTED]")
            sanitized = sanitized.replace(self._api_key, "[REDACTED]")
        return sanitized

    def _require_api_key(self) -> str:
        if not self._api_key:
            raise CursorCloudApiError("Cursor Cloud API key is not configured", status_code=None)
        return self._api_key

    def _build_request(
        self,
        path: str,
        *,
        method: str = "GET",
        query: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
    ) -> urllib.request.Request:
        key = self._require_api_key()
        url = f"{self.api_base}{path}"
        if query:
            filtered = {k: v for k, v in query.items() if v is not None and v != ""}
            if filtered:
                url = f"{url}?{urllib.parse.urlencode(filtered)}"
        req_headers = {
            "Authorization": _basic_auth_header(key),
            "Accept": "application/json",
            "User-Agent": "thirdeye-cursor-cloud/1.0",
        }
        if headers:
            req_headers.update(headers)
        return urllib.request.Request(url, data=body, headers=req_headers, method=method)

    def _dispatch(self, req: urllib.request.Request, *, timeout: float) -> Any:
        if self._opener is not None:
            open_fn = getattr(self._opener, "open", None)
            if callable(open_fn):
                return open_fn(req, timeout=timeout)
            return self._opener(req, timeout=timeout)
        if self._transport is not None:
            try:
                return self._transport(req, timeout=timeout)
            except TypeError:
                return self._transport(req)
        return _DEFAULT_OPENER.open(req, timeout=timeout)

    def _open_with_retries(
        self,
        path: str,
        *,
        method: str = "GET",
        query: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        body: bytes | None = None,
        timeout: float | None = None,
    ) -> Any:
        effective_timeout = self.timeout if timeout is None else timeout
        sleep_fn = self._sleep_fn()
        for attempt in range(self.max_retries + 1):
            req = self._build_request(path, method=method, query=query, headers=headers, body=body)
            try:
                resp = self._dispatch(req, timeout=effective_timeout)
            except urllib.error.HTTPError as err:
                status = int(err.code)
                retry_after = _parse_retry_after(err.headers, max_backoff_s=self.backoff_max)
                snippet = self._sanitize_text(
                    _read_body_bytes(err, max_bytes=_ERROR_READ_MAX_BYTES)[:512]
                    .decode("utf-8", errors="replace")
                    .strip()
                )
                _close_quietly(err)
                if status in _RETRYABLE_STATUSES and attempt < self.max_retries:
                    delay = (
                        retry_after
                        if retry_after is not None
                        else min(self.backoff_base * (2**attempt), self.backoff_max)
                    )
                    sleep_fn(delay)
                    continue
                detail = f": {snippet}" if snippet else ""
                raise CursorCloudApiError(
                    f"Cursor Cloud API HTTP {status} for {path}{detail}",
                    status_code=status,
                ) from None
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
                if attempt < self.max_retries:
                    delay = min(self.backoff_base * (2**attempt), self.backoff_max)
                    sleep_fn(delay)
                    continue
                msg = self._sanitize_text(str(exc))
                raise CursorCloudApiError(
                    f"Cursor Cloud API transport error for {path}: {msg}",
                    status_code=None,
                ) from None

            status = _response_status(resp)
            if status < 400:
                return resp

            retry_after = _parse_retry_after(
                getattr(resp, "headers", None), max_backoff_s=self.backoff_max
            )
            snippet = self._sanitize_text(
                _read_body_bytes(resp, max_bytes=_ERROR_READ_MAX_BYTES)[:512]
                .decode("utf-8", errors="replace")
                .strip()
            )
            _close_quietly(resp)
            if status in _RETRYABLE_STATUSES and attempt < self.max_retries:
                delay = (
                    retry_after
                    if retry_after is not None
                    else min(self.backoff_base * (2**attempt), self.backoff_max)
                )
                sleep_fn(delay)
                continue
            detail = f": {snippet}" if snippet else ""
            raise CursorCloudApiError(
                f"Cursor Cloud API HTTP {status} for {path}{detail}",
                status_code=status,
            )

        raise CursorCloudApiError(
            f"Cursor Cloud API exhausted retries for {path}",
            status_code=None,
        )

    def _candidate_prefixes(self) -> tuple[str, ...]:
        if self._preferred_prefix in _AGENT_PREFIXES:
            other = (
                _AGENT_PREFIXES[1]
                if self._preferred_prefix == _AGENT_PREFIXES[0]
                else _AGENT_PREFIXES[0]
            )
            return (self._preferred_prefix, other)
        return _AGENT_PREFIXES

    def _open_with_prefix_fallback(
        self,
        suffix: str,
        *,
        query: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        prefixes = self._candidate_prefixes()
        last_error: CursorCloudApiError | None = None
        for idx, prefix in enumerate(prefixes):
            path = f"{prefix}{suffix}"
            try:
                resp = self._open_with_retries(
                    path,
                    query=query,
                    headers=headers,
                    timeout=timeout,
                )
            except CursorCloudApiError as exc:
                last_error = exc
                if exc.status_code in _FALLBACK_STATUSES and idx + 1 < len(prefixes):
                    continue
                raise
            self._preferred_prefix = prefix
            return resp
        assert last_error is not None
        raise last_error

    def _get_json(self, path: str, *, query: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._open_with_retries(path, query=query)
        try:
            raw = _read_body_bytes(resp)
        finally:
            _close_quietly(resp)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CursorCloudApiError(
                f"Invalid JSON response from {path}: {exc}",
                status_code=None,
            ) from None
        if not isinstance(parsed, dict):
            raise CursorCloudApiError(
                f"Expected JSON object from {path}, got {type(parsed).__name__}",
                status_code=None,
            )
        return parsed

    def _get_json_with_prefix_fallback(
        self, suffix: str, *, query: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        resp = self._open_with_prefix_fallback(suffix, query=query)
        try:
            raw = _read_body_bytes(resp)
        finally:
            _close_quietly(resp)
        if not raw:
            return {}
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise CursorCloudApiError(
                f"Invalid JSON response for {suffix}: {exc}",
                status_code=None,
            ) from None
        if not isinstance(parsed, dict):
            raise CursorCloudApiError(
                f"Expected JSON object for {suffix}, got {type(parsed).__name__}",
                status_code=None,
            )
        return parsed

    def list_agents(self, *, cursor: str | None = None, limit: int = 50) -> dict[str, Any]:
        query: dict[str, Any] = {"limit": limit}
        if cursor is not None:
            query["cursor"] = cursor
        return self._get_json_with_prefix_fallback("", query=query)

    def get_agent(self, agent_id: str) -> dict[str, Any]:
        validated_id = validate_agent_id(agent_id)
        encoded_id = urllib.parse.quote(validated_id, safe="")
        return self._get_json_with_prefix_fallback(f"/{encoded_id}")

    def list_runs(
        self, agent_id: str, *, cursor: str | None = None, limit: int = 50
    ) -> dict[str, Any]:
        validated_id = validate_agent_id(agent_id)
        encoded_id = urllib.parse.quote(validated_id, safe="")
        query: dict[str, Any] = {"limit": limit}
        if cursor is not None:
            query["cursor"] = cursor
        return self._get_json_with_prefix_fallback(f"/{encoded_id}/runs", query=query)

    def get_run(self, agent_id: str, run_id: str) -> dict[str, Any]:
        validated_agent = validate_agent_id(agent_id)
        validated_run = validate_run_id(run_id)
        encoded_agent = urllib.parse.quote(validated_agent, safe="")
        encoded_run = urllib.parse.quote(validated_run, safe="")
        return self._get_json_with_prefix_fallback(f"/{encoded_agent}/runs/{encoded_run}")

    def stream_run(
        self,
        agent_id: str,
        run_id: str,
        *,
        last_event_id: str | None = None,
    ) -> Iterator[SSEEvent]:
        validated_agent = validate_agent_id(agent_id)
        validated_run = validate_run_id(run_id)
        return self._stream_run_iter(validated_agent, validated_run, last_event_id=last_event_id)

    def _stream_run_iter(
        self,
        agent_id: str,
        run_id: str,
        *,
        last_event_id: str | None = None,
    ) -> Iterator[SSEEvent]:
        encoded_agent = urllib.parse.quote(agent_id, safe="")
        encoded_run = urllib.parse.quote(run_id, safe="")
        headers = {
            "Accept": "text/event-stream",
            "Cache-Control": "no-cache",
        }
        if last_event_id:
            headers["Last-Event-ID"] = last_event_id
        resp = self._open_with_prefix_fallback(
            f"/{encoded_agent}/runs/{encoded_run}/stream",
            headers=headers,
            timeout=self.stream_timeout,
        )
        try:
            yield from iter_sse_events(resp)
        except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError) as exc:
            msg = self._sanitize_text(str(exc))
            raise CursorCloudApiError(
                f"Cursor Cloud API stream error for {agent_id}/{run_id}: {msg}",
                status_code=None,
            ) from None
        finally:
            _close_quietly(resp)

    def get_conversation_v0(self, agent_id: str) -> dict[str, Any]:
        validated_agent = validate_agent_id(agent_id)
        encoded_agent = urllib.parse.quote(validated_agent, safe="")
        try:
            return self._get_json(f"/v0/agents/{encoded_agent}/conversation")
        except CursorCloudApiError as exc:
            if exc.status_code == 404:
                return {}
            raise
