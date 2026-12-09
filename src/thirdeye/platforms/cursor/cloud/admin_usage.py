"""Automatic Cursor Team/Enterprise Admin Usage API capture and reconciliation."""

from __future__ import annotations

import base64
import hashlib
import http.client
import ipaddress
import json
import math
import os
import re
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import yaml

from thirdeye._compat import fsops, proc
from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config, default_root
from thirdeye.meta import read_meta
from thirdeye.otel_export import export_session_accounting, export_turn_accounting
from thirdeye.paths import meta_path, otel_jobs_dir, platform_dir, session_dir
from thirdeye.platforms.cursor.tracing import (
    bogus_generation_id,
    resolve_turn_generation,
    resolve_turn_seq,
)
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.usage.errlog import log_capture_error
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow
from thirdeye.writer import utc_iso_ms

try:
    from thirdeye.ids import new_ulid
except ImportError:  # pragma: no cover - defensive fallback
    import uuid

    def new_ulid() -> str:
        return uuid.uuid4().hex


DEFAULT_API_BASE = "https://api.cursor.com"
DEFAULT_MID_RUN_DEBOUNCE_S = 30.0
DEFAULT_SETTLEMENT_OFFSETS: tuple[float, ...] = (15.0, 60.0, 300.0)
ADMIN_CALL_ID_PREFIX = "cursor-admin:"
_PLATFORM = "cursor"
_STATE_FILENAME = "cursor-admin-usage-state.json"
_STATE_LOCK_FILENAME = "cursor-admin-usage-state.lock"
_CLOUD_STATE_FILENAME = "cursor-cloud-state.json"
_MAX_PAGES = 1000
_SYNC_TIMEOUT_DEFAULT_S = 3.0
_MAX_RETRY_AFTER_S = 60.0

_SLEEP: Callable[[float], None] = time.sleep

Transport = Callable[
    [str, bytes, dict[str, str], float],
    tuple[int, dict[str, str], bytes | str] | dict[str, Any],
]

_OPENAI_MODEL_RE = re.compile(r"(?:^|[/\-:])(?:gpt|o1|o3|o4)(?:$|[\-._:])")


class AdminUsageAPIError(RuntimeError):
    """Raised when the Cursor Admin Usage API fails without leaking credentials."""

    def __init__(self, status: int | None, message: str) -> None:
        self.status = status
        super().__init__(message)


@dataclass(frozen=True)
class AdminUsageSyncResult:
    """Summary of one Cursor Admin Usage API sync pass."""

    fetched: int = 0
    matched: int = 0
    unmatched: int = 0
    skipped_inline: int = 0
    skipped_duplicate: int = 0
    appended: int = 0
    exported: int = 0
    latest_event_ts: str | None = None
    sessions_updated: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()


def _clean_str(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    text = str(value).strip()
    return text or None


def _read_cursor_yaml_section(config: Config | None) -> dict[str, Any]:
    config_file = config.config_file if config is not None else default_root() / "config.yaml"
    if not config_file.exists():
        return {}
    try:
        with open(config_file, encoding="utf-8") as handle:
            raw = yaml.safe_load(handle)
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(raw, dict):
        return {}
    section = raw.get("cursor")
    return section if isinstance(section, dict) else {}


def resolve_admin_api_key(
    config: Config | None = None,
    admin_api_key: str | None = None,
) -> str | None:
    """Resolve the Cursor Admin API key without logging or exposing secrets.

    Resolution order:
    1. Explicit ``admin_api_key`` argument
    2. ``THIRDEYE_GROK_ADMIN_API_KEY`` env var
    3. ``THIRDEYE_CURSOR_ADMIN_API_KEY`` env var
    4. ``CURSOR_ADMIN_API_KEY`` env var
    5. ``config.cursor.admin_api_key`` attribute
    6. ``config.yaml`` ``cursor.admin_api_key``
    """
    candidates = (
        admin_api_key,
        os.environ.get("THIRDEYE_GROK_ADMIN_API_KEY"),
        os.environ.get("THIRDEYE_CURSOR_ADMIN_API_KEY"),
        os.environ.get("CURSOR_ADMIN_API_KEY"),
        getattr(getattr(config, "cursor", None), "admin_api_key", None),
        _read_cursor_yaml_section(config).get("admin_api_key"),
    )
    for candidate in candidates:
        cleaned = _clean_str(candidate)
        if cleaned:
            return cleaned
    return None


def resolve_api_base(
    config: Config | None = None,
    api_base: str | None = None,
) -> str:
    """Resolve the Cursor Admin API base URL."""
    candidates = (
        api_base,
        os.environ.get("THIRDEYE_GROK_CLOUD_API_BASE"),
        os.environ.get("THIRDEYE_CURSOR_API_BASE"),
        getattr(getattr(config, "cursor", None), "api_base", None),
        _read_cursor_yaml_section(config).get("api_base"),
        DEFAULT_API_BASE,
    )
    for candidate in candidates:
        cleaned = _clean_str(candidate)
        if cleaned:
            return cleaned.rstrip("/")
    return DEFAULT_API_BASE


def _is_loopback_host(host: str | None) -> bool:
    if not host:
        return False
    normalized = host.strip().lower().rstrip(".")
    if normalized == "localhost":
        return True
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def _validate_api_base(api_base: str) -> str:
    cleaned = (_clean_str(api_base) or DEFAULT_API_BASE).rstrip("/")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme not in {"https", "http"}:
        raise ValueError(f"invalid api_base scheme: {api_base!r}")
    if not parsed.hostname:
        raise ValueError(f"invalid api_base host: {api_base!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("api_base must not include userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("api_base must not include query or fragment")
    if parsed.scheme == "http" and not _is_loopback_host(parsed.hostname):
        raise ValueError("http api_base is only allowed for loopback hosts")
    return cleaned


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            f"HTTP redirect ({code}) rejected",
            headers,
            fp,
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _urlopen_transport(
    url: str,
    body: bytes,
    headers: dict[str, str],
    timeout_s: float,
) -> tuple[int, dict[str, str], bytes]:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with _NO_REDIRECT_OPENER.open(request, timeout=timeout_s) as response:
            status = int(getattr(response, "status", 200))
            resp_headers = {str(k).lower(): str(v) for k, v in response.headers.items()}
            return status, resp_headers, response.read()
    except urllib.error.HTTPError as exc:
        try:
            resp_headers = (
                {str(k).lower(): str(v) for k, v in exc.headers.items()}
                if exc.headers is not None
                else {}
            )
            raw = exc.read() if hasattr(exc, "read") else b""
            return int(exc.code), resp_headers, raw
        finally:
            if hasattr(exc, "close"):
                try:
                    exc.close()
                except Exception:
                    pass


def _parse_retry_after(headers: dict[str, str]) -> float | None:
    raw = None
    for key, value in headers.items():
        if str(key).lower() == "retry-after":
            raw = str(value).strip()
            break
    if not raw:
        return None
    try:
        seconds = float(raw)
    except ValueError:
        seconds = None
    if seconds is not None:
        return min(_MAX_RETRY_AFTER_S, max(0.0, seconds)) if math.isfinite(seconds) else None
    try:
        parsed_dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if parsed_dt.tzinfo is None:
        parsed_dt = parsed_dt.replace(tzinfo=UTC)
    return min(_MAX_RETRY_AFTER_S, max(0.0, (parsed_dt - datetime.now(UTC)).total_seconds()))


def _coerce_epoch_ms(
    value: int | float | str | datetime | None,
    *,
    name: str = "date",
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"invalid {name}: {value!r}")
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
        try:
            return int(dt.timestamp() * 1000)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"invalid {name}: {value!r}") from exc
    if isinstance(value, int):
        if value < 0:
            raise ValueError(f"invalid {name}: {value!r}")
        return value if value > 100_000_000_000 else value * 1000
    if isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            raise ValueError(f"invalid {name}: {value!r}")
        return int(value) if value > 1e11 else int(value * 1000)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError(f"invalid {name}: {value!r}")
        num = _optional_number(text)
        if num is not None:
            if isinstance(num, float) and not math.isfinite(num):
                raise ValueError(f"invalid {name}: {value!r}")
            if num < 0:
                raise ValueError(f"invalid {name}: {value!r}")
            if isinstance(num, int):
                return num if num > 100_000_000_000 else num * 1000
            return int(num) if num > 1e11 else int(num * 1000)
        dt = _parse_ts(text)
        if dt is None:
            raise ValueError(f"invalid {name}: {value!r}")
        try:
            return int(dt.timestamp() * 1000)
        except (OverflowError, OSError, ValueError) as exc:
            raise ValueError(f"invalid {name}: {value!r}") from exc
    raise ValueError(f"invalid {name}: {value!r}")


def _format_utc_iso_ms(dt: datetime) -> str:
    utc_dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{utc_dt.microsecond // 1000:03d}Z"


class AdminUsageClient:
    """HTTP client for Cursor's Team/Enterprise Admin Usage API."""

    def __init__(
        self,
        admin_api_key: str,
        *,
        api_base: str = DEFAULT_API_BASE,
        transport: Transport | None = None,
        sleep: Callable[[float], None] | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 4,
        base_backoff_s: float = 1.0,
    ) -> None:
        cleaned_key = _clean_str(admin_api_key)
        if not cleaned_key:
            raise ValueError("admin_api_key must be non-empty")
        self._admin_api_key = cleaned_key
        self.api_base = _validate_api_base(api_base)
        self._transport: Transport = transport or _urlopen_transport
        self._sleep = sleep
        self.timeout_s = float(timeout_s)
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_s = max(0.0, float(base_backoff_s))

    def __repr__(self) -> str:
        return f"AdminUsageClient(api_base={self.api_base!r})"

    def _auth_header(self) -> str:
        token = base64.b64encode(f"{self._admin_api_key}:".encode()).decode("ascii")
        return f"Basic {token}"

    def _do_sleep(self, delay_s: float) -> None:
        sleep_fn = self._sleep if self._sleep is not None else _SLEEP
        sleep_fn(max(0.0, delay_s))

    def _post_json(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        url = f"{self.api_base}{path}"
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Authorization": self._auth_header(),
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "thirdeye",
        }
        last_error: AdminUsageAPIError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                result = self._transport(url, body, headers, self.timeout_s)
            except urllib.error.HTTPError as exc:
                try:
                    resp_headers = (
                        {str(k).lower(): str(v) for k, v in exc.headers.items()}
                        if exc.headers is not None
                        else {}
                    )
                    raw = exc.read() if hasattr(exc, "read") else b""
                    result = (int(exc.code), resp_headers, raw)
                finally:
                    if hasattr(exc, "close"):
                        try:
                            exc.close()
                        except Exception:
                            pass
            except (
                urllib.error.URLError,
                TimeoutError,
                http.client.HTTPException,
                OSError,
            ) as exc:
                detail = exc.reason if isinstance(exc, urllib.error.URLError) else exc
                msg = f"Cursor Admin API request failed: {detail}".replace(
                    self._admin_api_key, "[REDACTED]"
                )
                last_error = AdminUsageAPIError(None, msg)
                if attempt < self.max_retries:
                    self._do_sleep(self.base_backoff_s * (2**attempt))
                    continue
                raise last_error from exc

            if isinstance(result, dict):
                return result

            status, resp_headers, raw_body = result
            if 200 <= status < 300:
                text = (
                    raw_body.decode("utf-8", errors="replace")
                    if isinstance(raw_body, (bytes, bytearray))
                    else str(raw_body)
                )
                if not text.strip():
                    return {}
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError as exc:
                    raise AdminUsageAPIError(
                        status, "Cursor Admin API returned invalid JSON"
                    ) from exc
                if not isinstance(parsed, dict):
                    raise AdminUsageAPIError(status, "Cursor Admin API returned non-object JSON")
                return parsed

            if status == 429 or 500 <= status < 600:
                last_error = AdminUsageAPIError(status, f"Cursor Admin API returned HTTP {status}")
                if attempt < self.max_retries:
                    retry_after = _parse_retry_after(resp_headers) if status == 429 else None
                    delay = (
                        retry_after
                        if retry_after is not None
                        else self.base_backoff_s * (2**attempt)
                    )
                    self._do_sleep(delay)
                    continue
                raise last_error

            raise AdminUsageAPIError(status, f"Cursor Admin API returned HTTP {status}")

        raise last_error or AdminUsageAPIError(None, "Cursor Admin API request failed")

    def fetch_filtered_usage_events(
        self,
        *,
        start_date: int | float | str | datetime | None = None,
        end_date: int | float | str | datetime | None = None,
        cloud_agent_id: str | None = None,
        hosting_type: str | None = None,
        page: int = 1,
        page_size: int = 100,
    ) -> dict[str, Any]:
        """Call ``POST {api_base}/teams/filtered-usage-events`` for one page."""
        body: dict[str, Any] = {
            "page": max(1, int(page)),
            "pageSize": max(1, int(page_size)),
        }
        start_ms = _coerce_epoch_ms(start_date, name="start_date")
        end_ms = _coerce_epoch_ms(end_date, name="end_date")
        if start_ms is not None:
            body["startDate"] = start_ms
        if end_ms is not None:
            body["endDate"] = end_ms
        if cloud_agent_id:
            body["cloudAgentId"] = cloud_agent_id
        if hosting_type:
            body["hostingType"] = hosting_type
        return self._post_json("/teams/filtered-usage-events", body)

    def iter_filtered_usage_events(
        self,
        *,
        start_date: int | float | str | datetime | None = None,
        end_date: int | float | str | datetime | None = None,
        cloud_agent_id: str | None = None,
        hosting_type: str | None = None,
        page_size: int = 100,
    ) -> Iterator[dict[str, Any]]:
        """Iterate over all paginated events from ``/teams/filtered-usage-events``."""
        effective_page_size = max(1, int(page_size))
        for page in range(1, _MAX_PAGES + 1):
            response = self.fetch_filtered_usage_events(
                start_date=start_date,
                end_date=end_date,
                cloud_agent_id=cloud_agent_id,
                hosting_type=hosting_type,
                page=page,
                page_size=effective_page_size,
            )
            events = _extract_events_list(response)
            if not events:
                break
            for item in events:
                if isinstance(item, dict):
                    yield item

            pagination = response.get("pagination")
            if isinstance(pagination, dict):
                has_next = pagination.get("hasNextPage")
                if has_next is False:
                    break
                num_pages = _optional_int(pagination.get("numPages"))
                if num_pages is not None and page >= num_pages:
                    break
                if has_next is True:
                    continue

            total = _optional_int(
                response.get("totalUsageEventsCount")
                if "totalUsageEventsCount" in response
                else response.get("totalCount")
            )
            if total is not None and page * effective_page_size >= total:
                break
            if len(events) < effective_page_size:
                break


def _extract_events_list(response: dict[str, Any]) -> list[Any]:
    for key in ("usageEvents", "events", "items"):
        value = response.get(key)
        if isinstance(value, list):
            return value
    return []


def _optional_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    try:
        if isinstance(value, float):
            if not math.isfinite(value):
                return None
            ival = int(value)
        elif isinstance(value, str):
            text = value.strip()
            if not text:
                return None
            if "." in text or "e" in text.lower():
                parsed = float(text)
                if not math.isfinite(parsed):
                    return None
                ival = int(parsed)
            else:
                ival = int(text)
        else:
            ival = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return ival if ival >= 0 else None


def _optional_number(value: Any) -> int | float | None:
    if value is None or isinstance(value, bool) or value == "":
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    try:
        text = str(value).strip()
        if not text:
            return None
        if "." in text or "e" in text.lower():
            parsed = float(text)
            return parsed if math.isfinite(parsed) else None
        return int(text)
    except (TypeError, ValueError, OverflowError):
        return None


def infer_provider_name(model: str) -> str:
    """Infer OTel GenAI provider name from a Cursor model identifier."""
    normalized = model.strip().lower()
    if not normalized:
        return _PLATFORM
    if "claude" in normalized:
        return "anthropic"
    if _OPENAI_MODEL_RE.search(normalized):
        return "openai"
    if "gemini" in normalized:
        return "google"
    if "grok" in normalized:
        return "xai"
    return _PLATFORM


def _normalize_timestamp(raw: Any) -> str:
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        num = float(raw)
        if not math.isfinite(num):
            return utc_iso_ms()
        epoch_s = num / 1000.0 if abs(num) > 1e11 else num
        try:
            dt = datetime.fromtimestamp(epoch_s, tz=UTC)
            return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"
        except (ValueError, OverflowError, OSError):
            return utc_iso_ms()
    if isinstance(raw, str):
        text = raw.strip()
        if text:
            num = _optional_number(text)
            if num is not None:
                return _normalize_timestamp(num)
            parsed = _parse_ts(text)
            if parsed is not None:
                return parsed.strftime("%Y-%m-%dT%H:%M:%S.") + f"{parsed.microsecond // 1000:03d}Z"
    return utc_iso_ms()


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    text = ts.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC)


def _extract_event_id(event: dict[str, Any]) -> str:
    for key in ("eventId", "id", "usageEventId"):
        cleaned = _clean_str(event.get(key))
        if cleaned:
            return cleaned
    canonical = json.dumps(
        {
            "timestamp": event.get("timestamp"),
            "model": event.get("model"),
            "cloudAgentId": event.get("cloudAgentId"),
            "conversationId": event.get("conversationId"),
            "kind": event.get("kind"),
            "tokenUsage": event.get("tokenUsage"),
        },
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:24]


def _extract_generation_id(event: dict[str, Any]) -> str | None:
    for key in ("generationId", "generation_id"):
        cleaned = _clean_str(event.get(key))
        if cleaned:
            return cleaned
    return None


def _pick_number(
    primary: dict[str, Any],
    secondary: dict[str, Any],
    *keys: str,
) -> int | float | None:
    for mapping in (primary, secondary):
        for key in keys:
            if key in mapping:
                val = _optional_number(mapping.get(key))
                if val is not None:
                    return val
    return None


def _normalize_usage_event(
    event: dict[str, Any],
    *,
    session_id: str,
    seq: int,
    event_id: str,
    event_ts: str,
) -> tuple[UsageRow, dict[str, Any]] | None:
    """Convert one Admin API usage event into a cache-inclusive ``UsageRow`` and billing attrs."""
    token_usage = event.get("tokenUsage")
    source = token_usage if isinstance(token_usage, dict) else event
    raw_input = _optional_int(source.get("inputTokens"))
    raw_output = _optional_int(source.get("outputTokens"))
    cache_read = _optional_int(source.get("cacheReadTokens"))
    cache_write = _optional_int(source.get("cacheWriteTokens"))
    if (
        raw_input is None
        and raw_output is not None
        and (cache_read is not None or cache_write is not None)
    ):
        raw_input = 0
    if raw_input is None or raw_output is None:
        return None

    total_input = raw_input + (cache_read or 0) + (cache_write or 0)

    model = _clean_str(event.get("model")) or _clean_str(source.get("model")) or "unknown"
    row = UsageRow(
        session_id=session_id,
        seq=seq,
        call_id=f"{ADMIN_CALL_ID_PREFIX}{event_id}",
        ts=event_ts,
        platform=_PLATFORM,
        provider_name=infer_provider_name(model),
        response_model=model,
        input_tokens=total_input,
        output_tokens=raw_output,
        cache_read_input_tokens=cache_read,
        cache_creation_input_tokens=cache_write,
    )

    billing_attrs: dict[str, Any] = {}
    charged_cents = _pick_number(event, source, "chargedCents", "charged_cents")
    if charged_cents is not None:
        billing_attrs["cursor.billing.charged_cents"] = charged_cents

    total_cents = _pick_number(source, event, "totalCents", "total_cents")
    if total_cents is not None:
        billing_attrs["cursor.billing.total_cents"] = total_cents

    if charged_cents is not None and charged_cents > 0:
        billing_attrs["operation.cost"] = float(charged_cents) / 100.0
    elif total_cents is not None:
        billing_attrs["operation.cost"] = float(total_cents) / 100.0

    token_fee_cents = _pick_number(event, source, "cursorTokenFee", "cursor_token_fee")
    if token_fee_cents is not None:
        billing_attrs["cursor.billing.token_fee_cents"] = token_fee_cents

    requests_costs = _pick_number(event, source, "requestsCosts", "requests_costs")
    if requests_costs is not None:
        billing_attrs["cursor.billing.requests_costs"] = requests_costs

    kind = _clean_str(event.get("kind"))
    if kind:
        billing_attrs["cursor.billing.kind"] = kind

    cloud_agent_id = _clean_str(event.get("cloudAgentId") or event.get("cloud_agent_id"))
    if cloud_agent_id:
        billing_attrs["cursor.cloud_agent_id"] = cloud_agent_id

    return row, billing_attrs


def _state_path(session_dir_: Path) -> Path:
    return session_dir_ / _STATE_FILENAME


def _state_lock_path(session_dir_: Path) -> Path:
    return session_dir_ / _STATE_LOCK_FILENAME


def _read_admin_state_unlocked(session_dir_: Path) -> dict[str, Any]:
    path = _state_path(session_dir_)
    if not path.exists():
        return {
            "seen_event_ids": [],
            "last_mid_run_poll_epoch": None,
            "last_sync_ts": None,
            "cloud_agent_id": None,
        }
    try:
        raw = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    seen = raw.get("seen_event_ids")
    seen_list = [str(item) for item in seen if item] if isinstance(seen, list) else []
    last_poll = _optional_number(raw.get("last_mid_run_poll_epoch"))
    last_sync = _clean_str(raw.get("last_sync_ts"))
    cloud_agent_id = _clean_str(raw.get("cloud_agent_id"))
    return {
        "seen_event_ids": seen_list,
        "last_mid_run_poll_epoch": float(last_poll) if last_poll is not None else None,
        "last_sync_ts": last_sync,
        "cloud_agent_id": cloud_agent_id,
    }


def _write_admin_state_unlocked(session_dir_: Path, state: dict[str, Any]) -> None:
    session_dir_.mkdir(parents=True, exist_ok=True)
    target = _state_path(session_dir_)
    fd, tmp_name = tempfile.mkstemp(dir=session_dir_, prefix=f"{_STATE_FILENAME}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(state, handle, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsops.replace(tmp_name, target)
        fsops.sync_directory(session_dir_)
    except BaseException:
        fsops.unlink(Path(tmp_name), missing_ok=True)
        raise


def _mid_run_debounce_s(debounce_s: float | None) -> float:
    if debounce_s is not None:
        return max(0.0, float(debounce_s))
    raw = os.environ.get("THIRDEYE_CURSOR_USAGE_DEBOUNCE_S", "").strip()
    if not raw:
        return DEFAULT_MID_RUN_DEBOUNCE_S
    try:
        parsed = float(raw)
    except ValueError:
        return DEFAULT_MID_RUN_DEBOUNCE_S
    if not math.isfinite(parsed) or parsed < 0:
        return DEFAULT_MID_RUN_DEBOUNCE_S
    return parsed


def should_poll_mid_run(
    session_dir_: Path,
    *,
    now: float | None = None,
    debounce_s: float | None = None,
) -> bool:
    """Return True and record the poll timestamp if mid-run debounce cooldown elapsed."""
    current_epoch = float(time.time() if now is None else now)
    cooldown = _mid_run_debounce_s(debounce_s)
    with locked(_state_lock_path(session_dir_), LockMode.EXCLUSIVE):
        state = _read_admin_state_unlocked(session_dir_)
        last_epoch = state.get("last_mid_run_poll_epoch")
        if last_epoch is not None and (current_epoch - float(last_epoch)) < cooldown:
            return False
        state["last_mid_run_poll_epoch"] = current_epoch
        _write_admin_state_unlocked(session_dir_, state)
        return True


def record_mid_run_poll(session_dir_: Path, *, now: float | None = None) -> None:
    """Persist ``last_mid_run_poll_epoch`` in locked session state."""
    current_epoch = float(time.time() if now is None else now)
    with locked(_state_lock_path(session_dir_), LockMode.EXCLUSIVE):
        state = _read_admin_state_unlocked(session_dir_)
        state["last_mid_run_poll_epoch"] = current_epoch
        _write_admin_state_unlocked(session_dir_, state)


@dataclass
class _SessionLookup:
    by_cloud_agent_id: dict[str, tuple[str, Path]]
    by_conversation_id: dict[str, tuple[str, Path]]


def _build_session_lookup(config: Config) -> _SessionLookup:
    by_agent: dict[str, tuple[str, Path]] = {}
    by_conv: dict[str, tuple[str, Path]] = {}
    root = platform_dir(config.root, _PLATFORM)
    if not root.is_dir():
        return _SessionLookup(by_agent, by_conv)

    for candidate in sorted(root.iterdir()):
        if not candidate.is_dir():
            continue
        sid = candidate.name
        entry = (sid, candidate)
        by_conv.setdefault(sid, entry)

        cloud_state_file = candidate / _CLOUD_STATE_FILENAME
        if cloud_state_file.exists():
            try:
                cloud_state = json.loads(fsops.read_text(cloud_state_file, encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                cloud_state = {}
            if isinstance(cloud_state, dict):
                for key in ("cloud_agent_id", "cloudAgentId", "agent_id", "agentId", "id"):
                    val = _clean_str(cloud_state.get(key))
                    if val:
                        by_agent.setdefault(val, entry)
                for key in ("conversation_id", "conversationId"):
                    val = _clean_str(cloud_state.get(key))
                    if val:
                        by_conv.setdefault(val, entry)

        try:
            meta = read_meta(meta_path(candidate))
        except Exception:
            meta = None
        if meta is not None:
            by_conv.setdefault(meta.session_id, entry)
            extra = meta.extra if isinstance(meta.extra, dict) else {}
            for key in ("cloud_agent_id", "cloudAgentId", "agent_id", "agentId"):
                val = _clean_str(extra.get(key))
                if val:
                    by_agent.setdefault(val, entry)
            for key in ("conversation_id", "conversationId"):
                val = _clean_str(extra.get(key))
                if val:
                    by_conv.setdefault(val, entry)

        admin_state_file = _state_path(candidate)
        if admin_state_file.exists():
            admin_state = _read_admin_state_unlocked(candidate)
            stored_agent_id = admin_state.get("cloud_agent_id")
            if stored_agent_id:
                by_agent.setdefault(stored_agent_id, entry)

    return _SessionLookup(by_agent, by_conv)


def _match_session(
    _config: Config,
    event: dict[str, Any],
    lookup: _SessionLookup,
) -> tuple[str, Path] | None:
    cloud_agent_id = _clean_str(event.get("cloudAgentId") or event.get("cloud_agent_id"))
    if cloud_agent_id:
        if cloud_agent_id in lookup.by_cloud_agent_id:
            return lookup.by_cloud_agent_id[cloud_agent_id]
        if cloud_agent_id in lookup.by_conversation_id:
            return lookup.by_conversation_id[cloud_agent_id]

    conversation_id = _clean_str(event.get("conversationId") or event.get("conversation_id"))
    if conversation_id and conversation_id in lookup.by_conversation_id:
        return lookup.by_conversation_id[conversation_id]

    return None


@dataclass(frozen=True)
class _TurnWindow:
    turn_id: str
    turn_span_id: str
    stop_seq: int
    generation_id: str | None
    start_dt: datetime | None
    end_dt: datetime | None


def _event_gen_id(event: dict[str, Any]) -> str:
    data = event.get("data")
    if not isinstance(data, dict):
        return ""
    return _clean_str(data.get("generation_id") or data.get("generationId")) or ""


def _build_turn_windows(session_dir_: Path, session_id: str) -> list[_TurnWindow]:
    try:
        events = list(SessionReader(session_dir_).iter_events())
    except Exception:
        return []
    if not events:
        return []

    stop_events = [ev for ev in events if ev.get("t") == "turn_stop"]
    if not stop_events:
        return []

    try:
        meta = read_meta(meta_path(session_dir_))
    except Exception:
        meta = None

    events_by_seq: dict[int, dict[str, Any]] = {}
    for ev in events:
        seq = _optional_int(ev.get("seq"))
        if seq is not None:
            events_by_seq[seq] = ev

    windows: list[_TurnWindow] = []
    prev_stop_seq = -1
    prev_stop_dt: datetime | None = _parse_ts(str(events[0].get("ts") or ""))
    for stop_ev in stop_events:
        stop_seq = int(stop_ev.get("seq") or 0)
        data = stop_ev.get("data") if isinstance(stop_ev.get("data"), dict) else {}
        raw_gen_id = _clean_str(data.get("generation_id") or data.get("generationId")) or ""
        explicit_turn_id = _clean_str(data.get("turn_id") or data.get("turnId"))
        explicit_span_id = _clean_str(data.get("turn_span_id") or data.get("turnSpanId"))

        resolved_gen = resolve_turn_generation(
            events,
            generation_id=raw_gen_id,
            session_id=session_id,
            stop_seq=stop_seq,
        )
        gen_id: str | None = (
            resolved_gen
            if (resolved_gen and not bogus_generation_id(resolved_gen, session_id))
            else None
        )

        slice_events = [ev for ev in events if prev_stop_seq < int(ev.get("seq") or 0) <= stop_seq]
        gen_events = (
            [
                ev
                for ev in events
                if int(ev.get("seq") or 0) <= stop_seq and _event_gen_id(ev) == gen_id
            ]
            if gen_id
            else []
        )

        turn_seq: int | None = None
        if gen_id:
            turn_seq = resolve_turn_seq(
                events,
                generation_id=gen_id,
                session_id=session_id,
                through_seq=stop_seq,
            )
            if turn_seq is None and gen_events:
                turn_seq = int(gen_events[0].get("seq") or 0)
        if turn_seq is None:
            for ev in reversed(slice_events):
                if ev.get("t") == "user_message":
                    turn_seq = int(ev.get("seq") or 0)
                    break
        if turn_seq is None:
            session_start_ev = next(
                (ev for ev in slice_events if ev.get("t") == "session_start"),
                None,
            )
            if session_start_ev is not None:
                turn_seq = int(session_start_ev.get("seq") or 0)
            elif slice_events:
                turn_seq = int(slice_events[0].get("seq") or 0)
            else:
                turn_seq = stop_seq

        turn_id_str = explicit_turn_id or str(turn_seq)
        if explicit_span_id:
            span_id_str = explicit_span_id
        else:
            span_id_str = str(turn_span_id(_PLATFORM, session_id, turn_seq))

        candidate_events: list[dict[str, Any]] = []
        anchor_ev = events_by_seq.get(turn_seq)
        if anchor_ev is not None:
            candidate_events.append(anchor_ev)
        candidate_events.extend(gen_events)
        candidate_events.extend(slice_events)
        candidate_dts = [
            dt for ev in candidate_events if (dt := _parse_ts(str(ev.get("ts") or ""))) is not None
        ]
        start_dt = min(candidate_dts) if candidate_dts else prev_stop_dt
        end_dt = _parse_ts(str(stop_ev.get("ts") or ""))

        if len(stop_events) == 1 and meta is not None:
            meta_start = _parse_ts(meta.started_at)
            meta_end = _parse_ts(meta.ended_at)
            if (
                meta_end is not None
                and end_dt is not None
                and (end_dt - meta_end) > timedelta(seconds=60)
            ):
                start_dt = meta_start or start_dt
                end_dt = meta_end
            elif (
                meta_start is not None
                and start_dt is not None
                and (start_dt - meta_start) > timedelta(seconds=60)
            ):
                start_dt = meta_start
                if meta_end is not None:
                    end_dt = meta_end

        windows.append(
            _TurnWindow(
                turn_id=turn_id_str,
                turn_span_id=span_id_str,
                stop_seq=stop_seq,
                generation_id=gen_id,
                start_dt=start_dt,
                end_dt=end_dt,
            )
        )
        prev_stop_seq = stop_seq
        if end_dt is not None:
            prev_stop_dt = end_dt

    return windows


def _match_turn_window(
    windows: list[_TurnWindow],
    *,
    event: dict[str, Any],
    event_ts: str,
) -> _TurnWindow | None:
    if not windows:
        return None
    gen_id = _extract_generation_id(event)
    if gen_id:
        for window in windows:
            if window.generation_id == gen_id:
                return window

    explicit_turn = _clean_str(event.get("turnId") or event.get("turn_id"))
    if explicit_turn:
        for window in windows:
            if window.turn_id == explicit_turn:
                return window

    event_dt = _parse_ts(event_ts)
    if event_dt is None:
        return None

    in_window: list[tuple[int, float, _TurnWindow]] = []
    for idx, window in enumerate(windows):
        if gen_id and window.generation_id and window.generation_id != gen_id:
            continue
        if window.end_dt is None:
            continue
        lower = (window.start_dt or window.end_dt) - timedelta(seconds=5)
        upper = window.end_dt + timedelta(seconds=30)
        if idx + 1 < len(windows) and windows[idx + 1].start_dt is not None:
            next_start = windows[idx + 1].start_dt
            if next_start is not None and next_start > window.end_dt:
                upper = min(upper, next_start)
        if lower <= event_dt <= upper:
            strict_rank = (
                0 if (window.start_dt or window.end_dt) <= event_dt <= window.end_dt else 1
            )
            distance = abs((event_dt - window.end_dt).total_seconds())
            in_window.append((strict_rank, distance, window))

    if not in_window:
        return None
    in_window.sort(key=lambda item: (item[0], item[1]))
    return in_window[0][2]


def _inline_generation_ids(store: UsageStore) -> tuple[set[str], set[str]]:
    inline_ids: set[str] = set()
    admin_call_ids: set[str] = set()
    for row in store.iter_rows():
        if row.call_id.startswith(ADMIN_CALL_ID_PREFIX):
            admin_call_ids.add(row.call_id)
        elif row.call_id and (row.input_tokens > 0 or row.output_tokens > 0):
            inline_ids.add(row.call_id)
    return inline_ids, admin_call_ids


def _event_matches_filter(
    event: dict[str, Any],
    *,
    matched_session_id: str,
    agent_id: str | None,
    conversation_id: str | None,
    lookup: _SessionLookup | None = None,
) -> bool:
    if agent_id is None and conversation_id is None:
        return True
    event_agent = _clean_str(event.get("cloudAgentId") or event.get("cloud_agent_id"))
    event_conv = _clean_str(event.get("conversationId") or event.get("conversation_id"))
    if agent_id is not None:
        if event_agent is not None:
            return event_agent == agent_id
        if matched_session_id == agent_id:
            return True
        if lookup is not None:
            mapped = lookup.by_cloud_agent_id.get(agent_id)
            if mapped is not None and mapped[0] == matched_session_id:
                return True
        return False
    if conversation_id is not None:
        if matched_session_id == conversation_id or event_conv == conversation_id:
            return True
        if lookup is not None:
            mapped_conv = lookup.by_conversation_id.get(conversation_id)
            if mapped_conv is not None and mapped_conv[0] == matched_session_id:
                return True
    return False


def sync_usage_window(
    config: Config,
    *,
    since: int | float | str | datetime | None = None,
    until: int | float | str | datetime | None = None,
    agent_id: str | None = None,
    conversation_id: str | None = None,
    export: bool = True,
    in_process_export: bool = False,
    client: AdminUsageClient | None = None,
) -> AdminUsageSyncResult:
    """Pull Cursor Admin usage events, correlate to local sessions, persist, and export."""
    active_client = client
    if active_client is None:
        key = resolve_admin_api_key(config)
        if not key:
            return AdminUsageSyncResult()
        active_client = AdminUsageClient(
            admin_api_key=key,
            api_base=resolve_api_base(config),
        )

    lookup = _build_session_lookup(config)
    cleaned_agent_id = _clean_str(agent_id)
    cleaned_conv_id = _clean_str(conversation_id)
    if cleaned_agent_id and cleaned_conv_id:
        conv_entry = lookup.by_conversation_id.get(cleaned_conv_id)
        if conv_entry is not None:
            conv_sid, conv_sd = conv_entry
            lookup.by_cloud_agent_id[cleaned_agent_id] = (conv_sid, conv_sd)
            with locked(_state_lock_path(conv_sd), LockMode.EXCLUSIVE):
                state = _read_admin_state_unlocked(conv_sd)
                if state.get("cloud_agent_id") != cleaned_agent_id:
                    state["cloud_agent_id"] = cleaned_agent_id
                    _write_admin_state_unlocked(conv_sd, state)

    fetched = 0
    matched = 0
    unmatched = 0
    grouped: dict[str, tuple[Path, list[dict[str, Any]]]] = {}

    for event in active_client.iter_filtered_usage_events(
        start_date=since,
        end_date=until,
        cloud_agent_id=cleaned_agent_id,
    ):
        fetched += 1
        target = _match_session(config, event, lookup)
        if target is None:
            unmatched += 1
            continue
        sid, sd = target
        if not _event_matches_filter(
            event,
            matched_session_id=sid,
            agent_id=cleaned_agent_id,
            conversation_id=cleaned_conv_id,
            lookup=lookup,
        ):
            continue
        matched += 1
        if sid not in grouped:
            grouped[sid] = (sd, [])
        grouped[sid][1].append(event)

    skipped_inline = 0
    skipped_duplicate = 0
    appended = 0
    exported = 0
    latest_dt: datetime | None = None
    latest_ts: str | None = None
    sessions_updated: list[str] = []
    errors: list[str] = []

    for sid, (sd, session_events) in grouped.items():
        windows = _build_turn_windows(sd, sid)
        try:
            meta = read_meta(meta_path(sd))
        except Exception:
            meta = None
        cwd = meta.cwd if meta and meta.cwd else ""
        default_seq = meta.last_seq if meta and meta.last_seq >= 0 else 0

        rows_to_append: list[UsageRow] = []
        exports_to_emit: list[tuple[dict[str, Any], _TurnWindow | None]] = []

        with locked(_state_lock_path(sd), LockMode.EXCLUSIVE):
            state = _read_admin_state_unlocked(sd)
            seen_ids: list[str] = list(state["seen_event_ids"])
            seen_set = set(seen_ids)
            store = UsageStore(sd)
            inline_gen_ids, existing_admin_calls = _inline_generation_ids(store)
            observed_agent_id = cleaned_agent_id or state.get("cloud_agent_id")

            for event in session_events:
                event_agent_id = _clean_str(
                    event.get("cloudAgentId") or event.get("cloud_agent_id")
                )
                if observed_agent_id is None and event_agent_id is not None:
                    observed_agent_id = event_agent_id

                event_id = _extract_event_id(event)
                call_id = f"{ADMIN_CALL_ID_PREFIX}{event_id}"
                event_ts = _normalize_timestamp(event.get("timestamp"))
                event_dt = _parse_ts(event_ts)
                if event_dt is not None and (latest_dt is None or event_dt > latest_dt):
                    latest_dt = event_dt
                    latest_ts = event_ts

                if call_id in existing_admin_calls:
                    skipped_duplicate += 1
                    continue

                gen_id = _extract_generation_id(event)
                if gen_id and gen_id in inline_gen_ids:
                    skipped_inline += 1
                    continue

                turn_match = _match_turn_window(windows, event=event, event_ts=event_ts)
                if (
                    not gen_id
                    and turn_match is not None
                    and turn_match.generation_id
                    and turn_match.generation_id in inline_gen_ids
                ):
                    skipped_inline += 1
                    continue

                row_seq = turn_match.stop_seq if turn_match is not None else default_seq
                normalized = _normalize_usage_event(
                    event,
                    session_id=sid,
                    seq=row_seq,
                    event_id=event_id,
                    event_ts=event_ts,
                )
                if normalized is None:
                    continue
                usage_row, billing_attrs = normalized

                rows_to_append.append(usage_row)
                if event_id not in seen_set:
                    seen_ids.append(event_id)
                    seen_set.add(event_id)
                existing_admin_calls.add(call_id)

                accounting_payload = {
                    "accounting_id": call_id,
                    "usage": usage_row.to_dict(),
                    "attribution_status": "matched" if turn_match is not None else "pending",
                    "agent_id": event_agent_id,
                    "attributes": billing_attrs,
                    "call_id": call_id,
                }
                exports_to_emit.append((accounting_payload, turn_match))

            if rows_to_append:
                store.append(rows_to_append)
                appended += len(rows_to_append)
                sessions_updated.append(sid)

            state["seen_event_ids"] = seen_ids
            state["last_sync_ts"] = utc_iso_ms()
            if observed_agent_id:
                state["cloud_agent_id"] = observed_agent_id
            _write_admin_state_unlocked(sd, state)

        if export and config.logfire.enabled and config.logfire.token:
            for accounting_payload, turn_match in exports_to_emit:
                try:
                    if in_process_export:
                        from thirdeye.otel_export import (
                            _export_session_accounting_inner,
                            _export_turn_accounting_inner,
                        )

                        if turn_match is not None:
                            _export_turn_accounting_inner(
                                config=config,
                                session_dir_=sd,
                                session_id=sid,
                                platform=_PLATFORM,
                                cwd=cwd,
                                turn_id=turn_match.turn_id,
                                accounting=accounting_payload,
                                turn_span_id=turn_match.turn_span_id,
                            )
                        else:
                            _export_session_accounting_inner(
                                config=config,
                                session_dir_=sd,
                                session_id=sid,
                                platform=_PLATFORM,
                                cwd=cwd,
                                accounting=accounting_payload,
                            )
                        exported += 1
                    else:
                        if turn_match is not None:
                            queued = export_turn_accounting(
                                config,
                                sd,
                                sid,
                                _PLATFORM,
                                cwd,
                                turn_match.turn_id,
                                accounting_payload,
                                turn_span_id=turn_match.turn_span_id,
                            )
                        else:
                            queued = export_session_accounting(
                                config,
                                sd,
                                sid,
                                _PLATFORM,
                                cwd,
                                accounting_payload,
                            )
                        if queued:
                            exported += 1
                except Exception as exc:
                    errors.append(str(exc))
                    log_capture_error(
                        thirdeye_home=config.root,
                        phase="cursor_admin_usage_export",
                        error=exc,
                        platform=_PLATFORM,
                        session_id=sid,
                    )

    return AdminUsageSyncResult(
        fetched=fetched,
        matched=matched,
        unmatched=unmatched,
        skipped_inline=skipped_inline,
        skipped_duplicate=skipped_duplicate,
        appended=appended,
        exported=exported,
        latest_event_ts=latest_ts,
        sessions_updated=tuple(sessions_updated),
        errors=tuple(errors),
    )


def _sync_timeout_s() -> float:
    raw = os.environ.get("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "").strip()
    if not raw:
        return _SYNC_TIMEOUT_DEFAULT_S
    try:
        timeout_ms = float(raw)
    except ValueError:
        return _SYNC_TIMEOUT_DEFAULT_S
    if not math.isfinite(timeout_ms) or timeout_ms < 0:
        return _SYNC_TIMEOUT_DEFAULT_S
    return timeout_ms / 1000.0


def _spawn_worker(job_path: Path, *, wait: bool) -> bool:
    argv = [sys.executable, "-m", "thirdeye.otel_worker", str(job_path)]
    if wait:
        spawn_and_wait = getattr(proc, "spawn_and_wait", None)
        timeout_s = _sync_timeout_s()
        if callable(spawn_and_wait):
            return bool(spawn_and_wait(argv, timeout_s=timeout_s))
        child = proc.spawn_detached(argv)
        try:
            child.wait(timeout=timeout_s)
            return True
        except Exception:
            return False
    proc.spawn_detached(argv)
    return True


def enqueue_usage_sync_for_hook(
    config: Config,
    session_dir_: Path,
    session_id: str,
    cwd: str,
    *,
    force: bool = False,
    wait: bool = False,
    cloud_agent_id: str | None = None,
    turn_start_ts: str | None = None,
    turn_end_ts: str | None = None,
    retry_delays: Sequence[float] | None = None,
) -> bool:
    """Queue a detached ``cursor_usage_sync`` job for a Cursor hook invocation."""
    if not resolve_admin_api_key(config):
        return False
    try:
        if force:
            record_mid_run_poll(session_dir_)
        elif not should_poll_mid_run(session_dir_):
            return False
        jobs_dir = otel_jobs_dir(config.root)
        jobs_dir.mkdir(parents=True, exist_ok=True)
        job_path = jobs_dir / f"{new_ulid()}.json"
        payload: dict[str, Any] = {
            "kind": "cursor_usage_sync",
            "platform": _PLATFORM,
            "session_dir": str(session_dir_),
            "session_id": session_id,
            "cwd": cwd,
            "cloud_agent_id": _clean_str(cloud_agent_id),
            "turn_start_ts": _clean_str(turn_start_ts),
            "turn_end_ts": _clean_str(turn_end_ts),
            "retry_delays": [float(delay) for delay in (retry_delays or ())],
            "force": bool(force),
        }
        job_path.write_text(
            json.dumps(payload, default=str),
            encoding="utf-8",
            newline="\n",
        )
        completed = _spawn_worker(job_path, wait=wait)
        if wait and completed is False:
            log_capture_error(
                thirdeye_home=config.root,
                phase="cursor_admin_usage_spawn",
                level="warn",
                platform=_PLATFORM,
                session_id=session_id,
                message=f"usage sync worker did not complete within {_sync_timeout_s():.3f}s",
            )
        return True
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="cursor_admin_usage_enqueue",
            error=exc,
            platform=_PLATFORM,
            session_id=session_id,
        )
        return False


def _has_event_at_or_after(
    result: AdminUsageSyncResult,
    session_dir_: Path,
    cutoff_dt: datetime,
) -> bool:
    latest_dt = _parse_ts(result.latest_event_ts)
    if latest_dt is not None and latest_dt >= cutoff_dt:
        return True
    try:
        for row in UsageStore(session_dir_).iter_rows():
            if not row.call_id.startswith(ADMIN_CALL_ID_PREFIX):
                continue
            row_dt = _parse_ts(row.ts)
            if row_dt is not None and row_dt >= cutoff_dt:
                return True
    except Exception:
        pass
    return False


def _default_job_since(sd: Path) -> str:
    try:
        meta = read_meta(meta_path(sd))
    except Exception:
        meta = None
    if meta is not None and meta.started_at:
        started_dt = _parse_ts(meta.started_at)
        if started_dt is not None:
            return _format_utc_iso_ms(started_dt - timedelta(seconds=60))
    return _format_utc_iso_ms(datetime.now(UTC) - timedelta(hours=6))


def run_usage_sync_job(
    config: Config,
    payload: dict[str, Any],
    *,
    client: AdminUsageClient | None = None,
    sleep: Callable[[float], None] | None = None,
) -> int:
    """Execute a ``cursor_usage_sync`` worker job with optional bounded settlement retries."""
    session_id = str(payload.get("session_id") or "")
    raw_session_dir = payload.get("session_dir")
    sd = (
        Path(str(raw_session_dir))
        if raw_session_dir
        else session_dir(config.root, _PLATFORM, session_id)
    )
    cloud_agent_id = _clean_str(payload.get("cloud_agent_id"))
    turn_start_ts = _clean_str(payload.get("turn_start_ts"))
    turn_end_ts = _clean_str(payload.get("turn_end_ts"))
    cutoff_dt = _parse_ts(turn_start_ts) or _parse_ts(turn_end_ts)
    raw_since = payload.get("since")
    since: int | float | str | datetime | None = (
        raw_since
        if isinstance(raw_since, (int, float, datetime)) and not isinstance(raw_since, bool)
        else _clean_str(raw_since)
    )
    if since is None:
        since = _default_job_since(sd)
    raw_until = payload.get("until")
    explicit_until: int | float | str | datetime | None = (
        raw_until
        if isinstance(raw_until, (int, float, datetime)) and not isinstance(raw_until, bool)
        else _clean_str(raw_until)
    )
    export = bool(payload.get("export", True))
    retry_delays = [max(0.0, float(d)) for d in (payload.get("retry_delays") or ())]
    sleep_fn = sleep if sleep is not None else _SLEEP

    total_appended = 0
    for attempt in range(len(retry_delays) + 1):
        try:
            effective_until = (
                explicit_until
                if explicit_until is not None
                else _format_utc_iso_ms(datetime.now(UTC))
            )
            result = sync_usage_window(
                config,
                since=since,
                until=effective_until,
                agent_id=cloud_agent_id,
                conversation_id=session_id or None,
                export=export,
                in_process_export=True,
                client=client,
            )
            total_appended += result.appended
            if (
                cutoff_dt is None
                or result.appended > 0
                or _has_event_at_or_after(result, sd, cutoff_dt)
            ):
                break
        except Exception as exc:
            log_capture_error(
                thirdeye_home=config.root,
                phase="cursor_admin_usage_sync",
                error=exc,
                platform=_PLATFORM,
                session_id=session_id,
            )

        if attempt < len(retry_delays):
            sleep_fn(retry_delays[attempt])

    return total_appended


@dataclass
class _ScheduledSettlement:
    agent_id: str
    run_id: str
    completed_at: float
    next_index: int = 0


class SettlementScheduler:
    """Non-blocking post-run retry scheduler for Cursor Cloud usage settlement."""

    def __init__(
        self,
        offsets: Sequence[float] = DEFAULT_SETTLEMENT_OFFSETS,
        *,
        now_fn: Callable[[], float] = time.time,
    ) -> None:
        self.offsets: tuple[float, ...] = tuple(sorted(float(o) for o in offsets))
        self._now_fn = now_fn
        self._entries: dict[str, _ScheduledSettlement] = {}
        self._settled_runs: dict[str, str] = {}

    @staticmethod
    def _coerce_epoch(value: float | datetime | str | None, fallback: Callable[[], float]) -> float:
        if value is None:
            return float(fallback())
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
        if isinstance(value, datetime):
            dt = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
            return dt.timestamp()
        if isinstance(value, str):
            parsed = _parse_ts(value)
            if parsed is not None:
                return parsed.timestamp()
            return float(value)
        raise TypeError(f"unsupported timestamp value: {value!r}")

    def schedule(
        self,
        agent_id: str,
        run_id: str,
        completed_at: float | datetime | str | None = None,
    ) -> None:
        """Schedule post-run settlement retries for ``agent_id`` / ``run_id``."""
        if self._settled_runs.get(agent_id) == run_id:
            return
        existing = self._entries.get(agent_id)
        if existing is not None and existing.run_id == run_id:
            return
        completed_epoch = self._coerce_epoch(completed_at, self._now_fn)
        self._entries[agent_id] = _ScheduledSettlement(
            agent_id=agent_id,
            run_id=run_id,
            completed_at=completed_epoch,
            next_index=0,
        )

    def due_agents(self, now: float | datetime | str | None = None) -> list[str]:
        """Return agent IDs with a settlement offset due at ``now`` and advance them."""
        now_epoch = self._coerce_epoch(now, self._now_fn)
        due: list[str] = []
        exhausted: list[str] = []
        for agent_id, entry in self._entries.items():
            if entry.next_index >= len(self.offsets):
                exhausted.append(agent_id)
                continue
            elapsed = now_epoch - entry.completed_at
            fired = False
            while (
                entry.next_index < len(self.offsets) and elapsed >= self.offsets[entry.next_index]
            ):
                entry.next_index += 1
                fired = True
            if fired:
                due.append(agent_id)
            if entry.next_index >= len(self.offsets):
                exhausted.append(agent_id)
        for agent_id in exhausted:
            entry = self._entries.pop(agent_id, None)
            if entry is not None:
                self._settled_runs[agent_id] = entry.run_id
        return due

    def mark_settled(self, agent_id: str) -> None:
        """Cancel any remaining settlement retries for ``agent_id``."""
        entry = self._entries.pop(agent_id, None)
        if entry is not None:
            self._settled_runs[agent_id] = entry.run_id

    def run_id_for(self, agent_id: str) -> str | None:
        """Return the tracked ``run_id`` for an active settlement entry, if any."""
        entry = self._entries.get(agent_id)
        return entry.run_id if entry is not None else None
