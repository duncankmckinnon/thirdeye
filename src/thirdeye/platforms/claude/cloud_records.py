"""The raw record a cloud session ships and a local watcher replays.

A payload (an event, a usage row, session metadata) is serialised to JSON and
cut into records small enough to travel as log attributes. A transport carries
the records between the two machines; Logfire is the only one.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, fields
from datetime import UTC, datetime
from typing import Any, Protocol

from thirdeye import __version__
from thirdeye.config import Config
from thirdeye.otlp import OtlpExportError, check_status, display_url
from thirdeye.usage.errlog import log_capture_error

CHUNK_CHARS = 60_000
ATTR_PREFIX = "thirdeye.raw."
# In a session directory, how far its events have been shipped and as what source.
SHIP_CURSOR_NAME = "cloud_ship.json"

# Raised when older versions could not read, or would misread, what is sent.
_FORMAT_VERSION = 1
_VERSION_KEY = f"{ATTR_PREFIX}v"

_PLATFORM = "claude"
_MESSAGE = "thirdeye raw"
_SEVERITY_INFO = 9
_MAX_BATCH_RECORDS = 200
# Logfire's SDK splits requests above 5 MB; this leaves room for the attributes.
_MAX_BATCH_BODY_BYTES = 4_000_000
# The query API returns at most this many rows, however many are asked for.
_MAX_PAGE_ROWS = 10_000
_MAX_FETCH_ROWS = 200_000
# Records sent together share a timestamp; these put them in a stable order, so
# that pages neither skip nor repeat them.
_FETCH_ORDER = ("session_id", "source", "kind", "seq", "part")
_KINDS = frozenset({"event", "usage", "meta"})
_INT_FIELDS = frozenset({"seq", "part", "parts"})
_REQUIRED = frozenset({"kind", "session_id", "source", "body"}) | _INT_FIELDS

# Why a fetched row was dropped: the phase it is logged under, and the message.
_UNREADABLE = "claude_cloud_fetch"
_NEWER_VERSION = "claude_cloud_fetch_version"
_DROPPED_MESSAGES = {
    _UNREADABLE: "dropped {} fetched rows that could not be read",
    _NEWER_VERSION: "skipped {} records sent by a newer thirdeye; upgrade thirdeye to read them",
}

# Set by tests; otherwise imported on first fetch, since logfire is optional and
# costly to import in a hook.
LogfireQueryClient: Any = None


@dataclass(frozen=True)
class RawRecord:
    """One payload, or one chunk of it."""

    kind: str  # "event" | "usage" | "meta"
    session_id: str
    source: str
    seq: int  # 0 for meta
    part: int
    parts: int
    body: str  # JSON text, or one chunk of it
    t: str = ""  # event type; "" for usage/meta
    ts: str = ""  # event timestamp; "" for usage/meta
    owner: str = ""
    platform: str = _PLATFORM

    def attributes(self) -> dict[str, Any]:
        values = {ATTR_PREFIX + f.name: getattr(self, f.name) for f in fields(self)}
        return {_VERSION_KEY: _FORMAT_VERSION, **values}

    @classmethod
    def from_attributes(cls, attrs: Mapping[str, Any]) -> RawRecord | None:
        """The record ``attributes()`` described, or None if malformed or of a newer version."""
        # Records sent before there was a version are of the first.
        version = attrs.get(_VERSION_KEY, 1)
        if type(version) is not int or not 1 <= version <= _FORMAT_VERSION:
            return None
        values: dict[str, Any] = {}
        for f in fields(cls):
            key = ATTR_PREFIX + f.name
            if key not in attrs:
                if f.name in _REQUIRED:
                    return None
                continue
            value = attrs[key]
            if type(value) is not (int if f.name in _INT_FIELDS else str):
                return None
            values[f.name] = value
        record = cls(**values)
        if record.kind not in _KINDS or record.seq < 0 or not 0 <= record.part < record.parts:
            return None
        return record


def split_record(
    *,
    kind: str,
    session_id: str,
    source: str,
    seq: int,
    payload: Any,
    t: str = "",
    ts: str = "",
    owner: str = "",
) -> list[RawRecord]:
    """Serialise ``payload`` into as many records as its size needs."""
    text = _json_text(payload)
    session_id, source, t, ts, owner = map(_encodable, (session_id, source, t, ts, owner))
    chunks = [text[i : i + CHUNK_CHARS] for i in range(0, len(text), CHUNK_CHARS)]
    return [
        RawRecord(
            kind=kind,
            session_id=session_id,
            source=source,
            seq=seq,
            part=part,
            parts=len(chunks),
            body=chunk,
            t=t,
            ts=ts,
            owner=owner,
        )
        for part, chunk in enumerate(chunks)
    ]


def _json_text(payload: Any) -> str:
    """Compact JSON that can always be encoded as UTF-8."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    try:
        text.encode()
    except UnicodeEncodeError:
        # A lone surrogate, as left by output cut inside an emoji. Escaped, it
        # still loads as the same value.
        text = json.dumps(payload, separators=(",", ":"))
    return text


def _encodable(value: str) -> str:
    return value.encode(errors="replace").decode()


def join_records(records: Iterable[RawRecord]) -> Any | None:
    """The payload of one record group, or None unless it is complete.

    A part delivered twice counts once. Records that disagree, about a part's
    body or about which payload they belong to, yield None.
    """
    bodies: dict[int, str] = {}
    groups = set()
    for record in records:
        groups.add((record.kind, record.session_id, record.source, record.seq, record.parts))
        if bodies.setdefault(record.part, record.body) != record.body:
            return None
    if len(groups) != 1:
        return None
    parts = next(iter(groups))[-1]
    # The count comes first: ``parts`` is whatever a fetched row claimed.
    if len(bodies) != parts or sorted(bodies) != list(range(parts)):
        return None
    try:
        return json.loads("".join(bodies[part] for part in range(parts)))
    except ValueError:
        return None


@dataclass(frozen=True)
class Fetched:
    record: RawRecord
    received_at: datetime  # the backend's timestamp for the record (UTC)


class RawTransport(Protocol):
    def send(self, records: Sequence[RawRecord]) -> None:
        """Deliver ``records``, raising on failure."""

    def fetch(
        self,
        *,
        after: datetime,
        before: datetime | None = None,
        owner: str | None = None,
        limit: int = 10_000,
    ) -> list[Fetched]:
        """Every record received from ``after`` until ``before``, oldest first.

        Records are read ``limit`` at a time. One received exactly at either
        bound may or may not be included.
        """


class LogfireTransport:
    """Records as Logfire logs: written over OTLP/HTTP, read with the query API.

    The SDK is not used to write, since it reports delivery failures only to a
    logger.
    """

    def __init__(
        self, config: Config, *, timeout_s: float = 3.0, base_url: str | None = None
    ) -> None:
        self._config = config
        self._timeout_s = timeout_s
        self._base_url = base_url

    def send(self, records: Sequence[RawRecord]) -> None:
        """Return only once Logfire has accepted every record, else raise."""
        settings = self._config.logfire
        if not settings.enabled or not settings.token:
            raise RuntimeError("Logfire export is not enabled or has no write token")

        import requests

        url = self._logs_url(settings.token)
        headers = {
            "User-Agent": f"thirdeye/{__version__}",
            "Authorization": settings.token,
            "Content-Type": "application/x-protobuf",
        }
        with requests.Session() as session:
            # Without an auth handler, requests replaces the Authorization
            # header with a matching ~/.netrc entry.
            session.auth = lambda request: request
            for batch in _batches(records):
                try:
                    # Following a redirect would hand the token to another host.
                    response = session.post(
                        url,
                        data=_encode_logs(batch),
                        headers=headers,
                        timeout=self._timeout_s,
                        allow_redirects=False,
                    )
                except requests.RequestException as exc:
                    raise OtlpExportError(
                        f"could not reach {display_url(url)} ({type(exc).__name__})"
                    ) from None
                _check_accepted(response, url)

    def _logs_url(self, token: str) -> str:
        base_url = self._base_url
        if base_url is None:
            from logfire._internal.config import get_base_url_from_token

            base_url = get_base_url_from_token(token)
        return base_url.rstrip("/") + "/v1/logs"

    def fetch(
        self,
        *,
        after: datetime,
        before: datetime | None = None,
        owner: str | None = None,
        limit: int = 10_000,
    ) -> list[Fetched]:
        """See ``RawTransport.fetch``.

        Logfire does not document whether ``min_timestamp`` and
        ``max_timestamp`` are inclusive, so neither bound is to be relied on.
        """
        read_token = self._config.logfire.read_token
        if not read_token:
            raise RuntimeError("no Logfire read token")
        client_class = LogfireQueryClient
        if client_class is None:
            from logfire.query_client import LogfireQueryClient as client_class

        where = f"attributes->>'{ATTR_PREFIX}platform' = {_sql_string(_PLATFORM)}"
        if owner is not None:
            where += f" AND attributes->>'{ATTR_PREFIX}owner' = {_sql_string(owner)}"
        order = ", ".join(f"attributes->>'{ATTR_PREFIX}{name}'" for name in _FETCH_ORDER)
        query = (
            f"SELECT start_timestamp, attributes FROM records WHERE {where}"
            f" ORDER BY start_timestamp, {order}"
        )
        page = max(1, min(limit, _MAX_PAGE_ROWS))
        fetched: list[Fetched] = []
        dropped: Counter[str] = Counter()
        offset = 0
        with client_class(read_token=read_token) as client:
            while True:
                sql = f"{query} LIMIT {page} OFFSET {offset}"
                rows = client.query_json_rows(
                    sql, min_timestamp=after, max_timestamp=before, limit=page
                )["rows"]
                offset += len(rows)
                if offset > _MAX_FETCH_ROWS:
                    raise RuntimeError(f"more than {_MAX_FETCH_ROWS} rows to fetch; narrow `after`")
                for row in rows:
                    parsed = _parse_row(row)
                    if isinstance(parsed, Fetched):
                        fetched.append(parsed)
                    else:
                        dropped[parsed] += 1
                # Judged on the rows read, including any that did not parse.
                if len(rows) < page:
                    break
        for phase, count in dropped.items():
            log_capture_error(
                thirdeye_home=self._config.root,
                phase=phase,
                message=_DROPPED_MESSAGES[phase].format(count),
                platform=_PLATFORM,
            )
        return fetched


def _batches(records: Sequence[RawRecord]) -> Iterator[list[RawRecord]]:
    batch: list[RawRecord] = []
    size = 0
    for record in records:
        length = len(record.body.encode())
        full = len(batch) == _MAX_BATCH_RECORDS or size + length > _MAX_BATCH_BODY_BYTES
        if batch and full:
            yield batch
            batch, size = [], 0
        batch.append(record)
        size += length
    if batch:
        yield batch


def _encode_logs(records: Sequence[RawRecord]) -> bytes:
    """An OTLP ``ExportLogsServiceRequest``, one log record per raw record."""
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceRequest
    from opentelemetry.proto.common.v1.common_pb2 import AnyValue, KeyValue

    def key_value(key: str, value: str | int) -> KeyValue:
        kind = "int_value" if isinstance(value, int) else "string_value"
        return KeyValue(key=key, value=AnyValue(**{kind: value}))

    request = ExportLogsServiceRequest()
    resource_logs = request.resource_logs.add()
    resource_logs.resource.attributes.append(key_value("service.name", _PLATFORM))
    scope_logs = resource_logs.scope_logs.add()
    scope_logs.scope.name = "thirdeye"
    scope_logs.scope.version = __version__
    now = time.time_ns()
    for record in records:
        scope_logs.log_records.add(
            time_unix_nano=now,
            observed_time_unix_nano=now,
            severity_number=_SEVERITY_INFO,
            severity_text="info",
            body=AnyValue(string_value=_MESSAGE),
            attributes=[key_value(k, v) for k, v in record.attributes().items()],
        )
    return request.SerializeToString()


def _check_accepted(response: Any, url: str) -> None:
    """Raise unless Logfire accepted every log record."""
    check_status(response, url)
    if not response.headers.get("Content-Type", "").startswith("application/x-protobuf"):
        return
    from google.protobuf.message import DecodeError
    from opentelemetry.proto.collector.logs.v1.logs_service_pb2 import ExportLogsServiceResponse

    try:
        partial = ExportLogsServiceResponse.FromString(response.content).partial_success
    except DecodeError:
        return
    if partial.rejected_log_records:
        raise OtlpExportError(
            f"{display_url(url)} rejected {partial.rejected_log_records} log records: "
            f"{partial.error_message[:200]}"
        )


def _sql_string(value: str) -> str:
    escaped = value.replace("'", "''")
    return f"'{escaped}'"


def _parse_row(row: Mapping[str, Any]) -> Fetched | str:
    """The row's record, or the phase to log it under if it has none."""
    try:
        attrs = row["attributes"]
        if isinstance(attrs, str):
            attrs = json.loads(attrs)
        if not isinstance(attrs, Mapping):
            return _UNREADABLE
        version = attrs.get(_VERSION_KEY)
        if type(version) is int and version > _FORMAT_VERSION:
            return _NEWER_VERSION
        received_at = datetime.fromisoformat(row["start_timestamp"])
    except (KeyError, TypeError, ValueError):
        return _UNREADABLE
    record = RawRecord.from_attributes(attrs)
    if record is None:
        return _UNREADABLE
    if received_at.tzinfo is None:
        received_at = received_at.replace(tzinfo=UTC)
    return Fetched(record, received_at.astimezone(UTC))
