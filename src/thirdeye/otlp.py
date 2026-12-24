"""Send spans to any OpenTelemetry endpoint that accepts OTLP over HTTP.

The SDK's own exporter reports failures only to a logger and reads ``OTEL_*``
variables from the environment. An export worker inherits the shell of the
project the agent is working on, so those variables describe someone else's
telemetry. This module therefore takes everything from :class:`OtelSettings`,
and :meth:`OtlpDestination.flush` raises unless the endpoint accepted the spans,
which is what lets a turn be recorded as sent.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from thirdeye import __version__
from thirdeye.config import OTEL_CONTENT_FULL, OtelSettings

_TIMEOUT_S = (5, 10)
_RETRY_DELAYS_S = (1.0, 2.0, 4.0)
# Stay under the 30 s after which another worker may take over a turn.
_RETRY_BUDGET_S = 12.0
_RETRYABLE_STATUS = frozenset({429, 502, 503, 504})
_MAX_SPANS_PER_REQUEST = 512

# Text attributes that identify a span without quoting the session. Anything
# not listed is dropped in metadata mode, so a new attribute stays private
# until someone decides otherwise. Numbers and booleans always pass.
_METADATA_KEYS = frozenset(
    {
        "gen_ai.agent.name",
        "gen_ai.conversation.id",
        "gen_ai.operation.name",
        "gen_ai.provider.name",
        "gen_ai.request.model",
        "gen_ai.response.model",
        "gen_ai.system",
        "gen_ai.tool.call.id",
        "gen_ai.tool.name",
        "thirdeye.accounting.agent_id",
        "thirdeye.accounting.attribution_status",
        "thirdeye.accounting.billing.kind",
        "thirdeye.accounting.id",
        "thirdeye.platform",
        "thirdeye.repo",
        "thirdeye.turn.id",
        "thirdeye.turn.span_id",
        "thirdeye.turn.status",
    }
)


class OtlpExportError(RuntimeError):
    """The endpoint did not accept the spans. The message is safe to log."""


def display_url(url: str) -> str:
    """``url`` without anything that could hold a credential."""
    parts = urlsplit(url)
    host = parts.netloc.rpartition("@")[2]
    shown = urlunsplit((parts.scheme, host, parts.path, "", ""))
    return f"{shown}?..." if parts.query else shown


def _filter_attributes(
    attributes: dict[str, Any], content: str, extra_keys: Iterable[str]
) -> dict[str, Any]:
    # `logfire.*` attributes are instructions to Logfire's own backend.
    kept = {key: value for key, value in attributes.items() if not key.startswith("logfire.")}
    if content == OTEL_CONTENT_FULL:
        return kept
    allowed = _METADATA_KEYS.union(extra_keys)
    return {
        key: value
        for key, value in kept.items()
        if key in allowed or isinstance(value, (bool, int, float))
    }


class OtlpDestination:
    """Records spans for one platform and posts them when flushed."""

    def __init__(self, settings: OtelSettings, platform: str, id_generator: Any = None) -> None:
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import SpanLimits, SpanProcessor, TracerProvider
        from opentelemetry.sdk.trace.sampling import ALWAYS_ON

        self._settings = settings
        self._spans: list[Any] = []
        # Captured environment values the user opted in to, allowed in metadata mode.
        self.extra_keys: frozenset[str] = frozenset()
        destination = self

        class Collect(SpanProcessor):
            def on_end(self, span: Any) -> None:
                destination._spans.append(destination._project(span))

        # Everything the SDK would otherwise read from the environment is given.
        unset = SpanLimits.UNSET
        self._provider = TracerProvider(
            resource=Resource({"service.name": platform, **dict(settings.resource_attributes)}),
            sampler=ALWAYS_ON,
            id_generator=id_generator,
            span_limits=SpanLimits(
                max_attributes=unset,
                max_span_attributes=unset,
                max_attribute_length=unset,
                max_span_attribute_length=unset,
            ),
            shutdown_on_exit=False,
        )
        self._provider.add_span_processor(Collect())

    def get_tracer(self) -> Any:
        return self._provider.get_tracer("thirdeye", __version__)

    def _project(self, span: Any) -> Any:
        from opentelemetry.sdk.trace import ReadableSpan
        from opentelemetry.trace import Status

        content = self._settings.content
        status = span.status
        if content != OTEL_CONTENT_FULL:
            # An error's text is tool output.
            status = Status(status.status_code)
        return ReadableSpan(
            name=span.name,
            context=span.context,
            parent=span.parent,
            resource=span.resource,
            attributes=_filter_attributes(dict(span.attributes or {}), content, self.extra_keys),
            kind=span.kind,
            status=status,
            start_time=span.start_time,
            end_time=span.end_time,
            instrumentation_scope=span.instrumentation_scope,
        )

    def discard(self) -> None:
        """Forget spans left behind by an export that failed before its flush."""
        self._spans = []

    def flush(self, *, retry: bool = True) -> None:
        """Post every finished span. Raises :class:`OtlpExportError` on failure.

        Failed spans are dropped rather than kept: the caller decides whether
        the turn is exported again.
        """
        spans, self._spans = self._spans, []
        if not spans:
            raise OtlpExportError("no spans were recorded (is OTEL_SDK_DISABLED set?)")
        url = self._settings.traces_url
        if not url:
            raise OtlpExportError("no endpoint is configured")

        import requests

        deadline = time.monotonic() + (_RETRY_BUDGET_S if retry else 0)
        with requests.Session() as session:
            # Without an auth handler, requests replaces the Authorization
            # header with a matching ~/.netrc entry.
            session.auth = lambda request: request
            for start in range(0, len(spans), _MAX_SPANS_PER_REQUEST):
                self._send(session, url, spans[start : start + _MAX_SPANS_PER_REQUEST], deadline)

    def _send(self, session: Any, url: str, spans: list[Any], deadline: float) -> None:
        from opentelemetry.exporter.otlp.proto.common.trace_encoder import encode_spans

        response = self._post(session, url, encode_spans(spans).SerializeToString(), deadline)
        if response.status_code == 413 and len(spans) > 1:
            middle = len(spans) // 2
            self._send(session, url, spans[:middle], deadline)
            self._send(session, url, spans[middle:], deadline)
            return
        _check(response, url)

    def _post(self, session: Any, url: str, body: bytes, deadline: float) -> Any:
        import requests

        headers = {
            "User-Agent": f"thirdeye/{__version__}",
            **dict(self._settings.headers),
            "Content-Type": "application/x-protobuf",
        }
        for delay in (*_RETRY_DELAYS_S, None):
            response = None
            failure = ""
            try:
                # Following a redirect would hand the API key to another host.
                response = session.post(
                    url, data=body, headers=headers, timeout=_TIMEOUT_S, allow_redirects=False
                )
            except requests.RequestException as exc:
                # Its message quotes the full URL, which may hold a key.
                failure = type(exc).__name__
            if response is not None and response.status_code not in _RETRYABLE_STATUS:
                return response
            if response is not None:
                delay = _retry_after(response, delay)
            if delay is None or time.monotonic() + delay > deadline:
                if response is not None:
                    return response
                raise OtlpExportError(f"could not reach {display_url(url)} ({failure})")
            time.sleep(delay)
        raise AssertionError("unreachable")


def _retry_after(response: Any, delay: float | None) -> float | None:
    raw = response.headers.get("Retry-After", "")
    if delay is None or not raw.isdigit():
        return delay
    return max(delay, float(raw))


def check_status(response: Any, url: str) -> None:
    """Raise unless the endpoint answered with success."""
    status = response.status_code
    if not 200 <= status < 300:
        detail = ""
        if 300 <= status < 400:
            detail = ". It redirects elsewhere; use the final URL as the endpoint"
        elif response.headers.get("Content-Type", "").startswith(
            ("text/plain", "application/json")
        ):
            text = " ".join(response.text.split())[:200]
            detail = f": {text}" if text else ""
        raise OtlpExportError(
            f"{display_url(url)} answered HTTP {status} {response.reason or ''}".rstrip() + detail
        )


def _check(response: Any, url: str) -> None:
    """Raise unless the endpoint accepted every span."""
    check_status(response, url)
    if not response.headers.get("Content-Type", "").startswith("application/x-protobuf"):
        return
    from google.protobuf.message import DecodeError
    from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceResponse

    try:
        partial = ExportTraceServiceResponse.FromString(response.content).partial_success
    except DecodeError:
        return
    if partial.rejected_spans:
        raise OtlpExportError(
            f"{display_url(url)} rejected {partial.rejected_spans} spans: "
            f"{partial.error_message[:200]}"
        )


def send_test_span(settings: OtelSettings) -> None:
    """Post one harmless span, so credentials can be checked without a session."""
    destination = OtlpDestination(settings, "thirdeye")
    destination.get_tracer().start_span("thirdeye connection test").end()
    destination.flush(retry=False)
