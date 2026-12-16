"""A local OTLP/HTTP endpoint that records what it is sent."""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest


def _value(value: Any) -> Any:
    kind = value.WhichOneof("value")
    if kind == "array_value":
        return [_value(v) for v in value.array_value.values]
    return getattr(value, kind)


class Collector:
    def __init__(self) -> None:
        # Responses to give before accepting: (status, headers, body).
        self.replies: list[tuple[int, dict[str, str], bytes]] = []
        self.requests: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []
        self.url = ""
        self.before_reply: Callable[[], Any] = lambda: None

    def receive(self, path: str, headers: dict[str, str], body: bytes) -> tuple[int, dict, bytes]:
        message = ExportTraceServiceRequest.FromString(body)
        self.requests.append({"path": path, "headers": headers, "body": body})
        if self.replies:
            reply = self.replies.pop(0)
            if reply[0] >= 300:
                return reply
        else:
            reply = (200, {}, b"")
        for group in message.resource_spans:
            resource = {a.key: _value(a.value) for a in group.resource.attributes}
            for scope in group.scope_spans:
                for span in scope.spans:
                    self.spans.append(
                        {
                            "name": span.name,
                            "trace_id": span.trace_id.hex(),
                            "span_id": span.span_id.hex(),
                            "parent_id": span.parent_span_id.hex(),
                            "attributes": {a.key: _value(a.value) for a in span.attributes},
                            "status": (span.status.code, span.status.message),
                            "resource": resource,
                        }
                    )
        return reply

    @property
    def names(self) -> list[str]:
        return [span["name"] for span in self.spans]


@contextmanager
def running_collector() -> Iterator[Collector]:
    collector = Collector()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            collector.before_reply()
            status, headers, reply = collector.receive(self.path, dict(self.headers), body)
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)

        def log_message(self, *args: Any) -> None:
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    collector.url = f"http://127.0.0.1:{server.server_port}"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield collector
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
