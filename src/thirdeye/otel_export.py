"""Turn a completed ``thirdeye.tracing.model.TurnSpanDict`` into OTel spans.

thirdeye mirrors coding-agent sessions into Logfire. The previous design
exported every raw hook event live, one at a time, from whichever short-lived
hook subprocess happened to fire — which meant a tool span and the LLM call
that requested it were built by two different, unordered processes, and
nesting one under the other required persisting span ids to disk and racing/
polling for them across processes.

That's no longer necessary: a platform adapter (Claude's ``Stop`` hook,
Codex's ``notify`` hook) now assembles an entire turn — every LLM call, tool
call, permission request, and nested subagent invocation it produced — into
one ``TurnSpanDict`` *before* calling into this module, and hands the whole
thing to ``export_turn`` as a single atomic unit. That is what eliminates
almost all of the cross-process span-resolution machinery this module used to
need: there is exactly one process, exporting a fully-known tree, so parent
spans always already exist by the time their children are built.

The resulting trace shape, per thirdeye session:

- **Session** — a root span, no input/output, purely an anchor other spans
  nest under. Persisted (trace_id, span_id) to ``otel.json`` in the session
  directory, same as before, since later turns are still separate processes
  that need to find the same root.
- **Agent-turn** — one span per user prompt through to its final response (or
  point of interruption), carrying the turn's own input/output messages and
  status.
- Each turn's LLM calls nest under the turn span; each LLM call's tool calls
  nest under *that specific* LLM call's span, not flatly under the turn.
  Permission requests nest directly under the turn as point-in-time spans.
- Subagent invocations nest recursively: structurally a subagent invocation
  is just another turn one level deeper, so the same recursive exporter
  (``_export_turn_subtree``) handles them with no special-casing beyond the
  span name.

Platform branching does not belong in this module — the harness-specific
adapters own building the ``TurnSpanDict``; this module's job is only turning
one into spans.

The actual Logfire call — including a flush, a real network round trip —
never happens in the hook process itself. ``export_turn`` only ever writes a
small job file and spawns a detached, unwaited-for child process
(``thirdeye.otel_worker``) to do the work, so a slow or unreachable Logfire
endpoint adds no latency to the hook invocation that triggered it. The spawn
goes through ``thirdeye._compat.proc.spawn_detached``, which detaches the child
from the hook's process group (its own session on POSIX, its own console-less
process on Windows) so it survives even if the harness kills that group once
the hook returns.

Safety: this module runs inside hook subprocesses whose stdout the harness
may treat as a hook decision. Every public function here must never raise and
never write to stdout — a Logfire hiccup must be invisible to the turn it
rode in on. Failures are logged via ``usage.errlog`` (a file), same as every
other capture-side failure path in thirdeye.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os

# Spawning now goes through `thirdeye._compat.proc`, but the symbol stays
# imported because existing baseline tests patch `otel_export.subprocess.Popen`;
# the shared module object also patches the compatibility shim's underlying call.
import subprocess  # noqa: F401
import sys
import time
import warnings
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from datetime import datetime
from functools import lru_cache, wraps
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops, proc
from thirdeye.config import LOGFIRE, OTEL_PREFIX, Config
from thirdeye.ids import new_ulid
from thirdeye.paths import otel_jobs_dir, otel_state_path
from thirdeye.span_ids import (
    chat_span_id,
    root_span_id_for_session,
    tool_span_id,
    trace_id_for_session,
)
from thirdeye.tracing.model import ToolCallSpanDict, TurnSpanDict
from thirdeye.usage.errlog import log_capture_error

# Cache across calls *within one process*. Each hook invocation is its own
# short-lived process, so this only saves repeat configure() calls when a
# single process exports more than one turn (e.g. the eval runner).
# `id_generator` is the one instance handed to `logfire.configure`; the emit
# path must reach *that* object, since setting a slot on any other one would
# silently do nothing.
_state: dict[str, Any] = {"attempted": False, "instance": None, "id_generator": None}
# OTLP destinations by (settings, platform), so each platform keeps its own
# service name. Each one is only ever used by one thread at a time.
_otlp_destinations: dict[Any, Any] = {}
_otlp_id_generators: dict[str, Any] = {}

# Which destination the export running right now is for. Set only by
# `_per_destination`; everything below reads it rather than passing it along.
_destination: ContextVar[str] = ContextVar("export_destination", default=LOGFIRE)

_ATTR_PRIMITIVES = (str, bool, int, float)
# Logfire's own convention for telling its backend which JSON-encoded string
# attributes to parse back into structured data (objects/arrays) rather than
# render as opaque text. Spans built via `logfire.span()` get this set
# automatically; ours go through the raw OTel API, so `_flatten_attrs` sets
# it by hand. Without it, `gen_ai.input.messages` / `.output.messages` never
# render as a chat view in the UI, just a flat "prompt" text field.
_LOGFIRE_JSON_SCHEMA_KEY = "logfire.json_schema"

_FLUSH_TIMEOUT_MS = 2000
_DEFAULT_SYNC_TIMEOUT_MS = 3000

# The name a platform goes by on Logfire's Agents page. Only platforms whose
# internal key differs from the name their CLI is known by need an entry; any
# other platform is used verbatim. Deliberately separate from `thirdeye.platform`
# and from the configured service name, which both stay the internal key.
_AGENT_NAMES = {"claude": "claude-code", "cursor": "cursor", "grok": "grok-build"}

# Where a turn's model hides when the turn records no individual model calls to
# read it off. A subagent invocation reconstructed from a start/stop hook pair
# is the case: the hook payload names the model it dispatched, but the calls it
# made were never captured, so the free-form `attributes` bag is the only copy.
# Most preferred first; Cursor's own spelling before the bare key any other
# producer might use.
_TURN_MODEL_ATTRS = ("cursor.subagent.model", "model")

# The provider a platform talks to, for spans that describe no single LLM call
# and so have no provider of their own to report. A chat span always prefers
# the provider the call itself reported; this is only the fallback. An unlisted
# platform yields nothing rather than a guess. Mirrors the per-call providers
# the platform capture modules already hardcode.
_PROVIDER_NAMES = {
    "claude": "anthropic",
    "codex": "openai",
    "antigravity": "google",
    "grok": "xai",
}

# Maps a key in an `UsageDict` to the OTel GenAI semantic-convention attribute
# it becomes. `UsageDict` is `total=False`, so only keys actually present are
# ever emitted — an absent count means "not reported", not zero.
_USAGE_KEYS = {
    "input_tokens": "gen_ai.usage.input_tokens",
    "output_tokens": "gen_ai.usage.output_tokens",
    "cache_read_input_tokens": "gen_ai.usage.cache_read.input_tokens",
    "cache_creation_input_tokens": "gen_ai.usage.cache_creation.input_tokens",
    "reasoning_output_tokens": "gen_ai.usage.reasoning.output_tokens",
}
_AGGREGATED_USAGE_KEYS = {
    source: target.replace("gen_ai.usage.", "gen_ai.aggregated_usage.", 1)
    for source, target in _USAGE_KEYS.items()
}


def is_available() -> bool:
    try:
        import logfire  # noqa: F401
    except ImportError:
        return False
    return True


def status(config: Config) -> dict[str, Any]:
    """Cheap, side-effect-free summary for `thirdeye logfire status` / the UI."""
    return {
        "package_installed": is_available(),
        "enabled": config.logfire.enabled,
        "has_token": bool(config.logfire.token),
        "has_api_key": bool(config.logfire.api_key),
    }


def _silence_background_noise() -> None:
    """Logfire/OTel log network hiccups (bad token, unreachable host) on their
    own, straight to stderr, from a background thread — a `warnings.warn()`
    from Logfire's token-check thread, and an `opentelemetry` logger call from
    the OTLP exporter. Both fire asynchronously, sometimes after our own call
    into logfire has already returned, so scoping suppression to a `with`
    block around that call does not reliably catch them (confirmed by hand:
    `warnings.catch_warnings()` + `redirect_stderr` around configure() let the
    warning through anyway). A permanent, process-global filter is the only
    thing that reliably catches a write timed after our call site.

    This runs inside hook subprocesses whose stdout Claude Code may read as a
    hook decision; even stderr noise here is a leak into the user's actual
    coding session, so this is deliberately permanent for the process, not
    scoped to one export call.
    """
    warnings.filterwarnings("ignore", module=r"logfire\..*")
    logging.getLogger("opentelemetry").setLevel(logging.CRITICAL + 1)


def ignore_project_endpoints() -> None:
    """Keep sessions out of the telemetry of the project being worked on.

    An export process inherits the agent's shell, and the Logfire SDK also sends
    everything to these endpoints when they are set. Call this first in any
    process that exports: the change is permanent, and unsafe once threads run.
    """
    for signal in ("", "TRACES_", "METRICS_", "LOGS_"):
        os.environ.pop(f"OTEL_EXPORTER_OTLP_{signal}ENDPOINT", None)


def _build_id_generator() -> Any:
    """Build a generator that lets us hand the SDK ids of our own choosing.

    Span ids for this trace tree are *derived*, not minted (see
    ``thirdeye.span_ids``), because a tool span emitted while a turn is still
    running has to name the ``chat`` span that requested it as its parent —
    and that chat span isn't exported until the turn ends. But OTel's
    ``IdGenerator`` interface is context-free (``generate_span_id()`` takes no
    arguments), so there is nothing to key an id off of. What can be
    controlled is the *sequence*: a mutable slot, set immediately before a
    ``start_span`` call and cleared as it's read, so the next id the SDK draws
    is the one we just chose. Anything the SDK starts that we didn't
    pre-allocate for still gets an ordinary random id.

    Worker processes are single-threaded and every span here is started
    synchronously, so "the next id drawn" is unambiguous. `logfire.configure`
    can emit a `Logfire configured` span (env `LOGFIRE_EMIT_CONFIGURATION_SPAN`,
    soon the SDK default) that would draw an id — `_advanced_options` opts
    that out, and `TestPreallocatedIdGenerator` keeps a canary on, because a
    regression would misparent spans invisibly.

    The class is defined inside this function because its base class lives in
    ``opentelemetry``, present only with the optional ``logfire`` extra;
    importing it at module scope would break every hook invocation without it.
    """
    from opentelemetry.sdk.trace.id_generator import IdGenerator, RandomIdGenerator

    class PreallocatedIdGenerator(IdGenerator):
        """Returns a pre-set id if one is pending, else a random one."""

        def __init__(self) -> None:
            self.next_span_id: int | None = None
            self.next_trace_id: int | None = None
            self._random = RandomIdGenerator()

        def generate_span_id(self) -> int:
            value, self.next_span_id = self.next_span_id, None
            return value if value is not None else self._random.generate_span_id()

        def generate_trace_id(self) -> int:
            value, self.next_trace_id = self.next_trace_id, None
            return value if value is not None else self._random.generate_trace_id()

    return PreallocatedIdGenerator()


def _id_generator() -> Any:
    """The current destination's generator, created on first use and cached.

    Destinations are exported to in parallel, so each needs its own pending id.
    """
    destination = _destination.get()
    if destination != LOGFIRE:
        return _otlp_id_generators.setdefault(destination, _build_id_generator())
    if _state["id_generator"] is None:
        _state["id_generator"] = _build_id_generator()
    return _state["id_generator"]


def _advanced_options() -> Any:
    """SDK options for this process's one `logfire.configure` call.

    Each export worker is short-lived (one job, then exit). A `Logfire
    configured` span on every `configure()` would flood the project with
    one-off traces — once per hook, once per live-span batch. Opt out even
    when `LOGFIRE_EMIT_CONFIGURATION_SPAN` is set or becomes the SDK default.
    That also keeps `configure()` from drawing ids that would steal a pending
    slot from `_start_span_with_id`.

    The field shipped in logfire 4.33; older extras still allowed by our
    lower bound omit it, so pass it only when the dataclass knows the name.
    """
    import logfire

    kwargs: dict[str, Any] = {"id_generator": _id_generator()}
    if "emit_configuration_span" in getattr(logfire.AdvancedOptions, "__dataclass_fields__", {}):
        kwargs["emit_configuration_span"] = False
    return logfire.AdvancedOptions(**kwargs)


_captured_attributes: ContextVar[dict[str, Any] | None] = ContextVar(
    "captured_attributes", default=None
)


def _captured_span_attributes() -> dict[str, Any]:
    """Keep session-level environment tags off descendant spans."""
    return {
        key: value
        for key, value in (_captured_attributes.get() or {}).items()
        if key != "logfire.tags"
    }


def _start_span_with_id(
    tracer: Any,
    name: str,
    span_id: int,
    *,
    parent_ctx: Any = None,
    start_time: int | None = None,
    attributes: dict[str, Any] | None = None,
    trace_id: int | None = None,
    kind: Any = None,
) -> Any:
    """Start a span carrying a span id we chose rather than one the SDK minted.

    `trace_id` is only honored for a span with no parent — a child always
    inherits its parent's trace — so it is passed for the session root and
    nowhere else. It's assigned unconditionally so a value left pending by an
    earlier call can never leak into a later root span.
    """
    generator = _id_generator()
    generator.next_span_id = span_id
    generator.next_trace_id = trace_id
    kwargs = {
        "context": parent_ctx,
        "start_time": start_time,
        "attributes": {**_captured_span_attributes(), **(attributes or {})},
    }
    if kind is not None:
        kwargs["kind"] = kind
    return tracer.start_span(name, **kwargs)


@contextmanager
def logfire_destination() -> Iterator[None]:
    """Make Logfire the current destination, whatever this context was using."""
    token = _destination.set(LOGFIRE)
    try:
        yield
    finally:
        _destination.reset(token)


def _get_instance(config: Config, platform: str):
    """Return a configured Logfire instance, or None if export is inactive.

    Never raises. Cached for the life of this process. The service name is
    fixed to the *first* platform seen by this process, so Claude Code and
    Codex sessions show up as distinct services (``claude`` / ``codex``) in
    Logfire instead of one indistinguishable ``thirdeye`` — the OTel scope
    (the tracer name below) already says "thirdeye", so it needn't be
    repeated in the service name too. Each hook invocation is its own
    short-lived, single-platform process, so this only matters for a process
    that exports more than one platform's turns (e.g. the eval runner),
    where the first platform wins.
    """
    if _destination.get() != LOGFIRE:
        return _get_otlp_destination(config, platform)
    if _state["attempted"]:
        return _state["instance"]
    _state["attempted"] = True
    if not config.logfire.enabled or not config.logfire.token:
        return None
    try:
        import logfire
    except ImportError:
        return None
    _silence_background_noise()
    try:
        instance = logfire.configure(
            token=config.logfire.token,
            send_to_logfire=True,
            console=False,
            service_name=platform,
            # A coding agent's tool calls and messages are full of words the
            # default patterns match ("auth" in git's `Author:` lines,
            # "api_key" in a config being edited), and a single match
            # redacts the whole value, so content goes out as captured.
            scrubbing=False,
            # Keeping the SDK is what preserves retries and the
            # OTLP wire format for free; the one thing it doesn't give us is
            # ids of our own choosing, and this injects those through its
            # normal path rather than around it.
            advanced=_advanced_options(),
        )
    except Exception as exc:
        log_capture_error(thirdeye_home=config.root, phase="logfire_configure", error=exc)
        return None
    _state["instance"] = instance
    return instance


def _get_otlp_destination(config: Config, platform: str) -> Any:
    from thirdeye.otlp import OtlpDestination

    settings = config.otel_endpoint(_destination.get())
    key = (settings, platform)
    if key not in _otlp_destinations:
        _silence_background_noise()
        _otlp_destinations[key] = OtlpDestination(settings, platform, _id_generator())
    destination = _otlp_destinations[key]
    destination.discard()
    destination.extra_keys = frozenset(_captured_span_attributes())
    return destination


def _get_tracer(instance: Any) -> Any:
    if _destination.get() != LOGFIRE:
        return instance.get_tracer()
    return instance.config.get_tracer_provider().get_tracer("thirdeye")


def _flush(instance: Any, what: str) -> None:
    """Deliver everything built so far, or raise."""
    if _destination.get() != LOGFIRE:
        instance.flush()
    elif instance.force_flush(timeout_millis=_FLUSH_TIMEOUT_MS) is False:
        raise RuntimeError(f"{what} was not flushed")


def _accounting_receipt(kwargs: dict[str, Any]) -> str:
    owner = kwargs.get("turn_id") or "session"
    return f"accounting:{owner}:{kwargs['accounting']['accounting_id']}"


def _per_destination(receipt: Any = None) -> Any:
    """Run an export once for each configured destination.

    Endpoints run in parallel, so a slow one delays none of the others, and one
    failing never stops the rest; their errors are raised together at the end.
    ``receipt`` names the export for callers that retry on an error, so a retry
    skips the destinations that already have it.
    """

    def decorate(export: Any) -> Any:
        @wraps(export)
        def run(**kwargs: Any) -> None:
            session_dir_ = kwargs["session_dir_"]
            destinations = kwargs["config"].export_destinations(kwargs["platform"])
            if destinations in ((), (LOGFIRE,)):
                export(**kwargs)
                return

            name = receipt(kwargs) if receipt and len(destinations) > 1 else None
            waiting = [
                destination
                for destination in destinations
                if not (name and _receipt_path(session_dir_, name, destination).exists())
            ]
            errors: dict[str, Exception] = {}
            if waiting:
                with ThreadPoolExecutor(max_workers=len(waiting)) as pool:
                    results: dict[str, Future[None]] = {
                        destination: pool.submit(
                            # A thread starts without this one's context variables.
                            copy_context().run,
                            _export_to,
                            destination,
                            export,
                            session_dir_,
                            kwargs,
                        )
                        for destination in waiting
                    }
                for destination, result in results.items():
                    error = result.exception()
                    if isinstance(error, Exception):
                        errors[destination] = error
            if not errors:
                return
            if name:
                for destination in waiting:
                    if destination not in errors:
                        _atomic_create(_receipt_path(session_dir_, name, destination), "sent")
            summary = "; ".join(
                f"{destination}: {' '.join(str(error).split())}"
                for destination, error in errors.items()
            )
            raise RuntimeError(summary) from next(iter(errors.values()))

        return run

    return decorate


def _export_to(destination: str, export: Any, session_dir_: Path, kwargs: dict[str, Any]) -> None:
    _destination.set(destination)
    if destination == LOGFIRE:
        export(**kwargs)
        return
    root_sent = _otlp_root_path(session_dir_)
    had_root = root_sent.exists()
    try:
        export(**kwargs)
    except Exception:
        # The session's root span was in the batch that failed. Forget it so
        # the next export sends it again.
        if not had_root:
            fsops.unlink(root_sent, missing_ok=True)
        raise


def _destination_suffix(destination: str) -> str:
    """A filename suffix for a destination. Hashed, since names are free text."""
    if destination == LOGFIRE:
        return ""
    name = destination.removeprefix(OTEL_PREFIX)
    return f".otel-{hashlib.sha256(name.encode()).hexdigest()[:12]}"


def _otlp_root_path(session_dir_: Path) -> Path:
    """Present once the session's root span was sent to the current endpoint."""
    return session_dir_ / f"otel-root{_destination_suffix(_destination.get())}.json"


def _receipt_path(session_dir_: Path, name: str, destination: str) -> Path:
    return _turn_claim_path(session_dir_, f"{destination}:{name}")


def _ts_to_ns(ts: str) -> int:
    s = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    return int(datetime.fromisoformat(s).timestamp() * 1_000_000_000)


def _flatten_attrs(data: Any) -> dict[str, Any]:
    """OTel attribute values must be a primitive or a homogeneous sequence of
    one; anything else (nested dicts, mixed lists) is JSON-encoded to a
    string, and its key recorded under a `logfire.json_schema` companion
    attribute so Logfire's backend parses it back into structured data
    (object/array) instead of rendering it as opaque text.
    """
    if not isinstance(data, dict):
        return {}
    out: dict[str, Any] = {}
    schema_properties: dict[str, Any] = {}
    for key, value in data.items():
        if value is None:
            continue
        if isinstance(value, _ATTR_PRIMITIVES):
            out[key] = value
        elif isinstance(value, (list, tuple)) and all(
            isinstance(v, _ATTR_PRIMITIVES) for v in value
        ):
            out[key] = list(value)
        else:
            try:
                out[key] = json.dumps(value, default=str, ensure_ascii=False)
            except (TypeError, ValueError):
                out[key] = str(value)
            else:
                schema_properties[key] = {"type": "object" if isinstance(value, dict) else "array"}
    if schema_properties:
        out[_LOGFIRE_JSON_SCHEMA_KEY] = json.dumps(
            {"type": "object", "properties": schema_properties}
        )
    return out


def _merge_raw(*parts: Any) -> dict[str, Any]:
    """Merge zero or more raw (pre-flatten) attribute dicts, later keys
    overriding earlier ones. Used to combine several sources into one dict
    before a single `_flatten_attrs` pass, so the resulting
    `logfire.json_schema` covers every JSON-encoded key instead of just
    whichever source was flattened last.
    """
    merged: dict[str, Any] = {}
    for part in parts:
        if isinstance(part, dict):
            merged.update(part)
    return merged


def _message(role: str, content: str) -> list[dict[str, Any]]:
    return [{"role": role, "parts": [{"type": "text", "content": content}]}]


def _read_root(path: Path) -> tuple[int, int] | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return int(raw["trace_id"], 16), int(raw["span_id"], 16)
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return None


def _atomic_create(path: Path, payload: str) -> bool:
    """Write `payload` to `path` iff it doesn't already exist. Returns whether
    this call was the one that created it.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, payload.encode())
        finally:
            os.close(fd)
        return True
    except FileExistsError:
        return False


def _root_or_ownership(root_path: Path) -> tuple[tuple[int, int] | None, Path | None]:
    """Return an existing root or exclusive ownership of creating it.

    A short-lived sibling lock serializes the read/persist/start sequence
    across detached workers. Derived root ids mean two concurrent first
    exports can no longer produce *split* traces — they'd derive the same
    ids — but without the lock they would each emit their own copy of the
    session root span, since neither's atomic create would tell it apart from
    a win. Sessions rooted before derivation landed keep whatever ids
    ``otel.json`` already holds, so the lock still guards those too.
    """
    lock_path = root_path.with_name(f"{root_path.name}.lock")
    deadline = time.monotonic() + 2.0
    while time.monotonic() < deadline:
        root = _read_root(root_path)
        if root is not None:
            return root, None
        if _atomic_create(lock_path, str(os.getpid())):
            return None, lock_path
        time.sleep(0.02)

    # A worker may have died while owning the lock. Reclaim only an old lock;
    # otherwise decline this export rather than emitting a split trace.
    try:
        if time.time() - lock_path.stat().st_mtime > 2.0:
            fsops.unlink(lock_path, missing_ok=True)
            if _atomic_create(lock_path, str(os.getpid())):
                return None, lock_path
    except OSError:
        pass
    return _read_root(root_path), None


def _span_payload(trace_id: int, span_id: int) -> str:
    return json.dumps({"trace_id": f"{trace_id:032x}", "span_id": f"{span_id:016x}"})


def _create_root_atomic(path: Path, trace_id: int, span_id: int) -> tuple[tuple[int, int], bool]:
    """Persist (trace_id, span_id) as the session's root, first writer wins.

    A losing writer's own generated ids are simply discarded in favor of the
    winner's, so every process agrees on one root going forward. The boolean
    records whether this call created the file; comparing ids cannot answer
    that once every worker derives the same deterministic root.
    """
    if _atomic_create(path, _span_payload(trace_id, span_id)):
        return (trace_id, span_id), True
    return _read_root(path) or (trace_id, span_id), False


def _parent_context(trace_id: int, span_id: int):
    from opentelemetry import trace as otel_trace

    span_context = otel_trace.SpanContext(
        trace_id=trace_id,
        span_id=span_id,
        is_remote=True,
        trace_flags=otel_trace.TraceFlags(otel_trace.TraceFlags.SAMPLED),
    )
    return otel_trace.set_span_in_context(otel_trace.NonRecordingSpan(span_context))


def shape_captured_env(captured: dict[str, str]) -> dict[str, Any]:
    """Turn a raw ``{ENV_VAR: value}`` capture into span attributes plus tags.

    Every name becomes an OTel-style dotted key — lowercased, ``_`` mapped to
    ``.`` — so ``WB_PLAN`` reads as ``wb.plan`` and ``BUILD_LABEL`` as
    ``build.label``. No pattern is privileged; the transform is uniform. Values
    pass through unchanged. Non-empty values are also returned, de-duplicated,
    as ``logfire.tags`` for the caller to place on the session span only.
    """
    attributes: dict[str, Any] = {
        name.lower().replace("_", "."): value for name, value in captured.items()
    }
    tags = sorted({value for value in captured.values() if value})
    if tags:
        attributes["logfire.tags"] = tags
    return attributes


def _resolve_captured_attributes(
    config: Config, captured_env: dict[str, str] | None
) -> dict[str, Any]:
    """Shape the env context for an export job.

    When ``captured_env`` is None this reads ``os.environ`` through the
    configured capture patterns — correct for platforms whose export runs in
    a normal child of the agent process. A caller whose own environment is
    unreliable (Codex's argv-invoked ``notify``) resolves the raw dict itself
    and passes it here instead.
    """
    if captured_env is None:
        from thirdeye.env_capture import capture_env

        captured_env = capture_env(config.capture_env_patterns)
    return shape_captured_env(captured_env)


def _write_job(thirdeye_home: Path, payload: dict[str, Any]) -> Path:
    jobs_dir = otel_jobs_dir(thirdeye_home)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_path = jobs_dir / f"{new_ulid()}.json"
    tmp = jobs_dir / f".{job_path.name}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(payload, default=str))
            handle.flush()
        fsops.replace(tmp, job_path)
    except Exception:
        fsops.unlink(tmp, missing_ok=True)
        raise
    return job_path


def _write_accounting_job(thirdeye_home: Path, payload: dict[str, Any]) -> Path:
    """Persist one deterministic accounting job without creating duplicates."""
    jobs_dir = otel_jobs_dir(thirdeye_home)
    jobs_dir.mkdir(parents=True, exist_ok=True)
    job_id = str(payload["job_id"])
    digest = hashlib.sha256(job_id.encode("utf-8")).hexdigest()
    job_path = jobs_dir / f"accounting-{digest}.json"
    queued = {**payload, "state": "queued", "attempt": int(payload.get("attempt", 0))}
    serialized = json.dumps(queued, default=str)
    tmp = jobs_dir / f".accounting-{digest}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized)
            handle.flush()
        try:
            os.link(tmp, job_path)
        except FileExistsError:
            pass
        except OSError:
            _atomic_create(job_path, serialized)
    finally:
        fsops.unlink(tmp, missing_ok=True)
    return job_path


def _sync_mode_enabled() -> bool:
    return os.environ.get("THIRDEYE_OTEL_SYNC", "").strip().lower() in {"1", "true", "yes"}


def _sync_timeout_s() -> float:
    raw = os.environ.get("THIRDEYE_OTEL_SYNC_TIMEOUT_MS", "").strip()
    if not raw:
        return _DEFAULT_SYNC_TIMEOUT_MS / 1000.0
    try:
        timeout_ms = float(raw)
    except ValueError:
        return _DEFAULT_SYNC_TIMEOUT_MS / 1000.0
    if not math.isfinite(timeout_ms) or timeout_ms < 0:
        return _DEFAULT_SYNC_TIMEOUT_MS / 1000.0
    return min(timeout_ms / 1000.0, 300.0)


def _spawn(job_path: Path) -> None:
    """Hand a job file to a detached ``thirdeye.otel_worker``.

    A job *file*, not a pipe: writing to a subprocess's stdin can itself block
    the caller if the payload is large and the child hasn't started reading
    yet (a big tool output could fill the pipe buffer). A local file write has
    no such risk. ``spawn_detached`` gives the child its own process group (or,
    on Windows, its own detached process with no console) so it isn't killed
    alongside the hook that spawned it.
    """
    proc.spawn_detached([sys.executable, "-m", "thirdeye.otel_worker", str(job_path)])


def _spawn_terminal(
    job_path: Path,
    *,
    config: Config,
    phase: str,
    platform: str,
    session_id: str,
) -> None:
    """Dispatch a terminal export job: bounded sync+drain when enabled, else detached."""
    if not _sync_mode_enabled():
        _spawn(job_path)
        return
    timeout_s = _sync_timeout_s()
    completed = proc.spawn_and_wait(
        [sys.executable, "-m", "thirdeye.otel_worker", str(job_path), "--drain"],
        timeout_s=timeout_s,
    )
    if not completed:
        log_capture_error(
            thirdeye_home=config.root,
            phase=phase,
            level="warn",
            platform=platform,
            session_id=session_id,
            message=f"sync worker drain did not finish cleanly within {timeout_s:.3f}s",
        )


# How long a "pending" turn claim is honored before being treated as
# abandoned (the worker that made it died mid-export) and reclaimed by a
# later retry — same threshold and pending/sent shape the old per-turn Codex
# export claim used.
_TURN_CLAIM_STALE_S = 30.0


def _turn_claim_path(session_dir_: Path, turn_id: str, destination: str | None = None) -> Path:
    # Hashed, not the raw turn_id, as a filename: nothing guarantees any
    # platform's turn id is filesystem- or path-traversal-safe.
    digest = hashlib.sha256(turn_id.encode()).hexdigest()
    # Logfire's name has no suffix because it predates other destinations.
    suffix = _destination_suffix(destination or _destination.get())
    return session_dir_ / "otel-turns-sent" / f"{digest}{suffix}.json"


def turn_export_sent(session_dir_: Path, turn_id: str) -> bool:
    """Whether a turn's span tree was fully exported to at least one destination.

    Sent spans cannot be changed, so one delivery is enough to make the turn
    final for callers deciding whether to add to it.
    """
    claim = _turn_claim_path(session_dir_, turn_id, LOGFIRE)
    for path in (claim, *claim.parent.glob(f"{claim.stem}.otel-*.json")):
        try:
            if path.read_text(encoding="utf-8") == "sent":
                return True
        except OSError:
            continue
    return False


def _claim_turn_export(session_dir_: Path, turn_id: str) -> bool:
    """First-wins claim on exporting this turn's span tree, ever, for this
    session. A replayed/duplicate hook invocation for the same turn (e.g. the
    open-turn-marker catch-all firing after the turn was already closed out
    normally) must not export it a second time — but a claim only becomes
    permanent ("sent") once the whole subtree has actually been built and
    flushed; until then it's "pending", so a crash or a failed flush partway
    through releases the claim (see `_export_turn_inner`) rather than losing
    the turn forever.
    """
    claim_path = _turn_claim_path(session_dir_, turn_id)
    try:
        state = claim_path.read_text(encoding="utf-8")
    except OSError:
        state = ""
    if state == "sent":
        return False
    if state == "pending":
        try:
            stale = time.time() - claim_path.stat().st_mtime > _TURN_CLAIM_STALE_S
        except OSError:
            stale = True
        if not stale:
            return False
        fsops.unlink(claim_path, missing_ok=True)
    return _atomic_create(claim_path, "pending")


def export_turn(
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    turn: TurnSpanDict,
    *,
    captured_env: dict[str, str] | None = None,
) -> None:
    """Hand a completed turn off for background export. Never raises, never
    blocks on network I/O — the actual Logfire call happens in a detached
    child process this spawns and does not wait for. See module docstring.

    ``captured_env`` lets a caller whose own ``os.environ`` is unreliable
    supply the raw opted-in env dict; when omitted it is read here.
    """
    if not config.exports(platform):
        return
    try:
        job_path = _write_job(
            config.root,
            {
                "kind": "turn",
                "captured_attributes": _resolve_captured_attributes(config, captured_env),
                "session_dir": str(session_dir_),
                "session_id": session_id,
                "platform": platform,
                "cwd": cwd,
                "turn": turn,
            },
        )
        _spawn_terminal(
            job_path,
            config=config,
            phase="logfire_turn_export_spawn",
            platform=platform,
            session_id=session_id,
        )
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="logfire_turn_export_spawn",
            error=exc,
            platform=platform,
            session_id=session_id,
        )


def export_spans(
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    trace_id: int,
    spans: list[dict[str, Any]],
    *,
    captured_env: dict[str, str] | None = None,
) -> bool:
    """Hand already-built spans off for background export.

    IDs are serialized as decimal strings so their full unsigned 64-/128-bit
    values survive the JSON boundary without relying on a consumer's numeric
    precision. As with :func:`export_turn`, this function only performs local
    file/process work and never lets a capture failure reach its caller. The
    return value says whether the job was durably written and dispatched, so a
    live cursor is never advanced past a failed local write.
    """
    if not config.exports(platform):
        return False
    try:
        serialized_spans = []
        for span in spans:
            serialized = dict(span)
            serialized["span_id"] = str(int(span["span_id"]))
            serialized["parent_span_id"] = str(int(span["parent_span_id"]))
            serialized_spans.append(serialized)
        job_path = _write_job(
            config.root,
            {
                "kind": "spans",
                "captured_attributes": _resolve_captured_attributes(config, captured_env),
                "session_dir": str(session_dir_),
                "session_id": session_id,
                "platform": platform,
                "cwd": cwd,
                "trace_id": str(int(trace_id)),
                "spans": serialized_spans,
            },
        )
        _spawn(job_path)
        return True
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="logfire_spans_export_spawn",
            error=exc,
            platform=platform,
            session_id=session_id,
        )
        return False


def export_session_accounting(
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    accounting: dict[str, Any],
    *,
    captured_env: dict[str, str] | None = None,
) -> bool:
    """Queue accounting that has no owning user turn."""
    if not config.exports(platform):
        return False
    try:
        accounting_id = str(accounting["accounting_id"])
        logical_span_id = f"accounting:{session_id}:{accounting_id}"
        job_path = _write_accounting_job(
            config.root,
            {
                "job_id": logical_span_id,
                "kind": "session_accounting",
                "session_dir": str(session_dir_),
                "session_id": session_id,
                "platform": platform,
                "cwd": cwd,
                "captured_attributes": _resolve_captured_attributes(config, captured_env),
                "accounting_id": accounting_id,
                "destination": "session-accounting-span",
                "usage": dict(accounting["usage"]),
                "attribution_status": str(accounting["attribution_status"]),
                "agent_id": accounting.get("agent_id"),
                "attributes": dict(accounting.get("attributes") or {}),
                "span_id": logical_span_id,
            },
        )
        _spawn_terminal(
            job_path,
            config=config,
            phase="logfire_session_accounting_export_spawn",
            platform=platform,
            session_id=session_id,
        )
        return True
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="logfire_session_accounting_export_spawn",
            error=exc,
            platform=platform,
            session_id=session_id,
        )
        return False


def export_turn_accounting(
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    turn_id: str,
    accounting: dict[str, Any],
    *,
    turn_span_id: str | int | None = None,
    captured_env: dict[str, str] | None = None,
) -> bool:
    """Queue unmatched accounting owned by an already-exported user turn."""
    if not config.exports(platform):
        return False
    try:
        accounting_id = str(accounting["accounting_id"])
        logical_span_id = f"accounting:{session_id}:{turn_id}:{accounting_id}"
        payload: dict[str, Any] = {
            "job_id": logical_span_id,
            "kind": "turn_accounting",
            "session_dir": str(session_dir_),
            "session_id": session_id,
            "platform": platform,
            "cwd": cwd,
            "captured_attributes": _resolve_captured_attributes(config, captured_env),
            "turn_id": turn_id,
            "accounting_id": accounting_id,
            "destination": "turn-accounting-span",
            "usage": dict(accounting["usage"]),
            "attribution_status": str(accounting["attribution_status"]),
            "agent_id": accounting.get("agent_id"),
            "attributes": dict(accounting.get("attributes") or {}),
            "span_id": logical_span_id,
        }
        if turn_span_id is not None:
            payload["turn_span_id"] = str(turn_span_id)
        job_path = _write_accounting_job(config.root, payload)
        _spawn_terminal(
            job_path,
            config=config,
            phase="logfire_turn_accounting_export_spawn",
            platform=platform,
            session_id=session_id,
        )
        return True
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="logfire_turn_accounting_export_spawn",
            error=exc,
            platform=platform,
            session_id=session_id,
        )
        return False


def export_subagent_turn(
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    turn: TurnSpanDict,
    tool_use_id: str = "",
    *,
    parent_span_id: str | None = None,
    captured_env: dict[str, str] | None = None,
) -> None:
    """Hand a completed subagent turn off for background export, nested
    under the tool span (already exported, live, when the dispatching tool
    call itself completed) that dispatched it -- not under whichever turn
    happens to be open in this session when the subagent's own Stop fires.

    A subagent can run well past its dispatching turn's own Stop, so by the
    time this is called that turn's span tree may already be exported (with
    no way to graft a child onto it after the fact) or a wholly unrelated
    later turn may be in progress. Parenting is independent of turn export
    for exactly the same reason a live tool/chat span's is: the deterministic
    `tool_span_id` gives Logfire everything it needs to place this in the
    tree without its parent needing to still be open, or even in this
    process. Never raises, never blocks on network I/O -- same contract as
    `export_turn`.
    """
    if not config.exports(platform):
        return
    try:
        try:
            state = json.loads(otel_state_path(session_dir_).read_text(encoding="utf-8"))
            trace_id = int(state["trace_id"], 16)
        except (OSError, TypeError, ValueError, KeyError, json.JSONDecodeError):
            trace_id = trace_id_for_session(platform, session_id)
        if parent_span_id is None:
            if not tool_use_id:
                return
            parent_span_id = str(int(tool_span_id(platform, session_id, tool_use_id)))
        job_path = _write_job(
            config.root,
            {
                "kind": "subagent_turn",
                "captured_attributes": _resolve_captured_attributes(config, captured_env),
                "session_dir": str(session_dir_),
                "session_id": session_id,
                "platform": platform,
                "cwd": cwd,
                "trace_id": str(trace_id),
                "parent_span_id": str(int(parent_span_id)),
                "turn": turn,
            },
        )
        _spawn_terminal(
            job_path,
            config=config,
            phase="logfire_subagent_turn_export_spawn",
            platform=platform,
            session_id=session_id,
        )
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="logfire_subagent_turn_export_spawn",
            error=exc,
            platform=platform,
            session_id=session_id,
        )


@_per_destination()
def _export_turn_inner(
    *,
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    turn: TurnSpanDict,
) -> None:
    instance = _get_instance(config, platform)
    if instance is None:
        return
    if not _claim_turn_export(session_dir_, turn["turn_id"]):
        return
    claim_path = _turn_claim_path(session_dir_, turn["turn_id"])

    try:
        tracer, parent = _resolve_session_parent(
            instance=instance,
            session_dir_=session_dir_,
            session_id=session_id,
            platform=platform,
            cwd=cwd,
            fallback_ts=turn["start_ts"],
        )
        parent_ctx = _parent_context(*parent)
        _export_turn_subtree(
            tracer, parent_ctx, turn, session_id=session_id, platform=platform, cwd=cwd
        )
        _flush(instance, "turn export")
    except Exception:
        fsops.unlink(claim_path, missing_ok=True)
        raise
    claim_path.write_text("sent", encoding="utf-8", newline="\n")


@_per_destination()
def _export_subagent_turn_inner(
    *,
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    trace_id: int | str,
    parent_span_id: int | str,
    turn: TurnSpanDict,
) -> None:
    """Export one subagent's turn under an already-known parent span id.

    Uses the same first-wins claim as `_export_turn_inner`, keyed separately
    (`subagent:<turn_id>`) so this and a same-session `build_turn` embedding
    that also happens to see this subagent (the fast, fully-synchronous case)
    can't both export it -- whichever claims first wins, the other is a no-op.
    Unlike a top-level turn, there is no session-root bootstrapping here: the
    parent (the dispatching tool's span) was already exported live by the
    time the subagent even started, so this only ever attaches to an existing
    remote parent context, never creates one.
    """
    instance = _get_instance(config, platform)
    if instance is None:
        return
    claim_id = f"subagent:{turn['turn_id']}"
    if not _claim_turn_export(session_dir_, claim_id):
        return
    claim_path = _turn_claim_path(session_dir_, claim_id)

    try:
        tracer = _get_tracer(instance)
        parent_ctx = _parent_context(int(trace_id), int(parent_span_id))
        _export_turn_subtree(
            tracer,
            parent_ctx,
            turn,
            session_id=session_id,
            platform=platform,
            cwd=cwd,
            span_name="invoke_agent",
        )
        _flush(instance, "subagent turn export")
    except Exception:
        fsops.unlink(claim_path, missing_ok=True)
        raise
    claim_path.write_text("sent", encoding="utf-8", newline="\n")


def _require_export_instance(config: Config, platform: str):
    instance = _get_instance(config, platform)
    if instance is None:
        raise RuntimeError("no export destination available for accounting export")
    return instance


def _resolve_session_parent(
    *,
    instance: Any,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    fallback_ts: str,
) -> tuple[Any, tuple[int, int]]:
    """Return (tracer, (trace_id, root_span_id)), creating the session root if needed."""
    tracer = _get_tracer(instance)
    root_path = (
        otel_state_path(session_dir_)
        if _destination.get() == LOGFIRE
        else _otlp_root_path(session_dir_)
    )
    parent, root_lock = _root_or_ownership(root_path)
    try:
        if parent is None and root_lock is None:
            raise RuntimeError("could not resolve or create session root")
        if parent is None:
            root_ns = _ts_to_ns(fallback_ts)
            derived = (
                trace_id_for_session(platform, session_id),
                root_span_id_for_session(platform, session_id),
            )
            # Every destination shows the same trace. A session first exported
            # before ids were derived keeps the ids Logfire already has.
            ids = _read_root(otel_state_path(session_dir_)) or derived
            parent, created_root = _create_root_atomic(root_path, *ids)
            if created_root:
                root_span = _start_span_with_id(
                    tracer,
                    "session",
                    parent[1],
                    trace_id=parent[0],
                    start_time=root_ns,
                    attributes=_flatten_attrs(
                        {
                            **(_captured_attributes.get() or {}),
                            **_identity_attributes(
                                session_id=session_id, platform=platform, cwd=cwd
                            ),
                        }
                    ),
                )
                root_span.end(end_time=root_ns)
    finally:
        if root_lock is not None:
            fsops.unlink(root_lock, missing_ok=True)
    if parent is None:
        raise RuntimeError("could not resolve or create session root")
    return tracer, parent


@_per_destination(_accounting_receipt)
def _export_session_accounting_inner(
    *,
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    accounting: dict[str, Any],
) -> None:
    """Emit a session-owned accounting span under the durable session root."""
    instance = _require_export_instance(config, platform)
    usage = dict(accounting.get("usage") or {})
    fallback_ts = _accounting_timestamp(usage, "1970-01-01T00:00:00.000Z")
    tracer, parent = _resolve_session_parent(
        instance=instance,
        session_dir_=session_dir_,
        session_id=session_id,
        platform=platform,
        cwd=cwd,
        fallback_ts=fallback_ts,
    )
    _export_accounting_span(
        tracer,
        _parent_context(*parent),
        accounting,
        platform=platform,
        session_id=session_id,
        cwd=cwd,
        fallback_ts=fallback_ts,
    )
    _flush(instance, "session accounting export")


@_per_destination(_accounting_receipt)
def _export_turn_accounting_inner(
    *,
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    turn_id: str,
    accounting: dict[str, Any],
    turn_span_id: str | int | None = None,
) -> None:
    """Emit a turn-owned accounting span under existing turn/session context."""
    instance = _require_export_instance(config, platform)
    usage = dict(accounting.get("usage") or {})
    fallback_ts = _accounting_timestamp(usage, "1970-01-01T00:00:00.000Z")
    tracer, parent = _resolve_session_parent(
        instance=instance,
        session_dir_=session_dir_,
        session_id=session_id,
        platform=platform,
        cwd=cwd,
        fallback_ts=fallback_ts,
    )
    if turn_span_id is not None and str(turn_span_id) != "":
        parent_ctx = _parent_context(parent[0], int(turn_span_id))
    else:
        parent_ctx = _parent_context(*parent)
    _export_accounting_span(
        tracer,
        parent_ctx,
        accounting,
        platform=platform,
        session_id=session_id,
        cwd=cwd,
        fallback_ts=fallback_ts,
        turn_id=turn_id,
    )
    _flush(instance, "turn accounting export")


@lru_cache(maxsize=128)
def _repo_name(cwd: str) -> str | None:
    """The name of the git repository `cwd` sits in, or None outside one.

    Walks upward from `cwd` looking for `.git` — a directory in an ordinary
    clone, a file in a worktree or submodule, so existence is the test rather
    than being a directory. Complements `thirdeye.cwd`: the directory an agent
    was started from is often some subdirectory of the project, and only the
    repo root groups those sessions together.

    Cached because it is consulted once per span, and it swallows OS errors
    rather than raising: export runs in a background worker that can outlive
    the directory the session ran in.
    """
    if not cwd:
        return None
    try:
        path = Path(cwd).resolve()
        for candidate in (path, *path.parents):
            if (candidate / ".git").exists():
                # The filesystem root is not a project name worth reporting.
                return candidate.name or None
    except OSError:
        return None
    return None


def _agent_name(platform: str, model: str | None = None) -> str:
    """The `gen_ai.agent.name` a platform's spans are attributed to.

    Qualified by `model` when one is known, e.g. `claude-code[claude-opus-4-5]`.
    Logfire's Agents page groups solely on this attribute, so a bare platform
    name collapses every model a CLI ever ran into one agent, and that agent
    can only ever show a single underlying LLM. Appending the model splits them
    into one agent per LLM while keeping the platform as a shared prefix, so a
    CLI's variants still sort together in the list.

    Bracketed rather than joined with a separator: model ids contain `-`, `.`,
    and `:` already, and a bracket is the one delimiter that stays unambiguous
    against all of them.
    """
    name = _AGENT_NAMES.get(platform, platform)
    return f"{name}[{model}]" if model else name


def _turn_model(turn: TurnSpanDict) -> str | None:
    """The model a turn is attributed to, or None when it made no model call.

    A turn is usually one model end to end, but not always: a harness can slip
    a small-model call (a summary, a topic label) into a turn driven by a large
    one. Attributing the turn to whichever model it called *most* keeps that
    kind of sidecall from relabelling the whole invocation, where taking the
    first call would let one cheap call at the front rename it outright.

    Ties go to the earliest model, since `Counter.most_common` preserves
    insertion order among equal counts -- with one call, or an even split, the
    turn is named after the model that opened it.

    Falls back to the turn's attributes when it made no call at all, which is
    how a hook-reconstructed subagent invocation reports the model it ran on.
    Actual calls win: they are what the turn really spent, where the attribute
    is only what the dispatcher asked for.
    """
    models = [call["model"] for call in turn["llm_calls"] if call.get("model")]
    if models:
        return Counter(models).most_common(1)[0][0]
    attributes = turn.get("attributes") or {}
    for key in _TURN_MODEL_ATTRS:
        value = attributes.get(key)
        if isinstance(value, str) and value:
            return value
    return None


def _provider_name(platform: str) -> str | None:
    """The provider a platform's spans default to, or None if unknown."""
    return _PROVIDER_NAMES.get(platform)


def _identity_attributes(
    *,
    session_id: str,
    platform: str,
    cwd: str,
    turn_id: Any = None,
    turn_span_id: Any = None,
    provider: str | None = None,
    model: str | None = None,
) -> dict[str, Any]:
    """Attributes naming the session and turn a span belongs to.

    A live span is exported while its `invoke_agent` parent is still open, so it
    has no parent row to inherit this from and cannot otherwise be attributed
    to a turn until the turn ends. Applied on the completed-turn path too, so
    the two paths keep one vocabulary.

    `gen_ai.agent.name` is the platform (optionally qualified by `model`)
    rather than anything per-session, so one Logfire agent covers every session
    a given CLI ever ran on a given model.
    """
    attributes: dict[str, Any] = {
        "gen_ai.conversation.id": session_id,
        "gen_ai.agent.name": _agent_name(platform, model),
        # A call's own provider when there is one, else the platform's. Dropped
        # by `_flatten_attrs` when neither is known.
        "gen_ai.provider.name": provider or _provider_name(platform),
        "thirdeye.platform": platform,
        "thirdeye.cwd": cwd,
        # Dropped by `_flatten_attrs` when None, i.e. outside a repository.
        "thirdeye.repo": _repo_name(cwd),
    }
    if turn_id is not None:
        attributes["thirdeye.turn.id"] = str(turn_id)
    if turn_span_id is not None:
        attributes["thirdeye.turn.span_id"] = str(turn_span_id)
    return attributes


_PRICING_EFFORT_SUFFIXES: tuple[str, ...] = (
    "-minimal",
    "-low",
    "-medium",
    "-high",
    "-xhigh",
    "-max",
    "-thinking",
    ":thinking",
)


def _pricing_model_candidates(model: str) -> list[str]:
    """Return ordered ``genai-prices`` lookup candidates without altering span attributes.

    Always tries the exact model name first so cataloged models like
    ``mistral-medium``, ``kimi-k2-thinking``, or ``claude-opus-4.8-fast`` match
    verbatim. Only falls back to stripping reasoning-effort qualifiers (never
    ``-fast``, which is a distinct pricing tier) and checking ``-preview``
    equivalents (e.g. ``gemini-3.1-pro`` -> ``gemini-3.1-pro-preview``).
    """
    base = model.strip()
    if not base:
        return []
    candidates: list[str] = [base]
    current = base
    while True:
        lowered = current.lower()
        stripped: str | None = None
        for suffix in _PRICING_EFFORT_SUFFIXES:
            if lowered.endswith(suffix) and len(current) > len(suffix):
                stripped = current[: -len(suffix)]
                break
        if stripped is None or stripped in candidates:
            break
        candidates.append(stripped)
        current = stripped
    for candidate in list(candidates):
        if not candidate.lower().endswith("-preview"):
            preview = f"{candidate}-preview"
            if preview not in candidates:
                candidates.append(preview)
    return candidates


def _cost_attributes(attributes: dict[str, Any]) -> dict[str, Any]:
    """Price a chat span's token usage into `operation.cost`, or `{}`.

    Logfire surfaces cost from this attribute; when it is missing the UI falls
    back to pricing `gen_ai.usage.input_tokens` at the model's full input rate.
    That count is cache-inclusive (the convention Logfire's own Anthropic
    instrumentation uses), so on a cache-heavy session — where nearly every
    input token is a cache read billed at a tenth of the rate — the fallback
    overstates cost by roughly 9x.

    `genai_prices` is the same library Logfire's instrumentation prices with,
    so the two agree by construction. It also requires the cache-inclusive
    convention: it rejects a `cache_read_tokens` larger than `input_tokens`.

    Best-effort by design, matching Logfire's own handling — an unpriceable
    model or a missing dependency costs the span its cost attribute, never the
    span itself.
    """
    if attributes.get("operation.cost") is not None:
        return {}
    model = attributes.get("gen_ai.response.model")
    input_tokens = attributes.get("gen_ai.usage.input_tokens")
    if not model or not isinstance(input_tokens, int):
        return {}
    candidates = _pricing_model_candidates(str(model))
    if not candidates:
        return {}
    try:
        from genai_prices import calc_price
        from genai_prices.types import Usage

        usage = Usage(
            input_tokens=input_tokens,
            output_tokens=attributes.get("gen_ai.usage.output_tokens"),
            cache_read_tokens=attributes.get("gen_ai.usage.cache_read.input_tokens"),
            cache_write_tokens=attributes.get("gen_ai.usage.cache_creation.input_tokens"),
        )
        provider = attributes.get("gen_ai.provider.name")
        providers_to_try = (provider, None) if provider else (None,)
        for provider_id in providers_to_try:
            for candidate in candidates:
                try:
                    price = calc_price(
                        usage,
                        model_ref=candidate,
                        provider_id=provider_id,
                    )
                    return {"operation.cost": float(price.total_price)}
                except LookupError:
                    continue
        return {}
    except Exception:
        return {}


def _chat_core_attributes(call_or_attributes: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Return unflattened chat attributes and the provider name they imply."""
    if all(
        key in call_or_attributes
        for key in ("input_messages", "output_messages", "provider", "usage")
    ):
        model = call_or_attributes.get("model") or ""
        provider: str | None = call_or_attributes["provider"]
        attributes: dict[str, Any] = {
            "gen_ai.input.messages": call_or_attributes["input_messages"],
            "gen_ai.output.messages": call_or_attributes["output_messages"],
            "gen_ai.provider.name": provider,
            # Superseded by `provider.name`, but still what pydantic-ai's own
            # instrumentation emits alongside it, and what Logfire's older
            # views read the provider from. Cheap enough to carry both.
            "gen_ai.system": provider,
            "gen_ai.operation.name": "chat",
        }
        if model:
            # `request.model` is the attribute the convention builds the span
            # name from and the LLM views group by; `response.model` on its own
            # is only Recommended, so a span carrying just that one has no
            # model as far as those views are concerned. When the model is
            # unknown both are left absent rather than emitted as "", which
            # would collect every modelless call under one blank name.
            attributes["gen_ai.request.model"] = model
            attributes["gen_ai.response.model"] = model
        usage = call_or_attributes["usage"]
        for source, target in _USAGE_KEYS.items():
            if source in usage:
                attributes[target] = usage[source]
        return attributes, provider
    attributes = dict(call_or_attributes)
    return attributes, attributes.get("gen_ai.provider.name")


def _chat_attributes(
    call_or_attributes: dict[str, Any],
    *,
    session_id: str,
    platform: str,
    cwd: str,
    turn_id: Any = None,
    turn_span_id: Any = None,
) -> dict[str, Any]:
    """Build flattened attributes for a chat span.

    Completed-turn export passes an LLM-call record, while live batch export
    passes the already-built semantic attributes from its job. Accepting both
    forms keeps the vocabulary and JSON handling in one place.
    """
    attributes, provider = _chat_core_attributes(call_or_attributes)
    if all(
        key in call_or_attributes
        for key in ("input_messages", "output_messages", "provider", "usage")
    ):
        attributes = _merge_raw(attributes, call_or_attributes.get("attributes"))
    merged = _merge_raw(
        attributes,
        _identity_attributes(
            session_id=session_id,
            platform=platform,
            cwd=cwd,
            turn_id=turn_id,
            turn_span_id=turn_span_id,
            provider=provider,
        ),
    )
    return _flatten_attrs(_merge_raw(merged, _cost_attributes(merged)))


def _has_copilot_native_billing(attributes: dict[str, Any]) -> bool:
    return any(
        key.startswith("copilot.billing") or "nano_aiu" in str(key).lower() for key in attributes
    )


def _accounting_attributes_raw(accounting: dict[str, Any]) -> dict[str, Any]:
    """Unflattened projection of one usage row onto its export span."""
    usage = dict(accounting.get("usage") or {})
    attributes = _merge_raw(
        usage,
        accounting.get("attributes"),
        {
            "thirdeye.accounting.id": str(accounting["accounting_id"]),
            "thirdeye.accounting.attribution_status": str(accounting["attribution_status"]),
            "thirdeye.accounting.agent_id": accounting.get("agent_id"),
            "thirdeye.accounting.usage": usage,
        },
    )
    # Native Copilot billing units are not an estimated USD model price.
    if _has_copilot_native_billing(attributes):
        attributes["thirdeye.accounting.billing.kind"] = "copilot-native-unit"
    return attributes


def _accounting_attributes(accounting: dict[str, Any]) -> dict[str, Any]:
    """Project an immutable usage row onto its one allowed export span."""
    return _flatten_attrs(_accounting_attributes_raw(accounting))


def _accounting_span_id(
    platform: str, session_id: str, accounting_id: str, turn_id: str | None = None
) -> int:
    """Return an OTel-safe deterministic ID for an accounting fallback span."""
    return chat_span_id(platform, session_id, f"accounting:{turn_id or 'session'}:{accounting_id}")


def _accounting_timestamp(usage: dict[str, Any], fallback: str) -> str:
    value = usage.get("ts")
    if isinstance(value, str):
        try:
            _ts_to_ns(value)
        except ValueError:
            pass
        else:
            return value
    return fallback


def _export_accounting_span(
    tracer: Any,
    parent_ctx: Any,
    accounting: dict[str, Any],
    *,
    platform: str,
    session_id: str,
    cwd: str,
    fallback_ts: str,
    turn_id: str | None = None,
) -> None:
    usage = dict(accounting.get("usage") or {})
    ts = _accounting_timestamp(usage, fallback_ts)
    span = _start_span_with_id(
        tracer,
        "accounting",
        _accounting_span_id(platform, session_id, str(accounting["accounting_id"]), turn_id),
        parent_ctx=parent_ctx,
        start_time=_ts_to_ns(ts),
        attributes=_flatten_attrs(
            _merge_raw(
                _identity_attributes(
                    session_id=session_id,
                    platform=platform,
                    cwd=cwd,
                    turn_id=turn_id,
                ),
                _accounting_attributes_raw(accounting),
            )
        ),
    )
    span.end(end_time=_ts_to_ns(ts))


# Raw payload keys each platform uses for a tool's arguments and result, in
# the order `_tool_attributes` tries them.
_TOOL_ARGUMENT_KEYS = ("tool_input", "arguments", "input", "command")
_TOOL_RESULT_KEYS = ("tool_response", "tool_result", "result", "output")


def _tool_attributes(
    attributes: dict[str, Any],
    *,
    session_id: str,
    platform: str,
    cwd: str,
    turn_id: Any = None,
    turn_span_id: Any = None,
    tool_name: str | None = None,
    tool_call_id: str | None = None,
) -> dict[str, Any]:
    """Enrich and flatten a tool span using OTel GenAI tool conventions.

    Platform adapters keep their raw hook fields for local fidelity. This
    projection gives every harness the same Logfire-facing vocabulary.
    """
    semantic: dict[str, Any] = {"gen_ai.operation.name": "execute_tool"}
    if tool_name:
        semantic["gen_ai.tool.name"] = tool_name
    if tool_call_id:
        semantic["gen_ai.tool.call.id"] = tool_call_id
    # Projected payload is moved, not copied: leaving the source key on the
    # span would ship the same (potentially large) body twice.
    # An empty payload says nothing (Codex records "" for fire-and-forget
    # tools such as send_message), so it isn't left behind as a raw key.
    consumed: set[str] = {
        key
        for key in (*_TOOL_ARGUMENT_KEYS, *_TOOL_RESULT_KEYS)
        if key in attributes and attributes[key] in (None, "")
    }
    if "gen_ai.tool.call.arguments" not in attributes:
        for key in _TOOL_ARGUMENT_KEYS:
            if key in attributes and attributes[key] not in (None, ""):
                semantic["gen_ai.tool.call.arguments"] = attributes[key]
                consumed.add(key)
                break
    if "gen_ai.tool.call.result" not in attributes:
        for key in _TOOL_RESULT_KEYS:
            if key in attributes and attributes[key] not in (None, ""):
                semantic["gen_ai.tool.call.result"] = attributes[key]
                consumed.add(key)
                break
    raw = {k: v for k, v in attributes.items() if k not in consumed} if consumed else attributes
    return _flatten_attrs(
        _merge_raw(
            semantic,
            raw,
            _identity_attributes(
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn_id,
                turn_span_id=turn_span_id,
            ),
        )
    )


def _interaction_attributes(
    attributes: dict[str, Any],
    *,
    session_id: str,
    platform: str,
    cwd: str,
    turn_id: Any = None,
    turn_span_id: Any = None,
) -> dict[str, Any]:
    """Build flattened attributes for an interaction span.

    Merges raw interaction attributes with identity attributes, then flattens
    once so nested payloads are JSON-encoded with proper schema annotations.
    """
    return _flatten_attrs(
        _merge_raw(
            attributes,
            _identity_attributes(
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn_id,
                turn_span_id=turn_span_id,
            ),
        )
    )


def _end_span(span: Any, end_time: int, error: Any = None) -> None:
    """End ``span``, first marking it failed when its producer recorded ``error``.

    Logfire files a span whose status is ERROR at error level, so the status
    alone is what makes a failed tool call stand out from successful ones.
    """
    if error:
        from opentelemetry.trace import Status, StatusCode

        span.set_status(Status(StatusCode.ERROR, str(error)))
    span.end(end_time=end_time)


@_per_destination()
def _export_spans_batch(
    *,
    config: Config,
    session_dir_: Path,
    session_id: str,
    platform: str,
    cwd: str,
    trace_id: int | str,
    spans: list[dict[str, Any]],
) -> None:
    """Emit a batch of independently-parented spans and flush exactly once.

    A parent need not be present in this batch. The remote parent context is
    sufficient for Logfire to reconstruct the tree when the parent arrives.
    ``session_dir_`` is part of the common job envelope and intentionally
    unused here; unlike turn export, live spans have no turn-level claim.
    """
    del session_dir_
    instance = _get_instance(config, platform)
    if instance is None:
        return

    tracer = _get_tracer(instance)
    trace_id_int = int(trace_id)
    for span_data in spans:
        name = span_data["name"]
        raw_attributes = span_data.get("attributes", {})
        turn_id = span_data.get("turn_seq")
        turn_span_id_ = span_data.get("turn_span_id")
        if name == "chat" or name.startswith("chat "):
            attributes = _chat_attributes(
                raw_attributes,
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn_id,
                turn_span_id=turn_span_id_,
            )
        elif name.startswith("tool:"):
            attributes = _tool_attributes(
                raw_attributes,
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn_id,
                turn_span_id=turn_span_id_,
                tool_name=span_data.get("tool_name") or name.removeprefix("tool:").strip(),
                tool_call_id=span_data.get("tool_call_id"),
            )
        elif name == "reasoning" or name.startswith("interaction:"):
            attributes = _interaction_attributes(
                raw_attributes,
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn_id,
                turn_span_id=turn_span_id_,
            )
        else:
            attributes = _flatten_attrs(raw_attributes)
        parent_ctx = _parent_context(trace_id_int, int(span_data["parent_span_id"]))
        span = _start_span_with_id(
            tracer,
            name,
            int(span_data["span_id"]),
            parent_ctx=parent_ctx,
            start_time=_ts_to_ns(span_data["start_ts"]),
            attributes=attributes,
        )
        _end_span(span, _ts_to_ns(span_data["end_ts"]), span_data.get("error"))

    _flush(instance, "span batch")


def _export_tool_span(
    tracer: Any,
    parent_ctx: Any,
    tool_call: ToolCallSpanDict,
    *,
    turn: TurnSpanDict,
    session_id: str,
    platform: str,
    cwd: str,
) -> None:
    """Export one tool call under ``parent_ctx``, then the calls it made
    (its ``children``) under it in turn."""
    from opentelemetry.trace import SpanKind

    tool_span = _start_span_with_id(
        tracer,
        f"tool: {tool_call['name']}",
        tool_span_id(platform, session_id, tool_call["tool_call_id"]),
        parent_ctx=parent_ctx,
        kind=SpanKind.INTERNAL,
        start_time=_ts_to_ns(tool_call["start_ts"]),
        attributes=_tool_attributes(
            tool_call["attributes"],
            session_id=session_id,
            platform=platform,
            cwd=cwd,
            turn_id=turn["turn_id"],
            turn_span_id=turn.get("turn_span_id"),
            tool_name=tool_call["name"],
            tool_call_id=tool_call["tool_call_id"],
        ),
    )
    _end_span(tool_span, _ts_to_ns(tool_call["end_ts"]), tool_call.get("error"))
    children = tool_call.get("children") or []
    if children:
        tool_ctx = tool_span.get_span_context()
        child_parent_ctx = _parent_context(tool_ctx.trace_id, tool_ctx.span_id)
        for child in children:
            _export_tool_span(
                tracer,
                child_parent_ctx,
                child,
                turn=turn,
                session_id=session_id,
                platform=platform,
                cwd=cwd,
            )


def _export_turn_subtree(
    tracer: Any,
    parent_ctx: Any,
    turn: TurnSpanDict,
    *,
    session_id: str,
    platform: str,
    cwd: str,
    span_name: str = "invoke_agent",
) -> None:
    """Export one turn and its whole subtree (LLM calls, their tool calls,
    permission requests, and recursively any nested subagent turns).

    A subagent invocation is structurally just another turn one level deeper,
    so it is exported by recursing into this same function rather than any
    dedicated subagent-handling logic.
    """

    turn_attrs: dict[str, Any] = {
        # The model is applied here and nowhere else: this is the one span the
        # Agents page groups on, and the only one whose model is settled at the
        # time it is written. A chat span exported live, mid-turn, cannot know
        # what the rest of the turn will call, so qualifying descendants too
        # would name the same turn's spans inconsistently depending on which
        # export path emitted them.
        **_identity_attributes(
            session_id=session_id, platform=platform, cwd=cwd, model=_turn_model(turn)
        ),
        "thirdeye.turn.status": turn["status"],
        "thirdeye.turn.id": turn["turn_id"],
        # What Logfire's Agents page matches a span on: an `invoke_agent`
        # operation carrying the agent's name (the latter from the shared
        # vocabulary above). A pydantic-ai agent gets both from its own
        # instrumentation; spans built through the raw OTel API get neither,
        # and without them a turn is just an anonymous span and the session
        # never registers as an agent run at all.
        "gen_ai.operation.name": "invoke_agent",
    }
    # pydantic-ai's names for a run's cumulative usage: a backend summing
    # `gen_ai.usage.*` across a trace would otherwise count every token twice,
    # once here and once on the chat span that spent it.
    for source, value in (turn.get("usage") or {}).items():
        if source in _AGGREGATED_USAGE_KEYS:
            turn_attrs[_AGGREGATED_USAGE_KEYS[source]] = value
    if turn["input_message"]:
        turn_attrs["gen_ai.input.messages"] = _message("user", turn["input_message"])
    if turn["output_message"]:
        turn_attrs["gen_ai.output.messages"] = _message("assistant", turn["output_message"])

    turn_id = turn.get("turn_span_id")
    if turn_id is None:
        turn_span = tracer.start_span(
            span_name,
            context=parent_ctx,
            start_time=_ts_to_ns(turn["start_ts"]),
            attributes={
                **_captured_span_attributes(),
                **_flatten_attrs(_merge_raw(turn_attrs, turn.get("attributes"))),
            },
        )
    else:
        turn_span = _start_span_with_id(
            tracer,
            span_name,
            int(turn_id),
            parent_ctx=parent_ctx,
            start_time=_ts_to_ns(turn["start_ts"]),
            attributes={
                **_captured_span_attributes(),
                **_flatten_attrs(_merge_raw(turn_attrs, turn.get("attributes"))),
            },
        )
    turn_span.end(end_time=_ts_to_ns(turn["end_ts"]))
    turn_ctx = turn_span.get_span_context()
    turn_parent_ctx = _parent_context(turn_ctx.trace_id, turn_ctx.span_id)
    accounting_by_call = {
        str(accounting["call_id"]): accounting
        for accounting in turn.get("accounting_calls") or []
        if accounting.get("call_id") is not None
    }

    for interaction in turn.get("interactions") or []:
        kind = interaction["kind"]
        # Every record already carries the ids the producer derived, so this
        # loop only re-emits them: the supplied `parent_span_id` is
        # authoritative (it may name a span deeper than the turn, such as the
        # chat span an interaction belongs to) and is never replaced by the
        # turn's own context.
        interaction_span = _start_span_with_id(
            tracer,
            "reasoning" if kind == "reasoning" else f"interaction: {kind}",
            int(interaction["span_id"]),
            parent_ctx=_parent_context(turn_ctx.trace_id, int(interaction["parent_span_id"])),
            start_time=_ts_to_ns(interaction["start_ts"]),
            attributes=_interaction_attributes(
                interaction["attributes"],
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn["turn_id"],
                turn_span_id=turn.get("turn_span_id"),
            ),
        )
        interaction_span.end(end_time=_ts_to_ns(interaction["end_ts"]))

    for llm_call in turn["llm_calls"]:
        model = llm_call.get("model") or ""
        core_attrs, provider = _chat_core_attributes(llm_call)
        raw_call_attrs = _merge_raw(
            core_attrs,
            llm_call.get("attributes"),
            _identity_attributes(
                session_id=session_id,
                platform=platform,
                cwd=cwd,
                turn_id=turn["turn_id"],
                turn_span_id=turn.get("turn_span_id"),
                provider=provider,
            ),
        )
        accounting = accounting_by_call.get(str(llm_call["call_id"]))
        if accounting is not None:
            # Actual accounting, rather than the semantic LLM record, owns
            # the token fields for this chat span. Merge raw then flatten once
            # so one logfire.json_schema covers chat messages and usage JSON.
            raw_call_attrs = _merge_raw(raw_call_attrs, _accounting_attributes_raw(accounting))
        if _has_copilot_native_billing(raw_call_attrs):
            raw_call_attrs["thirdeye.accounting.billing.kind"] = "copilot-native-unit"
        else:
            raw_call_attrs = _merge_raw(raw_call_attrs, _cost_attributes(raw_call_attrs))
        call_span = _start_span_with_id(
            tracer,
            f"chat {model}" if model else "chat",
            chat_span_id(platform, session_id, llm_call["call_id"]),
            parent_ctx=turn_parent_ctx,
            start_time=_ts_to_ns(llm_call["start_ts"]),
            attributes=_flatten_attrs(raw_call_attrs),
        )
        call_span.end(end_time=_ts_to_ns(llm_call["end_ts"]))
        call_ctx = call_span.get_span_context()
        call_parent_ctx = _parent_context(call_ctx.trace_id, call_ctx.span_id)

        for tool_call in llm_call["tool_calls"]:
            _export_tool_span(
                tracer,
                call_parent_ctx,
                tool_call,
                turn=turn,
                session_id=session_id,
                platform=platform,
                cwd=cwd,
            )

    known_call_ids = {str(call["call_id"]) for call in turn["llm_calls"]}
    for accounting in turn.get("accounting_calls") or []:
        call_id = accounting.get("call_id")
        if call_id is not None and str(call_id) in known_call_ids:
            continue
        # Unknown call ids do not prove chat-span ownership. Keep the usage on
        # a concrete user-turn accounting span instead of inventing a chat.
        _export_accounting_span(
            tracer,
            turn_parent_ctx,
            accounting,
            platform=platform,
            session_id=session_id,
            cwd=cwd,
            fallback_ts=turn["end_ts"],
            turn_id=turn["turn_id"],
        )

    for orphan in turn.get("orphan_tool_calls") or []:
        parent_call_id = orphan["parent_call_id"]
        tool_call = orphan["tool_call"]
        orphan_parent_ctx = _parent_context(
            turn_ctx.trace_id, int(chat_span_id(platform, session_id, parent_call_id))
        )
        _export_tool_span(
            tracer,
            orphan_parent_ctx,
            tool_call,
            turn=turn,
            session_id=session_id,
            platform=platform,
            cwd=cwd,
        )

    for permission_request in turn["permission_requests"]:
        pr_ts = _ts_to_ns(permission_request["ts"])
        pr_attrs = _flatten_attrs(permission_request["attributes"])
        pr_attrs["gen_ai.conversation.id"] = session_id
        pr_attrs["thirdeye.platform"] = platform
        pr_attrs["thirdeye.cwd"] = cwd
        pr_repo = _repo_name(cwd)
        if pr_repo:
            pr_attrs["thirdeye.repo"] = pr_repo
        pr_span = tracer.start_span(
            f"permission_request: {permission_request['tool_name']}",
            context=turn_parent_ctx,
            start_time=pr_ts,
            attributes={**_captured_span_attributes(), **pr_attrs},
        )
        pr_span.end(end_time=pr_ts)

    for subagent in turn["subagents"]:
        _export_turn_subtree(
            tracer,
            turn_parent_ctx,
            subagent,
            session_id=session_id,
            platform=platform,
            cwd=cwd,
            span_name="invoke_agent",
        )
