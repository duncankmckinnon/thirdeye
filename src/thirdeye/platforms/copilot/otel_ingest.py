"""Incremental ingestion of VS Code Copilot Chat OpenTelemetry JSONL traces."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thirdeye import otel_export
from thirdeye._compat import fsops
from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.store import Store
from thirdeye.tags import TagStore
from thirdeye.tracing.model import (
    LlmCallSpanDict,
    ToolCallSpanDict,
    TurnSpanDict,
    UsageDict,
    last_assistant_text,
)
from thirdeye.usage.store import UsageStore
from thirdeye.usage.types import UsageRow
from thirdeye.writer import utc_iso_ms

from .constants import PLATFORM_NAME
from .vscode import configured_vscode_otel_outfile

_MAX_SEEN_IDS = 50_000


def _ingest_state_path(root: Path) -> Path:
    return root / "logs" / "copilot-vscode-otel.state.json"


def _load_ingest_state(root: Path) -> dict[str, Any]:
    path = _ingest_state_path(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_ingest_state(root: Path, state: dict[str, Any]) -> None:
    path = _ingest_state_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".otel_state.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(state, indent=2, sort_keys=True) + "\n")
        fsops.replace(tmp, path)
    except BaseException:
        fsops.unlink(tmp, missing_ok=True)
        raise


def read_otel_jsonl_lines(
    path: Path,
    *,
    offset: int = 0,
    file_id: tuple[int, int] | None = None,
) -> tuple[list[dict[str, Any]], int, tuple[int, int] | None]:
    """Incrementally read complete newline-delimited JSON objects from ``path``.

    Uses binary mode so partial writes without a trailing newline wait until the
    next poll cycle, and detects file truncation or replacement cleanly.
    """

    if not path.exists():
        return [], 0, None

    stat = path.stat()
    current_id = (int(stat.st_dev), int(stat.st_ino))
    read_offset = offset
    if (
        read_offset < 0
        or read_offset > stat.st_size
        or (file_id is not None and file_id != current_id)
    ):
        read_offset = 0

    with open(path, "rb") as handle:
        handle.seek(read_offset)
        chunk = handle.read()

    if not chunk:
        return [], read_offset, current_id

    last_nl = chunk.rfind(b"\n")
    if last_nl == -1:
        return [], read_offset, current_id

    complete = chunk[: last_nl + 1]
    next_offset = read_offset + len(complete)
    objects: list[dict[str, Any]] = []
    for raw_line in complete.splitlines():
        line = raw_line.decode("utf-8", errors="replace").strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            objects.append(parsed)
        elif isinstance(parsed, list):
            objects.extend(item for item in parsed if isinstance(item, dict))
    return objects, next_offset, current_id


def _otlp_value(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    if "stringValue" in value:
        return value["stringValue"]
    if "intValue" in value:
        try:
            return int(value["intValue"])
        except (TypeError, ValueError):
            return value["intValue"]
    if "doubleValue" in value:
        try:
            return float(value["doubleValue"])
        except (TypeError, ValueError):
            return value["doubleValue"]
    if "boolValue" in value:
        return bool(value["boolValue"])
    if "arrayValue" in value and isinstance(value["arrayValue"], dict):
        return [_otlp_value(item) for item in value["arrayValue"].get("values") or []]
    if "kvlistValue" in value and isinstance(value["kvlistValue"], dict):
        return _normalize_attrs(value["kvlistValue"].get("values") or [])
    return value


def _normalize_attrs(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, list):
        attrs: dict[str, Any] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            key = item.get("key")
            if isinstance(key, str) and key:
                attrs[key] = _otlp_value(item.get("value"))
        return attrs
    return {}


def _ns_or_iso_to_iso(value: Any, fallback: str | None = None) -> str:
    if isinstance(value, str):
        stripped = value.strip()
        if stripped.isdigit():
            value = int(stripped)
        else:
            iso = stripped[:-1] + "+00:00" if stripped.endswith("Z") else stripped
            try:
                dt = datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=UTC)
                return dt.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
            except ValueError:
                pass
    if isinstance(value, list | tuple) and len(value) == 2:
        try:
            secs = int(value[0])
            nanos = int(value[1])
            dt = datetime.fromtimestamp(secs + nanos / 1_000_000_000, tz=UTC)
            return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        except (OSError, OverflowError, TypeError, ValueError):
            pass
    if isinstance(value, int | float) and not isinstance(value, bool):
        num = float(value)
        if num > 1_000_000_000_000_000:
            seconds = num / 1_000_000_000.0
        elif num > 1_000_000_000_000:
            seconds = num / 1_000.0
        else:
            seconds = num
        try:
            dt = datetime.fromtimestamp(seconds, tz=UTC)
            return dt.isoformat(timespec="milliseconds").replace("+00:00", "Z")
        except (OSError, OverflowError, ValueError):
            pass
    return fallback or utc_iso_ms()


def _normalize_span(
    raw: dict[str, Any],
    resource_attrs: dict[str, Any] | None = None,
) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    if resource_attrs:
        attrs.update(resource_attrs)
    attrs.update(_normalize_attrs(raw.get("attributes")))

    start_raw = (
        raw.get("startTimeUnixNano")
        or raw.get("startTime")
        or raw.get("start_time")
        or raw.get("start_ts")
    )
    end_raw = (
        raw.get("endTimeUnixNano")
        or raw.get("endTime")
        or raw.get("end_time")
        or raw.get("end_ts")
        or start_raw
    )
    start_ts = _ns_or_iso_to_iso(start_raw)
    end_ts = _ns_or_iso_to_iso(end_raw, fallback=start_ts)

    events_out: list[dict[str, Any]] = []
    for ev in raw.get("events") or []:
        if not isinstance(ev, dict):
            continue
        events_out.append(
            {
                "name": str(ev.get("name") or ""),
                "ts": _ns_or_iso_to_iso(
                    ev.get("timeUnixNano") or ev.get("time"), fallback=start_ts
                ),
                "attributes": _normalize_attrs(ev.get("attributes")),
            }
        )

    status_raw = raw.get("status")
    status_code = 0
    status_msg = ""
    if isinstance(status_raw, dict):
        raw_code = status_raw.get("code", 0)
        if isinstance(raw_code, int):
            status_code = raw_code
        elif isinstance(raw_code, str) and raw_code.upper() in {"ERROR", "STATUS_CODE_ERROR", "2"}:
            status_code = 2
        msg = status_raw.get("message")
        if isinstance(msg, str):
            status_msg = msg
    elif isinstance(status_raw, str) and status_raw.lower() == "error":
        status_code = 2

    return {
        "trace_id": str(raw.get("traceId") or raw.get("trace_id") or ""),
        "span_id": str(raw.get("spanId") or raw.get("span_id") or ""),
        "parent_span_id": str(raw.get("parentSpanId") or raw.get("parent_span_id") or ""),
        "name": str(raw.get("name") or ""),
        "start_ts": start_ts,
        "end_ts": end_ts,
        "attributes": attrs,
        "events": events_out,
        "status_code": status_code,
        "status_message": status_msg,
    }


def extract_spans(record: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract normalized spans from either an OTLP ExportTraceServiceRequest or flat span."""

    resource_spans = record.get("resourceSpans")
    if isinstance(resource_spans, list):
        spans: list[dict[str, Any]] = []
        for rs in resource_spans:
            if not isinstance(rs, dict):
                continue
            resource_attrs = _normalize_attrs((rs.get("resource") or {}).get("attributes"))
            scope_list = rs.get("scopeSpans") or rs.get("instrumentationLibrarySpans") or []
            if not isinstance(scope_list, list):
                continue
            for ss in scope_list:
                if not isinstance(ss, dict):
                    continue
                for span in ss.get("spans") or []:
                    if isinstance(span, dict):
                        spans.append(_normalize_span(span, resource_attrs))
        return spans

    if "spans" in record and isinstance(record["spans"], list):
        resource_attrs = _normalize_attrs((record.get("resource") or {}).get("attributes"))
        return [
            _normalize_span(span, resource_attrs)
            for span in record["spans"]
            if isinstance(span, dict)
        ]

    if any(key in record for key in ("spanId", "span_id", "name")):
        return [_normalize_span(record)]
    return []


def _int_attr(attrs: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = attrs.get(key)
        if isinstance(val, int) and not isinstance(val, bool):
            return val
        if isinstance(val, float) and val.is_integer():
            return int(val)
        if isinstance(val, str) and val.strip().isdigit():
            return int(val.strip())
    return None


def _str_attr(attrs: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = attrs.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def _parse_json_list_attr(attrs: dict[str, Any], *keys: str) -> list[dict[str, Any]]:
    for key in keys:
        val = attrs.get(key)
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except json.JSONDecodeError:
                continue
        if isinstance(val, list):
            return [item for item in val if isinstance(item, dict)]
    return []


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        if "parts" in msg and isinstance(msg.get("parts"), list):
            normalized.append(msg)
            continue
        content = msg.get("content")
        role = msg.get("role") or "assistant"
        if isinstance(content, str) and content:
            normalized.append({"role": role, "parts": [{"type": "text", "content": content}]})
        else:
            normalized.append(msg)
    return normalized


def _extract_message_text(messages: list[dict[str, Any]]) -> str:
    parts_text: list[str] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            parts_text.append(content.strip())
            continue
        for part in msg.get("parts") or []:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("content") or part.get("text")
                if isinstance(text, str) and text.strip():
                    parts_text.append(text.strip())
    return "\n".join(parts_text)


def _messages_from_events(events: list[dict[str, Any]], *, role: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in events:
        name = ev["name"]
        attrs = ev["attributes"]
        if role == "user" and name in {"gen_ai.user.message", "user_message"}:
            content = _str_attr(attrs, "content", "gen_ai.prompt", "message")
            if content:
                out.append({"role": "user", "parts": [{"type": "text", "content": content}]})
        elif role == "assistant" and name in {
            "gen_ai.assistant.message",
            "gen_ai.choice",
            "assistant_message",
        }:
            content = _str_attr(attrs, "content", "gen_ai.completion", "message.content")
            if content:
                out.append({"role": "assistant", "parts": [{"type": "text", "content": content}]})
    return out


def _span_kind(span: dict[str, Any]) -> str:
    attrs = span["attributes"]
    op = _str_attr(attrs, "gen_ai.operation.name").lower()
    name = span["name"].lower()
    if op == "execute_tool" or name.startswith("execute_tool") or "gen_ai.tool.name" in attrs:
        return "tool"
    if op in {"invoke_agent", "invoke_workflow"} or name.startswith("invoke_agent"):
        return "agent"
    if (
        op == "chat"
        or name.startswith("chat")
        or any(
            k in attrs
            for k in (
                "gen_ai.request.model",
                "gen_ai.response.model",
                "gen_ai.usage.input_tokens",
                "gen_ai.usage.output_tokens",
            )
        )
    ):
        return "chat"
    return "other"


def _sanitize_session_component(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("._-")
    return cleaned or "session"


def _session_id_for_span(span: dict[str, Any]) -> str:
    attrs = span["attributes"]
    sid = _str_attr(attrs, "gen_ai.conversation.id", "copilot.sessionId", "session.id", "sessionId")
    if sid:
        return f"vscode-{_sanitize_session_component(sid)}"
    trace_id = span.get("trace_id") or span.get("span_id") or "unknown"
    return f"vscode-{_sanitize_session_component(trace_id)}"


def _build_usage_dict(attrs: dict[str, Any]) -> UsageDict:
    usage: UsageDict = {}
    inp = _int_attr(attrs, "gen_ai.usage.input_tokens")
    out = _int_attr(attrs, "gen_ai.usage.output_tokens")
    cache_read = _int_attr(
        attrs, "gen_ai.usage.cache_read.input_tokens", "gen_ai.usage.cache_read_input_tokens"
    )
    cache_create = _int_attr(
        attrs,
        "gen_ai.usage.cache_creation.input_tokens",
        "gen_ai.usage.cache_creation_input_tokens",
    )
    reasoning = _int_attr(
        attrs,
        "gen_ai.usage.reasoning.output_tokens",
        "gen_ai.usage.reasoning_output_tokens",
    )
    if inp is not None:
        usage["input_tokens"] = inp
    if out is not None:
        usage["output_tokens"] = out
    if cache_read is not None:
        usage["cache_read_input_tokens"] = cache_read
    if cache_create is not None:
        usage["cache_creation_input_tokens"] = cache_create
    if reasoning is not None:
        usage["reasoning_output_tokens"] = reasoning
    return usage


def _build_turn_from_spans(
    trace_id: str, group: list[dict[str, Any]]
) -> tuple[TurnSpanDict, list[dict[str, Any]], str]:
    sorted_spans = sorted(group, key=lambda s: (s["start_ts"], s["span_id"]))
    agent_span = next((s for s in sorted_spans if _span_kind(s) == "agent"), None)
    chat_spans = [s for s in sorted_spans if _span_kind(s) == "chat"]
    tool_spans = [s for s in sorted_spans if _span_kind(s) == "tool"]

    tools_by_parent: dict[str, list[ToolCallSpanDict]] = defaultdict(list)
    unparented_tools: list[ToolCallSpanDict] = []
    chat_ids = {s["span_id"] for s in chat_spans if s["span_id"]}

    for ts in tool_spans:
        t_attrs = ts["attributes"]
        t_name = (
            _str_attr(t_attrs, "gen_ai.tool.name")
            or ts["name"].removeprefix("execute_tool").strip()
            or "tool"
        )
        t_id = _str_attr(t_attrs, "gen_ai.tool.call.id") or ts["span_id"] or f"tool-{trace_id}"
        tool_dict: ToolCallSpanDict = {
            "tool_call_id": t_id,
            "name": t_name,
            "start_ts": ts["start_ts"],
            "end_ts": ts["end_ts"],
            "attributes": {
                "copilot.source": "vscode_otel",
                **{k: v for k, v in t_attrs.items() if k.startswith("gen_ai.tool.")},
            },
        }
        if ts["status_code"] == 2:
            tool_dict["error"] = (
                ts["status_message"] or _str_attr(t_attrs, "error.type") or "tool error"
            )
        parent = ts["parent_span_id"]
        if parent and parent in chat_ids:
            tools_by_parent[parent].append(tool_dict)
        elif chat_spans:
            preceding = [cs for cs in chat_spans if cs["start_ts"] <= ts["start_ts"]]
            chosen = preceding[-1] if preceding else chat_spans[0]
            chosen_key = chosen["span_id"] or f"chat-idx-{chat_spans.index(chosen)}"
            tools_by_parent[chosen_key].append(tool_dict)
        else:
            unparented_tools.append(tool_dict)

    llm_calls: list[LlmCallSpanDict] = []
    usage_entries: list[dict[str, Any]] = []
    for idx, cs in enumerate(chat_spans):
        c_attrs = cs["attributes"]
        model = _str_attr(c_attrs, "gen_ai.response.model", "gen_ai.request.model") or "unknown"
        provider = _str_attr(c_attrs, "gen_ai.provider.name", "gen_ai.system") or "copilot"
        input_msgs = _normalize_messages(
            _parse_json_list_attr(c_attrs, "gen_ai.input.messages")
            or _messages_from_events(cs["events"], role="user")
        )
        output_msgs = _normalize_messages(
            _parse_json_list_attr(c_attrs, "gen_ai.output.messages")
            or _messages_from_events(cs["events"], role="assistant")
        )
        usage = _build_usage_dict(c_attrs)
        call_id = cs["span_id"] or f"chat-{len(llm_calls)}"
        attached_tools = list(tools_by_parent.get(cs["span_id"] or f"chat-idx-{idx}", []))
        llm_call: LlmCallSpanDict = {
            "call_id": call_id,
            "provider": provider,
            "model": model,
            "start_ts": cs["start_ts"],
            "end_ts": cs["end_ts"],
            "input_messages": input_msgs,
            "output_messages": output_msgs,
            "usage": usage,
            "tool_calls": attached_tools,
            "attributes": {"copilot.source": "vscode_otel"},
        }
        llm_calls.append(llm_call)
        if usage.get("input_tokens") is not None or usage.get("output_tokens") is not None:
            usage_entries.append(
                {
                    "span_id": cs["span_id"],
                    "call_id": call_id,
                    "ts": cs["end_ts"],
                    "provider_name": provider,
                    "response_model": model,
                    "input_tokens": int(usage.get("input_tokens") or 0),
                    "output_tokens": int(usage.get("output_tokens") or 0),
                    "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
                    "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
                    "reasoning_output_tokens": usage.get("reasoning_output_tokens"),
                }
            )

    if unparented_tools:
        synthetic_model = "unknown"
        llm_calls.append(
            {
                "call_id": f"vscode-synthetic-{trace_id or sorted_spans[0]['span_id']}",
                "provider": "copilot",
                "model": synthetic_model,
                "start_ts": sorted_spans[0]["start_ts"],
                "end_ts": sorted_spans[-1]["end_ts"],
                "input_messages": [],
                "output_messages": [],
                "usage": {},
                "tool_calls": unparented_tools,
                "attributes": {"copilot.source": "vscode_otel", "copilot.synthetic_chat": True},
            }
        )

    anchor = agent_span or sorted_spans[0]
    root_attrs = anchor["attributes"]
    cwd = _str_attr(root_attrs, "copilot.workspace_folder", "workspace.path", "cwd")
    turn_id = trace_id or anchor["span_id"] or f"vscode-turn-{anchor['start_ts']}"
    input_message = _extract_message_text(
        _parse_json_list_attr(root_attrs, "gen_ai.input.messages")
    )
    if not input_message:
        input_message = _extract_message_text(_messages_from_events(anchor["events"], role="user"))
    if not input_message and llm_calls:
        input_message = _extract_message_text(llm_calls[0]["input_messages"])

    output_message = _extract_message_text(
        _parse_json_list_attr(root_attrs, "gen_ai.output.messages")
    )
    if not output_message:
        output_message = _extract_message_text(
            _messages_from_events(anchor["events"], role="assistant")
        )
    if not output_message:
        output_message = last_assistant_text(llm_calls)

    any_errored = any(s["status_code"] == 2 for s in sorted_spans)
    turn: TurnSpanDict = {
        "turn_id": turn_id,
        "start_ts": min(s["start_ts"] for s in sorted_spans),
        "end_ts": max(s["end_ts"] for s in sorted_spans),
        "input_message": input_message,
        "output_message": output_message,
        "status": "errored" if any_errored else "completed",
        "llm_calls": llm_calls,
        "permission_requests": [],
        "subagents": [],
        "attributes": {
            "copilot.source": "vscode_otel",
            "thirdeye.source": "vscode",
        },
    }
    return turn, usage_entries, cwd


def _trace_is_ready(
    spans: list[dict[str, Any]],
    *,
    updated_at: float,
    now: float,
    flush_pending: bool,
    pending_idle_s: float,
) -> bool:
    if flush_pending or (now - updated_at >= pending_idle_s):
        return True
    if any(_span_kind(s) == "agent" for s in spans):
        return True
    return all(not s.get("parent_span_id") for s in spans)


def ingest_vscode_otel_file(
    config: Config,
    outfile: Path | None = None,
    *,
    export: bool = True,
    flush_pending: bool = False,
    pending_idle_s: float = 15.0,
) -> dict[str, Any]:
    """Read new OTel JSONL spans from VS Code, record local sessions, and export complete turns."""

    target = outfile or configured_vscode_otel_outfile(config)
    state = _load_ingest_state(config.root)
    files_state: dict[str, Any] = dict(state.get("files") or {})
    seen_list: list[str] = list(state.get("seen_span_keys") or [])
    seen_set = set(seen_list)
    pending_traces: dict[str, Any] = (
        dict(state.get("pending_traces") or {})
        if isinstance(state.get("pending_traces"), dict)
        else {}
    )

    key = str(target)
    file_entry = files_state.get(key) or {}
    raw_file_id = file_entry.get("file_id")
    prior_file_id = (
        (int(raw_file_id[0]), int(raw_file_id[1]))
        if isinstance(raw_file_id, list) and len(raw_file_id) == 2
        else None
    )
    prior_offset = int(file_entry.get("offset") or 0)

    records, next_offset, next_file_id = read_otel_jsonl_lines(
        target,
        offset=prior_offset,
        file_id=prior_file_id,
    )

    now = time.time()
    raw_spans: list[dict[str, Any]] = []
    for record in records:
        raw_spans.extend(extract_spans(record))

    fresh_spans: list[dict[str, Any]] = []
    for span in raw_spans:
        sid = _session_id_for_span(span)
        dedup_key = f"{sid}|{span['trace_id']}|{span['span_id']}|{span['start_ts']}"
        if dedup_key in seen_set:
            continue
        seen_set.add(dedup_key)
        seen_list.append(dedup_key)
        fresh_spans.append(span)

    store = Store(config)
    usage_rows_written = 0
    touched_sessions: list[str] = []

    fresh_by_session: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for span in fresh_spans:
        sid = _session_id_for_span(span)
        fresh_by_session[sid].append(span)

    for sid, session_spans in fresh_by_session.items():
        touched_sessions.append(sid)
        session_path = session_dir(config.root, PLATFORM_NAME, sid)
        first_cwd = ""
        for span in session_spans:
            cwd = _str_attr(span["attributes"], "copilot.workspace_folder", "workspace.path", "cwd")
            if cwd:
                first_cwd = cwd
                break

        writer = store.open_session(sid, platform=PLATFORM_NAME, cwd=first_cwd or "")
        span_seq: dict[str, int] = {}
        last_seq = 0
        new_usage_rows: list[UsageRow] = []
        try:
            for span in session_spans:
                seq = writer.append(
                    "copilot_vscode_otel_span",
                    data=span,
                    ts=span["end_ts"] or span["start_ts"],
                )
                last_seq = seq
                if span.get("span_id"):
                    span_seq[str(span["span_id"])] = seq
        finally:
            writer.close()

        tag_store = TagStore(session_path)
        if "vscode" not in tag_store.unique_tags():
            tag_store.add(0, "vscode", source="auto")

        # Record usage rows immediately against each chat span's exact seq.
        for span in session_spans:
            if _span_kind(span) != "chat":
                continue
            attrs = span["attributes"]
            usage = _build_usage_dict(attrs)
            if usage.get("input_tokens") is None and usage.get("output_tokens") is None:
                continue
            model = _str_attr(attrs, "gen_ai.response.model", "gen_ai.request.model") or "unknown"
            provider = _str_attr(attrs, "gen_ai.provider.name", "gen_ai.system") or "copilot"
            call_id = str(span.get("span_id") or f"chat-{span['start_ts']}")
            seq = span_seq.get(call_id, last_seq)
            new_usage_rows.append(
                UsageRow(
                    session_id=sid,
                    seq=seq,
                    call_id=call_id,
                    ts=span["end_ts"],
                    platform=PLATFORM_NAME,
                    provider_name=provider,
                    response_model=model,
                    input_tokens=int(usage.get("input_tokens") or 0),
                    output_tokens=int(usage.get("output_tokens") or 0),
                    cache_read_input_tokens=usage.get("cache_read_input_tokens"),
                    cache_creation_input_tokens=usage.get("cache_creation_input_tokens"),
                    reasoning_output_tokens=usage.get("reasoning_output_tokens"),
                )
            )
            usage_rows_written += 1

        if new_usage_rows:
            UsageStore(session_path).append(new_usage_rows)

        for span in session_spans:
            trace_id = span["trace_id"] or span["span_id"] or f"span-{span['start_ts']}"
            tkey = f"{sid}|{trace_id}"
            existing = pending_traces.get(tkey)
            if isinstance(existing, dict) and isinstance(existing.get("spans"), list):
                existing["spans"].append(span)
                existing["updated_at"] = now
                if first_cwd and not existing.get("cwd"):
                    existing["cwd"] = first_cwd
            else:
                pending_traces[tkey] = {
                    "sid": sid,
                    "trace_id": trace_id,
                    "cwd": first_cwd,
                    "spans": [span],
                    "updated_at": now,
                }

    can_export = bool(export and config.logfire.enabled and config.logfire.token)
    turns_exported = 0
    ready_keys: list[str] = []
    for tkey, entry in list(pending_traces.items()):
        if not isinstance(entry, dict) or not isinstance(entry.get("spans"), list):
            ready_keys.append(tkey)
            continue
        spans_group = entry["spans"]
        updated_at = float(entry.get("updated_at") or now)
        if not _trace_is_ready(
            spans_group,
            updated_at=updated_at,
            now=now,
            flush_pending=flush_pending,
            pending_idle_s=pending_idle_s,
        ):
            continue
        ready_keys.append(tkey)
        sid = str(entry.get("sid") or "")
        trace_id = str(entry.get("trace_id") or "")
        if not sid or not spans_group:
            continue
        turn, _usage_entries, turn_cwd = _build_turn_from_spans(trace_id, spans_group)
        if export:
            session_path = session_dir(config.root, PLATFORM_NAME, sid)
            otel_export.export_turn(
                config,
                session_path,
                sid,
                PLATFORM_NAME,
                turn_cwd or str(entry.get("cwd") or ""),
                turn,
            )
            if can_export:
                turns_exported += 1

    for tkey in ready_keys:
        pending_traces.pop(tkey, None)

    if len(seen_list) > _MAX_SEEN_IDS:
        seen_list = seen_list[-_MAX_SEEN_IDS:]

    if next_file_id is not None:
        files_state[key] = {"offset": next_offset, "file_id": list(next_file_id)}
    state["files"] = files_state
    state["seen_span_keys"] = seen_list
    state["pending_traces"] = pending_traces
    _save_ingest_state(config.root, state)

    return {
        "outfile": str(target),
        "spans_read": len(fresh_spans),
        "turns_exported": turns_exported,
        "pending_traces": len(pending_traces),
        "usage_rows": usage_rows_written,
        "sessions": sorted(set(touched_sessions)),
    }
