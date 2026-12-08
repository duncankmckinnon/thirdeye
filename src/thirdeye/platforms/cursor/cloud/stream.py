"""SSE stream projection into Thirdeye store and OTel export for Cursor Cloud."""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from thirdeye.config import Config
from thirdeye.meta import read_meta, write_meta
from thirdeye.otel_export import export_turn
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.cursor.cloud.client import CursorCloudClient
from thirdeye.platforms.cursor.cloud.state import (
    ensure_run_state,
    read_cloud_state,
    update_cloud_state,
    validate_agent_id,
    validate_run_id,
)
from thirdeye.platforms.cursor.live_spans import emit_live_interactions
from thirdeye.platforms.cursor.tracing import build_turn
from thirdeye.reader import SessionReader
from thirdeye.store import Store
from thirdeye.tags import TagStore, extract_hashtags
from thirdeye.tracing.model import TurnSpanDict

_PLATFORM = "cursor"

TERMINAL_RUN_STATUSES = frozenset(
    {
        "COMPLETED",
        "FINISHED",
        "ERROR",
        "FAILED",
        "FAILURE",
        "CANCELLED",
        "CANCELED",
        "EXPIRED",
        "ABORTED",
    }
)
ACTIVE_RUN_STATUSES = frozenset(
    {
        "CREATING",
        "RUNNING",
        "IN_PROGRESS",
        "WAITING_FOR_BACKGROUND_WORK",
        "PENDING",
        "QUEUED",
    }
)
ERROR_RUN_STATUSES = frozenset({"ERROR", "FAILED", "FAILURE"})
INTERRUPTED_RUN_STATUSES = frozenset({"CANCELLED", "CANCELED", "EXPIRED", "ABORTED"})

_THINKING_TYPES = frozenset(
    {
        "thinking",
        "thought",
        "thinking_delta",
        "thinking-delta",
        "thought_delta",
        "assistant_thought",
        "reasoning",
        "reasoning_delta",
    }
)
_ASSISTANT_TYPES = frozenset(
    {
        "assistant",
        "assistant_delta",
        "assistant-delta",
        "assistant_text",
        "assistant_message",
        "text",
        "text_delta",
        "text-delta",
        "output_delta",
        "message",
    }
)
_TOOL_START_TYPES = frozenset(
    {
        "tool_call",
        "tool-call-started",
        "tool_call_started",
        "tool_start",
        "toolstart",
    }
)
_TOOL_END_TYPES = frozenset(
    {
        "tool_result",
        "tool-call-completed",
        "tool_call_completed",
        "tool-call-failed",
        "tool_call_failed",
        "tool_end",
        "toolend",
    }
)
_STATUS_TYPES = frozenset(
    {
        "run_status",
        "status",
        "result",
        "done",
        "completed",
        "finished",
        "run_completed",
        "run_failed",
        "run_cancelled",
        "error",
        "failed",
        "cancelled",
        "canceled",
        "expired",
    }
)


@dataclass(frozen=True)
class RunSyncOutcome:
    """Result of syncing or streaming a single Cursor Cloud agent run."""

    agent_id: str
    run_id: str
    status: str
    finalized: bool
    events_written: int
    events_processed: int
    last_event_id: str | None
    turn_stop_seq: int | None
    exported: bool
    cwd: str


OnRunCompleted = Callable[[str, str, RunSyncOutcome], Any]


def _first_str(mapping: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _nested_dict(mapping: dict[str, Any], *keys: str) -> dict[str, Any]:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, dict):
            return val
    return {}


def _extract_text_field(mapping: dict[str, Any], *keys: str) -> str:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val:
            return val
        if isinstance(val, dict):
            nested = _first_str(val, "text", "delta", "content", "output", "summary", "prompt")
            if nested:
                return nested
    return ""


def _extract_int(mapping: dict[str, Any], *keys: str) -> int | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, bool) or val is None:
            continue
        try:
            return int(val)
        except (TypeError, ValueError):
            continue
    return None


def extract_cloud_metadata(
    *sources: dict[str, Any] | None,
) -> dict[str, Any]:
    """Extract repo_url, branch_name, pr_url, cwd, model, duration_ms, usage, prompt, result."""
    repo_url: str | None = None
    branch_name: str | None = None
    pr_url: str | None = None
    cwd: str | None = None
    model: str | None = None
    duration_ms: int | None = None
    prompt = ""
    result = ""
    usage: dict[str, int] = {}

    for src in sources:
        if not isinstance(src, dict):
            continue
        source_obj = _nested_dict(src, "source")
        target_obj = _nested_dict(src, "target")
        git_obj = _nested_dict(src, "git")
        usage_obj = _nested_dict(src, "usage", "tokenUsage", "token_usage")

        if not repo_url:
            repo_url = (
                _first_str(src, "repo_url", "repoUrl", "repository", "repo")
                or _first_str(source_obj, "repository", "repo_url", "repoUrl", "url")
                or _first_str(git_obj, "repo_url", "repoUrl", "repository")
            )
        if not branch_name:
            branch_name = (
                _first_str(src, "branch_name", "branchName", "branch")
                or _first_str(target_obj, "branchName", "branch_name", "branch")
                or _first_str(git_obj, "branch", "branchName", "branch_name")
                or _first_str(source_obj, "ref", "branch")
            )
        if not pr_url:
            pr_url = (
                _first_str(src, "pr_url", "prUrl", "pullRequestUrl", "pull_request_url")
                or _first_str(target_obj, "prUrl", "pr_url", "pullRequestUrl")
                or _first_str(git_obj, "pr_url", "prUrl", "pullRequestUrl")
            )
        if not cwd:
            cwd = _first_str(
                src,
                "cwd",
                "workspace_path",
                "workspacePath",
                "workspace",
                "working_dir",
                "workingDir",
            )
        if not model:
            model = _first_str(src, "model", "model_name", "modelName", "model_id", "modelId")
        if duration_ms is None:
            duration_ms = _extract_int(src, "duration_ms", "durationMs", "duration")
        if not prompt:
            prompt = _extract_text_field(src, "prompt", "input", "task", "user_message")
            if not prompt and source_obj:
                prompt = _extract_text_field(source_obj, "prompt", "text")
        if not result:
            result = _extract_text_field(
                src,
                "result",
                "summary",
                "output",
                "response",
                "finalResponse",
                "final_response",
            )

        for target_key, candidates in (
            ("input_tokens", ("input_tokens", "inputTokens")),
            ("output_tokens", ("output_tokens", "outputTokens")),
            ("cache_read_tokens", ("cache_read_tokens", "cacheReadTokens")),
            ("cache_write_tokens", ("cache_write_tokens", "cacheWriteTokens")),
        ):
            if target_key not in usage:
                val = _extract_int(src, *candidates)
                if val is None and usage_obj:
                    val = _extract_int(usage_obj, *candidates)
                if val is not None:
                    usage[target_key] = val

    return {
        "repo_url": repo_url,
        "branch_name": branch_name,
        "pr_url": pr_url,
        "cwd": cwd,
        "model": model or "",
        "duration_ms": duration_ms,
        "usage": usage,
        "prompt": prompt,
        "result": result,
    }


def ensure_cloud_tags(
    config: Config,
    agent_id: str,
    seq: int,
    *,
    prompt_text: str | None = None,
) -> None:
    """Ensure the session is tagged with 'cloud' and any #hashtags from prompt."""
    try:
        sd = session_dir(config.root, _PLATFORM, agent_id)
        tags = TagStore(sd)
        existing = tags.unique_tags() if tags.path.exists() else set()
        added = False
        if "cloud" not in existing:
            tags.add(seq, "cloud", source="auto")
            existing.add("cloud")
            added = True
        if prompt_text:
            for tag in sorted(extract_hashtags(prompt_text)):
                if tag not in existing:
                    tags.add(seq, tag, source="auto")
                    existing.add(tag)
                    added = True
        if added:
            mp = meta_path(sd)
            meta = read_meta(mp)
            if meta is not None:
                meta.tag_count = tags.tagged_seq_count()
                write_meta(mp, meta)
    except Exception:
        pass


def normalize_stop_status(raw_status: str) -> str:
    upper = raw_status.strip().upper()
    if upper in ERROR_RUN_STATUSES:
        return "error"
    if upper in INTERRUPTED_RUN_STATUSES:
        return "cancelled"
    return "completed"


def finalize_and_export_turn(
    config: Config,
    *,
    sd: Path,
    agent_id: str,
    run_id: str,
    cwd: str,
    stop_seq: int,
    raw_status: str,
    repo_url: str | None,
    branch_name: str | None,
    pr_url: str | None,
    export: bool,
) -> bool:
    """Build the Cursor turn, attach cloud attributes, and export if enabled."""
    turn: TurnSpanDict | None = build_turn(
        session_dir_=sd,
        session_id=agent_id,
        generation_id=run_id,
        stop_seq=stop_seq,
    )
    if turn is None:
        return False

    attrs = turn.setdefault("attributes", {})
    if "thirdeye.cursor.hosting" not in attrs:
        attrs["thirdeye.cursor.hosting"] = "cloud"
    attrs["cursor.cloud.agent_id"] = agent_id
    attrs["cursor.cloud.run_id"] = run_id
    if pr_url:
        attrs["cursor.cloud.pr_url"] = pr_url
    if branch_name:
        attrs["cursor.cloud.branch"] = branch_name
    if repo_url:
        attrs["cursor.cloud.repo_url"] = repo_url

    upper = raw_status.strip().upper()
    if upper in ERROR_RUN_STATUSES:
        turn["status"] = "errored"
    elif upper in INTERRUPTED_RUN_STATUSES:
        turn["status"] = "interrupted"

    if export:
        export_turn(config, sd, agent_id, _PLATFORM, cwd, turn)
        return bool(config.logfire.enabled and config.logfire.token)
    return False


_TERMINAL_TOOL_STATUSES = frozenset(
    {
        "completed",
        "succeeded",
        "success",
        "finished",
        "done",
        "error",
        "failed",
        "failure",
    }
)
_FAILED_TOOL_STATUSES = frozenset({"error", "failed", "failure"})


def _classify_tool_call_dict(
    data: dict[str, Any], tc: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    merged = {**data, **tc}
    tc_status = str(tc.get("status") or "").strip().lower()
    if tc_status in _FAILED_TOOL_STATUSES:
        return "tool-call-failed", merged
    if tc_status in _TERMINAL_TOOL_STATUSES or any(
        k in tc for k in ("result", "output", "tool_output", "toolOutput")
    ):
        return "tool-call-completed", merged
    return "tool-call-started", merged


def _unwrap_interaction(sse_event: str, data: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    ev_lower = sse_event.strip().lower()
    explicit_type = data.get("type") or data.get("kind") or data.get("event")
    if explicit_type:
        raw_type = str(explicit_type)
    elif ev_lower and ev_lower != "message":
        raw_type = ev_lower
    else:
        raw_type = str(data.get("subtype") or ev_lower)
    kind_lower = raw_type.strip().lower()

    if ev_lower == "interaction_update" or kind_lower == "interaction_update":
        nested_type = _first_str(data, "subtype", "kind", "interaction_type", "interactionType")
        if nested_type:
            kind_lower = nested_type.lower()
        for key in ("toolCallStarted", "tool-call-started", "tool_call_started"):
            if isinstance(data.get(key), dict):
                merged = {**data, **data[key]}
                return "tool-call-started", merged
        for key in ("toolCallCompleted", "tool-call-completed", "tool_call_completed"):
            if isinstance(data.get(key), dict):
                merged = {**data, **data[key]}
                return "tool-call-completed", merged
        if isinstance(data.get("thinking"), dict):
            return "thinking", {**data, **data["thinking"]}
        if isinstance(data.get("assistant"), dict):
            return "assistant", {**data, **data["assistant"]}
        if isinstance(data.get("tool_call"), dict):
            return _classify_tool_call_dict(data, data["tool_call"])

    if kind_lower in {"tool_call", "tool-call"}:
        subtype = str(data.get("subtype") or "").strip().lower()
        nested_tc = data.get("tool_call")
        payload = {**data, **nested_tc} if isinstance(nested_tc, dict) else data
        if subtype in {"completed", "finished", "result"}:
            return "tool-call-completed", payload
        if subtype in {"failed", "error"}:
            return "tool-call-failed", payload
        if subtype in {"started", "start"}:
            return "tool-call-started", payload
        if isinstance(nested_tc, dict):
            return _classify_tool_call_dict(data, nested_tc)

    if isinstance(data.get("toolCallStarted"), dict):
        return "tool-call-started", {**data, **data["toolCallStarted"]}
    if isinstance(data.get("toolCallCompleted"), dict):
        return "tool-call-completed", {**data, **data["toolCallCompleted"]}
    return kind_lower, data


def _extract_tool_call_id(payload: dict[str, Any]) -> str:
    return (
        _first_str(
            payload,
            "tool_call_id",
            "toolCallId",
            "tool_use_id",
            "toolUseId",
            "call_id",
            "callId",
            "id",
        )
        or ""
    )


def _extract_tool_name(payload: dict[str, Any]) -> str:
    return _first_str(payload, "tool_name", "toolName", "name", "tool") or "unknown"


def _format_error_value(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        nested = _first_str(value, "message", "detail", "error", "reason", "msg")
        if nested:
            return nested
        if value:
            return json.dumps(value, sort_keys=True)
        return ""
    if isinstance(value, bool):
        return ""
    if value is not None:
        return str(value).strip()
    return ""


def _extract_tool_error(payload: dict[str, Any], kind: str) -> tuple[bool, str]:
    status = str(payload.get("status") or "").strip().lower()
    is_err = (
        kind in {"tool-call-failed", "tool_call_failed"}
        or status in _FAILED_TOOL_STATUSES
        or payload.get("is_error") is True
        or payload.get("isError") is True
    )
    err_msg = ""
    for key in ("error", "error_message", "errorMessage"):
        val = payload.get(key)
        if isinstance(val, bool):
            if val:
                is_err = True
            continue
        formatted = _format_error_value(val)
        if formatted:
            is_err = True
            if not err_msg:
                err_msg = formatted

    exit_code = _extract_int(payload, "exit_code", "exitCode")
    if exit_code is not None and exit_code != 0:
        is_err = True

    if is_err and not err_msg:
        msg = _first_str(payload, "message")
        if msg:
            err_msg = msg
        elif exit_code is not None and exit_code != 0:
            err_msg = f"exit code {exit_code}"
        else:
            err_msg = "tool failed"
    return is_err, err_msg


def stream_run_to_store(
    config: Config,
    client: CursorCloudClient,
    agent_id: str,
    run_id: str,
    *,
    agent_meta: dict[str, Any] | None = None,
    run_meta: dict[str, Any] | None = None,
    export: bool = True,
    on_run_completed: OnRunCompleted | None = None,
) -> RunSyncOutcome:
    """Stream one active Cursor Cloud run via SSE into Store and export when completed."""
    validate_agent_id(agent_id)
    validate_run_id(run_id)

    meta_info = extract_cloud_metadata(run_meta, agent_meta)
    initial_state = read_cloud_state(config.root, agent_id)
    repo_url: str | None = meta_info["repo_url"] or initial_state.get("repo_url")
    branch_name: str | None = meta_info["branch_name"] or initial_state.get("branch_name")
    pr_url: str | None = meta_info["pr_url"] or initial_state.get("pr_url")
    cwd: str = meta_info["cwd"] or repo_url or os.getcwd()

    existing_run = initial_state["runs"].get(run_id, {})
    if existing_run.get("finalized"):
        return RunSyncOutcome(
            agent_id=agent_id,
            run_id=run_id,
            status=str(existing_run.get("status") or "COMPLETED"),
            finalized=True,
            events_written=0,
            events_processed=0,
            last_event_id=existing_run.get("last_event_id"),
            turn_stop_seq=existing_run.get("turn_stop_seq"),
            exported=False,
            cwd=cwd,
        )

    initial_last_event_id: str | None = existing_run.get("last_event_id")
    last_event_id: str | None = initial_last_event_id
    skipping_replay = initial_last_event_id is not None
    seen_tool_call_ids: set[str] = set(existing_run.get("seen_tool_call_ids") or [])
    open_tool_call_ids: set[str] = set(existing_run.get("open_tool_call_ids") or [])
    user_message_emitted = bool(existing_run.get("user_message_emitted", False))
    assistant_message_emitted = bool(existing_run.get("assistant_message_emitted", False))
    run_status = str(
        (run_meta or {}).get("status") or existing_run.get("status") or "RUNNING"
    ).upper()

    store = Store(config)
    sd = session_dir(config.root, _PLATFORM, agent_id)
    emitted_assistant_texts: set[str] = set()
    if assistant_message_emitted and sd.is_dir():
        try:
            for existing_ev in SessionReader(sd).iter_events():
                if existing_ev.get("t") != "assistant_message":
                    continue
                ev_data = existing_ev.get("data")
                if (
                    isinstance(ev_data, dict)
                    and ev_data.get("generation_id") == run_id
                    and isinstance(ev_data.get("text"), str)
                ):
                    emitted_assistant_texts.add(ev_data["text"])
        except Exception:
            pass

    thought_buf: list[str] = []
    assistant_buf: list[str] = []
    thought_model = ""
    assistant_model = ""
    latest_model: str = meta_info["model"]
    latest_usage: dict[str, int] = dict(meta_info["usage"])
    latest_duration_ms: int | None = meta_info["duration_ms"]
    terminal_status: str | None = None
    events_written = 0
    events_processed = 0
    turn_stop_seq: int | None = existing_run.get("turn_stop_seq")

    def _emit_user_message_once(prompt_text: str) -> None:
        nonlocal user_message_emitted, events_written
        if user_message_emitted or not prompt_text:
            return
        seq = store.append_event(
            session_id=agent_id,
            platform=_PLATFORM,
            cwd=cwd,
            t="user_message",
            data={
                "prompt": prompt_text,
                "generation_id": run_id,
                "cursor_hosting": "cloud",
            },
        )
        events_written += 1
        user_message_emitted = True
        ensure_cloud_tags(config, agent_id, seq, prompt_text=prompt_text)

    def _flush_thought() -> None:
        nonlocal events_written, thought_model
        if not thought_buf:
            return
        text = "".join(thought_buf)
        thought_buf.clear()
        payload: dict[str, Any] = {
            "text": text,
            "generation_id": run_id,
            "cursor_hosting": "cloud",
        }
        chosen_model = thought_model or latest_model
        if chosen_model:
            payload["model"] = chosen_model
        thought_model = ""
        seq = store.append_event(
            session_id=agent_id,
            platform=_PLATFORM,
            cwd=cwd,
            t="assistant_thought",
            data=payload,
        )
        events_written += 1
        ensure_cloud_tags(config, agent_id, seq)
        if export:
            emit_live_interactions(config, sd, agent_id, cwd, run_id, seq)

    def _flush_assistant() -> None:
        nonlocal events_written, assistant_model, assistant_message_emitted
        if not assistant_buf:
            return
        text = "".join(assistant_buf)
        assistant_buf.clear()
        payload: dict[str, Any] = {
            "text": text,
            "generation_id": run_id,
            "cursor_hosting": "cloud",
        }
        chosen_model = assistant_model or latest_model
        if chosen_model:
            payload["model"] = chosen_model
        assistant_model = ""
        seq = store.append_event(
            session_id=agent_id,
            platform=_PLATFORM,
            cwd=cwd,
            t="assistant_message",
            data=payload,
        )
        events_written += 1
        assistant_message_emitted = True
        emitted_assistant_texts.add(text)
        ensure_cloud_tags(config, agent_id, seq)
        if export:
            emit_live_interactions(config, sd, agent_id, cwd, run_id, seq)

    def _persist_state(*, finalized: bool) -> None:
        def _mutate(state: dict[str, Any]) -> None:
            if repo_url:
                state["repo_url"] = repo_url
            if branch_name:
                state["branch_name"] = branch_name
            if pr_url:
                state["pr_url"] = pr_url
            entry = ensure_run_state(state, run_id)
            entry["status"] = terminal_status or run_status
            entry["finalized"] = finalized
            entry["last_event_id"] = last_event_id
            entry["seen_tool_call_ids"] = sorted(seen_tool_call_ids)
            entry["open_tool_call_ids"] = sorted(open_tool_call_ids)
            entry["user_message_emitted"] = user_message_emitted
            entry["assistant_message_emitted"] = assistant_message_emitted
            if turn_stop_seq is not None:
                entry["turn_stop_seq"] = turn_stop_seq

        update_cloud_state(config.root, agent_id, _mutate)

    if meta_info["prompt"]:
        _emit_user_message_once(meta_info["prompt"])

    stream_finished_cleanly = False
    try:
        for sse in client.stream_run(agent_id, run_id, last_event_id=initial_last_event_id):
            if skipping_replay and sse.id is not None and sse.id == initial_last_event_id:
                continue
            skipping_replay = False
            events_processed += 1
            if sse.id is not None:
                last_event_id = sse.id

            raw_data = sse.data if isinstance(sse.data, dict) else {"text": sse.data}
            ev_meta = extract_cloud_metadata(raw_data)
            if ev_meta["repo_url"]:
                repo_url = ev_meta["repo_url"]
            if ev_meta["branch_name"]:
                branch_name = ev_meta["branch_name"]
            if ev_meta["pr_url"]:
                pr_url = ev_meta["pr_url"]
            if ev_meta["model"]:
                latest_model = ev_meta["model"]
            if ev_meta["usage"]:
                latest_usage.update(ev_meta["usage"])
            if ev_meta["duration_ms"] is not None:
                latest_duration_ms = ev_meta["duration_ms"]

            kind, payload = _unwrap_interaction(sse.event, raw_data)

            if kind in {"user_message", "prompt", "user"}:
                prompt_text = _extract_text_field(payload, "prompt", "input", "text", "content")
                _emit_user_message_once(prompt_text)
                continue

            if kind in _THINKING_TYPES:
                if assistant_buf:
                    _flush_assistant()
                delta = _extract_text_field(
                    payload, "delta", "text", "content", "chunk", "thinking"
                )
                if delta:
                    thought_buf.append(delta)
                if ev_meta["model"]:
                    thought_model = ev_meta["model"]
                continue

            if kind in _ASSISTANT_TYPES:
                if thought_buf:
                    _flush_thought()
                delta = _extract_text_field(
                    payload, "delta", "text", "content", "output", "response", "chunk", "assistant"
                )
                if delta:
                    assistant_buf.append(delta)
                if ev_meta["model"]:
                    assistant_model = ev_meta["model"]
                continue

            if kind in _TOOL_START_TYPES:
                _flush_thought()
                _flush_assistant()
                call_id = _extract_tool_call_id(payload)
                if call_id and (call_id in open_tool_call_ids or call_id in seen_tool_call_ids):
                    continue
                tool_name = _extract_tool_name(payload)
                tool_data: dict[str, Any] = {
                    "tool_name": tool_name,
                    "generation_id": run_id,
                    "cursor_hosting": "cloud",
                }
                if call_id:
                    tool_data["tool_call_id"] = call_id
                    open_tool_call_ids.add(call_id)
                for key in (
                    "tool_input",
                    "toolInput",
                    "arguments",
                    "input",
                    "command",
                    "file_path",
                    "filePath",
                    "path",
                ):
                    if key in payload and payload[key] is not None:
                        tool_data[key] = payload[key]
                seq = store.append_event(
                    session_id=agent_id,
                    platform=_PLATFORM,
                    cwd=cwd,
                    t="tool_call",
                    data=tool_data,
                )
                events_written += 1
                ensure_cloud_tags(config, agent_id, seq)
                continue

            if kind in _TOOL_END_TYPES:
                _flush_thought()
                _flush_assistant()
                call_id = _extract_tool_call_id(payload)
                if call_id and call_id in seen_tool_call_ids:
                    continue
                tool_name = _extract_tool_name(payload)
                result_data: dict[str, Any] = {
                    "tool_name": tool_name,
                    "generation_id": run_id,
                    "cursor_hosting": "cloud",
                }
                if call_id:
                    result_data["tool_call_id"] = call_id
                    seen_tool_call_ids.add(call_id)
                    open_tool_call_ids.discard(call_id)
                for key in (
                    "tool_output",
                    "toolOutput",
                    "result",
                    "output",
                    "stdout",
                    "response",
                    "edits",
                    "diff",
                ):
                    if key in payload and payload[key] is not None:
                        result_data[key] = payload[key]
                exit_code = _extract_int(payload, "exit_code", "exitCode")
                if exit_code is not None:
                    result_data["exit_code"] = exit_code
                tool_duration = _extract_int(payload, "duration_ms", "durationMs", "duration")
                if tool_duration is not None:
                    result_data["duration_ms"] = tool_duration
                is_err, err_msg = _extract_tool_error(payload, kind)
                if is_err:
                    result_data["is_error"] = True
                    result_data["error"] = err_msg
                seq = store.append_event(
                    session_id=agent_id,
                    platform=_PLATFORM,
                    cwd=cwd,
                    t="tool_result",
                    data=result_data,
                )
                events_written += 1
                ensure_cloud_tags(config, agent_id, seq)
                if export:
                    emit_live_interactions(config, sd, agent_id, cwd, run_id, seq)
                continue

            if (
                kind in _STATUS_TYPES
                or str(payload.get("status") or "").upper() in TERMINAL_RUN_STATUSES
            ):
                status_candidate = str(payload.get("status") or "").strip().upper()
                if not status_candidate:
                    subtype = str(payload.get("subtype") or "").strip().lower()
                    if subtype in {"cancelled", "canceled", "aborted"}:
                        status_candidate = "CANCELLED"
                    elif subtype in {"error", "failed", "failure"}:
                        status_candidate = "FAILED"
                    elif payload.get("is_error") is True or payload.get("isError") is True:
                        status_candidate = "FAILED"
                    elif subtype in {"success", "completed"}:
                        status_candidate = "COMPLETED"
                    elif kind == "result" and (
                        payload.get("is_error") is False or payload.get("isError") is False
                    ):
                        status_candidate = "COMPLETED"
                    elif kind in {"done", "completed", "finished", "run_completed", "result"}:
                        status_candidate = "COMPLETED"
                    elif kind in {"error", "failed", "run_failed"}:
                        status_candidate = "FAILED"
                    elif kind in {"cancelled", "canceled", "run_cancelled"}:
                        status_candidate = "CANCELLED"
                    elif kind == "expired":
                        status_candidate = "EXPIRED"
                if status_candidate:
                    run_status = status_candidate
                if status_candidate in TERMINAL_RUN_STATUSES:
                    terminal_status = status_candidate
                    final_text = _extract_text_field(
                        payload, "result", "output", "summary", "response", "text"
                    )
                    if (
                        final_text
                        and not assistant_buf
                        and final_text not in emitted_assistant_texts
                    ):
                        assistant_buf.append(final_text)
                continue

        stream_finished_cleanly = True
    finally:
        _flush_thought()
        _flush_assistant()
        if not stream_finished_cleanly or terminal_status is None:
            _persist_state(finalized=False)

    if terminal_status is None:
        return RunSyncOutcome(
            agent_id=agent_id,
            run_id=run_id,
            status=run_status,
            finalized=False,
            events_written=events_written,
            events_processed=events_processed,
            last_event_id=last_event_id,
            turn_stop_seq=turn_stop_seq,
            exported=False,
            cwd=cwd,
        )

    if turn_stop_seq is None:
        stop_payload: dict[str, Any] = {
            "generation_id": run_id,
            "cursor_hosting": "cloud",
            "status": normalize_stop_status(terminal_status),
        }
        if latest_model:
            stop_payload["model"] = latest_model
        if latest_duration_ms is not None:
            stop_payload["duration_ms"] = latest_duration_ms
        stop_payload.update(latest_usage)

        turn_stop_seq = store.append_event(
            session_id=agent_id,
            platform=_PLATFORM,
            cwd=cwd,
            t="turn_stop",
            data=stop_payload,
        )
        events_written += 1
        ensure_cloud_tags(config, agent_id, turn_stop_seq)
        _persist_state(finalized=False)

    exported = finalize_and_export_turn(
        config,
        sd=sd,
        agent_id=agent_id,
        run_id=run_id,
        cwd=cwd,
        stop_seq=turn_stop_seq,
        raw_status=terminal_status,
        repo_url=repo_url,
        branch_name=branch_name,
        pr_url=pr_url,
        export=export,
    )
    _persist_state(finalized=True)

    outcome = RunSyncOutcome(
        agent_id=agent_id,
        run_id=run_id,
        status=terminal_status,
        finalized=True,
        events_written=events_written,
        events_processed=events_processed,
        last_event_id=last_event_id,
        turn_stop_seq=turn_stop_seq,
        exported=exported,
        cwd=cwd,
    )
    if on_run_completed is not None:
        on_run_completed(agent_id, run_id, outcome)
    return outcome
