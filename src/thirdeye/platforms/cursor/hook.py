"""Fail-open dispatcher for Cursor IDE and CLI hooks."""

from __future__ import annotations

import io
import json
import os
import sys
from collections.abc import Callable, Sequence
from typing import Any

from thirdeye.config import Config
from thirdeye.env_capture import capture_env, env_to_tag
from thirdeye.meta import read_meta, write_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.cursor.constants import (
    DEDICATED_AFTER_TOOL_NAMES,
    MCP_TOOL_NAMES,
    READ_TOOL_NAMES,
    SHELL_TOOL_NAMES,
    STRIP_KEYS,
    is_cloud_hosting,
)
from thirdeye.platforms.cursor.install import should_skip_project_hook
from thirdeye.platforms.cursor.tracing import bogus_generation_id, format_error_value
from thirdeye.platforms.provenance import foreign_payload_reason
from thirdeye.store import Store
from thirdeye.tags import TagStore, extract_hashtags
from thirdeye.usage.errlog import log_capture_error

_PLATFORM = "cursor"


def _read_stdin() -> dict[str, Any]:
    try:
        buffer = getattr(sys.stdin, "buffer", None)
        if buffer is None:
            raw = sys.stdin.read()
        else:
            raw = io.TextIOWrapper(buffer, encoding="utf-8").read()
    except (OSError, ValueError):
        return {}
    if not raw:
        return {}
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _get_str(payload: dict[str, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def _event_name(payload: dict[str, Any]) -> str:
    return _get_str(payload, "hook_event_name", "hookEventName", "event_name", "eventName")


def _session_id(payload: dict[str, Any]) -> str:
    return _get_str(payload, "conversation_id", "conversationId")


def _generation_id(payload: dict[str, Any]) -> str:
    return _get_str(payload, "generation_id", "generationId")


def _cwd(payload: dict[str, Any]) -> str:
    explicit = payload.get("cwd")
    if explicit:
        return str(explicit)
    roots = payload.get("workspace_roots")
    if isinstance(roots, list) and roots:
        return str(roots[0])
    return os.getcwd()


def _strip(payload: dict[str, Any]) -> dict[str, Any]:
    session_id = _session_id(payload)
    generation_id = _generation_id(payload)
    omit_gen = {"generation_id", "generationId"}
    data = {
        key: value
        for key, value in payload.items()
        if key not in STRIP_KEYS and key not in omit_gen
    }
    if generation_id and not bogus_generation_id(generation_id, session_id):
        data["generation_id"] = generation_id
    if is_cloud_hosting():
        data["cursor_hosting"] = "cloud"
    return data


def _ensure_session_tags(config: Config, session_id: str, seq: int) -> None:
    """Capture env-derived and cloud hosting tags once for a session."""
    try:
        to_add: list[str] = []
        captured = capture_env(config.capture_env_patterns)
        for name, value in captured.items():
            tag = env_to_tag(name, value)
            if tag is not None:
                to_add.append(tag)
        if is_cloud_hosting():
            to_add.append("cloud")
        if not to_add:
            return
        sd = session_dir(config.root, _PLATFORM, session_id)
        tags = TagStore(sd)
        existing = tags.unique_tags() if tags.path.exists() else set()
        added = False
        for tag in to_add:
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


def _emit(
    payload: dict[str, Any], event_type: str, extra: dict[str, Any] | None = None
) -> int | None:
    session_id = _session_id(payload)
    if not session_id:
        return None
    data = _strip(payload)
    if extra:
        data.update(extra)
    config = Config.load()
    seq = Store(config).append_event(
        session_id=session_id,
        platform=_PLATFORM,
        cwd=_cwd(payload),
        t=event_type,
        data=data,
    )
    if seq is not None and (seq == 0 or event_type == "session_start"):
        _ensure_session_tags(config, session_id, seq)
    return seq


_PERMISSION_ALLOW_EVENTS = frozenset(
    {
        "beforeShellExecution",
        "beforeMCPExecution",
        "beforeReadFile",
        "beforeTabFileRead",
        "preToolUse",
    }
)


def _print_permissive(event: str) -> None:
    output = sys.__stdout__ or sys.stdout
    if event == "beforeSubmitPrompt":
        payload = '{"continue": true, "permission": "allow"}'
    elif event in _PERMISSION_ALLOW_EVENTS or event.startswith("before"):
        payload = '{"permission": "allow"}'
    else:
        payload = '{"continue": true}'
    try:
        output.write(payload)
        output.flush()
    except Exception:
        pass


def _session_start(payload: dict[str, Any]) -> None:
    _emit(payload, "session_start")


def _session_end(payload: dict[str, Any]) -> None:
    session_id = _session_id(payload)
    if not session_id:
        return
    from thirdeye.writer import utc_iso_ms

    pre_end_ts = utc_iso_ms()
    config = Config.load()
    fallback_ran = False
    try:
        if _session_needs_fallback(config, session_id):
            fallback_ran = True
            _finalize_turn(
                payload,
                capture_usage=False,
                error_phase="cursor_session_end_export",
                session_wide=True,
            )
    except Exception as exc:
        try:
            log_capture_error(
                thirdeye_home=config.root,
                phase="cursor_session_end_export",
                error=exc,
                platform=_PLATFORM,
                session_id=session_id,
            )
        except Exception:
            pass
    seq = _emit(payload, "session_end")
    if seq is not None:
        _capture_usage(config, session_id, payload, seq)
    if not fallback_ran:
        from thirdeye.otel_export import _sync_mode_enabled
        from thirdeye.platforms.cursor.cloud.admin_usage import (
            resolve_admin_api_key,
            should_poll_mid_run,
        )

        sd = session_dir(config.root, _PLATFORM, session_id)
        if resolve_admin_api_key(config) and should_poll_mid_run(sd, debounce_s=10.0):
            sync_mode = _sync_mode_enabled()
            turn_start_ts = _resolve_turn_start_ts(
                sd,
                session_id,
                generation_id=_generation_id(payload),
                stop_seq=seq,
                session_wide=True,
                fallback_ts=pre_end_ts,
            )
            _enqueue_admin_usage(
                payload,
                force=True,
                wait=sync_mode,
                turn_start_ts=turn_start_ts,
                retry_delays=(1.5,) if sync_mode else (5.0, 20.0),
            )
    Store(config).close_session(session_id, platform=_PLATFORM)


def _session_needs_fallback(config: Config, session_id: str) -> bool:
    from thirdeye.reader import SessionReader

    sd = session_dir(config.root, _PLATFORM, session_id)
    if not sd.is_dir():
        return False
    events = list(SessionReader(sd).iter_events())
    return bool(events) and not any(event.get("t") == "turn_stop" for event in events)


def _before_submit(payload: dict[str, Any]) -> None:
    seq = _emit(payload, "user_message")
    session_id = _session_id(payload)
    if seq is None or not session_id:
        return
    try:
        prompt = _get_str(payload, "prompt", "input", "text")
        found = extract_hashtags(prompt)
        if not found:
            return
        config = Config.load()
        sd = session_dir(config.root, _PLATFORM, session_id)
        tags = TagStore(sd)
        for tag in found:
            tags.add(seq, tag, source="auto")
        meta = read_meta(meta_path(sd))
        if meta is not None:
            meta.tag_count = tags.tagged_seq_count()
            write_meta(meta_path(sd), meta)
    except Exception:
        pass


def _after_thought(payload: dict[str, Any]) -> None:
    seq = _emit(payload, "assistant_thought")
    _emit_live(payload, seq)
    _finalize_background_subagents(payload)


def _after_response(payload: dict[str, Any]) -> None:
    seq = _emit(payload, "assistant_message")
    _emit_live(payload, seq)
    _finalize_background_subagents(payload)
    _enqueue_admin_usage(payload, force=False, wait=False)


def _tool_name(payload: dict[str, Any], default: str) -> str:
    return _get_str(payload, "tool_name", "toolName", "name", "tool", default=default)


def _before_shell(payload: dict[str, Any]) -> None:
    _emit(payload, "tool_call", {"tool_name": "shell", "cursor_tool_family": "shell"})


def _after_shell(payload: dict[str, Any]) -> None:
    seq = _emit(payload, "tool_result", {"tool_name": "shell", "cursor_tool_family": "shell"})
    _emit_live(payload, seq)


def _before_mcp(payload: dict[str, Any]) -> None:
    name = _tool_name(payload, "mcp")
    _emit(payload, "tool_call", {"tool_name": name, "cursor_tool_family": "mcp"})


def _after_mcp(payload: dict[str, Any]) -> None:
    name = _tool_name(payload, "mcp")
    seq = _emit(payload, "tool_result", {"tool_name": name, "cursor_tool_family": "mcp"})
    _emit_live(payload, seq)


def _instant_tool(payload: dict[str, Any], event_type: str, name: str) -> None:
    seq = _emit(payload, event_type, {"tool_name": name, "cursor_instant": True})
    _emit_live(payload, seq)


def _before_read(payload: dict[str, Any]) -> None:
    _emit(
        payload,
        "tool_call",
        {"tool_name": "read_file", "cursor_tool_family": "read_file"},
    )


def _emit_live(payload: dict[str, Any], seq: int | None) -> None:
    session_id = _session_id(payload)
    generation_id = _generation_id(payload)
    if seq is None or not session_id or not generation_id:
        return
    try:
        from thirdeye.platforms.cursor.live_spans import emit_live_interactions

        config = Config.load()
        emit_live_interactions(
            config,
            session_dir(config.root, _PLATFORM, session_id),
            session_id,
            _cwd(payload),
            generation_id,
            seq,
        )
    except Exception:
        pass


def _pre_tool_use(payload: dict[str, Any]) -> None:
    name = _tool_name(payload, "unknown")
    normalized_name = name.lower()
    if normalized_name in READ_TOOL_NAMES:
        return
    if normalized_name in MCP_TOOL_NAMES and is_cloud_hosting():
        _emit(payload, "tool_call", {"tool_name": name, "cursor_tool_family": "mcp"})
        return
    if normalized_name in DEDICATED_AFTER_TOOL_NAMES:
        return
    seq = _emit(payload, "tool_call", {"tool_name": name})
    if normalized_name == "task":
        _emit_task_parent(payload, seq)


def _post_tool_use(payload: dict[str, Any]) -> None:
    name = _tool_name(payload, "unknown")
    normalized_name = name.lower()
    if normalized_name in READ_TOOL_NAMES:
        seq = _emit(
            payload,
            "tool_result",
            {"tool_name": "read_file", "cursor_tool_family": "read_file"},
        )
        _emit_live(payload, seq)
        return
    if normalized_name in MCP_TOOL_NAMES and is_cloud_hosting():
        seq = _emit(
            payload,
            "tool_result",
            {"tool_name": name, "cursor_tool_family": "mcp"},
        )
        _emit_live(payload, seq)
        return
    if normalized_name in DEDICATED_AFTER_TOOL_NAMES:
        return
    seq = _emit(payload, "tool_result", {"tool_name": name})
    _emit_live(payload, seq)


def _normalize_tool_extra(payload: dict[str, Any]) -> dict[str, Any]:
    name = _tool_name(payload, "unknown")
    normalized_name = name.lower()
    if normalized_name in READ_TOOL_NAMES:
        return {"tool_name": "read_file", "cursor_tool_family": "read_file"}
    if normalized_name in SHELL_TOOL_NAMES:
        return {"tool_name": "shell", "cursor_tool_family": "shell"}
    if normalized_name in MCP_TOOL_NAMES:
        return {"tool_name": name, "cursor_tool_family": "mcp"}
    return {"tool_name": name}


def _has_nonempty_structured_error(value: Any) -> bool:
    return isinstance(value, (dict, list)) and bool(value)


def _extract_error_text(payload: dict[str, Any]) -> str:
    for key in ("error", "error_message", "errorMessage", "message", "reason"):
        text = format_error_value(payload.get(key))
        if text:
            return text
    return ""


def _post_tool_use_failure(payload: dict[str, Any]) -> None:
    extra = _normalize_tool_extra(payload)
    extra["is_error"] = True
    if not _has_nonempty_structured_error(payload.get("error")):
        error_text = _extract_error_text(payload)
        if error_text:
            extra["error"] = error_text
    seq = _emit(payload, "tool_result", extra)
    _emit_live(payload, seq)


def _pre_compact(payload: dict[str, Any]) -> None:
    _emit(payload, "pre_compact")


def _emit_task_parent(payload: dict[str, Any], seq: int | None, tool_call_id: str = "") -> None:
    session_id = _session_id(payload)
    if seq is None or not session_id:
        return
    call_id = tool_call_id or _get_str(
        payload, "tool_call_id", "toolCallId", "tool_use_id", "toolUseId"
    )
    if not call_id:
        return
    try:
        from thirdeye.platforms.cursor.live_spans import emit_task_parent_span

        config = Config.load()
        emit_task_parent_span(
            config,
            session_dir(config.root, _PLATFORM, session_id),
            session_id,
            _cwd(payload),
            call_id,
            seq,
        )
    except Exception:
        pass


def _resolve_turn_start_ts(
    sd: Any,
    session_id: str,
    *,
    generation_id: str,
    stop_seq: int | None,
    session_wide: bool,
    fallback_ts: str,
) -> str:
    try:
        from datetime import UTC, timedelta

        from thirdeye.platforms.cursor.cloud.admin_usage import _format_utc_iso_ms, _parse_ts
        from thirdeye.platforms.cursor.tracing import (
            _event_generation_id,
            resolve_turn_generation,
            resolve_turn_seq,
        )
        from thirdeye.reader import SessionReader

        if sd.is_dir():
            seq_range = (0, stop_seq + 1) if stop_seq is not None else None
            events = list(SessionReader(sd).iter_events(seq_range=seq_range))
            if events:
                anchor: dict[str, Any] | None = None
                if session_wide:
                    anchor = next(
                        (ev for ev in events if ev.get("t") == "session_start"),
                        events[0],
                    )
                elif generation_id and stop_seq is not None:
                    resolved_gen = resolve_turn_generation(
                        events,
                        generation_id=generation_id,
                        session_id=session_id,
                        stop_seq=stop_seq,
                    )
                    if resolved_gen and not bogus_generation_id(resolved_gen, session_id):
                        turn_seq = resolve_turn_seq(
                            events,
                            generation_id=resolved_gen,
                            session_id=session_id,
                            through_seq=stop_seq,
                        )
                        if turn_seq is not None:
                            anchor = next(
                                (ev for ev in events if int(ev.get("seq") or 0) == turn_seq),
                                None,
                            )
                        if anchor is None:
                            anchor = next(
                                (ev for ev in events if _event_generation_id(ev) == resolved_gen),
                                None,
                            )
                if anchor is None:
                    for ev in reversed(events):
                        seq = int(ev.get("seq") or 0)
                        if stop_seq is not None and seq > stop_seq:
                            continue
                        if ev.get("t") == "user_message":
                            anchor = ev
                            break
                        if ev.get("t") == "turn_stop" and stop_seq is not None and seq < stop_seq:
                            break
                if anchor is None:
                    anchor = events[-1]
                dt = _parse_ts(str(anchor.get("ts") or ""))
                if dt is not None:
                    return _format_utc_iso_ms(dt.astimezone(UTC) - timedelta(seconds=5))
    except Exception:
        pass
    return fallback_ts


def _enqueue_admin_usage(
    payload: dict[str, Any],
    *,
    force: bool,
    wait: bool = False,
    turn_start_ts: str | None = None,
    retry_delays: tuple[float, ...] = (),
) -> None:
    session_id = _session_id(payload)
    if not session_id:
        return
    try:
        from thirdeye.platforms.cursor.cloud.admin_usage import enqueue_usage_sync_for_hook

        config = Config.load()
        sd = session_dir(config.root, _PLATFORM, session_id)
        cloud_agent_id = (
            _get_str(payload, "cloud_agent_id", "cloudAgentId", "agent_id", "agentId")
            or os.environ.get("CURSOR_CLOUD_AGENT_ID")
            or None
        )
        enqueue_usage_sync_for_hook(
            config,
            sd,
            session_id,
            _cwd(payload),
            force=force,
            wait=wait,
            cloud_agent_id=cloud_agent_id,
            turn_start_ts=turn_start_ts if force else None,
            retry_delays=retry_delays,
        )
    except Exception:
        pass


def _capture_usage(config: Config, session_id: str, payload: dict[str, Any], seq: int) -> None:
    try:
        from thirdeye.platforms.cursor.usage import capture_usage_cursor

        capture_usage_cursor(
            thirdeye_home=config.root,
            session_id=session_id,
            payload=payload,
            triggering_seq=seq,
        )
    except Exception:
        pass


def _stop(payload: dict[str, Any]) -> None:
    _finalize_turn(payload)


def _finalize_turn(
    payload: dict[str, Any],
    *,
    capture_usage: bool = True,
    error_phase: str = "",
    session_wide: bool = False,
) -> None:
    session_id = _session_id(payload)
    if not session_id:
        return
    from thirdeye.writer import utc_iso_ms

    pre_export_ts = utc_iso_ms()
    config = Config.load()
    cwd = _cwd(payload)
    seq = _emit(payload, "turn_stop")
    if seq is None:
        return
    if capture_usage:
        _capture_usage(config, session_id, payload, seq)
    generation_id = _generation_id(payload)
    sd = session_dir(config.root, _PLATFORM, session_id)
    try:
        from thirdeye.otel_export import export_turn
        from thirdeye.platforms.cursor.tracing import build_session_turn, build_turn

        if session_wide:
            turn = build_session_turn(session_dir_=sd, session_id=session_id, stop_seq=seq)
        else:
            turn = build_turn(
                session_dir_=sd,
                session_id=session_id,
                generation_id=generation_id,
                stop_seq=seq,
            )
            if turn is None and is_cloud_hosting():
                from thirdeye.reader import SessionReader

                has_prior_stop = any(
                    int(event.get("seq") or 0) < seq
                    for event in SessionReader(sd).iter_events(types={"turn_stop"})
                )
                if not has_prior_stop:
                    turn = build_session_turn(session_dir_=sd, session_id=session_id, stop_seq=seq)
        if turn is not None:
            export_turn(config, sd, session_id, _PLATFORM, cwd, turn)
    except Exception as exc:
        if error_phase:
            try:
                log_capture_error(
                    thirdeye_home=config.root,
                    phase=error_phase,
                    error=exc,
                    platform=_PLATFORM,
                    session_id=session_id,
                )
            except Exception:
                pass
    _finalize_background_subagents(payload)
    sync_mode = False
    try:
        from thirdeye.otel_export import _sync_mode_enabled

        sync_mode = _sync_mode_enabled()
    except Exception:
        pass
    turn_start_ts = _resolve_turn_start_ts(
        sd,
        session_id,
        generation_id=generation_id,
        stop_seq=seq,
        session_wide=session_wide,
        fallback_ts=pre_export_ts,
    )
    _enqueue_admin_usage(
        payload,
        force=True,
        wait=sync_mode,
        turn_start_ts=turn_start_ts,
        retry_delays=(1.5,) if sync_mode else (5.0, 20.0),
    )


def _finalize_background_subagents(payload: dict[str, Any]) -> None:
    """Synthesize a parent stop when an IDE child transcript has turn_ended."""
    try:
        from thirdeye.platforms.cursor.ide_children import (
            exportable_child_pairs,
            parent_session_for_child,
            pending_ended_child_ids,
            unmatched_task_ids,
        )
        from thirdeye.reader import SessionReader
        from thirdeye.usage.errlog import log_capture_error

        child_or_parent = _session_id(payload)
        if not child_or_parent:
            return
        parent_from_child = parent_session_for_child(child_or_parent)
        parent_sid = parent_from_child or child_or_parent
        only_child = child_or_parent if parent_from_child else ""
        config = Config.load()
        sd = session_dir(config.root, _PLATFORM, parent_sid)
        if not sd.is_dir():
            return
        events = list(SessionReader(sd).iter_events())
        pairs = exportable_child_pairs(
            parent_sid, events, only_child=only_child, thirdeye_home=config.root
        )
        if not pairs:
            if only_child:
                unmatched = unmatched_task_ids(events)
                pending = pending_ended_child_ids(parent_sid, events)
                if unmatched and only_child in pending:
                    log_capture_error(
                        thirdeye_home=config.root,
                        phase="cursor_background_subagent_unpaired",
                        level="warn",
                        platform=_PLATFORM,
                        session_id=parent_sid,
                        message=(
                            f"unmatched={unmatched!r} pending={pending!r} only_child={only_child!r}"
                        ),
                    )
            return
        for subagent_id, child_sid in pairs:
            _subagent_stop(
                {
                    "conversation_id": parent_sid,
                    "cwd": _cwd(payload),
                    "hook_event_name": "subagentStop",
                    "subagent_id": subagent_id,
                    "child_session_id": child_sid,
                }
            )
    except Exception as exc:
        try:
            log_capture_error(
                thirdeye_home=Config.load().root,
                phase="cursor_background_subagent_finalize",
                error=exc,
                platform=_PLATFORM,
                session_id=_session_id(payload),
            )
        except Exception:
            pass


def _subagent_start(payload: dict[str, Any]) -> None:
    _emit(payload, "subagent_start")


def _subagent_stop(payload: dict[str, Any]) -> None:
    session_id = _session_id(payload)
    if not session_id:
        return
    seq = _emit(payload, "subagent_message")
    if seq is None:
        return
    try:
        from thirdeye.otel_export import export_subagent_turn
        from thirdeye.platforms.cursor.tracing import resolve_subagent_export
        from thirdeye.reader import SessionReader
        from thirdeye.span_ids import turn_span_id

        config = Config.load()
        sd = session_dir(config.root, _PLATFORM, session_id)
        stop_event = SessionReader(sd).get_event(seq)
        try:
            resolved = resolve_subagent_export(sd, session_id, stop_event)
        except Exception:
            # The stop is durable before resolution begins. Retry that exact
            # event once from disk so a transient snapshot/read failure cannot
            # strand a modern lifecycle without its detached export job.
            stop_event = SessionReader(sd).get_event(seq)
            resolved = resolve_subagent_export(sd, session_id, stop_event)
        if resolved is None:
            return
        if resolved.tool_call_id:
            _emit_task_parent(payload, seq, resolved.tool_call_id)
            export_subagent_turn(
                config,
                sd,
                session_id,
                _PLATFORM,
                _cwd(payload),
                resolved.turn,
                tool_use_id=resolved.tool_call_id,
            )
            return
        if resolved.parent_turn_seq is not None:
            export_subagent_turn(
                config,
                sd,
                session_id,
                _PLATFORM,
                _cwd(payload),
                resolved.turn,
                parent_span_id=str(turn_span_id(_PLATFORM, session_id, resolved.parent_turn_seq)),
            )
            return
        log_capture_error(
            thirdeye_home=config.root,
            phase="cursor_subagent_parent_resolution",
            platform=_PLATFORM,
            session_id=session_id,
            message=(
                "No proven parent for Cursor subagent "
                f"{resolved.turn['attributes'].get('cursor.subagent.id', '')!r}"
            ),
        )
    except Exception:
        pass


_HANDLERS: dict[str, Callable[[dict[str, Any]], None]] = {
    "sessionStart": _session_start,
    "sessionEnd": _session_end,
    "beforeSubmitPrompt": _before_submit,
    "afterAgentResponse": _after_response,
    "afterAgentThought": _after_thought,
    "beforeShellExecution": _before_shell,
    "afterShellExecution": _after_shell,
    "beforeMCPExecution": _before_mcp,
    "afterMCPExecution": _after_mcp,
    "beforeReadFile": _before_read,
    "afterFileEdit": lambda p: _instant_tool(p, "tool_result", "edit_file"),
    "beforeTabFileRead": lambda p: _instant_tool(p, "tool_call", "read_file_tab"),
    "afterTabFileEdit": lambda p: _instant_tool(p, "tool_result", "edit_file_tab"),
    "preToolUse": _pre_tool_use,
    "postToolUse": _post_tool_use,
    "postToolUseFailure": _post_tool_use_failure,
    "subagentStart": _subagent_start,
    "subagentStop": _subagent_stop,
    "preCompact": _pre_compact,
    "stop": _stop,
}


def main(argv: Sequence[str] | None = None) -> int:
    event = ""
    try:
        payload = _read_stdin()
        event = _event_name(payload)
        if should_skip_project_hook(argv, event=event):
            return 0
        foreign_reason = foreign_payload_reason(payload, _PLATFORM)
        if foreign_reason is not None:
            log_capture_error(
                thirdeye_home=Config.load().root,
                phase="foreign_payload",
                message=foreign_reason,
                platform=_PLATFORM,
                session_id=_session_id(payload),
            )
        else:
            handler = _HANDLERS.get(event)
            if handler is not None:
                handler(payload)
    except Exception:
        pass
    finally:
        _print_permissive(event)
    return 0
