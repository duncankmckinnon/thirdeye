"""Fail-open stdin hook dispatcher for Grok Build (``grok`` CLI).

Grok Build treats ``SessionStart`` stdout as injected context and ``Stop`` stdout
as JSON decision control, so this dispatcher MUST produce ZERO stdout and ALWAYS
exit ``0``.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, TypedDict, cast

from thirdeye._compat import fsops
from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.env_capture import capture_env, env_to_tag
from thirdeye.meta import read_meta, write_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.grok.constants import (
    PLATFORM_NAME,
    STRIP_KEYS,
    is_cloud_hosting,
)
from thirdeye.platforms.grok.install import should_skip_project_hook
from thirdeye.platforms.grok.transcript import (
    latest_assistant_text_since,
    latest_turn_start_offset,
    normalize_iso_ms,
    read_summary,
    resolve_transcript_path,
    slice_turn_updates,
    summary_model_id,
)
from thirdeye.platforms.grok.usage import utc_iso_ms
from thirdeye.platforms.provenance import foreign_payload_reason
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.store import Store
from thirdeye.tags import TagStore, extract_hashtags
from thirdeye.usage.errlog import log_capture_error


class _OptionalOpenTurnFields(TypedDict, total=False):
    prompt_id: str | None
    model_id: str
    is_subagent: bool
    committed_call_ids: list[str]
    committed_tool_use_ids: list[str]


class OpenTurnMarker(_OptionalOpenTurnFields):
    turn_seq: int
    turn_span_id: str
    start_ts: str
    prompt: str
    transcript_path: str | None
    transcript_offset: int


_REQUIRED_OPEN_TURN_FIELDS = frozenset(
    {
        "turn_seq",
        "turn_span_id",
        "start_ts",
        "prompt",
        "transcript_path",
        "transcript_offset",
    }
)
_COMMITTED_ID_LIMIT = 512
_MARKER_LOCK = threading.Lock()
_SESSION_STATE_LOCK = threading.Lock()

_EVENT_NAME_ALIASES: dict[str, str] = {
    "SessionStart": "SessionStart",
    "session_start": "SessionStart",
    "UserPromptSubmit": "UserPromptSubmit",
    "user_prompt_submit": "UserPromptSubmit",
    "PostToolUse": "PostToolUse",
    "post_tool_use": "PostToolUse",
    "PostToolUseFailure": "PostToolUseFailure",
    "post_tool_use_failure": "PostToolUseFailure",
    "PermissionDenied": "PermissionDenied",
    "permission_denied": "PermissionDenied",
    "Stop": "Stop",
    "stop": "Stop",
    "StopFailure": "StopFailure",
    "stop_failure": "StopFailure",
    "StopCancelled": "StopCancelled",
    "stop_cancelled": "StopCancelled",
    "SubagentStart": "SubagentStart",
    "subagent_start": "SubagentStart",
    "SubagentStop": "SubagentStop",
    "subagent_stop": "SubagentStop",
    "PreCompact": "PreCompact",
    "pre_compact": "PreCompact",
    "PostCompact": "PostCompact",
    "post_compact": "PostCompact",
    "SessionEnd": "SessionEnd",
    "session_end": "SessionEnd",
}


def _open_turn_path(sd: Path) -> Path:
    return sd / "grok-open-turn.json"


def _open_turn_lock_path(sd: Path) -> Path:
    return sd / "grok-open-turn.lock"


def _session_state_path(sd: Path) -> Path:
    return sd / "grok-session.json"


def _session_state_lock_path(sd: Path) -> Path:
    return sd / "grok-session.lock"


def _subagent_stops_path(sd: Path) -> Path:
    return sd / "grok-subagent-stops.json"


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(data))
            fh.flush()
            os.fsync(fh.fileno())
        fsops.replace(tmp_name, path)
    except BaseException:
        fsops.unlink(Path(tmp_name), missing_ok=True)
        raise


@contextlib.contextmanager
def _locked_open_turn(sd: Path, mode: LockMode) -> Iterator[None]:
    with _MARKER_LOCK:
        sd.mkdir(parents=True, exist_ok=True)
        with locked(_open_turn_lock_path(sd), mode):
            yield


@contextlib.contextmanager
def _locked_session_state(sd: Path, mode: LockMode) -> Iterator[None]:
    with _SESSION_STATE_LOCK:
        sd.mkdir(parents=True, exist_ok=True)
        with locked(_session_state_lock_path(sd), mode):
            yield


def _valid_str_list(value: object) -> bool:
    return value is None or (isinstance(value, list) and all(isinstance(i, str) for i in value))


def _read_open_turn_unlocked(sd: Path) -> OpenTurnMarker | None:
    path = _open_turn_path(sd)
    if not path.is_file():
        return None
    try:
        marker = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(marker, dict) or not _REQUIRED_OPEN_TURN_FIELDS.issubset(marker):
        return None
    turn_seq = marker.get("turn_seq")
    offset = marker.get("transcript_offset")
    if (
        not isinstance(turn_seq, int)
        or isinstance(turn_seq, bool)
        or turn_seq < 0
        or not isinstance(offset, int)
        or isinstance(offset, bool)
        or offset < 0
        or not isinstance(marker.get("turn_span_id"), str)
        or not isinstance(marker.get("start_ts"), str)
        or not isinstance(marker.get("prompt"), str)
        or not _valid_str_list(marker.get("committed_call_ids"))
        or not _valid_str_list(marker.get("committed_tool_use_ids"))
    ):
        return None
    return cast(OpenTurnMarker, marker)


def committed_call_ids(marker: OpenTurnMarker) -> list[str]:
    return list(marker.get("committed_call_ids") or [])


def committed_tool_use_ids(marker: OpenTurnMarker) -> list[str]:
    return list(marker.get("committed_tool_use_ids") or [])


def _read_open_turn(sd: Path) -> OpenTurnMarker | None:
    try:
        with _locked_open_turn(sd, LockMode.SHARED):
            return _read_open_turn_unlocked(sd)
    except OSError:
        return None


def _write_open_turn(sd: Path, marker: OpenTurnMarker) -> None:
    with _locked_open_turn(sd, LockMode.EXCLUSIVE):
        _atomic_write_json(_open_turn_path(sd), marker)


def _record_committed_spans_unlocked(
    sd: Path,
    marker: OpenTurnMarker,
    *,
    newly_committed_call_ids: list[str] | None = None,
    newly_committed_tool_use_ids: list[str] | None = None,
) -> None:
    updated = dict(marker)
    if newly_committed_call_ids:
        merged = committed_call_ids(marker)
        merged.extend(i for i in newly_committed_call_ids if i not in merged)
        updated["committed_call_ids"] = merged[-_COMMITTED_ID_LIMIT:]
    if newly_committed_tool_use_ids:
        merged_tools = committed_tool_use_ids(marker)
        merged_tools.extend(i for i in newly_committed_tool_use_ids if i not in merged_tools)
        updated["committed_tool_use_ids"] = merged_tools[-_COMMITTED_ID_LIMIT:]
    _atomic_write_json(_open_turn_path(sd), updated)


def _delete_open_turn(sd: Path, *, expected_turn_seq: int) -> bool:
    try:
        with _locked_open_turn(sd, LockMode.EXCLUSIVE):
            marker = _read_open_turn_unlocked(sd)
            if marker is None or marker["turn_seq"] != expected_turn_seq:
                return False
            fsops.unlink(_open_turn_path(sd), missing_ok=True)
            return True
    except OSError:
        return False


def _pop_open_turn(sd: Path, *, expected_turn_seq: int | None = None) -> OpenTurnMarker | None:
    """Atomically read and remove ``grok-open-turn.json`` under an exclusive lock."""
    try:
        with _locked_open_turn(sd, LockMode.EXCLUSIVE):
            marker = _read_open_turn_unlocked(sd)
            if marker is None:
                return None
            if expected_turn_seq is not None and marker["turn_seq"] != expected_turn_seq:
                return None
            try:
                return marker
            finally:
                fsops.unlink(_open_turn_path(sd), missing_ok=True)
    except OSError:
        return None


def _read_session_state_unlocked(sd: Path) -> dict[str, Any]:
    path = _session_state_path(sd)
    if not path.is_file():
        return {}
    try:
        data = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}


def _read_session_state(sd: Path) -> dict[str, Any]:
    try:
        with _locked_session_state(sd, LockMode.SHARED):
            return _read_session_state_unlocked(sd)
    except OSError:
        return {}


def _write_session_state(sd: Path, **fields: Any) -> None:
    try:
        with _locked_session_state(sd, LockMode.EXCLUSIVE):
            current = _read_session_state_unlocked(sd)
            current.update({k: v for k, v in fields.items() if v not in (None, "")})
            _atomic_write_json(_session_state_path(sd), current)
    except OSError:
        pass


def _is_parent_owned_session(
    sd: Path,
    *,
    marker: OpenTurnMarker | None = None,
    state: dict[str, Any] | None = None,
) -> bool:
    """Return True if ``sd`` belongs to a parent session rather than a standalone child."""
    if marker is not None:
        return not bool(marker.get("is_subagent"))
    if state is None:
        state = _read_session_state(sd)
    if "is_subagent" in state:
        return not bool(state["is_subagent"])
    return meta_path(sd).is_file()


def _claim_subagent_stop(sd: Path, subagent_id: str) -> bool:
    """Return True if this ``subagent_id`` has not yet been recorded as stopped."""
    if not subagent_id:
        return True
    try:
        with _locked_open_turn(sd, LockMode.EXCLUSIVE):
            path = _subagent_stops_path(sd)
            stopped: list[str] = []
            if path.is_file():
                try:
                    raw = json.loads(fsops.read_text(path, encoding="utf-8"))
                    if isinstance(raw, list):
                        stopped = [str(item) for item in raw if isinstance(item, str)]
                except (OSError, UnicodeError, json.JSONDecodeError):
                    stopped = []
            if subagent_id in stopped:
                return False
            stopped.append(subagent_id)
            _atomic_write_json(path, stopped[-_COMMITTED_ID_LIMIT:])
            return True
    except OSError:
        return True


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
    except (json.JSONDecodeError, RecursionError):
        return {}
    return value if isinstance(value, dict) else {}


def _get_str(payload: dict[str, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def _session_id(payload: dict[str, Any]) -> str:
    return _get_str(payload, "sessionId", "session_id")


def _event_name(payload: dict[str, Any]) -> str:
    for candidate in (
        _get_str(payload, "hook_event_name"),
        _get_str(payload, "hookEventName"),
        os.environ.get("GROK_HOOK_EVENT", "").strip(),
    ):
        if candidate and candidate in _EVENT_NAME_ALIASES:
            return _EVENT_NAME_ALIASES[candidate]
    return ""


def _cwd(payload: dict[str, Any]) -> str:
    explicit = payload.get("cwd") or payload.get("workspaceRoot")
    if explicit:
        return str(explicit)
    return os.getcwd()


def _transcript_path(payload: dict[str, Any]) -> str | None:
    val = payload.get("transcriptPath") or payload.get("transcript_path")
    return str(val) if val else None


def _strip_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in payload.items() if k not in STRIP_KEYS}


def _reject_foreign_payload(payload: dict[str, Any]) -> bool:
    try:
        reason = foreign_payload_reason(payload, expected=PLATFORM_NAME)
    except Exception:
        return False
    if reason is None:
        return False
    try:
        config = Config.load()
        log_capture_error(
            thirdeye_home=config.root,
            phase="foreign_payload",
            level="warn",
            platform=PLATFORM_NAME,
            session_id=_session_id(payload),
            message=reason,
            silent_fallback=True,
        )
    except Exception:
        pass
    return True


def _resolve_model_hint(
    sd: Path,
    sid: str,
    tx_path: str | None,
    payload: dict[str, Any] | None = None,
) -> str:
    if isinstance(payload, dict):
        explicit = _get_str(payload, "modelId", "model_id")
        if explicit:
            return explicit
    resolved_tx = resolve_transcript_path(tx_path, session_id=sid)
    if resolved_tx is not None:
        model = summary_model_id(read_summary(resolved_tx))
        if model:
            return model
    state = _read_session_state(sd)
    return str(state.get("model_id") or "")


def _close_interrupted_turn(
    config: Config,
    sd: Path,
    sid: str,
    cwd: str,
    marker: OpenTurnMarker,
    proving_seq: int,
) -> None:
    """Export an abandoned open turn as ``interrupted`` before starting a new one."""
    from thirdeye.otel_export import export_turn
    from thirdeye.platforms.grok.tracing import build_turn
    from thirdeye.platforms.grok.usage import capture_usage_grok

    try:
        end_ts = SessionReader(sd).get_event(proving_seq).get("ts", "") or marker["start_ts"]
        model_id = _resolve_model_hint(sd, sid, marker["transcript_path"]) or str(
            marker.get("model_id") or ""
        )
        capture_usage_grok(
            thirdeye_home=config.root,
            session_id=sid,
            transcript_path=marker["transcript_path"],
            triggering_seq=proving_seq,
            fallback_model=model_id,
            fallback_ts=end_ts or utc_iso_ms(),
        )
        fresh_marker = _pop_open_turn(sd, expected_turn_seq=marker["turn_seq"])
        committed_source = fresh_marker or marker
        turn = build_turn(
            session_dir_=sd,
            session_id=sid,
            turn_seq=marker["turn_seq"],
            stop_seq=max(proving_seq - 1, marker["turn_seq"]),
            start_ts=marker["start_ts"],
            end_ts=end_ts,
            prompt=marker["prompt"],
            transcript_path=marker["transcript_path"],
            transcript_offset=marker["transcript_offset"],
            prompt_id=marker.get("prompt_id"),
            model_id=model_id,
            status="interrupted",
            turn_span_id_override=marker["turn_span_id"],
            extra_attributes={"grok.hosting": "cloud"} if is_cloud_hosting() else None,
            committed_call_ids=committed_call_ids(committed_source),
            committed_tool_use_ids=committed_tool_use_ids(committed_source),
        )
        export_turn(config, sd, sid, PLATFORM_NAME, cwd, turn)
    except Exception:
        pass
    finally:
        _delete_open_turn(sd, expected_turn_seq=marker["turn_seq"])


def _ensure_cloud_tag(sd: Path, seq: int) -> None:
    if not is_cloud_hosting():
        return
    try:
        tagstore = TagStore(sd)
        if "cloud" in tagstore.unique_tags():
            return
        tagstore.add(seq, "cloud", source="auto")
        mp = meta_path(sd)
        m = read_meta(mp)
        if m is not None:
            m.tag_count = tagstore.tagged_seq_count()
            write_meta(mp, m)
    except Exception:
        pass


def _handle_session_start(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    subagent_type = _get_str(payload, "subagentType", "subagent_type")
    subagent_id = _get_str(payload, "subagentId", "subagent_id")
    is_parent_owned = _is_parent_owned_session(sd)

    data = _strip_payload(payload)
    model_id = _get_str(payload, "modelId", "model_id")
    if model_id:
        data["model_id"] = model_id
    if payload.get("agentType"):
        data["agent_type"] = str(payload["agentType"])
    if subagent_type:
        data["subagent_type"] = subagent_type
    if subagent_id:
        data["subagent_id"] = subagent_id

    if subagent_type and is_parent_owned:
        Store(config).append_event(
            session_id=sid,
            platform=PLATFORM_NAME,
            cwd=cwd,
            t="subagent_session_start",
            data=data,
        )
        return

    seq = Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="session_start",
        data=data,
    )
    if seq is None:
        return

    _write_session_state(
        sd,
        model_id=model_id,
        transcript_path=_transcript_path(payload),
        is_subagent=bool(subagent_type),
    )

    captured = capture_env(config.capture_env_patterns)
    if captured:
        tagstore = TagStore(sd)
        added = False
        for name, value in captured.items():
            tag = env_to_tag(name, value)
            if tag is None:
                continue
            tagstore.add(seq, tag, source="auto")
            added = True
        if added:
            try:
                mp = meta_path(sd)
                m = read_meta(mp)
                if m is not None:
                    m.tag_count = tagstore.tagged_seq_count()
                    write_meta(mp, m)
            except Exception:
                pass
    _ensure_cloud_tag(sd, seq)


def _handle_user_prompt_submit(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    prompt = str(payload.get("prompt") or "")
    prompt_id = _get_str(payload, "promptId", "prompt_id") or None
    subagent_type = _get_str(payload, "subagentType", "subagent_type")
    tx_path = _transcript_path(payload)

    marker = _read_open_turn(sd)
    state = _read_session_state(sd)
    is_parent_owned = _is_parent_owned_session(sd, marker=marker, state=state)
    if subagent_type and is_parent_owned:
        # Child prompt inside a parent-owned session: preserve parent's marker.
        data = _strip_payload(payload)
        if prompt:
            data["prompt"] = prompt
        data["subagent_type"] = subagent_type
        Store(config).append_event(
            session_id=sid,
            platform=PLATFORM_NAME,
            cwd=cwd,
            t="subagent_user_message",
            data=data,
        )
        return

    data = _strip_payload(payload)
    if prompt:
        data["prompt"] = prompt
    if prompt_id:
        data["prompt_id"] = prompt_id
    if subagent_type:
        data["subagent_type"] = subagent_type

    seq = Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="user_message",
        data=data,
    )
    if seq is None:
        return

    if marker is not None:
        _close_interrupted_turn(config, sd, sid, cwd, marker, seq)

    if subagent_type:
        if not state.get("is_subagent"):
            _write_session_state(sd, is_subagent=True)
    elif "is_subagent" not in state:
        _write_session_state(sd, is_subagent=False)

    try:
        tags = extract_hashtags(prompt)
        if tags:
            tagstore = TagStore(sd)
            for tag in tags:
                tagstore.add(seq, tag, source="auto")
            mp = meta_path(sd)
            m = read_meta(mp)
            if m is not None:
                m.tag_count = tagstore.tagged_seq_count()
                write_meta(mp, m)
    except Exception:
        pass
    _ensure_cloud_tag(sd, seq)

    try:
        start_ts = SessionReader(sd).get_event(seq).get("ts", "")
        state = _read_session_state(sd)
        effective_tx = tx_path or state.get("transcript_path")
        tx_offset = latest_turn_start_offset(effective_tx, session_id=sid)
        model_id = _resolve_model_hint(sd, sid, effective_tx, payload)
        _write_open_turn(
            sd,
            {
                "turn_seq": seq,
                "turn_span_id": str(turn_span_id(PLATFORM_NAME, sid, seq)),
                "start_ts": start_ts,
                "prompt": prompt,
                "prompt_id": prompt_id,
                "model_id": model_id,
                "is_subagent": bool(subagent_type),
                "transcript_path": effective_tx,
                "transcript_offset": tx_offset,
            },
        )
    except Exception:
        pass


def _handle_tool_result(payload: dict[str, Any], *, is_failure: bool) -> None:
    from thirdeye.platforms.grok.live_spans import emit_live_spans

    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)

    tool_name = _get_str(payload, "toolName", "tool_name")
    tool_use_id = _get_str(payload, "toolUseId", "tool_use_id")
    tool_input = payload.get("toolInput") if "toolInput" in payload else payload.get("tool_input")
    tool_response = (
        payload.get("toolResult") if "toolResult" in payload else payload.get("tool_response")
    )
    duration_ms = (
        payload.get("durationMs") if "durationMs" in payload else payload.get("duration_ms")
    )
    is_bg = (
        payload.get("isBackgrounded")
        if "isBackgrounded" in payload
        else payload.get("is_backgrounded")
    )
    is_interrupt = (
        payload.get("isInterrupt") if "isInterrupt" in payload else payload.get("is_interrupt")
    )
    subagent_type = _get_str(payload, "subagentType", "subagent_type")
    subagent_id = _get_str(payload, "subagentId", "subagent_id")
    is_parent_subagent = bool(subagent_type) and _is_parent_owned_session(sd)

    data: dict[str, Any] = _strip_payload(payload) if is_parent_subagent else {}
    if tool_name:
        data["tool_name"] = tool_name
    if tool_use_id:
        data["tool_use_id"] = tool_use_id
    if tool_input is not None:
        data["tool_input"] = tool_input
    if tool_response is not None:
        data["tool_response"] = tool_response
    if duration_ms is not None:
        data["duration_ms"] = duration_ms
    if is_bg is not None:
        data["is_backgrounded"] = bool(is_bg)
    if is_interrupt is not None:
        data["is_interrupt"] = bool(is_interrupt)
    if subagent_type:
        data["subagent_type"] = subagent_type
    if subagent_id:
        data["subagent_id"] = subagent_id
    if payload.get("error"):
        data["error"] = str(payload["error"])
    elif is_failure:
        data["error"] = "tool execution failed"

    if is_parent_subagent:
        Store(config).append_event(
            session_id=sid,
            platform=PLATFORM_NAME,
            cwd=cwd,
            t="subagent_tool_result",
            data=data,
        )
        return

    Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="tool_result",
        data=data,
    )

    tx_path = _transcript_path(payload)
    emit_live_spans(config, sd, sid, cwd, transcript_path=tx_path)


def _handle_post_tool_use(payload: dict[str, Any]) -> None:
    _handle_tool_result(payload, is_failure=False)


def _handle_post_tool_use_failure(payload: dict[str, Any]) -> None:
    _handle_tool_result(payload, is_failure=True)


def _handle_permission_denied(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    tool_name = _get_str(payload, "toolName", "tool_name")
    tool_use_id = _get_str(payload, "toolUseId", "tool_use_id")
    tool_input = payload.get("toolInput") if "toolInput" in payload else payload.get("tool_input")

    data: dict[str, Any] = _strip_payload(payload)
    if tool_name:
        data["tool_name"] = tool_name
    if tool_use_id:
        data["tool_use_id"] = tool_use_id
    if tool_input is not None:
        data["tool_input"] = tool_input

    Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="permission_denied",
        data=data,
    )


def _handle_stop_like(payload: dict[str, Any], *, event_name: str) -> None:
    from thirdeye.otel_export import export_turn
    from thirdeye.platforms.grok.tracing import build_turn, stop_to_status
    from thirdeye.platforms.grok.usage import capture_usage_grok

    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    marker = _read_open_turn(sd)
    state = _read_session_state(sd)
    subagent_type = _get_str(payload, "subagentType", "subagent_type")

    if subagent_type and _is_parent_owned_session(sd, marker=marker, state=state):
        data = _strip_payload(payload)
        data["stop_event"] = event_name
        data["subagent_type"] = subagent_type
        Store(config).append_event(
            session_id=sid,
            platform=PLATFORM_NAME,
            cwd=cwd,
            t="subagent_stop_detail",
            data=data,
        )
        return

    tx_path_in = _transcript_path(payload)
    tx_path = (
        tx_path_in
        or (marker["transcript_path"] if marker else None)
        or state.get("transcript_path")
    )
    tx_offset = marker["transcript_offset"] if marker is not None else 0
    prompt_id = (
        _get_str(payload, "promptId", "prompt_id")
        or (marker.get("prompt_id") if marker else None)
        or None
    )

    last_assistant = _get_str(payload, "lastAssistantMessage", "last_assistant_message")
    if not last_assistant:
        last_assistant = latest_assistant_text_since(
            tx_path,
            offset=tx_offset,
            prompt_id=prompt_id,
            session_id=sid,
        )

    data = _strip_payload(payload)
    data["stop_event"] = event_name
    if last_assistant:
        data["response"] = last_assistant
    if payload.get("reason"):
        data["reason"] = str(payload["reason"])
    if payload.get("error"):
        data["error"] = str(payload["error"])
    if payload.get("errorDetails"):
        data["error_details"] = str(payload["errorDetails"])
    if payload.get("cancelledBy"):
        data["cancelled_by"] = str(payload["cancelledBy"])
    if payload.get("reasonDetails"):
        data["reason_details"] = str(payload["reasonDetails"])

    seq = Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="assistant_message",
        data=data,
    )
    if seq is None:
        return

    model_id = _resolve_model_hint(sd, sid, tx_path, payload) or (
        str(marker.get("model_id") or "") if marker else ""
    )
    payload_ts = normalize_iso_ms(payload.get("timestamp") or payload.get("ts"))
    stop_ts = SessionReader(sd).get_event(seq).get("ts", "")
    capture_usage_grok(
        thirdeye_home=config.root,
        session_id=sid,
        transcript_path=tx_path,
        triggering_seq=seq,
        fallback_model=model_id,
        fallback_ts=payload_ts or stop_ts or utc_iso_ms(),
    )

    try:
        turn_seq = marker["turn_seq"] if marker is not None else seq
        start_ts = marker["start_ts"] if marker is not None else stop_ts
        prompt = marker["prompt"] if marker is not None else _get_str(payload, "prompt")

        records = slice_turn_updates(
            tx_path,
            offset=tx_offset,
            prompt_id=prompt_id,
            session_id=sid,
        )
        turn_completed = next(
            (
                r.update
                for r in reversed(records)
                if r.update.get("sessionUpdate") == "turn_completed"
            ),
            None,
        )
        status = stop_to_status(event_name, payload, turn_completed)

        extra_attrs: dict[str, Any] = {"grok.stop_event": event_name}
        if is_cloud_hosting():
            extra_attrs["grok.hosting"] = "cloud"
        if payload.get("reason"):
            key = "grok.cancel_reason" if event_name == "StopCancelled" else "grok.reason"
            extra_attrs[key] = str(payload["reason"])
        if payload.get("error"):
            extra_attrs["grok.error"] = str(payload["error"])
        if payload.get("errorDetails"):
            extra_attrs["grok.error_details"] = str(payload["errorDetails"])
        if payload.get("cancelledBy"):
            extra_attrs["grok.cancelled_by"] = str(payload["cancelledBy"])
        if payload.get("reasonDetails"):
            extra_attrs["grok.reason_details"] = str(payload["reasonDetails"])
        if payload.get("backgroundTasks") is not None:
            extra_attrs["grok.background_tasks"] = payload["backgroundTasks"]
        if payload.get("sessionCrons") is not None:
            extra_attrs["grok.session_crons"] = payload["sessionCrons"]
        if subagent_type:
            extra_attrs["thirdeye.subagent.type"] = subagent_type

        fresh_marker = (
            _pop_open_turn(sd, expected_turn_seq=marker["turn_seq"]) if marker is not None else None
        )
        committed_source = fresh_marker or marker
        turn = build_turn(
            session_dir_=sd,
            session_id=sid,
            turn_seq=turn_seq,
            stop_seq=seq,
            start_ts=start_ts,
            end_ts=stop_ts,
            prompt=prompt,
            transcript_path=tx_path,
            transcript_offset=tx_offset,
            prompt_id=prompt_id,
            model_id=model_id,
            status=status,
            turn_span_id_override=marker["turn_span_id"] if marker is not None else None,
            extra_attributes=extra_attrs,
            last_assistant_fallback=last_assistant,
            committed_call_ids=(
                committed_call_ids(committed_source) if committed_source is not None else None
            ),
            committed_tool_use_ids=(
                committed_tool_use_ids(committed_source) if committed_source is not None else None
            ),
        )
        export_turn(config, sd, sid, PLATFORM_NAME, cwd, turn)
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="export_turn",
            message=str(exc),
            platform=PLATFORM_NAME,
            session_id=sid,
        )
    finally:
        if marker is not None:
            _delete_open_turn(sd, expected_turn_seq=marker["turn_seq"])


def _handle_stop(payload: dict[str, Any]) -> None:
    _handle_stop_like(payload, event_name="Stop")


def _handle_stop_failure(payload: dict[str, Any]) -> None:
    _handle_stop_like(payload, event_name="StopFailure")


def _handle_stop_cancelled(payload: dict[str, Any]) -> None:
    _handle_stop_like(payload, event_name="StopCancelled")


def _handle_subagent_start(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    subagent_id = _get_str(payload, "subagentId", "subagent_id")
    subagent_type = _get_str(payload, "subagentType", "subagent_type")
    description = _get_str(payload, "description")

    data: dict[str, Any] = _strip_payload(payload)
    if subagent_id:
        data["subagent_id"] = subagent_id
    if subagent_type:
        data["subagent_type"] = subagent_type
    if description:
        data["description"] = description

    Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="subagent_start",
        data=data,
    )


def _handle_subagent_stop(payload: dict[str, Any]) -> None:
    phase = _get_str(payload, "phase").strip().lower()
    if phase == "gate":
        return

    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    subagent_id = _get_str(payload, "subagentId", "subagent_id")
    if not _claim_subagent_stop(sd, subagent_id):
        return

    subagent_type = _get_str(payload, "subagentType", "subagent_type")
    last_msg = _get_str(payload, "lastAssistantMessage", "last_assistant_message")

    data: dict[str, Any] = _strip_payload(payload)
    if subagent_id:
        data["subagent_id"] = subagent_id
    if subagent_type:
        data["subagent_type"] = subagent_type
    if phase:
        data["phase"] = phase
    if last_msg:
        data["last_assistant_message"] = last_msg

    Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="subagent_stop",
        data=data,
    )


def _handle_pre_compact(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    Store(Config.load()).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="compact_start",
        data=_strip_payload(payload),
    )


def _handle_post_compact(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    Store(Config.load()).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="compact_end",
        data=_strip_payload(payload),
    )


def _handle_session_end(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    # Skip closing a parent-owned session when subagentType indicates a child session sharing its ID.
    if _get_str(payload, "subagentType", "subagent_type") and _is_parent_owned_session(sd):
        return

    data = _strip_payload(payload)
    if payload.get("turnCount") is not None:
        data["turn_count"] = payload["turnCount"]
    if payload.get("toolCallCount") is not None:
        data["tool_call_count"] = payload["toolCallCount"]

    seq = Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="session_end",
        data=data,
    )
    if seq is not None:
        marker = _read_open_turn(sd)
        if marker is not None:
            _close_interrupted_turn(config, sd, sid, cwd, marker, seq)
        Store(config).close_session(sid, platform=PLATFORM_NAME)


_DISPATCH = {
    "SessionStart": _handle_session_start,
    "UserPromptSubmit": _handle_user_prompt_submit,
    "PostToolUse": _handle_post_tool_use,
    "PostToolUseFailure": _handle_post_tool_use_failure,
    "PermissionDenied": _handle_permission_denied,
    "Stop": _handle_stop,
    "StopFailure": _handle_stop_failure,
    "StopCancelled": _handle_stop_cancelled,
    "SubagentStart": _handle_subagent_start,
    "SubagentStop": _handle_subagent_stop,
    "PreCompact": _handle_pre_compact,
    "PostCompact": _handle_post_compact,
    "SessionEnd": _handle_session_end,
}


def dispatch(payload: dict[str, Any]) -> None:
    """Route one parsed Grok Build hook payload."""
    if not payload or _reject_foreign_payload(payload):
        return
    handler = _DISPATCH.get(_event_name(payload))
    if handler is not None:
        handler(payload)


def main(argv: Sequence[str] | None = None) -> None:
    """Fail-open hook entrypoint. Never writes to stdout and always exits 0."""
    try:
        payload = _read_stdin()
        if not payload:
            return
        if should_skip_project_hook(argv, event=_event_name(payload)):
            return
        dispatch(payload)
    except Exception:
        pass
