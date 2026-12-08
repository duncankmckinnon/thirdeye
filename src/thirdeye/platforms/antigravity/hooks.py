"""Fail-open stdin hook dispatcher for Google Antigravity."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypedDict, cast

from thirdeye._compat.locking import LockMode, locked
from thirdeye.config import Config
from thirdeye.env_capture import capture_env, env_to_tag
from thirdeye.meta import read_meta, write_meta
from thirdeye.paths import meta_path, session_dir
from thirdeye.platforms.antigravity.constants import PLATFORM_NAME, STRIP_KEYS
from thirdeye.platforms.antigravity.transcript import latest_user_input_step
from thirdeye.platforms.provenance import foreign_payload_reason
from thirdeye.reader import SessionReader
from thirdeye.span_ids import turn_span_id
from thirdeye.store import Store
from thirdeye.tags import TagStore, extract_hashtags
from thirdeye.usage.errlog import log_capture_error


class OpenTurnMarker(TypedDict):
    turn_seq: int
    turn_span_id: str
    start_ts: str
    prompt: str
    transcript_path: str | None
    transcript_offset: int
    transcript_source: str | None
    user_step_index: int | None
    last_invocation_num: int


_OPEN_TURN_FIELDS = frozenset(OpenTurnMarker.__annotations__)
_MARKER_LOCK = threading.Lock()


def _open_turn_path(sd: Path) -> Path:
    return sd / "antigravity-open-turn.json"


def _open_turn_lock_path(sd: Path) -> Path:
    return sd / "antigravity-open-turn.lock"


@contextlib.contextmanager
def _locked_open_turn(sd: Path, mode: LockMode) -> Iterator[None]:
    with _MARKER_LOCK:
        sd.mkdir(parents=True, exist_ok=True)
        with locked(_open_turn_lock_path(sd), mode):
            yield


def _read_open_turn_unlocked(sd: Path) -> OpenTurnMarker | None:
    path = _open_turn_path(sd)
    if not path.is_file():
        return None
    try:
        marker = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(marker, dict) or not _OPEN_TURN_FIELDS.issubset(marker):
        return None
    turn_seq = marker.get("turn_seq")
    offset = marker.get("transcript_offset")
    inv_num = marker.get("last_invocation_num")
    if (
        not isinstance(turn_seq, int)
        or isinstance(turn_seq, bool)
        or turn_seq < 0
        or not isinstance(offset, int)
        or isinstance(offset, bool)
        or offset < 0
        or not isinstance(inv_num, int)
        or isinstance(inv_num, bool)
        or not isinstance(marker.get("turn_span_id"), str)
        or not isinstance(marker.get("start_ts"), str)
        or not isinstance(marker.get("prompt"), str)
    ):
        return None
    return cast(OpenTurnMarker, marker)


def _read_open_turn(sd: Path) -> OpenTurnMarker | None:
    try:
        with _locked_open_turn(sd, LockMode.SHARED):
            return _read_open_turn_unlocked(sd)
    except OSError:
        return None


def _write_open_turn(sd: Path, marker: OpenTurnMarker) -> None:
    with _locked_open_turn(sd, LockMode.EXCLUSIVE):
        _open_turn_path(sd).write_text(json.dumps(marker), encoding="utf-8", newline="\n")


def _delete_open_turn(sd: Path, *, expected_turn_seq: int) -> bool:
    try:
        with _locked_open_turn(sd, LockMode.EXCLUSIVE):
            marker = _read_open_turn_unlocked(sd)
            if marker is None or marker["turn_seq"] != expected_turn_seq:
                return False
            _open_turn_path(sd).unlink(missing_ok=True)
            return True
    except OSError:
        return False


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


def _write_stdout_ok() -> None:
    output = sys.__stdout__ or sys.stdout
    try:
        output.write("{}\n")
        output.flush()
    except Exception:
        pass


def _get_str(payload: dict[str, Any], *keys: str, default: str = "") -> str:
    for key in keys:
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def _session_id(payload: dict[str, Any]) -> str:
    return _get_str(payload, "conversationId", "conversation_id", "session_id")


def _event_name(payload: dict[str, Any]) -> str:
    return _get_str(payload, "hookEventName", "hook_event_name")


def _cwd(payload: dict[str, Any]) -> str:
    explicit = payload.get("cwd")
    if explicit:
        return str(explicit)
    workspaces = payload.get("workspacePaths")
    if isinstance(workspaces, list) and workspaces:
        return str(workspaces[0])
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
    from thirdeye.platforms.antigravity.tracing import build_turn
    from thirdeye.platforms.antigravity.usage import capture_usage_antigravity

    try:
        end_ts = SessionReader(sd).get_event(proving_seq).get("ts", "") or marker["start_ts"]
        capture_usage_antigravity(
            thirdeye_home=config.root,
            session_id=sid,
            transcript_path=marker["transcript_path"],
            triggering_seq=proving_seq,
        )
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
            transcript_source=marker["transcript_source"],
            status="interrupted",
            turn_span_id_override=marker["turn_span_id"],
        )
        _delete_open_turn(sd, expected_turn_seq=marker["turn_seq"])
        export_turn(config, sd, sid, PLATFORM_NAME, cwd, turn)
    except Exception:
        _delete_open_turn(sd, expected_turn_seq=marker["turn_seq"])


def _handle_session_start(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    seq = Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="session_start",
        data=_strip_payload(payload),
    )
    if seq is None:
        return
    captured = capture_env(config.capture_env_patterns)
    if not captured:
        return
    sd = session_dir(config.root, PLATFORM_NAME, sid)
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


def _is_new_turn(
    marker: OpenTurnMarker | None,
    *,
    prompt: str,
    invocation_num: int,
    user_step_idx: int | None,
) -> bool:
    if marker is None:
        return True
    if user_step_idx is not None and marker["user_step_index"] is not None:
        if user_step_idx > marker["user_step_index"]:
            return True
        if user_step_idx == marker["user_step_index"]:
            return False
    if invocation_num == 0 and marker["last_invocation_num"] >= 0:
        return True
    if prompt and prompt != marker["prompt"]:
        return True
    return False


def _handle_pre_invocation(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    prompt = str(payload.get("lastUserInput") or "")
    raw_inv = payload.get("invocationNum")
    invocation_num = raw_inv if isinstance(raw_inv, int) and not isinstance(raw_inv, bool) else -1
    tx_path = _transcript_path(payload)
    user_step_idx, tx_offset, tx_source = latest_user_input_step(tx_path)

    marker = _read_open_turn(sd)
    if not _is_new_turn(
        marker,
        prompt=prompt,
        invocation_num=invocation_num,
        user_step_idx=user_step_idx,
    ):
        assert marker is not None
        updated: OpenTurnMarker = {
            **marker,
            "last_invocation_num": max(marker["last_invocation_num"], invocation_num),
            "transcript_path": tx_path or marker["transcript_path"],
        }
        try:
            _write_open_turn(sd, updated)
        except OSError:
            pass
        return

    data = _strip_payload(payload)
    if prompt:
        data["prompt"] = prompt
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

    try:
        start_ts = SessionReader(sd).get_event(seq).get("ts", "")
        _write_open_turn(
            sd,
            {
                "turn_seq": seq,
                "turn_span_id": str(turn_span_id(PLATFORM_NAME, sid, seq)),
                "start_ts": start_ts,
                "prompt": prompt,
                "transcript_path": tx_path,
                "transcript_offset": tx_offset,
                "transcript_source": tx_source,
                "user_step_index": user_step_idx,
                "last_invocation_num": invocation_num,
            },
        )
    except Exception:
        pass


def _handle_post_tool_use(payload: dict[str, Any]) -> None:
    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()

    tool_call = payload.get("toolCall")
    tc = tool_call if isinstance(tool_call, dict) else {}
    data: dict[str, Any] = {}
    if tc.get("name") is not None:
        data["tool_name"] = str(tc["name"])
    if tc.get("id") is not None:
        data["tool_use_id"] = str(tc["id"])
    if "args" in tc:
        data["tool_input"] = tc["args"]
    if payload.get("stepIdx") is not None:
        data["step_idx"] = payload["stepIdx"]
    if payload.get("error"):
        data["error"] = str(payload["error"])
    if payload.get("modelName"):
        data["model"] = str(payload["modelName"])

    Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="tool_result",
        data=data,
    )


def _handle_post_invocation(payload: dict[str, Any]) -> None:
    from thirdeye.platforms.antigravity.usage import capture_usage_antigravity

    sid = _session_id(payload)
    if not sid:
        return
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    marker = _read_open_turn(sd)
    triggering_seq = marker["turn_seq"] if marker is not None else 0
    capture_usage_antigravity(
        thirdeye_home=config.root,
        session_id=sid,
        transcript_path=_transcript_path(payload),
        triggering_seq=triggering_seq,
    )


def _handle_stop(payload: dict[str, Any]) -> None:
    from thirdeye.otel_export import export_turn
    from thirdeye.platforms.antigravity.tracing import build_turn, termination_to_status
    from thirdeye.platforms.antigravity.usage import capture_usage_antigravity

    sid = _session_id(payload)
    if not sid:
        return
    cwd = _cwd(payload)
    config = Config.load()
    sd = session_dir(config.root, PLATFORM_NAME, sid)
    marker = _read_open_turn(sd)

    data = _strip_payload(payload)
    if "terminationReason" in payload:
        data["termination_reason"] = payload["terminationReason"]
    if payload.get("error"):
        data["error"] = str(payload["error"])

    seq = Store(config).append_event(
        session_id=sid,
        platform=PLATFORM_NAME,
        cwd=cwd,
        t="assistant_message",
        data=data,
    )
    if seq is None:
        return

    tx_path = _transcript_path(payload) or (marker["transcript_path"] if marker else None)
    capture_usage_antigravity(
        thirdeye_home=config.root,
        session_id=sid,
        transcript_path=tx_path,
        triggering_seq=seq,
    )

    try:
        stop_ts = SessionReader(sd).get_event(seq).get("ts", "")
        turn_seq = marker["turn_seq"] if marker is not None else seq
        start_ts = marker["start_ts"] if marker is not None else stop_ts
        prompt = marker["prompt"] if marker is not None else str(payload.get("lastUserInput") or "")
        status = termination_to_status(payload.get("terminationReason"), payload.get("error"))

        extra_attrs: dict[str, Any] = {}
        if payload.get("terminationReason"):
            extra_attrs["antigravity.termination_reason"] = str(payload["terminationReason"])
        if payload.get("error"):
            extra_attrs["antigravity.error"] = str(payload["error"])
        if payload.get("modelName"):
            extra_attrs["model"] = str(payload["modelName"])

        turn = build_turn(
            session_dir_=sd,
            session_id=sid,
            turn_seq=turn_seq,
            stop_seq=seq,
            start_ts=start_ts,
            end_ts=stop_ts,
            prompt=prompt,
            transcript_path=tx_path,
            transcript_offset=marker["transcript_offset"] if marker is not None else None,
            transcript_source=marker["transcript_source"] if marker is not None else None,
            status=status,
            turn_span_id_override=marker["turn_span_id"] if marker is not None else None,
            extra_attributes=extra_attrs,
        )
        if marker is not None:
            _delete_open_turn(sd, expected_turn_seq=marker["turn_seq"])
        export_turn(config, sd, sid, PLATFORM_NAME, cwd, turn)
    except Exception as exc:
        log_capture_error(
            thirdeye_home=config.root,
            phase="export_turn",
            message=str(exc),
            platform=PLATFORM_NAME,
            session_id=sid,
        )


_DISPATCH = {
    "SessionStart": _handle_session_start,
    "PreInvocation": _handle_pre_invocation,
    "PostToolUse": _handle_post_tool_use,
    "PostInvocation": _handle_post_invocation,
    "Stop": _handle_stop,
}


def dispatch(payload: dict[str, Any]) -> None:
    """Route one parsed Antigravity hook payload."""
    if not payload or _reject_foreign_payload(payload):
        return
    handler = _DISPATCH.get(_event_name(payload))
    if handler is not None:
        handler(payload)


def main() -> None:
    try:
        dispatch(_read_stdin())
    except Exception:
        pass
    finally:
        _write_stdout_ok()
