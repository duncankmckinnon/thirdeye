"""Atomic local state for Cursor Cloud agent sync and SSE resume."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops
from thirdeye._compat.locking import LockMode, locked
from thirdeye.paths import platform_dir, session_dir

_CURSOR_PLATFORM = "cursor"
_CLOUD_STATE_FILENAME = "cursor-cloud-state.json"
_CLOUD_STATE_LOCK = "cursor-cloud-state.lock"
_SYNC_STATE_FILENAME = "cursor-cloud-sync.json"
_SYNC_STATE_LOCK = "cursor-cloud-sync.lock"


_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_AGENT_INVALID_CHARS = ("/", "\\", "\x00", ":", "<", ">", '"', "|", "?", "*")


def validate_agent_id(agent_id: str) -> str:
    """Validate that a Cursor Cloud agent ID is safe as a single path segment."""
    if not isinstance(agent_id, str) or not agent_id or agent_id.strip() != agent_id:
        raise ValueError("agent_id must be a non-empty, trimmed string")
    if agent_id in {".", ".."} or agent_id.endswith("."):
        raise ValueError("agent_id must not be '.', '..', or end with '.'")
    if any(ch in agent_id for ch in _AGENT_INVALID_CHARS):
        raise ValueError("agent_id contains invalid path characters")
    if any(ord(ch) < 32 or ch == "\x7f" for ch in agent_id):
        raise ValueError("agent_id contains control characters")
    stem = agent_id.split(".", 1)[0].upper()
    if stem in _WINDOWS_RESERVED_NAMES:
        raise ValueError("agent_id must not be a Windows reserved device name")
    return agent_id


def validate_run_id(run_id: str) -> str:
    """Validate that a Cursor Cloud run ID is a safe non-empty trimmed string."""
    if not isinstance(run_id, str) or not run_id or run_id.strip() != run_id:
        raise ValueError("run_id must be a non-empty, trimmed string")
    if run_id in {".", ".."}:
        raise ValueError("run_id must not be '.' or '..'")
    if any(ch in run_id for ch in ("/", "\\", "\x00")):
        raise ValueError("run_id contains invalid path characters")
    if any(ord(ch) < 32 or ch == "\x7f" for ch in run_id):
        raise ValueError("run_id contains control characters")
    return run_id


def cloud_state_path(thirdeye_root: Path, agent_id: str) -> Path:
    validated = validate_agent_id(agent_id)
    return session_dir(thirdeye_root, _CURSOR_PLATFORM, validated) / _CLOUD_STATE_FILENAME


def cloud_state_lock_path(thirdeye_root: Path, agent_id: str) -> Path:
    validated = validate_agent_id(agent_id)
    return session_dir(thirdeye_root, _CURSOR_PLATFORM, validated) / _CLOUD_STATE_LOCK


def sync_state_path(thirdeye_root: Path) -> Path:
    return Path(thirdeye_root) / "state" / _SYNC_STATE_FILENAME


def sync_state_lock_path(thirdeye_root: Path) -> Path:
    return Path(thirdeye_root) / "state" / _SYNC_STATE_LOCK


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(data, indent=2, sort_keys=False) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        fsops.replace(tmp_name, path)
    except BaseException:
        fsops.unlink(Path(tmp_name), missing_ok=True)
        raise


def _read_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        raw = json.loads(fsops.read_text(path, encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def default_run_state() -> dict[str, Any]:
    return {
        "status": None,
        "finalized": False,
        "last_event_id": None,
        "seen_tool_call_ids": [],
        "open_tool_call_ids": [],
        "user_message_emitted": False,
        "assistant_message_emitted": False,
        "turn_stop_seq": None,
    }


def _normalize_run_state(raw: Any) -> dict[str, Any]:
    base = default_run_state()
    if not isinstance(raw, dict):
        return base
    if raw.get("status") is not None:
        base["status"] = str(raw["status"])
    base["finalized"] = bool(raw.get("finalized", False))
    last_event_id = raw.get("last_event_id")
    base["last_event_id"] = str(last_event_id) if last_event_id not in (None, "") else None
    seen = raw.get("seen_tool_call_ids")
    if isinstance(seen, list):
        base["seen_tool_call_ids"] = [str(item) for item in seen if isinstance(item, str)]
    opened = raw.get("open_tool_call_ids")
    if isinstance(opened, list):
        base["open_tool_call_ids"] = [str(item) for item in opened if isinstance(item, str)]
    base["user_message_emitted"] = bool(raw.get("user_message_emitted", False))
    base["assistant_message_emitted"] = bool(raw.get("assistant_message_emitted", False))
    stop_seq = raw.get("turn_stop_seq")
    if isinstance(stop_seq, int) and not isinstance(stop_seq, bool):
        base["turn_stop_seq"] = stop_seq
    return base


def _normalize_cloud_state(agent_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    runs_raw = raw.get("runs")
    runs: dict[str, dict[str, Any]] = {}
    if isinstance(runs_raw, dict):
        for rid, rstate in runs_raw.items():
            if isinstance(rid, str) and rid:
                runs[rid] = _normalize_run_state(rstate)
    return {
        "agent_id": agent_id,
        "repo_url": raw.get("repo_url") if isinstance(raw.get("repo_url"), str) else None,
        "branch_name": raw.get("branch_name") if isinstance(raw.get("branch_name"), str) else None,
        "pr_url": raw.get("pr_url") if isinstance(raw.get("pr_url"), str) else None,
        "runs": runs,
    }


def read_cloud_state(thirdeye_root: Path, agent_id: str) -> dict[str, Any]:
    validated = validate_agent_id(agent_id)
    path = cloud_state_path(thirdeye_root, validated)
    lock = cloud_state_lock_path(thirdeye_root, validated)
    if not path.exists() and not lock.exists():
        return _normalize_cloud_state(validated, {})
    with locked(lock, LockMode.SHARED):
        return _normalize_cloud_state(validated, _read_json_dict(path))


def update_cloud_state(
    thirdeye_root: Path,
    agent_id: str,
    mutator: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    """Atomically read-modify-write per-session cloud state under an exclusive lock."""
    validated = validate_agent_id(agent_id)
    path = cloud_state_path(thirdeye_root, validated)
    lock = cloud_state_lock_path(thirdeye_root, validated)
    with locked(lock, LockMode.EXCLUSIVE):
        state = _normalize_cloud_state(validated, _read_json_dict(path))
        mutator(state)
        normalized = _normalize_cloud_state(validated, state)
        _atomic_write_json(path, normalized)
        return normalized


def ensure_run_state(state: dict[str, Any], run_id: str) -> dict[str, Any]:
    validated_run = validate_run_id(run_id)
    runs = state.setdefault("runs", {})
    if validated_run not in runs or not isinstance(runs[validated_run], dict):
        runs[validated_run] = default_run_state()
    else:
        runs[validated_run] = _normalize_run_state(runs[validated_run])
    return runs[validated_run]


def _parse_iso(ts: str | None) -> datetime | None:
    if not ts or not isinstance(ts, str):
        return None
    normalized = ts[:-1] + "+00:00" if ts.endswith("Z") else ts
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def read_sync_state(thirdeye_root: Path) -> dict[str, str | None]:
    path = sync_state_path(thirdeye_root)
    lock = sync_state_lock_path(thirdeye_root)
    if not path.exists() and not lock.exists():
        return {"last_sync_ts": None, "high_water_ts": None}
    with locked(lock, LockMode.SHARED):
        raw = _read_json_dict(path)
    last_sync = raw.get("last_sync_ts")
    high_water = raw.get("high_water_ts")
    return {
        "last_sync_ts": last_sync if isinstance(last_sync, str) and last_sync else None,
        "high_water_ts": high_water if isinstance(high_water, str) and high_water else None,
    }


def update_sync_state(
    thirdeye_root: Path,
    *,
    last_sync_ts: str | None = None,
    high_water_ts: str | None = None,
) -> dict[str, str | None]:
    path = sync_state_path(thirdeye_root)
    lock = sync_state_lock_path(thirdeye_root)
    with locked(lock, LockMode.EXCLUSIVE):
        raw = _read_json_dict(path)
        current_last = raw.get("last_sync_ts") if isinstance(raw.get("last_sync_ts"), str) else None
        current_hw = raw.get("high_water_ts") if isinstance(raw.get("high_water_ts"), str) else None
        next_last = last_sync_ts if last_sync_ts is not None else current_last
        next_hw = current_hw
        if high_water_ts:
            new_dt = _parse_iso(high_water_ts)
            cur_dt = _parse_iso(current_hw)
            if current_hw is None or (new_dt is not None and (cur_dt is None or new_dt > cur_dt)):
                next_hw = high_water_ts
        payload: dict[str, Any] = {
            "last_sync_ts": next_last,
            "high_water_ts": next_hw,
        }
        _atomic_write_json(path, payload)
        return {"last_sync_ts": next_last, "high_water_ts": next_hw}


def count_synced_cloud_sessions(thirdeye_root: Path) -> int:
    cursor_dir = platform_dir(thirdeye_root, _CURSOR_PLATFORM)
    if not cursor_dir.is_dir():
        return 0
    count = 0
    try:
        for entry in cursor_dir.iterdir():
            if entry.is_dir() and (entry / _CLOUD_STATE_FILENAME).is_file():
                count += 1
    except OSError:
        return count
    return count
