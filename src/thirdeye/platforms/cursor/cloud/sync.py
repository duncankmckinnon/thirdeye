"""One-shot REST sync for Cursor Cloud Agents."""

from __future__ import annotations

import os
from collections.abc import Iterable
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.cursor.cloud.admin_usage import (
    resolve_admin_api_key,
    sync_usage_window,
)
from thirdeye.platforms.cursor.cloud.client import CursorCloudApiError, CursorCloudClient
from thirdeye.platforms.cursor.cloud.config import load_cursor_cloud_config
from thirdeye.platforms.cursor.cloud.state import (
    ensure_run_state,
    read_cloud_state,
    update_cloud_state,
    update_sync_state,
    validate_agent_id,
    validate_run_id,
)
from thirdeye.platforms.cursor.cloud.stream import (
    TERMINAL_RUN_STATUSES,
    OnRunCompleted,
    RunSyncOutcome,
    ensure_cloud_tags,
    extract_cloud_metadata,
    finalize_and_export_turn,
    normalize_stop_status,
)
from thirdeye.store import Store
from thirdeye.usage.errlog import log_capture_error
from thirdeye.writer import utc_iso_ms

_PLATFORM = "cursor"
_DEFAULT_LIMIT = 50


@dataclass(frozen=True)
class CloudSyncSummary:
    """Aggregate summary for one Cursor Cloud sync pass."""

    agents_seen: int
    runs_seen: int
    runs_synced: int
    runs_skipped: int
    runs_active: int
    runs_errored: int
    high_water_ts: str | None
    last_sync_ts: str
    outcomes: tuple[RunSyncOutcome, ...] = ()


def _parse_iso_dt(value: str | datetime | None, *, strict: bool = True) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, bool):
        if strict:
            raise ValueError(f"invalid timestamp: {value!r}")
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    if not isinstance(value, str):
        if strict:
            raise ValueError(f"invalid timestamp: {value!r}")
        return None
    stripped = value.strip()
    if not stripped:
        return None
    normalized = stripped[:-1] + "+00:00" if stripped.endswith("Z") else stripped
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError as exc:
        if strict:
            raise ValueError(f"invalid ISO-8601 timestamp: {value!r}") from exc
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _parse_remote_ts(value: Any) -> datetime | None:
    return _parse_iso_dt(value, strict=False)


def _extract_item_ts(item: dict[str, Any]) -> str | None:
    for key in (
        "updatedAt",
        "updated_at",
        "completedAt",
        "completed_at",
        "finishedAt",
        "finished_at",
        "endedAt",
        "ended_at",
        "createdAt",
        "created_at",
        "startedAt",
        "started_at",
    ):
        val = item.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _extract_list(payload: dict[str, Any], *keys: str) -> list[dict[str, Any]]:
    for key in (*keys, "items", "data", "results"):
        val = payload.get(key)
        if isinstance(val, list):
            return [entry for entry in val if isinstance(entry, dict)]
    return []


def _extract_next_cursor(payload: dict[str, Any]) -> str | None:
    for key in ("nextCursor", "next_cursor", "cursor"):
        val = payload.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _unwrap_agent(payload: dict[str, Any]) -> dict[str, Any]:
    nested = payload.get("agent")
    if isinstance(nested, dict) and not any(k in payload for k in ("id", "agentId", "agent_id")):
        return nested
    return payload


def _agent_id(agent: dict[str, Any]) -> str | None:
    for key in ("id", "agentId", "agent_id"):
        val = agent.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _run_id(run: dict[str, Any]) -> str | None:
    for key in ("id", "runId", "run_id"):
        val = run.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _paginate_agents(client: CursorCloudClient, *, limit: int) -> list[dict[str, Any]]:
    agents: list[dict[str, Any]] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    while True:
        page = client.list_agents(cursor=cursor, limit=limit)
        batch = _extract_list(page, "agents")
        agents.extend(batch)
        next_cursor = _extract_next_cursor(page)
        if not next_cursor or next_cursor in seen_cursors or not batch:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    return agents


def _paginate_runs(client: CursorCloudClient, agent_id: str, *, limit: int) -> list[dict[str, Any]]:
    runs: list[dict[str, Any]] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    while True:
        try:
            page = client.list_runs(agent_id, cursor=cursor, limit=limit)
        except CursorCloudApiError as exc:
            if exc.status_code == 404 and cursor is None:
                return []
            raise
        batch = _extract_list(page, "runs")
        runs.extend(batch)
        next_cursor = _extract_next_cursor(page)
        if not next_cursor or next_cursor in seen_cursors or not batch:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    return runs


def _unwrap_run(payload: dict[str, Any]) -> dict[str, Any]:
    nested = payload.get("run")
    if isinstance(nested, dict) and not any(k in payload for k in ("id", "runId", "run_id")):
        return nested
    return payload


def _normalize_msg_ts(raw: Any) -> str | None:
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped or None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        epoch_s = float(raw) / 1000.0 if abs(float(raw)) > 1e11 else float(raw)
        dt = datetime.fromtimestamp(epoch_s, tz=UTC)
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{dt.microsecond // 1000:03d}Z"
    return None


def _v0_messages(conv: dict[str, Any]) -> list[dict[str, Any]]:
    raw_msgs = conv.get("messages")
    if not isinstance(raw_msgs, list):
        return []
    parsed: list[dict[str, Any]] = []
    for item in raw_msgs:
        if not isinstance(item, dict):
            continue
        raw_type = str(item.get("type") or item.get("role") or "").strip().lower()
        text = ""
        for key in ("text", "content", "prompt", "message", "output"):
            val = item.get(key)
            if isinstance(val, str) and val:
                text = val
                break
        if not text:
            continue
        msg_ts: str | None = None
        for ts_key in ("timestamp", "createdAt", "created_at", "ts", "updatedAt", "updated_at"):
            if ts_key in item and item[ts_key] is not None:
                msg_ts = _normalize_msg_ts(item[ts_key])
                if msg_ts:
                    break
        if raw_type in {"user_message", "user"}:
            parsed.append({"kind": "user_message", "text": text, "ts": msg_ts})
        elif raw_type in {"assistant_thought", "thinking", "thought", "reasoning"}:
            parsed.append({"kind": "assistant_thought", "text": text, "ts": msg_ts})
        elif raw_type in {"assistant_message", "assistant"}:
            parsed.append({"kind": "assistant_message", "text": text, "ts": msg_ts})
    return parsed


_V0_SHARED_META_KEYS = (
    "git",
    "source",
    "target",
    "repo_url",
    "repoUrl",
    "repository",
    "branch_name",
    "branchName",
    "pr_url",
    "prUrl",
    "cwd",
    "workspace",
    "workspace_path",
    "workspacePath",
    "working_dir",
    "workingDir",
)
_V0_COMPLETION_META_KEYS = (
    "model",
    "model_name",
    "modelName",
    "durationMs",
    "duration_ms",
    "usage",
    "tokenUsage",
    "token_usage",
)


def _synthesize_v0_runs(
    agent: dict[str, Any], agent_id: str, conv: dict[str, Any]
) -> list[dict[str, Any]]:
    msgs = _v0_messages(conv)
    agent_status = str(agent.get("status") or "").strip().upper()
    meta = extract_cloud_metadata(agent)

    if not msgs:
        if agent_status not in TERMINAL_RUN_STATUSES and not meta["prompt"] and not meta["result"]:
            return []
        fallback_run_id = (
            _agent_or_run_str(agent, "runId", "run_id", "latestRunId", "latest_run_id")
            or f"{agent_id}:v0"
        )
        if fallback_run_id == agent_id:
            fallback_run_id = f"{agent_id}:v0"
        synthetic: dict[str, Any] = {
            "id": fallback_run_id,
            "status": agent_status or "COMPLETED",
            "_is_v0": True,
            "_v0_messages": [],
        }
        for key in (
            *_V0_SHARED_META_KEYS,
            *_V0_COMPLETION_META_KEYS,
            "prompt",
            "result",
            "summary",
            "output",
            "createdAt",
            "updatedAt",
            "completedAt",
        ):
            if key in agent:
                synthetic[key] = agent[key]
        return [synthetic]

    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for msg in msgs:
        if msg["kind"] == "user_message" and current:
            segments.append(current)
            current = [msg]
        else:
            current.append(msg)
    if current:
        segments.append(current)

    runs: list[dict[str, Any]] = []
    total = len(segments)
    for idx, seg in enumerate(segments):
        is_last = idx == total - 1
        seg_run_id = f"{agent_id}:v0" if idx == 0 else f"{agent_id}:v0:{idx + 1}"
        user_texts = [m["text"] for m in seg if m["kind"] == "user_message"]
        assistant_texts = [m["text"] for m in seg if m["kind"] == "assistant_message"]
        seg_prompt = user_texts[0] if user_texts else (meta["prompt"] if total == 1 else "")
        seg_result = (
            "\n\n".join(assistant_texts) if assistant_texts else (meta["result"] if is_last else "")
        )
        if not is_last:
            seg_status = "COMPLETED"
        else:
            seg_status = agent_status or ("COMPLETED" if (seg_result or seg) else "")

        seg_ts = [m["ts"] for m in seg if m.get("ts")]
        synthetic = {
            "id": seg_run_id,
            "status": seg_status or "COMPLETED",
            "_is_v0": True,
            "_v0_messages": seg,
        }
        if seg_prompt:
            synthetic["prompt"] = seg_prompt
        if seg_result:
            synthetic["result"] = seg_result
        if seg_ts:
            synthetic["createdAt"] = seg_ts[0]
            synthetic["updatedAt"] = seg_ts[-1]
        elif is_last:
            for ts_key in ("createdAt", "created_at", "updatedAt", "updated_at", "completedAt"):
                if ts_key in agent:
                    synthetic[ts_key] = agent[ts_key]
        for key in _V0_SHARED_META_KEYS:
            if key in agent:
                synthetic[key] = agent[key]
        if is_last:
            for key in _V0_COMPLETION_META_KEYS:
                if key in agent:
                    synthetic[key] = agent[key]
        runs.append(synthetic)
    return runs


def _agent_or_run_str(mapping: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        val = mapping.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _sync_terminal_run(
    config: Config,
    client: CursorCloudClient,
    *,
    agent: dict[str, Any],
    run: dict[str, Any],
    agent_id: str,
    run_id: str,
    status_upper: str,
    export: bool,
    on_run_completed: OnRunCompleted | None,
) -> RunSyncOutcome:
    validate_agent_id(agent_id)
    validate_run_id(run_id)

    cloud_state = read_cloud_state(config.root, agent_id)
    run_state = cloud_state["runs"].get(run_id, {})
    is_v0 = bool(run.get("_is_v0")) or isinstance(run.get("_v0_messages"), list)
    meta_info = extract_cloud_metadata(run, agent)

    prompt = meta_info["prompt"]
    result = meta_info["result"]
    if not is_v0 and (not prompt or not result):
        detail: dict[str, Any] = {}
        try:
            raw_detail = client.get_run(agent_id, run_id)
            if isinstance(raw_detail, dict) and raw_detail:
                detail = _unwrap_run(raw_detail)
        except CursorCloudApiError as exc:
            if exc.status_code != 404:
                raise
        if detail:
            meta_info = extract_cloud_metadata(detail, run, agent)
            prompt = meta_info["prompt"]
            result = meta_info["result"]

    repo_url: str | None = meta_info["repo_url"] or cloud_state.get("repo_url")
    branch_name: str | None = meta_info["branch_name"] or cloud_state.get("branch_name")
    pr_url: str | None = meta_info["pr_url"] or cloud_state.get("pr_url")
    cwd: str = meta_info["cwd"] or repo_url or os.getcwd()

    conv_msgs: list[dict[str, Any]] = []
    prefetched_msgs = run.get("_v0_messages")
    if isinstance(prefetched_msgs, list):
        conv_msgs = prefetched_msgs
    elif isinstance(run.get("_v0_conversation"), dict):
        conv_msgs = _v0_messages(run["_v0_conversation"])

    if not prompt and conv_msgs:
        user_texts = [m["text"] for m in conv_msgs if m["kind"] == "user_message"]
        if user_texts:
            prompt = user_texts[0]
    if not result and conv_msgs:
        assistant_texts = [m["text"] for m in conv_msgs if m["kind"] == "assistant_message"]
        if assistant_texts:
            result = "\n\n".join(assistant_texts)
    thoughts = [m["text"] for m in conv_msgs if m["kind"] == "assistant_thought"]

    store = Store(config)
    sd = session_dir(config.root, _PLATFORM, agent_id)
    events_written = 0
    user_message_emitted = bool(run_state.get("user_message_emitted", False))
    assistant_message_emitted = bool(run_state.get("assistant_message_emitted", False))
    stop_seq: int | None = run_state.get("turn_stop_seq")

    def _persist_run_state(*, finalized: bool) -> None:
        def _mutate(state: dict[str, Any]) -> None:
            if repo_url:
                state["repo_url"] = repo_url
            if branch_name:
                state["branch_name"] = branch_name
            if pr_url:
                state["pr_url"] = pr_url
            entry = ensure_run_state(state, run_id)
            entry["status"] = status_upper
            entry["finalized"] = finalized
            entry["user_message_emitted"] = user_message_emitted
            entry["assistant_message_emitted"] = assistant_message_emitted
            if stop_seq is not None:
                entry["turn_stop_seq"] = stop_seq

        update_cloud_state(config.root, agent_id, _mutate)

    if stop_seq is None:
        if prompt and not user_message_emitted:
            seq = store.append_event(
                session_id=agent_id,
                platform=_PLATFORM,
                cwd=cwd,
                t="user_message",
                data={
                    "prompt": prompt,
                    "generation_id": run_id,
                    "cursor_hosting": "cloud",
                },
            )
            events_written += 1
            user_message_emitted = True
            ensure_cloud_tags(config, agent_id, seq, prompt_text=prompt)

        if not assistant_message_emitted:
            for thought_text in thoughts:
                payload: dict[str, Any] = {
                    "text": thought_text,
                    "generation_id": run_id,
                    "cursor_hosting": "cloud",
                }
                if meta_info["model"]:
                    payload["model"] = meta_info["model"]
                seq = store.append_event(
                    session_id=agent_id,
                    platform=_PLATFORM,
                    cwd=cwd,
                    t="assistant_thought",
                    data=payload,
                )
                events_written += 1
                ensure_cloud_tags(config, agent_id, seq)

        if result and not assistant_message_emitted:
            payload = {
                "text": result,
                "generation_id": run_id,
                "cursor_hosting": "cloud",
            }
            if meta_info["model"]:
                payload["model"] = meta_info["model"]
            seq = store.append_event(
                session_id=agent_id,
                platform=_PLATFORM,
                cwd=cwd,
                t="assistant_message",
                data=payload,
            )
            events_written += 1
            assistant_message_emitted = True
            ensure_cloud_tags(config, agent_id, seq)

        stop_payload: dict[str, Any] = {
            "generation_id": run_id,
            "cursor_hosting": "cloud",
            "status": normalize_stop_status(status_upper),
        }
        if meta_info["model"]:
            stop_payload["model"] = meta_info["model"]
        if meta_info["duration_ms"] is not None:
            stop_payload["duration_ms"] = meta_info["duration_ms"]
        stop_payload.update(meta_info["usage"])

        stop_seq = store.append_event(
            session_id=agent_id,
            platform=_PLATFORM,
            cwd=cwd,
            t="turn_stop",
            data=stop_payload,
        )
        events_written += 1
        ensure_cloud_tags(config, agent_id, stop_seq)
        _persist_run_state(finalized=False)

    exported = finalize_and_export_turn(
        config,
        sd=sd,
        agent_id=agent_id,
        run_id=run_id,
        cwd=cwd,
        stop_seq=stop_seq,
        raw_status=status_upper,
        repo_url=repo_url,
        branch_name=branch_name,
        pr_url=pr_url,
        export=export,
    )

    _persist_run_state(finalized=True)

    outcome = RunSyncOutcome(
        agent_id=agent_id,
        run_id=run_id,
        status=status_upper,
        finalized=True,
        events_written=events_written,
        events_processed=0,
        last_event_id=run_state.get("last_event_id"),
        turn_stop_seq=stop_seq,
        exported=exported,
        cwd=cwd,
    )
    if on_run_completed is not None:
        on_run_completed(agent_id, run_id, outcome)
    return outcome


def _max_ts(candidates: Iterable[str | None]) -> str | None:
    best_str: str | None = None
    best_dt: datetime | None = None
    for item in candidates:
        dt = _parse_remote_ts(item)
        if dt is None:
            continue
        if best_dt is None or dt > best_dt:
            best_dt = dt
            best_str = item
    return best_str


def _run_sort_key(run: dict[str, Any]) -> tuple[int, float]:
    for key in (
        "createdAt",
        "created_at",
        "startedAt",
        "started_at",
        "completedAt",
        "completed_at",
        "finishedAt",
        "finished_at",
        "endedAt",
        "ended_at",
        "updatedAt",
        "updated_at",
    ):
        dt = _parse_remote_ts(run.get(key))
        if dt is not None:
            return (0, dt.timestamp())
    return (1, 0.0)


def sync_cloud_agents(
    config: Config,
    client: CursorCloudClient | None = None,
    *,
    agent_id: str | None = None,
    since: str | datetime | None = None,
    limit: int = _DEFAULT_LIMIT,
    export: bool = True,
    on_run_completed: OnRunCompleted | None = None,
    include_usage: bool = True,
    skip_runs: AbstractSet[tuple[str, str]] | None = None,
) -> CloudSyncSummary:
    """Sync completed Cursor Cloud agent runs into the local Thirdeye store."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
        raise ValueError("limit must be a positive integer")
    since_dt = _parse_iso_dt(since, strict=True)
    resolved_client = (
        client if client is not None else CursorCloudClient(load_cursor_cloud_config(config))
    )

    if agent_id is not None:
        validate_agent_id(agent_id)
        agents = [_unwrap_agent(resolved_client.get_agent(agent_id))]
    else:
        agents = _paginate_agents(resolved_client, limit=limit)

    agents_seen = 0
    runs_seen = 0
    runs_synced = 0
    runs_skipped = 0
    runs_active = 0
    runs_errored = 0
    outcomes: list[RunSyncOutcome] = []
    observed_timestamps: list[str | None] = []

    for agent in agents:
        aid = _agent_id(agent) or agent_id
        if not aid:
            continue
        try:
            validate_agent_id(aid)
        except ValueError:
            runs_errored += 1
            continue

        agents_seen += 1
        agent_ts = _extract_item_ts(agent)

        try:
            runs = _paginate_runs(resolved_client, aid, limit=limit)
        except Exception as exc:
            runs_errored += 1
            log_capture_error(
                thirdeye_home=config.root,
                phase="cursor_cloud_list_runs",
                error=exc,
                platform=_PLATFORM,
                session_id=aid,
            )
            continue

        if not runs:
            try:
                conv = resolved_client.get_conversation_v0(aid)
                runs = _synthesize_v0_runs(agent, aid, conv)
            except Exception as exc:
                runs_errored += 1
                log_capture_error(
                    thirdeye_home=config.root,
                    phase="cursor_cloud_v0_fallback",
                    error=exc,
                    platform=_PLATFORM,
                    session_id=aid,
                )
                continue

        runs = sorted(runs, key=_run_sort_key)
        cloud_state = read_cloud_state(config.root, aid)

        for run in runs:
            rid = _run_id(run)
            if not rid:
                continue
            try:
                validate_run_id(rid)
            except ValueError:
                runs_errored += 1
                continue
            runs_seen += 1
            run_ts = _extract_item_ts(run) or agent_ts

            if since_dt is not None and run_ts is not None:
                run_dt = _parse_remote_ts(run_ts)
                if run_dt is not None and run_dt < since_dt:
                    runs_skipped += 1
                    continue

            run_state = cloud_state["runs"].get(rid, {})
            if run_state.get("finalized"):
                runs_skipped += 1
                observed_timestamps.append(run_ts)
                continue

            if skip_runs is not None and (aid, rid) in skip_runs:
                runs_active += 1
                continue

            status_upper = str(run.get("status") or agent.get("status") or "").strip().upper()
            if status_upper not in TERMINAL_RUN_STATUSES:
                runs_active += 1
                continue

            try:
                outcome = _sync_terminal_run(
                    config,
                    resolved_client,
                    agent=agent,
                    run=run,
                    agent_id=aid,
                    run_id=rid,
                    status_upper=status_upper,
                    export=export,
                    on_run_completed=on_run_completed,
                )
            except Exception as exc:
                runs_errored += 1
                log_capture_error(
                    thirdeye_home=config.root,
                    phase="cursor_cloud_sync_run",
                    error=exc,
                    platform=_PLATFORM,
                    session_id=aid,
                )
                continue

            observed_timestamps.append(run_ts)
            outcomes.append(outcome)
            runs_synced += 1

    last_sync_ts = utc_iso_ms()
    high_water = _max_ts(observed_timestamps)
    persisted = update_sync_state(
        config.root,
        last_sync_ts=last_sync_ts,
        high_water_ts=high_water,
    )
    if include_usage and resolve_admin_api_key(config):
        if isinstance(since, datetime):
            dt = since.replace(tzinfo=UTC) if since.tzinfo is None else since.astimezone(UTC)
            usage_since = dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        elif isinstance(since, str) and since.strip():
            usage_since = since.strip()
        else:
            usage_since = (datetime.now(UTC) - timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%S.%f")[
                :-3
            ] + "Z"
        try:
            sync_usage_window(
                config,
                since=usage_since,
                until=last_sync_ts,
                agent_id=agent_id,
                export=export,
            )
        except Exception as exc:
            log_capture_error(
                thirdeye_home=config.root,
                phase="cursor_cloud_sync_usage",
                error=exc,
                platform=_PLATFORM,
                session_id=agent_id or "",
            )
    return CloudSyncSummary(
        agents_seen=agents_seen,
        runs_seen=runs_seen,
        runs_synced=runs_synced,
        runs_skipped=runs_skipped,
        runs_active=runs_active,
        runs_errored=runs_errored,
        high_water_ts=persisted["high_water_ts"],
        last_sync_ts=last_sync_ts,
        outcomes=tuple(outcomes),
    )
