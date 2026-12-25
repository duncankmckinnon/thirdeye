"""Detached worker process for `thirdeye.otel_export`.

`otel_export.export_turn` and `otel_export.export_spans` write small job files
describing completed turns or live span batches and spawn this module
(``python -m thirdeye.otel_worker <job_path>``) as a detached, unwaited-for
child. All the actual Logfire work — configuring the SDK, building the turn's
whole span subtree, and flushing (a real network round trip) — happens here,
off the hook process's critical path.

Run standalone, never imported by anything that cares about its return value:
every failure mode ends in a clean process exit, never a traceback on stderr
(this can run well after the parent hook process, and possibly the coding
harness itself, is gone — there's no one left to usefully see it). A failure
is instead logged, best-effort, to the same breadcrumb log hook invocations
use -- without that, a span that silently never lands in Logfire is
otherwise indistinguishable from one that was never attempted.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops, proc
from thirdeye.paths import otel_jobs_dir

_JOB_CLAIM_STALE_S = 30.0
_JOB_MAX_ATTEMPTS = 5
_ACCOUNTING_KINDS = frozenset({"session_accounting", "turn_accounting"})


def _write_job_state(job_path: Path, payload: dict[str, Any]) -> None:
    """Atomically publish a claim/retry state without partial JSON."""
    temporary = job_path.with_name(f".{job_path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, default=str), encoding="utf-8", newline="\n")
    fsops.replace(temporary, job_path)
    fsops.sync_directory(job_path.parent)


def _job_claim_path(job_path: Path) -> Path:
    return job_path.with_suffix(f"{job_path.suffix}.claim")


def _parse_claim_pid(raw: str) -> int | None:
    stripped = raw.strip()
    if not stripped:
        return None
    try:
        data = json.loads(stripped)
    except json.JSONDecodeError:
        return int(stripped) if stripped.isdigit() and int(stripped) > 0 else None
    if isinstance(data, dict):
        pid = data.get("pid")
        if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0:
            return pid
        return None
    if isinstance(data, int) and not isinstance(data, bool) and data > 0:
        return data
    return None


def _create_job_claim(path: Path) -> bool:
    payload = json.dumps({"pid": os.getpid(), "ts": time.time()}).encode("utf-8")
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)
    return True


def _claim_job(job_path: Path, payload: dict[str, Any]) -> dict[str, Any] | None:
    """Recover a claimed-but-unsent job and claim it for this worker.

    Remote flush and local deletion cannot be a single transaction. A crash in
    between can retry a deterministic span, reducing but not eliminating
    remote duplicates.
    """
    state = payload.get("state")
    if state == "emitted":
        fsops.unlink(job_path, missing_ok=True)
        _release_job_claim(job_path)
        return None
    if state == "failed":
        _release_job_claim(job_path)
        return None
    claim_path = _job_claim_path(job_path)
    if not _create_job_claim(claim_path):
        try:
            stale = time.time() - claim_path.stat().st_mtime > _JOB_CLAIM_STALE_S
        except OSError:
            stale = True
        if not stale:
            return None
        fsops.unlink(claim_path, missing_ok=True)
        if not _create_job_claim(claim_path):
            return None
    claimed = dict(payload)
    claimed["state"] = "claimed"
    claimed["attempt"] = int(payload.get("attempt", 0))
    _write_job_state(job_path, claimed)
    return claimed


def _release_job_claim(job_path: Path) -> None:
    fsops.unlink(_job_claim_path(job_path), missing_ok=True)


def _retry_job(job_path: Path, payload: dict[str, Any]) -> None:
    next_attempt = int(payload.get("attempt", 0)) + 1
    retry = dict(payload)
    retry["attempt"] = next_attempt
    retry["state"] = "failed" if next_attempt >= _JOB_MAX_ATTEMPTS else "queued"
    _write_job_state(job_path, retry)


def _mark_emitted(job_path: Path, payload: dict[str, Any]) -> None:
    emitted = dict(payload)
    emitted["state"] = "emitted"
    _write_job_state(job_path, emitted)


def _accounting_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "accounting_id": payload["accounting_id"],
        "usage": payload["usage"],
        "attribution_status": payload["attribution_status"],
        "agent_id": payload.get("agent_id"),
        "attributes": payload.get("attributes") or {},
        "call_id": payload.get("call_id"),
    }


def _run_accounting_job(job_path: Path, payload: dict[str, Any]) -> None:
    """Claim, export, and ack one accounting job. Retryable on failure."""
    try:
        claimed = _claim_job(job_path, payload)
    except Exception as exc:
        _log_worker_failure(kind="job_claim", payload=payload, error=exc)
        return
    if claimed is None:
        return

    from thirdeye.otel_export import _captured_attributes

    token = _captured_attributes.set(claimed.get("captured_attributes") or {})
    kind = claimed.get("kind")
    delivered = False
    try:
        from thirdeye.config import Config
        from thirdeye.otel_export import (
            _export_session_accounting_inner,
            _export_turn_accounting_inner,
        )

        config = Config.load()
        if kind == "session_accounting":
            _export_session_accounting_inner(
                config=config,
                session_dir_=Path(claimed["session_dir"]),
                session_id=claimed["session_id"],
                platform=claimed["platform"],
                cwd=claimed["cwd"],
                accounting=_accounting_from_payload(claimed),
            )
        elif kind == "turn_accounting":
            _export_turn_accounting_inner(
                config=config,
                session_dir_=Path(claimed["session_dir"]),
                session_id=claimed["session_id"],
                platform=claimed["platform"],
                cwd=claimed["cwd"],
                turn_id=str(claimed["turn_id"]),
                accounting=_accounting_from_payload(claimed),
                turn_span_id=claimed.get("turn_span_id"),
            )
        else:
            raise RuntimeError(f"unhandled accounting job kind {kind!r}")
        _mark_emitted(job_path, claimed)
        delivered = True
    except Exception as exc:
        try:
            _retry_job(job_path, claimed)
        except Exception:
            pass
        _log_worker_failure(kind=str(kind or ""), payload=claimed, error=exc)
    finally:
        _captured_attributes.reset(token)
        _release_job_claim(job_path)
    if delivered:
        fsops.unlink(job_path, missing_ok=True)


def _acquire_ephemeral_claim(job_path: Path) -> bool:
    """Take a short-lived exclusive claim before unlinking a non-accounting job."""
    claim_path = _job_claim_path(job_path)
    for _ in range(2):
        if _create_job_claim(claim_path):
            return True
        try:
            st = claim_path.stat()
            raw = claim_path.read_text(encoding="utf-8")
        except FileNotFoundError:
            # Claim disappeared mid-check; retry creation without unlinking a sibling's file.
            continue
        except OSError:
            return False
        pid = _parse_claim_pid(raw)
        dead_pid = pid is not None and not proc.pid_alive(pid)
        expired = time.time() - st.st_mtime > _JOB_CLAIM_STALE_S
        if not dead_pid and not expired:
            return False
        try:
            current_st = claim_path.stat()
        except FileNotFoundError:
            continue
        except OSError:
            return False
        if (current_st.st_ino, current_st.st_mtime_ns) != (st.st_ino, st.st_mtime_ns):
            return False
        fsops.unlink(claim_path, missing_ok=True)
        if _create_job_claim(claim_path):
            return True
    return False


def _process_job(job_path: Path, *, ignore_missing: bool = False) -> str | None:
    try:
        payload = json.loads(fsops.read_text(job_path, encoding="utf-8"))
    except FileNotFoundError as exc:
        if not ignore_missing:
            _log_worker_failure(kind="job_read", payload={}, error=exc)
        return None
    except PermissionError as exc:
        _log_worker_failure(kind="job_read", payload={}, error=exc)
        return None
    except json.JSONDecodeError as exc:
        _log_worker_failure(kind="job_read", payload={}, error=exc)
        fsops.unlink(job_path, missing_ok=True)
        return None
    except OSError as exc:
        _log_worker_failure(kind="job_read", payload={}, error=exc)
        return None
    if not isinstance(payload, dict):
        _log_worker_failure(
            kind="job_read",
            payload={},
            error=ValueError(f"expected JSON object in {job_path.name}"),
        )
        fsops.unlink(job_path, missing_ok=True)
        return None

    platform = str(payload.get("platform") or "").strip() or None
    kind = payload.get("kind")
    if kind in _ACCOUNTING_KINDS:
        _run_accounting_job(job_path, payload)
        return platform

    if not _acquire_ephemeral_claim(job_path):
        return platform
    try:
        if not job_path.exists():
            return platform
        # Existing platforms delete the ULID job as soon as it is readable. There
        # is no scanner to respawn retained turn/spans/subagent jobs, so a crash
        # or export failure must not leave poison pills on disk.
        try:
            fsops.unlink(job_path, missing_ok=False)
        except FileNotFoundError:
            return platform

        from thirdeye.otel_export import _captured_attributes

        token = _captured_attributes.set(payload.get("captured_attributes") or {})
        try:
            from thirdeye.config import Config

            config = Config.load()
            if kind == "turn":
                from thirdeye.otel_export import _export_turn_inner

                _export_turn_inner(
                    config=config,
                    session_dir_=Path(payload["session_dir"]),
                    session_id=payload["session_id"],
                    platform=payload["platform"],
                    cwd=payload["cwd"],
                    turn=payload["turn"],
                )
            elif kind == "spans":
                from thirdeye.otel_export import _export_spans_batch

                _export_spans_batch(
                    config=config,
                    session_dir_=Path(payload["session_dir"]),
                    session_id=payload["session_id"],
                    platform=payload["platform"],
                    cwd=payload["cwd"],
                    trace_id=payload["trace_id"],
                    spans=payload["spans"],
                )
            elif kind == "subagent_turn":
                from thirdeye.otel_export import _export_subagent_turn_inner

                _export_subagent_turn_inner(
                    config=config,
                    session_dir_=Path(payload["session_dir"]),
                    session_id=payload["session_id"],
                    platform=payload["platform"],
                    cwd=payload["cwd"],
                    trace_id=payload["trace_id"],
                    parent_span_id=payload["parent_span_id"],
                    turn=payload["turn"],
                )
            elif kind == "cursor_usage_sync":
                from thirdeye.platforms.cursor.cloud.admin_usage import run_usage_sync_job

                run_usage_sync_job(config, payload)
        except Exception as exc:
            _log_worker_failure(kind=str(kind or ""), payload=payload, error=exc)
        finally:
            _captured_attributes.reset(token)
    finally:
        _release_job_claim(job_path)
    return platform


def _job_sort_key(path: Path) -> tuple[int, str]:
    try:
        return (path.stat().st_mtime_ns, path.name)
    except OSError:
        return (0, path.name)


def _has_active_sibling_claim(jobs_dir: Path) -> bool:
    my_pid = os.getpid()
    for claim_path in jobs_dir.glob("*.json.claim"):
        if claim_path.name.startswith("."):
            continue
        try:
            raw = claim_path.read_text(encoding="utf-8")
        except OSError:
            continue
        pid = _parse_claim_pid(raw)
        if pid is None or pid == my_pid:
            continue
        if proc.pid_alive(pid):
            return True
    return False


def _wait_for_active_claims(jobs_dir: Path, wait_active_s: float) -> None:
    if wait_active_s <= 0:
        return
    deadline = time.monotonic() + wait_active_s
    while _has_active_sibling_claim(jobs_dir):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(0.05, remaining))


def _drain_jobs(
    config_root: Path,
    *,
    exclude: Path | None = None,
    platform: str | None = None,
    wait_active_s: float = 2.0,
) -> None:
    """Process any remaining queued jobs in ``otel_jobs_dir`` oldest-first."""
    jobs_dir = otel_jobs_dir(config_root)
    if not jobs_dir.is_dir():
        return
    excluded: Path | None = None
    if exclude is not None:
        try:
            excluded = exclude.resolve()
        except OSError:
            excluded = exclude
    candidates = [
        path
        for path in jobs_dir.glob("*.json")
        if not path.name.startswith(".")
        and path.suffix == ".json"
        and not path.name.endswith(".claim")
    ]
    candidates.sort(key=_job_sort_key)
    for candidate in candidates:
        try:
            if excluded is not None and candidate.resolve() == excluded:
                continue
        except OSError:
            pass
        if platform:
            try:
                raw_candidate = fsops.read_text(candidate, encoding="utf-8")
                candidate_payload = json.loads(raw_candidate)
            except (FileNotFoundError, PermissionError, OSError):
                continue
            except json.JSONDecodeError:
                candidate_payload = None
            if isinstance(candidate_payload, dict):
                candidate_platform = str(candidate_payload.get("platform") or "").strip()
                if candidate_platform and candidate_platform != platform:
                    continue
        try:
            _process_job(candidate, ignore_missing=True)
        except Exception as exc:
            _log_worker_failure(kind="drain_job", payload={}, error=exc)

    _wait_for_active_claims(jobs_dir, wait_active_s)


def drain_queued(config_root: Path, *, timeout_s: float) -> bool:
    """Run any queued or in-flight jobs in a child, waiting at most ``timeout_s``.

    A child rather than :func:`_drain_jobs` in this process: the wait is then
    bounded, and the caller never configures an exporter. Returns False if the
    drain did not finish cleanly in time.
    """
    jobs_dir = otel_jobs_dir(config_root)
    if not any(jobs_dir.glob("*.json")) and not any(jobs_dir.glob("*.json.claim")):
        return True
    return proc.spawn_and_wait(
        [sys.executable, "-m", "thirdeye.otel_worker", "--drain"], timeout_s=timeout_s
    )


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        return
    drain = False
    job_args: list[str] = []
    for arg in argv:
        if arg == "--drain":
            drain = True
        else:
            job_args.append(arg)
    if not job_args and not drain:
        return

    from thirdeye.otel_export import ignore_project_endpoints

    ignore_project_endpoints()
    started = time.monotonic()
    primary_job: Path | None = Path(job_args[0]) if job_args else None
    primary_platform: str | None = None
    if primary_job is not None:
        primary_platform = _process_job(primary_job)

    if drain:
        try:
            from thirdeye.config import Config
            from thirdeye.otel_export import _sync_timeout_s

            remaining_s = max(0.0, _sync_timeout_s() - (time.monotonic() - started))
            _drain_jobs(
                Config.load().root,
                exclude=primary_job,
                platform=primary_platform if primary_job is not None else None,
                wait_active_s=min(2.0, remaining_s),
            )
        except Exception as exc:
            _log_worker_failure(kind="drain", payload={}, error=exc)


def _log_worker_failure(*, kind: str, payload: dict[str, Any], error: Exception) -> None:
    """Best-effort breadcrumb for an export that silently failed. Never
    raises -- if even this fails, there is genuinely no one left to tell.
    """
    try:
        from thirdeye.config import Config
        from thirdeye.usage.errlog import log_capture_error

        log_capture_error(
            thirdeye_home=Config.load().root,
            phase="otel_worker_export_failed",
            level="error",
            platform=str(payload.get("platform") or ""),
            session_id=str(payload.get("session_id") or ""),
            error=error,
            message=f"kind={kind}",
        )
    except Exception:
        pass


if __name__ == "__main__":
    main()
