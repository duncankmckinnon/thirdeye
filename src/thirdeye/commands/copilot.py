from __future__ import annotations

import json
import math
import os
import signal
import threading
from pathlib import Path
from typing import Any

import click

from thirdeye._compat.locking import LockTimeout
from thirdeye._compat.service import ServiceError
from thirdeye.config import Config
from thirdeye.platforms.copilot.capture import (
    _is_absence_diagnostic,
    _is_retryable_code,
)
from thirdeye.platforms.copilot.capture import sync as capture_sync
from thirdeye.platforms.copilot.constants import COPILOT_HOME_ENV
from thirdeye.platforms.copilot.identity import (
    resolve_sources,
    validate_native_id,
    validate_stored_session_id,
)
from thirdeye.platforms.copilot.otel_ingest import ingest_vscode_otel_file
from thirdeye.platforms.copilot.project_install import (
    install_project_hooks,
    project_hooks_status,
    uninstall_project_hooks,
)
from thirdeye.platforms.copilot.runtime import (
    all_archived_session_ids,
    reconcile_archived_sessions,
    reconcile_session,
    reconcile_stored_session,
)
from thirdeye.platforms.copilot.service import (
    DEFAULT_COPILOT_WATCH_INTERVAL_S,
    acquire_copilot_watch_lock,
    copilot_watch_service_status,
    install_copilot_watch_service,
    uninstall_copilot_watch_service,
)
from thirdeye.platforms.copilot.status import capture_status
from thirdeye.platforms.copilot.types import SourcePaths, SyncResult
from thirdeye.platforms.copilot.vscode import (
    install_vscode_otel,
    uninstall_vscode_otel,
    vscode_otel_status,
)
from thirdeye.platforms.copilot.watch import watch as watch_loop

_MIN_WATCH_INTERVAL = 0.1
_LOCATOR_KEYS = (
    "file",
    "path",
    "table",
    "row_id",
    "offset",
    "byte_offset",
    "generation",
    "file_generation",
)


def _source_home_option(fn):
    return click.option(
        "--source-home",
        type=click.Path(path_type=Path),
        default=None,
        help="Copilot home directory. Overrides COPILOT_HOME and ~/.copilot.",
    )(fn)


def _validate_interval(_ctx: click.Context, _param: click.Parameter, value: float) -> float:
    if not math.isfinite(value) or value < _MIN_WATCH_INTERVAL:
        raise click.BadParameter(
            f"interval must be finite and at least {_MIN_WATCH_INTERVAL} seconds"
        )
    return value


def _requested_home(source_home: Path | None) -> Path:
    if source_home is not None:
        return source_home
    configured = os.environ.get(COPILOT_HOME_ENV)
    if configured:
        return Path(configured)
    return Path.home() / ".copilot"


def _resolve_paths(source_home: Path | None) -> SourcePaths:
    try:
        return resolve_sources(source_home)
    except ValueError as exc:
        raise click.ClickException(
            f"Cannot resolve Copilot sources at {_requested_home(source_home)}: {exc}"
        ) from exc


def _counts_line(result: SyncResult) -> str:
    return (
        f"sessions={result['sessions']} "
        f"records_written={result['records_written']} "
        f"duplicate_records={result['duplicate_records']} "
        f"pending={result['pending']} "
        f"errors={result['errors']}"
    )


def _format_locator(locator: dict[str, Any]) -> str | None:
    parts: list[str] = []
    for key in _LOCATOR_KEYS:
        value = locator.get(key)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            parts.append(f"{key}={value}")
    return ",".join(parts) if parts else None


def _format_diagnostic(error: object) -> str:
    if not isinstance(error, dict):
        return str(error)
    code = error.get("code") or error.get("kind") or "error"
    if not isinstance(code, str) or not code:
        code = "error"
    message = error.get("message") or error.get("reason")
    bits = [f"{code}: {message}" if isinstance(message, str) and message else code]
    session = error.get("session") or error.get("native_session_id")
    if isinstance(session, str) and session:
        bits.append(f"session={session}")
    path = error.get("path")
    if isinstance(path, str) and path:
        bits.append(f"path={path}")
    source_id = error.get("source_id")
    if isinstance(source_id, str) and source_id:
        bits.append(f"source_id={source_id}")
    locator = error.get("locator")
    if isinstance(locator, dict):
        formatted = _format_locator(locator)
        if formatted:
            bits.append(f"locator={formatted}")
    return " ".join(bits)


def _format_last_hook(record: object) -> str:
    if not isinstance(record, dict):
        return "none"
    payload = record.get("payload") if isinstance(record.get("payload"), dict) else {}
    locator = record.get("locator") if isinstance(record.get("locator"), dict) else {}
    event = payload.get("event") or locator.get("event") or "unknown"
    observed_at = record.get("observed_at")
    session = record.get("native_session_id")
    observed = observed_at if isinstance(observed_at, str) and observed_at else "unknown"
    native_id = session if isinstance(session, str) and session else "unknown"
    return f"observed_at={observed} event={event} session={native_id}"


def _format_timestamp(value: object) -> str:
    return value if isinstance(value, str) and value else "none"


def _print_capability(label: str, capability: object) -> None:
    data = capability if isinstance(capability, dict) else {}
    path = data.get("path", "")
    click.echo(
        f"{label}: exists={data.get('exists', False)} "
        f"readable={data.get('readable', False)} path={path}"
    )


def _status_error_affects_exit(error: object) -> bool:
    """Reuse capture's absence/retryable classifiers; missing timestamps are diagnoses."""

    if not isinstance(error, dict):
        return True
    if _is_absence_diagnostic(error):
        return False
    if _is_retryable_code(error.get("code")):
        return False
    if error.get("kind") in {"missing_source_time", "copilot_reconcile_error"}:
        return False
    return True


def _print_sync_result(result: SyncResult) -> None:
    click.echo(_counts_line(result))


def _print_reconcile_result(result: dict[str, int]) -> None:
    click.echo(
        "reconcile "
        f"events={result.get('events', 0)} "
        f"usage={result.get('usage', 0)} "
        f"turns={result.get('turns', 0)} "
        f"exports_queued={result.get('exports', 0)} "
        f"pending={result.get('pending', 0)} "
        f"ambiguous={result.get('ambiguous', 0)} "
        f"conflicting={result.get('conflicting', 0)} "
        f"errors={result.get('errors', 0)}"
    )


def _print_sync_followup(config: Config, paths: SourcePaths, result: SyncResult) -> None:
    if result["errors"] == 0 and result["pending"] == 0:
        return
    if result["errors"] > 0 and result["sessions"] > 0:
        click.echo(f"imported with {result['errors']} source diagnostics")
    if result["errors"] > 0:
        status = capture_status(config, paths)
        for error in status.get("errors") or []:
            click.echo(f"  {_format_diagnostic(error)}")
        click.echo("See `thirdeye copilot status` for source diagnostics.")
    if result["pending"] > 0:
        click.echo("Pending work remains; rerun sync or use `thirdeye copilot watch`.")


def _print_status(
    status: dict[str, Any],
    *,
    service_info: dict[str, Any] | None = None,
    vscode_info: dict[str, Any] | None = None,
) -> None:
    paths = status.get("paths") or {}
    installation = status.get("installation") or {}
    pending = status.get("pending") or {}
    capabilities = status.get("capabilities") or {}
    configured = bool(installation.get("configured"))
    click.echo(f"Copilot home: {paths.get('home', '')}")
    click.echo(f"Session root: {paths.get('session_root', '')}")
    click.echo(f"Database: {paths.get('database', '')}")
    click.echo(f"Hooks file: {installation.get('hooks_file', '')}")
    if configured:
        click.echo("Hooks: configured")
    else:
        click.echo("Hooks: not configured (informational; persisted import still works)")
        click.echo("Install hooks with: thirdeye add --copilot")
    _print_capability("Transcripts", capabilities.get("transcripts"))
    _print_capability("Database", capabilities.get("database"))
    _print_capability("Database WAL", capabilities.get("database_wal"))
    click.echo(f"Last observed hook: {_format_last_hook(status.get('last_observed_hook'))}")
    click.echo(f"Last successful import: {_format_timestamp(status.get('last_successful_import'))}")
    click.echo(
        "Pending: "
        f"spool_records={pending.get('spool_records', 0)} "
        f"followup={pending.get('followup', 0)} "
        f"leases={pending.get('leases', 0)} "
        f"journals={pending.get('journals', 0)}"
    )
    projections = [
        item.get("projection") for item in status.get("sessions") or [] if isinstance(item, dict)
    ]
    exports = [
        item.get("export") for item in status.get("sessions") or [] if isinstance(item, dict)
    ]
    click.echo(
        "Projection: "
        f"pending={sum(item.get('pending', 0) for item in projections if isinstance(item, dict))} "
        f"ambiguous={sum(item.get('ambiguous', 0) for item in projections if isinstance(item, dict))} "
        f"conflicting={sum(item.get('conflicting', 0) for item in projections if isinstance(item, dict))}"
    )
    click.echo(
        "Export: "
        f"activated={sum(1 for item in exports if isinstance(item, dict) and item.get('activated'))} "
        f"queued={sum(item.get('queued', 0) for item in exports if isinstance(item, dict))} "
        f"delivered={sum(item.get('delivered', 0) for item in exports if isinstance(item, dict))} "
        f"errors={sum(item.get('errors', 0) for item in exports if isinstance(item, dict))}"
    )
    errors = status.get("errors") or []
    informational = [error for error in errors if not _status_error_affects_exit(error)]
    blocking = [error for error in errors if _status_error_affects_exit(error)]
    if informational:
        click.echo("Informational:")
        for error in informational:
            click.echo(f"  {_format_diagnostic(error)}")
    if blocking:
        click.echo("Source errors:")
        for error in blocking:
            click.echo(f"  {_format_diagnostic(error)}")
    else:
        click.echo("Source errors: none")
    if service_info is not None:
        state = "running" if service_info.get("running") else "stopped"
        if not service_info.get("installed"):
            state = "not installed"
        pid = service_info.get("pid")
        pid_part = f" pid={pid}" if pid else ""
        click.echo(f"Background watcher: {state} ({service_info.get('backend')}{pid_part})")
    if vscode_info is not None:
        vs_state = "enabled" if vscode_info.get("installed") else "not configured"
        click.echo(f"VS Code OTel: {vs_state} (outfile={vscode_info.get('outfile')})")
    click.echo(
        "Start an interactive Copilot CLI session in a trusted folder, then rerun; "
        "'Last observed hook' should update."
    )


@click.group(
    name="copilot", help="Capture and trace GitHub Copilot CLI, VS Code, and Cloud sessions."
)
def copilot_group() -> None:
    pass


@copilot_group.command("sync", help="One-shot local ingestion of Copilot CLI recordings.")
@click.option("--session-id", default=None, help="Exact native Copilot session ID.")
@click.option(
    "--export",
    "export_history",
    is_flag=True,
    default=False,
    help="Queue completed archived history for export after local reconciliation.",
)
@_source_home_option
def sync_cmd(session_id: str | None, export_history: bool, source_home: Path | None) -> None:
    config = Config.load()
    paths = _resolve_paths(source_home)
    try:
        if session_id is not None:
            validate_native_id(session_id)
        result = capture_sync(config, paths, session_id=session_id)
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    _print_sync_result(result)
    # Every sync refreshes only local V2 projections. Explicit opt-in is the
    # only sync path that can include completed history in export eligibility.
    # A selected native ID never exports or rebuilds unrelated archives.
    if session_id is None:
        if export_history:
            for derived in reconcile_archived_sessions(
                config, paths, export=True, include_history=True
            ).values():
                _print_reconcile_result(derived)
        else:
            reconcile_archived_sessions(config, paths)
    elif result["sessions"] > 0:
        derived = reconcile_session(
            config,
            paths,
            session_id,
            export=export_history,
            include_history=export_history,
        )
        if export_history:
            _print_reconcile_result(derived)
    _print_sync_followup(config, paths, result)
    if session_id is not None and result["sessions"] == 0:
        raise click.ClickException(
            f"Copilot session {session_id} was not found or could not be imported"
        )


@copilot_group.command(
    "reconcile", help="Build Copilot V2 projections from retained local archives."
)
@click.option("--session-id", default=None, help="Exact stored Thirdeye Copilot session ID.")
@click.option("--rebuild", is_flag=True, default=False, help="Rebuild derived state only.")
@click.option(
    "--export",
    "export_history",
    is_flag=True,
    default=False,
    help="Queue completed archived history for export after local reconciliation.",
)
def reconcile_cmd(session_id: str | None, rebuild: bool, export_history: bool) -> None:
    config = Config.load()
    if session_id is None:
        stored_ids = all_archived_session_ids(config)
    else:
        try:
            validate_stored_session_id(session_id)
            stored_ids = [session_id]
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
    failed = False
    for stored_id in stored_ids:
        try:
            result = reconcile_stored_session(
                config,
                stored_id,
                rebuild=rebuild,
                export=export_history,
                include_history=export_history,
            )
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        _print_reconcile_result(result)
        if result.get("errors", 0):
            failed = True
    if failed:
        raise click.ClickException("Copilot reconciliation completed with errors")


def _install_stop_signals(stop_event: threading.Event) -> list[tuple[int, Any]]:
    previous: list[tuple[int, Any]] = []

    def _handle(_signum: int, _frame: Any) -> None:
        stop_event.set()

    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is None:
            continue
        try:
            old = signal.getsignal(sig)
            signal.signal(sig, _handle)
            previous.append((sig, old))
        except (OSError, ValueError):
            continue
    return previous


def _restore_signals(previous: list[tuple[int, Any]]) -> None:
    for sig, old in previous:
        try:
            signal.signal(sig, old)
        except (OSError, ValueError):
            continue


@copilot_group.command("watch", help="Poll local Copilot CLI recordings until interrupted.")
@_source_home_option
@click.option(
    "--interval",
    type=float,
    default=1.0,
    show_default=True,
    callback=_validate_interval,
    help="Seconds between source polls. Must be finite and at least 0.1.",
)
@click.option(
    "--service",
    "service_mode",
    is_flag=True,
    hidden=True,
    help="Run as a managed background watcher with single-instance locking and VS Code OTel polling.",
)
@click.option(
    "--otel-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional override path for VS Code Copilot OTel JSONL ingestion.",
)
def watch_cmd(
    source_home: Path | None,
    interval: float,
    service_mode: bool,
    otel_file: Path | None,
) -> None:
    config = Config.load()
    paths = _resolve_paths(source_home)
    if service_mode:
        stop_event = threading.Event()
        previous_handlers = _install_stop_signals(stop_event)
        try:
            with acquire_copilot_watch_lock(config):
                watch_loop(
                    config,
                    paths,
                    interval=interval,
                    stop_event=stop_event,
                    reload_config=True,
                    ingest_vscode_otel=True,
                    otel_file=otel_file,
                )
        except LockTimeout:
            return
        except KeyboardInterrupt:
            pass
        except ValueError as exc:
            raise click.ClickException(str(exc)) from exc
        finally:
            _restore_signals(previous_handlers)
        return

    click.echo(
        f"Watching Copilot home {paths['home']} every {interval}s. "
        "Configured exports are queued locally. Ctrl-C to stop."
    )
    try:
        if otel_file is not None:
            watch_loop(
                config,
                paths,
                interval=interval,
                ingest_vscode_otel=True,
                otel_file=otel_file,
            )
        else:
            watch_loop(config, paths, interval=interval)
    except KeyboardInterrupt:
        pass
    except ValueError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("Stopped watching Copilot recordings.")


@copilot_group.command("status", help="Show Copilot CLI capture paths, hooks, and health.")
@_source_home_option
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def status_cmd(source_home: Path | None, as_json: bool) -> None:
    config = Config.load()
    paths = _resolve_paths(source_home)
    status = capture_status(config, paths)
    service_info: dict[str, Any] | None = None
    vscode_info: dict[str, Any] | None = None
    try:
        svc = copilot_watch_service_status(config)
        service_info = {
            "backend": svc.backend,
            "installed": svc.installed,
            "running": svc.running,
            "pid": svc.pid,
            "unit_path": str(svc.unit_path) if svc.unit_path else None,
            "log_path": str(svc.log_path) if svc.log_path else None,
            "detail": svc.detail,
        }
    except Exception:
        service_info = None
    try:
        vscode_info = vscode_otel_status(config)
    except Exception:
        vscode_info = None

    if as_json:
        payload = dict(status)
        if service_info is not None:
            payload["watch_service"] = service_info
        if vscode_info is not None:
            payload["vscode_otel"] = vscode_info
        click.echo(json.dumps(payload, indent=2))
    else:
        _print_status(status, service_info=service_info, vscode_info=vscode_info)
    if any(_status_error_affects_exit(error) for error in status.get("errors") or []):
        raise click.ClickException("Copilot source errors prevent a healthy status")


@copilot_group.command("enable", help="Install and start the background Copilot watcher service.")
@click.option(
    "--interval",
    type=float,
    default=DEFAULT_COPILOT_WATCH_INTERVAL_S,
    show_default=True,
    callback=_validate_interval,
    help="Seconds between background polls. Must be finite and at least 0.1.",
)
@_source_home_option
@click.option(
    "--with-vscode",
    is_flag=True,
    help="Also configure VS Code Copilot Chat OTel file export.",
)
@click.option(
    "--otel-file",
    type=click.Path(path_type=Path),
    default=None,
    help="Optional custom JSONL path for VS Code Copilot OTel file export.",
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def enable_cmd(
    interval: float,
    source_home: Path | None,
    with_vscode: bool,
    otel_file: Path | None,
    as_json: bool,
) -> None:
    config = Config.load()
    vscode_result: dict[str, Any] | None = None
    if with_vscode:
        try:
            vscode_result = install_vscode_otel(config, outfile=otel_file)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise click.ClickException(f"failed to configure VS Code OTel: {exc}") from exc
    try:
        svc = install_copilot_watch_service(
            config,
            interval=interval,
            source_home=source_home,
            otel_file=otel_file,
        )
    except (ServiceError, OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from exc
    payload = {
        "backend": svc.backend,
        "installed": svc.installed,
        "running": svc.running,
        "pid": svc.pid,
        "unit_path": str(svc.unit_path) if svc.unit_path else None,
        "log_path": str(svc.log_path) if svc.log_path else None,
        "detail": svc.detail,
        "vscode_otel": vscode_result,
    }
    if as_json:
        click.echo(json.dumps(payload, indent=2))
    else:
        click.echo(
            f"Copilot background watcher enabled ({svc.backend}, running={svc.running}"
            f"{f', pid={svc.pid}' if svc.pid else ''})."
        )
        if vscode_result is not None:
            click.echo(f"VS Code OTel configured -> {vscode_result['outfile']}")


@copilot_group.command("disable", help="Stop and remove the background Copilot watcher service.")
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def disable_cmd(as_json: bool) -> None:
    config = Config.load()
    try:
        uninstall_copilot_watch_service(config)
    except (ServiceError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps({"installed": False}))
    else:
        click.echo("Copilot background watcher disabled.")


@copilot_group.group("vscode", help="Configure and ingest VS Code Copilot Chat OTel traces.")
def vscode_group() -> None:
    pass


@vscode_group.command("install", help="Configure VS Code settings.json for Copilot OTel export.")
@click.option("--settings-path", type=click.Path(path_type=Path), default=None)
@click.option("--outfile", type=click.Path(path_type=Path), default=None)
@click.option("--variant", default="Code", show_default=True, help="VS Code flavor directory name.")
@click.option(
    "--no-content", is_flag=True, help="Set github.copilot.chat.otel.captureContent=false."
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def vscode_install_cmd(
    settings_path: Path | None,
    outfile: Path | None,
    variant: str,
    no_content: bool,
    as_json: bool,
) -> None:
    config = Config.load()
    try:
        res = install_vscode_otel(
            config,
            settings_path=settings_path,
            outfile=outfile,
            variant=variant,
            capture_content=not no_content,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(f"Configured VS Code Copilot OTel in {res['settings_path']} -> {res['outfile']}")


@vscode_group.command("remove", help="Remove thirdeye-managed VS Code Copilot OTel settings.")
@click.option("--settings-path", type=click.Path(path_type=Path), default=None)
@click.option("--variant", default="Code", show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def vscode_remove_cmd(settings_path: Path | None, variant: str, as_json: bool) -> None:
    config = Config.load()
    try:
        res = uninstall_vscode_otel(config, settings_path=settings_path, variant=variant)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        raise click.ClickException(str(exc)) from exc
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(f"Removed VS Code Copilot OTel settings from {res['settings_path']}")


@vscode_group.command("sync", help="Ingest new spans from VS Code's Copilot OTel JSONL output.")
@click.option("--outfile", type=click.Path(path_type=Path), default=None)
@click.option("--no-export", is_flag=True, help="Record locally without queueing Logfire export.")
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def vscode_sync_cmd(outfile: Path | None, no_export: bool, as_json: bool) -> None:
    config = Config.load()
    res = ingest_vscode_otel_file(config, outfile, export=not no_export, flush_pending=True)
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(
            f"VS Code OTel sync: spans={res['spans_read']} "
            f"turns_exported={res['turns_exported']} usage_rows={res['usage_rows']}"
        )


@vscode_group.command(
    "status", help="Show VS Code Copilot Chat OTel configuration and outfile status."
)
@click.option("--settings-path", type=click.Path(path_type=Path), default=None)
@click.option("--variant", default="Code", show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def vscode_status_cmd(settings_path: Path | None, variant: str, as_json: bool) -> None:
    config = Config.load()
    res = vscode_otel_status(config, settings_path=settings_path, variant=variant)
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        state = "configured" if res["installed"] else "not configured"
        click.echo(f"VS Code OTel: {state} ({res['settings_path']})")
        click.echo(
            f"Outfile: {res['outfile']} (exists={res['outfile_exists']}, bytes={res['outfile_bytes']})"
        )


@copilot_group.group(
    "cloud", help="Scaffold repository hooks for GitHub Copilot Coding Agent Cloud."
)
def cloud_group() -> None:
    pass


@cloud_group.command(
    "init", help="Install .github/hooks/thirdeye.json (and optional setup workflow)."
)
@click.option(
    "--project-dir",
    type=click.Path(path_type=Path),
    default=Path("."),
    show_default=True,
)
@click.option(
    "--with-workflow", is_flag=True, help="Also create .github/workflows/copilot-setup-steps.yml."
)
@click.option(
    "--force", is_flag=True, help="Overwrite an existing unmanaged copilot-setup-steps.yml."
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def cloud_init_cmd(project_dir: Path, with_workflow: bool, force: bool, as_json: bool) -> None:
    config_res = install_project_hooks(project_dir, with_workflow=with_workflow, force=force)
    if as_json:
        click.echo(json.dumps(config_res, indent=2))
    else:
        click.echo(f"Installed Copilot Cloud project hooks in {config_res['project_dir']}")
        click.echo(f"  hooks: {config_res['hooks_path']}")
        click.echo(f"  shim:  {config_res['shim_path']}")
        if config_res.get("workflow_written"):
            click.echo(f"  workflow: {config_res['workflow_path']}")
        elif config_res.get("workflow_skipped_reason"):
            click.echo(f"  workflow skipped: {config_res['workflow_skipped_reason']}")


@cloud_group.command(
    "remove", help="Remove thirdeye-managed Copilot Cloud hooks from a repository."
)
@click.option(
    "--project-dir",
    type=click.Path(path_type=Path),
    default=Path("."),
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def cloud_remove_cmd(project_dir: Path, as_json: bool) -> None:
    res = uninstall_project_hooks(project_dir)
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        click.echo(f"Removed thirdeye Copilot Cloud project hooks from {res['project_dir']}")


@cloud_group.command("status", help="Inspect repository-local Copilot Cloud hook configuration.")
@click.option(
    "--project-dir",
    type=click.Path(path_type=Path),
    default=Path("."),
    show_default=True,
)
@click.option("--json", "as_json", is_flag=True, help="Output structured JSON.")
def cloud_status_cmd(project_dir: Path, as_json: bool) -> None:
    res = project_hooks_status(project_dir)
    if as_json:
        click.echo(json.dumps(res, indent=2))
    else:
        state = "installed" if res["installed"] else "not installed"
        click.echo(f"Copilot Cloud project hooks: {state} ({res['project_dir']})")
