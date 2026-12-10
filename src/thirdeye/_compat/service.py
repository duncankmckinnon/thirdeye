"""Cross-platform user background service management.

Supports macOS ``launchd`` LaunchAgents, Linux ``systemd --user`` services
(with a detached background-process fallback when user systemd is unavailable),
and Windows Task Scheduler ``ONLOGON`` tasks.
"""

from __future__ import annotations

import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from thirdeye._compat import IS_WINDOWS, fsops, proc

_BACKENDS = frozenset({"launchd", "systemd", "schtasks", "detached"})


class ServiceError(RuntimeError):
    """Raised when installing, removing, or querying an OS background service fails."""


@dataclass(frozen=True)
class ServiceSpec:
    """Platform-independent description of a user background service."""

    name: str
    label: str
    description: str
    argv: tuple[str, ...]
    env: dict[str, str] = field(default_factory=dict)
    log_path: Path = Path("service.log")
    state_dir: Path = Path(".")


@dataclass(frozen=True)
class ServiceStatus:
    """Observed installation and runtime status for a background service."""

    backend: str
    installed: bool
    running: bool
    pid: int | None = None
    unit_path: Path | None = None
    log_path: Path | None = None
    detail: str = ""


def default_backend() -> str:
    """Select the native user service backend for the current OS."""
    if sys.platform == "darwin":
        return "launchd"
    if sys.platform.startswith("win"):
        return "schtasks"
    return "systemd"


def vscode_user_settings_path(variant: str = "Code") -> Path:
    """Return the user ``settings.json`` path for VS Code on this OS."""
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / variant / "User" / "settings.json"
    if sys.platform.startswith("win"):
        appdata = os.environ.get("APPDATA", "").strip()
        base = Path(appdata) if appdata else Path.home() / "AppData" / "Roaming"
        return base / variant / "User" / "settings.json"
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / variant / "User" / "settings.json"


def resolve_thirdeye_argv(*subargs: str) -> tuple[str, ...]:
    """Resolve an invocation of ``thirdeye`` suitable for a background service."""
    found = shutil.which("thirdeye")
    if found:
        return (str(Path(found)), *subargs)
    bin_name = "thirdeye.exe" if IS_WINDOWS else "thirdeye"
    sibling = Path(sys.executable).parent / bin_name
    if sibling.is_file():
        return (str(sibling), *subargs)
    return (sys.executable, "-m", "thirdeye", *subargs)


def build_service_env(thirdeye_root: Path, executable: str) -> dict[str, str]:
    """Build a minimal, secret-free environment mapping for a service unit."""
    env: dict[str, str] = {"THIRDEYE_HOME": str(thirdeye_root)}
    if not IS_WINDOWS:
        candidates = [
            str(Path(executable).parent),
            str(Path(sys.executable).parent),
            "/usr/local/bin",
            "/usr/bin",
            "/bin",
            "/usr/sbin",
            "/sbin",
        ]
        deduped: list[str] = []
        for entry in candidates:
            if entry and entry not in deduped:
                deduped.append(entry)
        env["PATH"] = os.pathsep.join(deduped)
    return env


def _run_cmd(argv: list[str], *, timeout_s: float = 15.0) -> subprocess.CompletedProcess[str]:
    return subprocess.run(argv, capture_output=True, text=True, timeout=timeout_s, check=False)


def _write_atomic_text(
    path: Path,
    content: str,
    *,
    newline: str = "\n",
    mode: int | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline=newline) as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        if mode is not None and not IS_WINDOWS:
            try:
                os.chmod(tmp_path, mode)
            except OSError:
                pass
        fsops.replace(tmp_path, path)
        fsops.sync_directory(path.parent)
    except BaseException:
        fsops.unlink(tmp_path, missing_ok=True)
        raise


def _pid_file_path(spec: ServiceSpec) -> Path:
    return spec.state_dir / f"{spec.name}.pid"


def _read_pid_value(path: Path) -> int | None:
    if not path.is_file():
        return None
    try:
        raw = fsops.read_text(path, encoding="utf-8").strip()
        pid = int(raw)
    except (OSError, ValueError):
        return None
    return pid if pid > 0 else None


def _read_live_pid(spec: ServiceSpec) -> int | None:
    pid = _read_pid_value(_pid_file_path(spec))
    if pid is not None and proc.pid_alive(pid):
        return pid
    return None


def _cmd_error_detail(res: subprocess.CompletedProcess[str]) -> str:
    detail = (res.stderr or res.stdout or "").strip()
    return detail or f"exit status {res.returncode}"


def _reject_control_chars(value: str, *, field_name: str, extra_forbidden: str = "") -> str:
    for ch in value:
        if ord(ch) < 32 or ch == "\x7f" or ch in extra_forbidden:
            raise ValueError(f"Unsupported control character in service {field_name}")
    return value


# --- launchd (macOS) ---


def _launchd_plist_path(spec: ServiceSpec) -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{spec.label}.plist"


def _launchd_domain() -> str:
    getuid = getattr(os, "getuid", None)
    uid = getuid() if callable(getuid) else 0
    return f"gui/{uid}"


def _render_launchd_plist(spec: ServiceSpec) -> str:
    payload: dict[str, Any] = {
        "Label": spec.label,
        "ProgramArguments": list(spec.argv),
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 10,
        "ProcessType": "Background",
        "StandardOutPath": str(spec.log_path),
        "StandardErrorPath": str(spec.log_path),
    }
    if spec.env:
        payload["EnvironmentVariables"] = dict(spec.env)
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=False).decode("utf-8")


def _install_launchd(spec: ServiceSpec) -> ServiceStatus:
    spec.log_path.parent.mkdir(parents=True, exist_ok=True)
    spec.state_dir.mkdir(parents=True, exist_ok=True)
    plist_path = _launchd_plist_path(spec)
    _write_atomic_text(plist_path, _render_launchd_plist(spec), newline="\n", mode=0o644)

    domain = _launchd_domain()
    _run_cmd(["launchctl", "bootout", f"{domain}/{spec.label}"])
    res = _run_cmd(["launchctl", "bootstrap", domain, str(plist_path)])
    if res.returncode != 0:
        fallback = _run_cmd(["launchctl", "load", "-w", str(plist_path)])
        if fallback.returncode != 0:
            raise ServiceError(
                f"Failed to bootstrap launchd service {spec.label}: {_cmd_error_detail(res)}"
            )
    return _status_launchd(spec)


def _uninstall_launchd(spec: ServiceSpec) -> None:
    plist_path = _launchd_plist_path(spec)
    domain = _launchd_domain()
    res = _run_cmd(["launchctl", "bootout", f"{domain}/{spec.label}"])
    if res.returncode != 0 and plist_path.is_file():
        _run_cmd(["launchctl", "unload", "-w", str(plist_path)])
    fsops.unlink(plist_path, missing_ok=True)


def _status_launchd(spec: ServiceSpec) -> ServiceStatus:
    plist_path = _launchd_plist_path(spec)
    live_pid = _read_live_pid(spec)
    if not plist_path.is_file() and live_pid is None:
        return ServiceStatus(
            backend="launchd",
            installed=False,
            running=False,
            unit_path=plist_path,
            log_path=spec.log_path,
        )

    domain = _launchd_domain()
    res = _run_cmd(["launchctl", "print", f"{domain}/{spec.label}"])
    pid: int | None = None
    running = False
    if res.returncode == 0:
        pid_match = re.search(r"(?m)^\s*pid\s*=\s*(\d+)\s*$", res.stdout or "")
        state_match = re.search(r"(?m)^\s*state\s*=\s*(\S+)\s*$", res.stdout or "")
        if pid_match:
            parsed = int(pid_match.group(1))
            if parsed > 0:
                pid = parsed
        state = state_match.group(1).lower() if state_match else ""
        running = state == "running" or (pid is not None and proc.pid_alive(pid))
    if pid is None and live_pid is not None:
        pid = live_pid
        running = True
    return ServiceStatus(
        backend="launchd",
        installed=plist_path.is_file() or res.returncode == 0,
        running=running,
        pid=pid,
        unit_path=plist_path,
        log_path=spec.log_path,
    )


# --- systemd --user (Linux) ---


def _systemd_unit_path(spec: ServiceSpec) -> Path:
    config_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(config_home).expanduser() if config_home else (Path.home() / ".config")
    return base / "systemd" / "user" / f"{spec.name}.service"


def _systemd_user_available() -> bool:
    if shutil.which("systemctl") is None:
        return False
    res = _run_cmd(["systemctl", "--user", "show-environment"])
    return res.returncode == 0


def _systemd_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("%", "%%")


def _systemd_quote_arg(arg: str) -> str:
    _reject_control_chars(arg, field_name="argv")
    escaped = _systemd_escape(arg)
    if any(ch.isspace() for ch in arg) or '"' in arg or "\\" in arg:
        return f'"{escaped}"'
    return escaped


def _render_systemd_unit(spec: ServiceSpec) -> str:
    description = _reject_control_chars(spec.description, field_name="description").replace(
        "%", "%%"
    )
    log_path_str = _systemd_escape(_reject_control_chars(str(spec.log_path), field_name="log_path"))
    exec_start = " ".join(_systemd_quote_arg(arg) for arg in spec.argv)
    lines = [
        "[Unit]",
        f"Description={description}",
        "After=network-online.target",
        "",
        "[Service]",
        "Type=simple",
        f"ExecStart={exec_start}",
    ]
    for key, value in spec.env.items():
        clean_k = _reject_control_chars(key, field_name="env key", extra_forbidden="=")
        clean_v = _reject_control_chars(value, field_name="env value")
        lines.append(f'Environment="{_systemd_escape(clean_k)}={_systemd_escape(clean_v)}"')
    lines.extend(
        [
            "Restart=on-failure",
            "RestartSec=10",
            f"StandardOutput=append:{log_path_str}",
            f"StandardError=append:{log_path_str}",
            "",
            "[Install]",
            "WantedBy=default.target",
            "",
        ]
    )
    return "\n".join(lines)


def _install_systemd(spec: ServiceSpec) -> ServiceStatus:
    if not _systemd_user_available():
        return _install_detached(spec)

    spec.log_path.parent.mkdir(parents=True, exist_ok=True)
    spec.state_dir.mkdir(parents=True, exist_ok=True)
    unit_path = _systemd_unit_path(spec)
    _write_atomic_text(unit_path, _render_systemd_unit(spec), newline="\n", mode=0o644)

    unit_name = f"{spec.name}.service"
    reload_res = _run_cmd(["systemctl", "--user", "daemon-reload"])
    if reload_res.returncode != 0:
        raise ServiceError(f"systemctl daemon-reload failed: {_cmd_error_detail(reload_res)}")
    enable_res = _run_cmd(["systemctl", "--user", "enable", "--now", unit_name])
    if enable_res.returncode != 0:
        raise ServiceError(
            f"systemctl enable --now {unit_name} failed: {_cmd_error_detail(enable_res)}"
        )
    restart_res = _run_cmd(["systemctl", "--user", "restart", unit_name])
    if restart_res.returncode != 0:
        raise ServiceError(
            f"systemctl restart {unit_name} failed: {_cmd_error_detail(restart_res)}"
        )
    return _status_systemd(spec)


def _uninstall_systemd(spec: ServiceSpec) -> None:
    unit_path = _systemd_unit_path(spec)
    unit_name = f"{spec.name}.service"
    if (unit_path.is_file() or shutil.which("systemctl") is not None) and _systemd_user_available():
        _run_cmd(["systemctl", "--user", "disable", "--now", unit_name])
        fsops.unlink(unit_path, missing_ok=True)
        _run_cmd(["systemctl", "--user", "daemon-reload"])
    else:
        fsops.unlink(unit_path, missing_ok=True)
    _uninstall_detached(spec)


def _status_systemd(spec: ServiceSpec) -> ServiceStatus:
    unit_path = _systemd_unit_path(spec)
    meta_path = _detached_meta_path(spec)
    if not unit_path.is_file() and meta_path.is_file():
        return _status_detached(spec)

    live_pid = _read_live_pid(spec)
    if not unit_path.is_file() and live_pid is None:
        return ServiceStatus(
            backend="systemd",
            installed=False,
            running=False,
            unit_path=unit_path,
            log_path=spec.log_path,
        )

    unit_name = f"{spec.name}.service"
    res = _run_cmd(
        ["systemctl", "--user", "show", unit_name, "--property=ActiveState,MainPID", "--value"]
    )
    active_state = ""
    pid: int | None = None
    if res.returncode == 0:
        lines = (res.stdout or "").splitlines()
        if lines:
            active_state = lines[0].strip().lower()
        if len(lines) > 1:
            try:
                parsed = int(lines[1].strip())
                if parsed > 0:
                    pid = parsed
            except ValueError:
                pass
    if pid is None and live_pid is not None:
        pid = live_pid
    running = active_state == "active" or (pid is not None and proc.pid_alive(pid))
    return ServiceStatus(
        backend="systemd",
        installed=unit_path.is_file(),
        running=running,
        pid=pid,
        unit_path=unit_path,
        log_path=spec.log_path,
    )


# --- schtasks (Windows) ---


def _schtasks_wrapper_path(spec: ServiceSpec) -> Path:
    return spec.state_dir / f"{spec.name}.cmd"


def _render_schtasks_wrapper(spec: ServiceSpec) -> str:
    lines = ["@echo off"]
    for key, value in spec.env.items():
        clean_k = _reject_control_chars(key, field_name="env key", extra_forbidden='="')
        clean_v = _reject_control_chars(value, field_name="env value", extra_forbidden='"')
        lines.append(f'set "{clean_k}={clean_v}"')
    args_parts: list[str] = []
    for arg in spec.argv:
        clean_arg = _reject_control_chars(arg, field_name="argv", extra_forbidden='"')
        args_parts.append(f'"{clean_arg}"')
    clean_log = _reject_control_chars(
        str(spec.log_path), field_name="log_path", extra_forbidden='"'
    )
    lines.append(f'{" ".join(args_parts)} >> "{clean_log}" 2>&1')
    lines.append("")
    return "\n".join(lines)


def _install_schtasks(spec: ServiceSpec) -> ServiceStatus:
    spec.log_path.parent.mkdir(parents=True, exist_ok=True)
    spec.state_dir.mkdir(parents=True, exist_ok=True)
    wrapper_path = _schtasks_wrapper_path(spec)
    _write_atomic_text(wrapper_path, _render_schtasks_wrapper(spec), newline="\r\n")

    create_res = _run_cmd(
        [
            "schtasks",
            "/Create",
            "/TN",
            spec.name,
            "/SC",
            "ONLOGON",
            "/RL",
            "LIMITED",
            "/F",
            "/TR",
            f'"{wrapper_path}"',
        ]
    )
    if create_res.returncode != 0:
        raise ServiceError(
            f"schtasks /Create failed for {spec.name}: {_cmd_error_detail(create_res)}"
        )
    _run_cmd(["schtasks", "/Run", "/TN", spec.name])
    return _status_schtasks(spec)


def _uninstall_schtasks(spec: ServiceSpec) -> None:
    _run_cmd(["schtasks", "/End", "/TN", spec.name])
    _run_cmd(["schtasks", "/Delete", "/TN", spec.name, "/F"])
    live_pid = _read_live_pid(spec)
    if live_pid is not None:
        proc.terminate_pid(live_pid)
    fsops.unlink(_schtasks_wrapper_path(spec), missing_ok=True)


def _status_schtasks(spec: ServiceSpec) -> ServiceStatus:
    wrapper_path = _schtasks_wrapper_path(spec)
    live_pid = _read_live_pid(spec)
    if not wrapper_path.is_file() and live_pid is None:
        return ServiceStatus(
            backend="schtasks",
            installed=False,
            running=False,
            unit_path=wrapper_path,
            log_path=spec.log_path,
        )

    res = _run_cmd(["schtasks", "/Query", "/TN", spec.name, "/FO", "LIST"])
    task_running = res.returncode == 0 and bool(
        re.search(r"(?mi)^status:\s*running\s*$", res.stdout or "")
    )
    running = task_running or live_pid is not None
    return ServiceStatus(
        backend="schtasks",
        installed=wrapper_path.is_file() or res.returncode == 0,
        running=running,
        pid=live_pid,
        unit_path=wrapper_path,
        log_path=spec.log_path,
    )


# --- detached fallback ---


def _detached_meta_path(spec: ServiceSpec) -> Path:
    return spec.state_dir / f"{spec.name}.service.json"


def _read_detached_pid(spec: ServiceSpec) -> int | None:
    meta_path = _detached_meta_path(spec)
    if meta_path.is_file():
        try:
            raw = json.loads(fsops.read_text(meta_path, encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            raw = {}
        if isinstance(raw, dict):
            pid_val = raw.get("pid")
            if isinstance(pid_val, int) and not isinstance(pid_val, bool) and pid_val > 0:
                return pid_val
    return _read_pid_value(_pid_file_path(spec))


def _install_detached(spec: ServiceSpec) -> ServiceStatus:
    existing_pid = _read_detached_pid(spec)
    if existing_pid is not None and proc.pid_alive(existing_pid):
        proc.terminate_pid(existing_pid)
    live_pid = _read_live_pid(spec)
    if live_pid is not None and live_pid != existing_pid:
        proc.terminate_pid(live_pid)

    spec.log_path.parent.mkdir(parents=True, exist_ok=True)
    spec.state_dir.mkdir(parents=True, exist_ok=True)
    child_env = {**os.environ, **spec.env}

    log_fh = open(spec.log_path, "a", encoding="utf-8")
    try:
        child = proc.spawn_detached(
            list(spec.argv),
            env=child_env,
            stdout=log_fh,
            stderr=log_fh,
        )
    finally:
        log_fh.close()

    meta_path = _detached_meta_path(spec)
    meta_payload = {
        "pid": child.pid,
        "argv": list(spec.argv),
        "log_path": str(spec.log_path),
    }
    _write_atomic_text(meta_path, json.dumps(meta_payload, indent=2) + "\n", newline="\n")
    running = proc.pid_alive(child.pid)
    return ServiceStatus(
        backend="detached",
        installed=True,
        running=running,
        pid=child.pid if running else None,
        unit_path=meta_path,
        log_path=spec.log_path,
        detail=(
            "detached background process (systemd --user unavailable; "
            "will not auto-start after reboot)"
        ),
    )


def _uninstall_detached(spec: ServiceSpec) -> None:
    recorded_pid = _read_detached_pid(spec)
    if recorded_pid is not None:
        proc.terminate_pid(recorded_pid)
    live_pid = _read_live_pid(spec)
    if live_pid is not None and live_pid != recorded_pid:
        proc.terminate_pid(live_pid)
    fsops.unlink(_detached_meta_path(spec), missing_ok=True)
    fsops.unlink(_pid_file_path(spec), missing_ok=True)


def _status_detached(spec: ServiceSpec) -> ServiceStatus:
    meta_path = _detached_meta_path(spec)
    recorded_pid = _read_detached_pid(spec)
    live_pid = _read_live_pid(spec)
    pid: int | None = None
    if recorded_pid is not None and proc.pid_alive(recorded_pid):
        pid = recorded_pid
    elif live_pid is not None:
        pid = live_pid
    running = pid is not None
    installed = meta_path.is_file() or running
    detail = (
        "detached background process (systemd --user unavailable; will not auto-start after reboot)"
        if installed
        else ""
    )
    return ServiceStatus(
        backend="detached",
        installed=installed,
        running=running,
        pid=pid,
        unit_path=meta_path,
        log_path=spec.log_path,
        detail=detail,
    )


def _resolve_backend(backend: str | None) -> str:
    resolved = default_backend() if backend is None else backend
    if resolved not in _BACKENDS:
        raise ValueError(f"Unsupported service backend: {resolved!r}")
    return resolved


def install_service(spec: ServiceSpec, *, backend: str | None = None) -> ServiceStatus:
    """Install and start the background service described by ``spec``."""
    resolved = _resolve_backend(backend)
    if resolved == "launchd":
        return _install_launchd(spec)
    if resolved == "systemd":
        return _install_systemd(spec)
    if resolved == "schtasks":
        return _install_schtasks(spec)
    return _install_detached(spec)


def uninstall_service(spec: ServiceSpec, *, backend: str | None = None) -> None:
    """Stop and remove the background service described by ``spec``."""
    resolved = _resolve_backend(backend)
    if resolved == "launchd":
        _uninstall_launchd(spec)
    elif resolved == "systemd":
        _uninstall_systemd(spec)
    elif resolved == "schtasks":
        _uninstall_schtasks(spec)
    else:
        _uninstall_detached(spec)


def service_status(spec: ServiceSpec, *, backend: str | None = None) -> ServiceStatus:
    """Return installation and liveness state for ``spec``."""
    resolved = _resolve_backend(backend)
    if resolved == "launchd":
        return _status_launchd(spec)
    if resolved == "systemd":
        return _status_systemd(spec)
    if resolved == "schtasks":
        return _status_schtasks(spec)
    return _status_detached(spec)
