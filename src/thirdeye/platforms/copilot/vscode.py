"""VS Code Copilot Chat OpenTelemetry file-exporter configuration helpers."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from thirdeye._compat import fsops
from thirdeye._compat.service import vscode_user_settings_path
from thirdeye.config import Config

VSCODE_OTEL_ENABLED_KEY = "github.copilot.chat.otel.enabled"
VSCODE_OTEL_EXPORTER_TYPE_KEY = "github.copilot.chat.otel.exporterType"
VSCODE_OTEL_OUTFILE_KEY = "github.copilot.chat.otel.outfile"
VSCODE_OTEL_CAPTURE_CONTENT_KEY = "github.copilot.chat.otel.captureContent"

MANAGED_VSCODE_OTEL_KEYS: tuple[str, ...] = (
    VSCODE_OTEL_ENABLED_KEY,
    VSCODE_OTEL_EXPORTER_TYPE_KEY,
    VSCODE_OTEL_OUTFILE_KEY,
    VSCODE_OTEL_CAPTURE_CONTENT_KEY,
)


def default_vscode_otel_outfile(root: Path) -> Path:
    """Return the default JSONL path configured for VS Code Copilot OTel export."""

    return root / "logs" / "copilot-vscode-otel.jsonl"


def _vscode_state_path(root: Path) -> Path:
    return root / "logs" / "copilot-vscode-otel-config.json"


def _strip_jsonc_comments_and_trailing_commas(text: str) -> str:
    """Strip ``//`` comments, ``/* */`` comments, and trailing commas outside strings."""

    out: list[str] = []
    i = 0
    n = len(text)
    in_string = False
    escaped = False
    while i < n:
        ch = text[i]
        if in_string:
            out.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            out.append(ch)
            i += 1
            continue
        if ch == "/" and i + 1 < n:
            nxt = text[i + 1]
            if nxt == "/":
                i += 2
                while i < n and text[i] not in "\r\n":
                    i += 1
                continue
            if nxt == "*":
                i += 2
                while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                    i += 1
                i += 2
                continue
        out.append(ch)
        i += 1

    # Remove trailing commas before closing brackets/braces outside strings.
    cleaned: list[str] = []
    text_no_comments = "".join(out)
    in_string = False
    escaped = False
    m = len(text_no_comments)
    i = 0
    while i < m:
        ch = text_no_comments[i]
        if in_string:
            cleaned.append(ch)
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            i += 1
            continue
        if ch == '"':
            in_string = True
            cleaned.append(ch)
            i += 1
            continue
        if ch == ",":
            j = i + 1
            while j < m and text_no_comments[j] in " \t\r\n":
                j += 1
            if j < m and text_no_comments[j] in "}]":
                i += 1
                continue
        cleaned.append(ch)
        i += 1
    return "".join(cleaned)


def parse_jsonc_object(text: str) -> dict[str, Any]:
    """Parse a JSONC string (comments + trailing commas allowed) as a JSON object."""

    stripped = text.strip()
    if not stripped:
        return {}
    normalized = _strip_jsonc_comments_and_trailing_commas(stripped)
    data = json.loads(normalized)
    if not isinstance(data, dict):
        raise ValueError("VS Code settings.json root must be a JSON object")
    return data


def resolve_vscode_settings_path(
    settings_path: Path | None = None,
    *,
    variant: str = "Code",
) -> Path:
    """Resolve the target VS Code user ``settings.json`` path."""

    if settings_path is not None:
        return settings_path
    return vscode_user_settings_path(variant=variant)


def configured_vscode_otel_outfile(config: Config) -> Path:
    """Return the configured OTel JSONL path (env, recorded install, or default)."""

    for env_key in ("COPILOT_OTEL_FILE_PATH", "COPILOT_OTEL_FILE_EXPORTER_PATH"):
        override = os.environ.get(env_key, "").strip()
        if override:
            return Path(override)
    state_path = _vscode_state_path(config.root)
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        outfile = raw.get("outfile")
        if isinstance(outfile, str) and outfile.strip():
            return Path(outfile)
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return default_vscode_otel_outfile(config.root)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".vscode.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(data, indent=2, sort_keys=False) + "\n")
        fsops.replace(tmp, path)
    except BaseException:
        fsops.unlink(tmp, missing_ok=True)
        raise


def install_vscode_otel(
    config: Config,
    *,
    settings_path: Path | None = None,
    outfile: Path | None = None,
    variant: str = "Code",
    capture_content: bool = True,
) -> dict[str, Any]:
    """Configure VS Code ``settings.json`` to emit Copilot Chat OTel traces to JSONL."""

    target = resolve_vscode_settings_path(settings_path, variant=variant)
    resolved_outfile = outfile or default_vscode_otel_outfile(config.root)
    resolved_outfile.parent.mkdir(parents=True, exist_ok=True)

    current: dict[str, Any] = {}
    if target.exists():
        current = parse_jsonc_object(target.read_text(encoding="utf-8"))

    updated = dict(current)
    updated[VSCODE_OTEL_ENABLED_KEY] = True
    updated[VSCODE_OTEL_EXPORTER_TYPE_KEY] = "file"
    updated[VSCODE_OTEL_OUTFILE_KEY] = str(resolved_outfile)
    updated[VSCODE_OTEL_CAPTURE_CONTENT_KEY] = bool(capture_content)
    _atomic_write_json(target, updated)
    _atomic_write_json(
        _vscode_state_path(config.root),
        {"settings_path": str(target), "outfile": str(resolved_outfile), "variant": variant},
    )
    return {
        "installed": True,
        "settings_path": str(target),
        "outfile": str(resolved_outfile),
        "capture_content": bool(capture_content),
    }


def uninstall_vscode_otel(
    config: Config,
    *,
    settings_path: Path | None = None,
    variant: str = "Code",
) -> dict[str, Any]:
    """Remove only thirdeye-managed Copilot OTel keys from VS Code ``settings.json``."""

    target = resolve_vscode_settings_path(settings_path, variant=variant)
    removed_keys: list[str] = []
    if target.exists():
        current = parse_jsonc_object(target.read_text(encoding="utf-8"))
        updated = dict(current)
        for key in MANAGED_VSCODE_OTEL_KEYS:
            if key in updated:
                del updated[key]
                removed_keys.append(key)
        if removed_keys:
            _atomic_write_json(target, updated)

    fsops.unlink(_vscode_state_path(config.root), missing_ok=True)
    return {
        "installed": False,
        "settings_path": str(target),
        "removed_keys": removed_keys,
    }


def vscode_otel_status(
    config: Config,
    *,
    settings_path: Path | None = None,
    outfile: Path | None = None,
    variant: str = "Code",
) -> dict[str, Any]:
    """Inspect VS Code Copilot Chat OTel exporter configuration and output file."""

    target = resolve_vscode_settings_path(settings_path, variant=variant)
    configured_outfile: Path | None = outfile
    enabled = False
    exporter_type: Any = None
    capture_content: Any = None
    parse_error: str | None = None

    if target.exists():
        try:
            current = parse_jsonc_object(target.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            parse_error = str(exc)
        else:
            enabled = current.get(VSCODE_OTEL_ENABLED_KEY) is True
            exporter_type = current.get(VSCODE_OTEL_EXPORTER_TYPE_KEY)
            capture_content = current.get(VSCODE_OTEL_CAPTURE_CONTENT_KEY)
            raw_outfile = current.get(VSCODE_OTEL_OUTFILE_KEY)
            if configured_outfile is None and isinstance(raw_outfile, str) and raw_outfile.strip():
                configured_outfile = Path(raw_outfile)

    if configured_outfile is None:
        configured_outfile = configured_vscode_otel_outfile(config)

    outfile_exists = configured_outfile.exists()
    outfile_bytes = configured_outfile.stat().st_size if outfile_exists else 0
    installed = bool(enabled and exporter_type == "file" and configured_outfile)
    return {
        "installed": installed,
        "settings_exists": target.exists(),
        "settings_path": str(target),
        "outfile": str(configured_outfile),
        "outfile_exists": outfile_exists,
        "outfile_bytes": outfile_bytes,
        "exporter_type": exporter_type,
        "capture_content": capture_content,
        "error": parse_error,
    }
