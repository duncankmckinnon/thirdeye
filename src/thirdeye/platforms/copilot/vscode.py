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


def configured_vscode_otel_outfile(config: Config, *, variant: str = "Code") -> Path:
    """Return the configured OTel JSONL path (env, recorded install, or default)."""

    for env_key in ("COPILOT_OTEL_FILE_PATH", "COPILOT_OTEL_FILE_EXPORTER_PATH"):
        override = os.environ.get(env_key, "").strip()
        if override:
            return Path(override)
    state_path = _vscode_state_path(config.root)
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            variants = raw.get("variants")
            if isinstance(variants, dict):
                entry = variants.get(variant) or variants.get(str(raw.get("default_variant") or ""))
                if isinstance(entry, dict):
                    v_out = entry.get("outfile")
                    if isinstance(v_out, str) and v_out.strip():
                        return Path(v_out)
            outfile = raw.get("outfile")
            if isinstance(outfile, str) and outfile.strip():
                return Path(outfile)
    except (OSError, json.JSONDecodeError, AttributeError):
        pass
    return default_vscode_otel_outfile(config.root)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".vscode.", suffix=".tmp", dir=str(path.parent))
    tmp = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        fsops.replace(tmp, path)
    except BaseException:
        fsops.unlink(tmp, missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, sort_keys=False) + "\n")


def _skip_ws_and_comments(text: str, pos: int) -> int:
    n = len(text)
    while pos < n:
        ch = text[pos]
        if ch in " \t\r\n":
            pos += 1
        elif ch == "/" and pos + 1 < n and text[pos + 1] == "/":
            pos += 2
            while pos < n and text[pos] not in "\r\n":
                pos += 1
        elif ch == "/" and pos + 1 < n and text[pos + 1] == "*":
            pos += 2
            while pos + 1 < n and not (text[pos] == "*" and text[pos + 1] == "/"):
                pos += 1
            pos += 2
        else:
            break
    return pos


def _scan_string(text: str, pos: int) -> tuple[str, int]:
    # Assumes text[pos] == '"'
    i = pos + 1
    n = len(text)
    escaped = False
    while i < n:
        ch = text[i]
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == '"':
            return json.loads(text[pos : i + 1]), i + 1
        i += 1
    raise ValueError("unterminated JSON string")


def _scan_value_end(text: str, pos: int) -> int:
    n = len(text)
    if pos >= n:
        raise ValueError("unexpected end of JSONC")
    ch = text[pos]
    if ch == '"':
        _, end = _scan_string(text, pos)
        return end
    if ch in "{[":
        close_ch = "}" if ch == "{" else "]"
        depth = 1
        i = pos + 1
        while i < n and depth > 0:
            c = text[i]
            if c == '"':
                _, i = _scan_string(text, i)
                continue
            if c == "/" and i + 1 < n and text[i + 1] in "/*":
                i = _skip_ws_and_comments(text, i)
                continue
            if c == ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
            i += 1
        return i
    i = pos
    while i < n and text[i] not in ",}] \t\r\n":
        i += 1
    return i


def _patch_jsonc_object(text: str, updates: dict[str, Any]) -> str | None:
    """Surgically update/insert top-level keys while preserving JSONC comments."""

    n = len(text)
    start = _skip_ws_and_comments(text, 0)
    if start >= n or text[start] != "{":
        return None
    pos = _skip_ws_and_comments(text, start + 1)
    value_ranges: dict[str, tuple[int, int]] = {}
    last_entry_end = start + 1
    has_entries = False
    root_end = -1

    while pos < n:
        if text[pos] == "}":
            root_end = pos
            break
        if text[pos] != '"':
            return None
        has_entries = True
        key, after_key = _scan_string(text, pos)
        colon = _skip_ws_and_comments(text, after_key)
        if colon >= n or text[colon] != ":":
            return None
        val_start = _skip_ws_and_comments(text, colon + 1)
        val_end = _scan_value_end(text, val_start)
        value_ranges[key] = (val_start, val_end)
        after_val = _skip_ws_and_comments(text, val_end)
        if after_val < n and text[after_val] == ",":
            last_entry_end = after_val + 1
            pos = _skip_ws_and_comments(text, after_val + 1)
        elif after_val < n and text[after_val] == "}":
            last_entry_end = val_end
            root_end = after_val
            break
        else:
            return None

    if root_end == -1:
        return None

    replacements: list[tuple[int, int, str]] = []
    missing: list[tuple[str, Any]] = []
    for k, v in updates.items():
        if k in value_ranges:
            v_start, v_end = value_ranges[k]
            replacements.append((v_start, v_end, json.dumps(v)))
        else:
            missing.append((k, v))

    patched = text
    # Apply value replacements back-to-front before inserting missing keys before '}'.
    for v_start, v_end, new_raw in sorted(replacements, reverse=True):
        patched = patched[:v_start] + new_raw + patched[v_end:]
        shift = len(new_raw) - (v_end - v_start)
        if v_end <= last_entry_end:
            last_entry_end += shift
        root_end += shift

    if missing:
        needs_comma = has_entries and patched[last_entry_end - 1 : last_entry_end] != ","
        insert_lines = "".join(f"  {json.dumps(k)}: {json.dumps(v)},\n" for k, v in missing)
        if needs_comma:
            patched = patched[:last_entry_end] + "," + patched[last_entry_end:]
            root_end += 1
        if not patched[:root_end].endswith("\n"):
            patched = patched[:root_end] + "\n" + patched[root_end:]
            root_end += 1
        patched = patched[:root_end] + insert_lines + patched[root_end:]

    return patched


def _load_vscode_state(root: Path) -> dict[str, Any]:
    path = _vscode_state_path(root)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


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

    raw_text = target.read_text(encoding="utf-8") if target.exists() else ""
    current = parse_jsonc_object(raw_text) if raw_text.strip() else {}
    updates: dict[str, Any] = {
        VSCODE_OTEL_ENABLED_KEY: True,
        VSCODE_OTEL_EXPORTER_TYPE_KEY: "file",
        VSCODE_OTEL_OUTFILE_KEY: str(resolved_outfile),
        VSCODE_OTEL_CAPTURE_CONTENT_KEY: bool(capture_content),
    }
    expected = {**current, **updates}

    patched_text = _patch_jsonc_object(raw_text, updates) if raw_text.strip() else None
    wrote_surgical = False
    if patched_text is not None:
        try:
            if parse_jsonc_object(patched_text) == expected:
                _atomic_write_text(
                    target, patched_text if patched_text.endswith("\n") else patched_text + "\n"
                )
                wrote_surgical = True
        except (ValueError, json.JSONDecodeError):
            wrote_surgical = False

    if not wrote_surgical:
        if raw_text.strip() and ("//" in raw_text or "/*" in raw_text):
            backup = target.with_name(f"{target.name}.thirdeye.bak")
            if not backup.exists():
                _atomic_write_text(backup, raw_text)
        _atomic_write_json(target, expected)

    state = _load_vscode_state(config.root)
    variants = dict(state.get("variants") or {}) if isinstance(state.get("variants"), dict) else {}
    variants[variant] = {"settings_path": str(target), "outfile": str(resolved_outfile)}
    _atomic_write_json(
        _vscode_state_path(config.root),
        {
            "variants": variants,
            "default_variant": variant,
            "settings_path": str(target),
            "outfile": str(resolved_outfile),
        },
    )
    return {
        "installed": True,
        "settings_path": str(target),
        "outfile": str(resolved_outfile),
        "capture_content": bool(capture_content),
        "variant": variant,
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

    state = _load_vscode_state(config.root)
    variants = dict(state.get("variants") or {}) if isinstance(state.get("variants"), dict) else {}
    variants.pop(variant, None)
    if variants:
        first_variant, first_info = next(iter(variants.items()))
        _atomic_write_json(
            _vscode_state_path(config.root),
            {
                "variants": variants,
                "default_variant": first_variant,
                "settings_path": first_info.get("settings_path", ""),
                "outfile": first_info.get("outfile", ""),
            },
        )
    else:
        fsops.unlink(_vscode_state_path(config.root), missing_ok=True)
    return {
        "installed": False,
        "settings_path": str(target),
        "removed_keys": removed_keys,
        "variant": variant,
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
    explicit_settings_outfile = False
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
            if isinstance(raw_outfile, str) and raw_outfile.strip():
                explicit_settings_outfile = True
                if configured_outfile is None:
                    configured_outfile = Path(raw_outfile)

    if configured_outfile is None:
        configured_outfile = configured_vscode_otel_outfile(config, variant=variant)

    outfile_exists = configured_outfile.exists()
    outfile_bytes = configured_outfile.stat().st_size if outfile_exists else 0
    installed = bool(enabled and exporter_type == "file" and explicit_settings_outfile)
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
        "variant": variant,
    }
