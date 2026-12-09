"""Configuration and secret redaction helpers for Cursor Cloud Agents."""

from __future__ import annotations

import os
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from thirdeye._compat import fsops
from thirdeye.config import Config

DEFAULT_CURSOR_API_BASE = "https://api.cursor.com"
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})


def validate_api_base(api_base: str) -> str:
    """Validate and normalize a Cursor Cloud API base URL."""
    if not isinstance(api_base, str):
        raise ValueError("api_base must be a non-empty URL string")
    cleaned = api_base.strip()
    if not cleaned:
        raise ValueError("api_base must be a non-empty URL string")
    if any(ch.isspace() or ord(ch) < 32 or ch == "\x7f" for ch in cleaned):
        raise ValueError("api_base must not contain whitespace or control characters")
    if "?" in cleaned or "#" in cleaned:
        raise ValueError("api_base must not contain query parameters or fragments")

    parsed = urllib.parse.urlsplit(cleaned)
    _ = parsed.port  # Validates port syntax if present.
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("api_base must not contain userinfo credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("api_base must not contain query parameters or fragments")

    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").lower()
    if not host:
        raise ValueError("api_base must include a valid hostname")
    if scheme == "https":
        pass
    elif scheme == "http":
        if host not in _LOOPBACK_HOSTS:
            raise ValueError("http api_base is only permitted for loopback hosts")
    else:
        raise ValueError("api_base must use https (or http for loopback hosts)")

    normalized = cleaned.rstrip("/")
    if not normalized:
        raise ValueError("api_base must be a valid URL")
    return normalized


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


def _read_cursor_section(config_file: Path) -> dict[str, Any]:
    if not config_file.exists():
        return {}
    try:
        raw = yaml.safe_load(fsops.read_text(config_file, encoding="utf-8"))
    except (OSError, yaml.YAMLError):
        return {}
    if not isinstance(raw, dict):
        return {}
    section = raw.get("cursor")
    return section if isinstance(section, dict) else {}


@dataclass(frozen=True)
class CursorCloudConfig:
    """Resolved Cursor Cloud Agents API settings."""

    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)
    api_base: str = DEFAULT_CURSOR_API_BASE


def load_cursor_cloud_config(config: Config | None = None) -> CursorCloudConfig:
    """Resolve Cursor Cloud settings from env vars, Config attributes, and config.yaml."""
    resolved = config if config is not None else Config.load()
    attr_cursor = getattr(resolved, "cursor", None)
    yaml_cursor = _read_cursor_section(resolved.config_file)

    api_key = (
        _clean_str(os.environ.get("THIRDEYE_GROK_CLOUD_API_KEY"))
        or _clean_str(os.environ.get("THIRDEYE_CURSOR_API_KEY"))
        or _clean_str(os.environ.get("CURSOR_API_KEY"))
        or _clean_str(getattr(attr_cursor, "api_key", None))
        or _clean_str(yaml_cursor.get("api_key"))
    )
    admin_api_key = (
        _clean_str(os.environ.get("THIRDEYE_GROK_ADMIN_API_KEY"))
        or _clean_str(os.environ.get("THIRDEYE_CURSOR_ADMIN_API_KEY"))
        or _clean_str(os.environ.get("CURSOR_ADMIN_API_KEY"))
        or _clean_str(getattr(attr_cursor, "admin_api_key", None))
        or _clean_str(yaml_cursor.get("admin_api_key"))
    )
    raw_base = (
        _clean_str(os.environ.get("THIRDEYE_GROK_CLOUD_API_BASE"))
        or _clean_str(os.environ.get("THIRDEYE_CURSOR_API_BASE"))
        or _clean_str(getattr(attr_cursor, "api_base", None))
        or _clean_str(yaml_cursor.get("api_base"))
        or DEFAULT_CURSOR_API_BASE
    )
    api_base = validate_api_base(raw_base)

    return CursorCloudConfig(
        api_key=api_key,
        admin_api_key=admin_api_key,
        api_base=api_base,
    )


def redact_secret_status(
    cloud_config: CursorCloudConfig | Config | None = None,
) -> dict[str, bool]:
    """Return boolean key presence without ever returning or logging secret values."""
    if cloud_config is None:
        resolved = load_cursor_cloud_config()
    elif isinstance(cloud_config, Config):
        resolved = load_cursor_cloud_config(cloud_config)
    else:
        resolved = cloud_config
    return {
        "has_api_key": bool(_clean_str(resolved.api_key)),
        "has_admin_api_key": bool(_clean_str(resolved.admin_api_key)),
    }
