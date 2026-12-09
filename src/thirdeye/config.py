from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from thirdeye._compat import fsops


def default_root() -> Path:
    env = os.environ.get("THIRDEYE_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".thirdeye"


def _parse_patterns(raw: str) -> tuple[str, ...]:
    return tuple(p.strip() for p in raw.split(",") if p.strip())


def _parse_bool_env(raw: str | None) -> bool | None:
    """Parse ``1``/``true``/``yes`` vs ``0``/``false``/``no`` env var values."""
    if raw is None:
        return None
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    return None


def _coerce_patterns(value: Any) -> tuple[str, ...]:
    """Normalize a config.yaml ``capture_env`` value to a pattern tuple.

    Accepts either a comma-separated string (``"WB_*, BUILD_LABEL"``) or a
    YAML list (``["WB_*", "BUILD_LABEL"]``); anything else yields ``()``.
    """
    if isinstance(value, str):
        return _parse_patterns(value)
    if isinstance(value, (list, tuple)):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return ()


DEFAULT_CURSOR_API_BASE = "https://api.cursor.com"


def _clean_str(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    stripped = value.strip()
    return stripped or None


@dataclass(frozen=True)
class CursorSettings:
    """Resolved Cursor / Grok Build Cloud & Admin API settings."""

    api_key: str | None = field(default=None, repr=False)
    admin_api_key: str | None = field(default=None, repr=False)
    api_base: str | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {}
        api_key = _clean_str(self.api_key)
        admin_api_key = _clean_str(self.admin_api_key)
        api_base = _clean_str(self.api_base)
        if api_key:
            payload["api_key"] = api_key
        if admin_api_key:
            payload["admin_api_key"] = admin_api_key
        if api_base:
            payload["api_base"] = api_base.rstrip("/") or api_base
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> CursorSettings:
        raw = raw if isinstance(raw, dict) else {}
        raw_base = _clean_str(raw.get("api_base"))
        api_base = raw_base.rstrip("/") or None if raw_base else None
        return cls(
            api_key=_clean_str(raw.get("api_key")),
            admin_api_key=_clean_str(raw.get("admin_api_key")),
            api_base=api_base,
        )


@dataclass(frozen=True)
class LogfireSettings:
    """Persisted Logfire export settings, read from config.yaml's ``logfire`` key.

    ``token`` is the Logfire write token (called "gateway key" in the UI/CLI,
    since that's the term users reach for). Persisted indefinitely to disk, not
    just for the current environment/session, so ``thirdeye logfire enable`` is
    a one-time setup step. ``api_key`` is a separate project key with managed
    dataset write scope; keeping it separate prevents dataset setup from
    changing live trace ingestion.
    """

    enabled: bool = False
    token: str | None = None
    api_key: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"enabled": self.enabled, "token": self.token, "api_key": self.api_key}

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> LogfireSettings:
        raw = raw or {}
        return cls(
            enabled=bool(raw.get("enabled", False)),
            token=raw.get("token") or None,
            api_key=raw.get("api_key") or None,
        )


def _read_config_yaml(config_file: Path) -> dict[str, Any]:
    if not config_file.exists():
        return {}
    try:
        with open(config_file, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _has_secrets(data: dict[str, Any]) -> bool:
    for section_key, secret_keys in (
        ("logfire", ("token", "api_key")),
        ("cursor", ("api_key", "admin_api_key")),
    ):
        section = data.get(section_key)
        if isinstance(section, dict) and any(_clean_str(section.get(k)) for k in secret_keys):
            return True
    return False


def _write_config_yaml(config_file: Path, data: dict[str, Any]) -> None:
    import thirdeye._compat as _compat

    config_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = config_file.with_suffix(config_file.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        yaml.safe_dump(data, f, sort_keys=False)
        f.flush()
        os.fsync(f.fileno())
    if not _compat.IS_WINDOWS and _has_secrets(data):
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    fsops.replace(tmp, config_file)


@dataclass(frozen=True)
class Config:
    root: Path
    capture_env_patterns: tuple[str, ...] = ()
    logfire: LogfireSettings = field(default_factory=LogfireSettings)
    cursor: CursorSettings = field(default_factory=CursorSettings)

    @classmethod
    def load(cls, root: Path | None = None) -> Config:
        resolved = Path(root) if root is not None else default_root()
        raw = _read_config_yaml(resolved / "config.yaml")
        # THIRDEYE_CAPTURE_ENV wins when set, so a one-off run can still
        # override; otherwise fall back to config.yaml's ``capture_env`` so
        # capture does not depend on the launching shell exporting anything
        # (workbench dispatches agents from contexts that may not source rc).
        patterns = _parse_patterns(os.environ.get("THIRDEYE_CAPTURE_ENV", ""))
        if not patterns:
            patterns = _coerce_patterns(raw.get("capture_env"))

        base_logfire = LogfireSettings.from_dict(raw.get("logfire"))
        token = base_logfire.token
        enabled = base_logfire.enabled
        api_key = base_logfire.api_key

        env_token = os.environ.get("THIRDEYE_LOGFIRE_TOKEN", "").strip()
        if env_token:
            token = env_token
            enabled = True
        env_enabled = _parse_bool_env(os.environ.get("THIRDEYE_LOGFIRE_ENABLED"))
        if env_enabled is not None:
            enabled = env_enabled
        env_api_key = os.environ.get("THIRDEYE_LOGFIRE_API_KEY", "").strip()
        if env_api_key:
            api_key = env_api_key

        base_cursor = CursorSettings.from_dict(raw.get("cursor"))
        cursor_api_key = (
            _clean_str(os.environ.get("THIRDEYE_GROK_CLOUD_API_KEY"))
            or _clean_str(os.environ.get("THIRDEYE_CURSOR_API_KEY"))
            or _clean_str(os.environ.get("CURSOR_API_KEY"))
            or base_cursor.api_key
        )
        cursor_admin_api_key = (
            _clean_str(os.environ.get("THIRDEYE_GROK_ADMIN_API_KEY"))
            or _clean_str(os.environ.get("THIRDEYE_CURSOR_ADMIN_API_KEY"))
            or _clean_str(os.environ.get("CURSOR_ADMIN_API_KEY"))
            or base_cursor.admin_api_key
        )
        raw_cursor_base = (
            _clean_str(os.environ.get("THIRDEYE_GROK_CLOUD_API_BASE"))
            or _clean_str(os.environ.get("THIRDEYE_CURSOR_API_BASE"))
            or base_cursor.api_base
            or DEFAULT_CURSOR_API_BASE
        )
        cursor_api_base = raw_cursor_base.rstrip("/") or DEFAULT_CURSOR_API_BASE

        return cls(
            root=resolved,
            capture_env_patterns=patterns,
            logfire=LogfireSettings(enabled=enabled, token=token, api_key=api_key),
            cursor=CursorSettings(
                api_key=cursor_api_key,
                admin_api_key=cursor_admin_api_key,
                api_base=cursor_api_base,
            ),
        )

    @property
    def traces_dir(self) -> Path:
        return self.root / "traces"

    @property
    def config_file(self) -> Path:
        return self.root / "config.yaml"

    def persisted_logfire_settings(self) -> LogfireSettings:
        """Read Logfire settings directly from ``config.yaml`` without env overrides."""
        raw = _read_config_yaml(self.config_file)
        return LogfireSettings.from_dict(raw.get("logfire"))

    def write_logfire_settings(self, settings: LogfireSettings) -> Config:
        """Persist ``settings`` to config.yaml, preserving other top-level keys.

        Returns a copy of this Config with the new settings applied, so callers
        don't need a second load() to see their own write.
        """
        data = _read_config_yaml(self.config_file)
        data["logfire"] = settings.to_dict()
        _write_config_yaml(self.config_file, data)
        return replace(self, logfire=settings)

    def persisted_cursor_settings(self) -> CursorSettings:
        """Read Cursor / Grok Cloud settings directly from ``config.yaml``."""
        raw = _read_config_yaml(self.config_file)
        return CursorSettings.from_dict(raw.get("cursor"))

    def write_cursor_settings(self, settings: CursorSettings) -> Config:
        """Persist ``settings`` under ``cursor:`` in config.yaml, preserving other keys."""
        data = _read_config_yaml(self.config_file)
        payload = settings.to_dict()
        if payload:
            data["cursor"] = payload
        else:
            data.pop("cursor", None)
        _write_config_yaml(self.config_file, data)
        resolved = CursorSettings(
            api_key=_clean_str(settings.api_key),
            admin_api_key=_clean_str(settings.admin_api_key),
            api_base=(
                (_clean_str(settings.api_base) or DEFAULT_CURSOR_API_BASE).rstrip("/")
                or DEFAULT_CURSOR_API_BASE
            ),
        )
        return replace(self, cursor=resolved)

    def write_capture_env_patterns(self, patterns: tuple[str, ...] | list[str]) -> Config:
        """Persist ``capture_env`` to config.yaml, preserving other top-level keys.

        An empty sequence removes the key. Returns a copy of this Config with
        the new patterns applied. ``THIRDEYE_CAPTURE_ENV`` still overrides this
        at load time when set.
        """
        cleaned = tuple(str(p).strip() for p in patterns if str(p).strip())
        data = _read_config_yaml(self.config_file)
        if cleaned:
            data["capture_env"] = list(cleaned)
        else:
            data.pop("capture_env", None)
        _write_config_yaml(self.config_file, data)
        return replace(self, capture_env_patterns=cleaned)


def load() -> Config:
    return Config.load()
