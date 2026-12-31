from __future__ import annotations

import os
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import yaml

from thirdeye._compat import fsops
from thirdeye.platforms.otlp.constants import DEFAULT_PORT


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


# Names for the places a session can be exported to: `logfire`, or
# `otel:<endpoint name>`.
LOGFIRE = "logfire"
OTEL_PREFIX = "otel:"
DEFAULT_OTEL_NAME = "default"

OTEL_CONTENT_FULL = "full"
OTEL_CONTENT_METADATA = "metadata"


@dataclass(frozen=True)
class ReceiverSettings:
    """The OTLP receiver's settings, config.yaml's ``receiver`` key."""

    port: int = DEFAULT_PORT

    def to_dict(self) -> dict[str, Any]:
        return {"port": self.port}

    @classmethod
    def from_dict(cls, raw: Any) -> ReceiverSettings:
        port = raw.get("port") if isinstance(raw, dict) else None
        # bool is an int subclass, and `port: true` is not port 1.
        if type(port) is not int or not 0 < port < 65536:
            return cls()
        return cls(port=port)


def _coerce_pairs(value: Any) -> tuple[tuple[str, str], ...]:
    if not isinstance(value, dict):
        return ()
    return tuple((str(k), str(v)) for k, v in value.items() if str(k).strip() and v is not None)


def parse_otel_headers(raw: str) -> tuple[tuple[str, str], ...]:
    """Parse the ``key=value,key2=value2`` form ``OTEL_EXPORTER_OTLP_HEADERS`` uses."""
    pairs = []
    for item in raw.split(","):
        name, separator, value = item.partition("=")
        if separator and name.strip():
            pairs.append((unquote(name.strip()), unquote(value.strip())))
    return tuple(pairs)


@dataclass(frozen=True)
class OtelSettings:
    """One OTLP/HTTP endpoint (an entry of ``otel.endpoints`` in config.yaml).

    ``headers`` usually carry an API key, so they are treated as secrets and
    belong to ``endpoint``: they must not be sent anywhere else.
    """

    name: str = DEFAULT_OTEL_NAME
    enabled: bool = False
    endpoint: str | None = None
    headers: tuple[tuple[str, str], ...] = field(default=(), repr=False)
    # Empty means every platform.
    platforms: tuple[str, ...] = ()
    content: str = OTEL_CONTENT_FULL
    resource_attributes: tuple[tuple[str, str], ...] = ()

    @property
    def destination(self) -> str:
        return f"{OTEL_PREFIX}{self.name}"

    @property
    def traces_url(self) -> str | None:
        """Where spans are posted. Like the OTel SDKs, a base URL gets ``/v1/traces``."""
        if not self.endpoint:
            return None
        parts = urlsplit(self.endpoint)
        path = parts.path.rstrip("/")
        if not path.endswith("/v1/traces"):
            path += "/v1/traces"
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ""))

    def accepts(self, platform: str) -> bool:
        return not self.platforms or platform in self.platforms

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "endpoint": self.endpoint,
            "headers": dict(self.headers),
            "platforms": list(self.platforms),
            "content": self.content,
            "resource_attributes": dict(self.resource_attributes),
        }

    @classmethod
    def from_dict(cls, name: str, raw: Any) -> OtelSettings:
        raw = raw if isinstance(raw, dict) else {}
        content = raw.get("content", OTEL_CONTENT_FULL)
        return cls(
            name=name,
            enabled=raw.get("enabled") is True,
            endpoint=_clean_str(raw.get("endpoint")),
            headers=_coerce_pairs(raw.get("headers")),
            platforms=_coerce_patterns(raw.get("platforms")),
            # A value we don't recognise must not send more than was intended.
            content=content if content == OTEL_CONTENT_FULL else OTEL_CONTENT_METADATA,
            resource_attributes=_coerce_pairs(raw.get("resource_attributes")),
        )


def _otel_from_yaml(data: dict[str, Any]) -> tuple[OtelSettings, ...]:
    section = data.get("otel")
    endpoints = section.get("endpoints") if isinstance(section, dict) else None
    if not isinstance(endpoints, dict):
        return ()
    return tuple(OtelSettings.from_dict(str(name), raw) for name, raw in endpoints.items())


def _otel_with_env(saved: tuple[OtelSettings, ...]) -> tuple[OtelSettings, ...]:
    """Apply ``THIRDEYE_OTEL_*`` overrides, which describe the default endpoint.

    Only thirdeye's own names are read. The standard ``OTEL_*`` variables in an
    agent's shell describe the project being worked on, not where the user
    wants their agent sessions sent.
    """
    endpoints = {settings.name: settings for settings in saved}
    settings = endpoints.get(DEFAULT_OTEL_NAME, OtelSettings())
    endpoint = _clean_str(os.environ.get("THIRDEYE_OTEL_ENDPOINT"))
    if endpoint:
        # Saved headers hold the saved endpoint's credentials.
        headers = settings.headers if endpoint == settings.endpoint else ()
        settings = replace(settings, endpoint=endpoint, headers=headers, enabled=True)
    raw_headers = _clean_str(os.environ.get("THIRDEYE_OTEL_HEADERS"))
    if raw_headers:
        settings = replace(settings, headers=parse_otel_headers(raw_headers))
    content = _clean_str(os.environ.get("THIRDEYE_OTEL_CONTENT"))
    if content:
        full = content.lower() == OTEL_CONTENT_FULL
        settings = replace(settings, content=OTEL_CONTENT_FULL if full else OTEL_CONTENT_METADATA)
    enabled = _parse_bool_env(os.environ.get("THIRDEYE_OTEL_ENABLED"))
    if enabled:
        settings = replace(settings, enabled=True)
    if settings.endpoint:
        endpoints[DEFAULT_OTEL_NAME] = settings
    if enabled is False:
        # Off means nothing is sent anywhere.
        return tuple(replace(settings, enabled=False) for settings in endpoints.values())
    return tuple(endpoints.values())


def _read_config_yaml(config_file: Path) -> dict[str, Any]:
    if not config_file.exists():
        return {}
    try:
        with open(config_file, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


class UnreadableConfig(Exception):
    """config.yaml exists but its settings cannot be read, so rewriting it would lose them."""


def _read_config_yaml_for_update(config_file: Path) -> dict[str, Any]:
    """Like :func:`_read_config_yaml`, raising instead of reading a broken file as empty."""
    if not config_file.exists():
        return {}
    try:
        with open(config_file, encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except (OSError, UnicodeError, yaml.YAMLError) as exc:
        raise UnreadableConfig(str(config_file)) from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise UnreadableConfig(str(config_file))
    return data


def _has_secrets(data: dict[str, Any]) -> bool:
    for section_key, secret_keys in (
        ("logfire", ("token", "api_key")),
        ("cursor", ("api_key", "admin_api_key")),
    ):
        section = data.get(section_key)
        if isinstance(section, dict) and any(_clean_str(section.get(k)) for k in secret_keys):
            return True
    return any(endpoint.headers for endpoint in _otel_from_yaml(data))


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
    otel: tuple[OtelSettings, ...] = ()
    receiver: ReceiverSettings = field(default_factory=ReceiverSettings)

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
            otel=_otel_with_env(_otel_from_yaml(raw)),
            receiver=ReceiverSettings.from_dict(raw.get("receiver")),
        )

    def export_destinations(self, platform: str) -> tuple[str, ...]:
        """Where sessions from ``platform`` are exported. Empty when nowhere."""
        return self._destinations(platform)

    def _destinations(self, platform: str | None = None) -> tuple[str, ...]:
        """Enabled destinations; those taking ``platform`` when one is given."""
        destinations = []
        if self.logfire.enabled and self.logfire.token:
            destinations.append(LOGFIRE)
        destinations += [
            endpoint.destination
            for endpoint in self.otel
            if endpoint.enabled
            and endpoint.endpoint
            and (platform is None or endpoint.accepts(platform))
        ]
        return tuple(destinations)

    def env_only_destinations(self) -> tuple[str, ...]:
        """Destinations active now that config.yaml alone would not export to.

        A background service does not see this shell's environment.
        """
        saved = replace(
            self,
            logfire=self.persisted_logfire_settings(),
            otel=tuple(self.persisted_otel_endpoints().values()),
        )._destinations()
        return tuple(name for name in self._destinations() if name not in saved)

    def exports(self, platform: str) -> bool:
        return bool(self.export_destinations(platform))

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

    def otel_endpoint(self, destination: str) -> OtelSettings:
        """The settings behind one ``otel:<name>`` destination."""
        return next(settings for settings in self.otel if settings.destination == destination)

    def persisted_otel_endpoints(self) -> dict[str, OtelSettings]:
        """Read OTel endpoints by name from ``config.yaml`` without env overrides."""
        saved = _otel_from_yaml(_read_config_yaml(self.config_file))
        return {settings.name: settings for settings in saved}

    def write_otel_endpoints(self, endpoints: Iterable[OtelSettings]) -> Config:
        """Replace ``otel.endpoints`` in config.yaml, preserving other keys."""
        endpoints = tuple(endpoints)
        data = _read_config_yaml(self.config_file)
        if endpoints:
            data["otel"] = {"endpoints": {each.name: each.to_dict() for each in endpoints}}
        else:
            data.pop("otel", None)
        _write_config_yaml(self.config_file, data)
        return replace(self, otel=endpoints)

    def persisted_receiver_settings(self) -> ReceiverSettings:
        """Read receiver settings directly from ``config.yaml``."""
        raw = _read_config_yaml(self.config_file)
        return ReceiverSettings.from_dict(raw.get("receiver"))

    def write_receiver_settings(self, settings: ReceiverSettings) -> Config:
        """Persist ``settings`` under ``receiver:`` in config.yaml, preserving other keys.

        Nothing is written when they are saved already. Raises
        :class:`UnreadableConfig` rather than replace a file that cannot be read.
        """
        data = _read_config_yaml_for_update(self.config_file)
        if ReceiverSettings.from_dict(data.get("receiver")) != settings:
            data["receiver"] = settings.to_dict()
            _write_config_yaml(self.config_file, data)
        return replace(self, receiver=settings)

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
