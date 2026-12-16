"""The part of ``thirdeye setup`` that chooses where sessions are exported.

Like the Logfire CLI, which this flow can hand over to: a sentence of context,
options with a short explanation, and one question at a time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from urllib.parse import urlsplit

import click

from thirdeye.commands import logfire_cmd, otel_cmd, prompts
from thirdeye.commands.prompts import Option
from thirdeye.config import (
    DEFAULT_OTEL_NAME,
    OTEL_CONTENT_FULL,
    OTEL_CONTENT_METADATA,
    Config,
    OtelSettings,
)
from thirdeye.logfire_auth import LogfireAuthError
from thirdeye.otlp import OtlpExportError, display_url, send_test_span


def configure_exports(agents: Mapping[str, str]) -> tuple[str, str]:
    """Walk through export setup. Returns the Logfire and OpenTelemetry statuses.

    ``agents`` maps platform names to the labels setup shows for them.
    """
    config = Config.load()
    active = [f"Logfire ({'on' if config.logfire.enabled else 'off'})"] * bool(config.logfire.token)
    active += [f"{each.name} ({_summary(each)})" for each in config.otel]

    click.echo("thirdeye always keeps your sessions on this machine. It can also send them to an")
    click.echo("observability backend while your agents work.\n")
    if active:
        click.echo(f"Already set up: {', '.join(active)}\n")
    nowhere = Option("none", "Nowhere", "keep them on this machine only")
    choice = prompts.select(
        "Where would you like to send your sessions?",
        [
            Option("logfire", "Pydantic Logfire", "hosted, sign in with your browser"),
            Option("otel", "OpenTelemetry endpoint", "any OTLP/HTTP backend"),
            Option("both", "Both"),
            Option("none", "No changes") if active else nowhere,
        ],
        default="none",
    )
    logfire_on = config.logfire.enabled and config.logfire.token
    otel_on = any(each.enabled for each in config.otel)
    logfire_status = "already configured" if logfire_on else "skipped"
    otel_status = "already configured" if otel_on else "skipped"
    if choice in {"logfire", "both"}:
        logfire_status = _configure_logfire()
    if choice in {"otel", "both"}:
        otel_status = _configure_otel(agents)
    return logfire_status, otel_status


def _mint_logfire_token() -> str:
    try:
        return logfire_cmd.mint_write_token()
    except LogfireAuthError as exc:
        raise click.ClickException(str(exc)) from exc


def _configure_logfire() -> str:
    settings = Config.load().logfire
    if settings.token and not prompts.confirm(
        "You already have a saved Logfire write token. Would you like to replace it?",
        default=False,
    ):
        logfire_cmd.enable_with_token(settings.token)
        click.echo("Logfire export is on, using the saved token (********)\n")
        return "already configured" if settings.enabled else "enabled"
    logfire_cmd.enable_with_token(_mint_logfire_token())
    click.echo("Successfully enabled Logfire export (token ********)\n")
    return "token updated" if settings.token else "enabled"


def _summary(settings: OtelSettings) -> str:
    url = display_url(settings.traces_url) if settings.traces_url else "no endpoint"
    return f"{url}, {'on' if settings.enabled else 'off'}"


def _configure_otel(agents: Mapping[str, str]) -> str:
    click.echo("OpenTelemetry export works with any endpoint that accepts OTLP over HTTP.")
    click.echo("Your backend's documentation lists its endpoint URL and the headers it needs.\n")
    done: list[str] = []
    while True:
        settings = _configure_endpoint(_choose_endpoint(), agents)
        if settings is not None:
            done.append(settings.name)
        if not prompts.confirm("Would you like to set up another endpoint?", default=False):
            prompts.gap()
            break
        prompts.gap()
    return f"enabled ({', '.join(dict.fromkeys(done))})" if done else "skipped"


def _choose_endpoint() -> OtelSettings:
    """A saved endpoint to change, or a blank one under a new name."""
    saved = Config.load().persisted_otel_endpoints()
    if not saved:
        return OtelSettings(name=DEFAULT_OTEL_NAME)
    options = [Option(name, name, _summary(settings)) for name, settings in saved.items()]
    options.append(Option(None, "Add a new endpoint"))
    chosen = prompts.select("Which endpoint would you like to set up?", options)
    if chosen is not None:
        return saved[chosen]

    def new_name(value: str) -> str:
        if otel_cmd.check_name(value) in saved:
            raise click.BadParameter(f"{value!r} is already used")
        return value

    return OtelSettings(name=prompts.text("Name for this endpoint, for example team:", new_name))


def _configure_endpoint(settings: OtelSettings, agents: Mapping[str, str]) -> OtelSettings | None:
    """Ask for one endpoint's options, check them, and save. ``None`` if abandoned."""
    settings = _ask_connection(settings)
    settings = replace(
        settings,
        platforms=_ask_agents(settings, agents),
        content=prompts.select(
            "What would you like to send?",
            [
                Option(
                    OTEL_CONTENT_FULL,
                    "Full content",
                    "prompts, replies, and tool data, without redaction",
                ),
                Option(
                    OTEL_CONTENT_METADATA,
                    "Metadata only",
                    "models, tool names, tokens, cost, and timing",
                ),
            ],
            default=settings.content,
        ),
    )
    settings = replace(settings, resource_attributes=_ask_attributes(settings))

    while True:
        url = display_url(settings.traces_url or "")
        click.echo(f"Sending a test span to {url}...")
        try:
            send_test_span(settings)
        except OtlpExportError as exc:
            click.echo(f"That didn't work: {exc}\n")
            action = prompts.select(
                "What would you like to do?",
                [
                    Option("edit", "Change the endpoint or its authentication"),
                    Option("save", "Save it anyway", "for example, if it isn't running yet"),
                    Option("skip", "Skip this endpoint"),
                ],
                default="edit",
            )
            if action == "edit":
                settings = _ask_connection(settings)
                continue
            if action == "skip":
                click.echo("Skipped. Nothing was saved for this endpoint.\n")
                return None
        else:
            click.echo("Successfully connected!\n")
        break

    config = Config.load()
    saved = config.persisted_otel_endpoints()
    settings = replace(settings, enabled=True)
    config.write_otel_endpoints({**saved, settings.name: settings}.values())
    click.echo(f"Your OpenTelemetry settings are stored in {config.config_file}\n")
    return settings


def _ask_connection(settings: OtelSettings) -> OtelSettings:
    endpoint = prompts.text(
        "Endpoint URL:",
        otel_cmd.check_endpoint,
        default=settings.endpoint or "http://localhost:4318",
    )
    prompts.gap()
    if otel_cmd.is_unencrypted(endpoint):
        click.echo("Warning: this endpoint is http://, so sessions and headers are unencrypted.\n")
    # Saved headers hold the previous endpoint's credentials.
    headers = settings.headers if endpoint == settings.endpoint else ()
    settings = replace(settings, endpoint=endpoint, headers=headers)
    return replace(settings, headers=_ask_headers(settings))


def _ask_headers(settings: OtelSettings) -> tuple[tuple[str, str], ...]:
    options = [
        Option("none", "No authentication", "usual for a Collector on this machine"),
        Option("bearer", "Bearer token", "sent as Authorization: Bearer ..."),
        Option("headers", "Custom headers", "such as x-api-key"),
    ]
    local = urlsplit(settings.endpoint or "").hostname in otel_cmd.LOCAL_HOSTS
    default = "none" if local else "headers"
    if settings.headers:
        names = ", ".join(name for name, _ in settings.headers)
        # Last, so the other methods keep their numbers.
        options.append(Option("keep", "Keep the current headers", names))
        default = "keep"
    choice = prompts.select("How does this endpoint authenticate you?", options, default=default)
    if choice == "keep":
        return settings.headers
    if choice == "none":
        return ()
    if choice == "bearer":
        header = prompts.secret("Token:", lambda token: _header("Authorization", token, "Bearer "))
        prompts.gap()
        return (header,)

    def header_name(value: str) -> str:
        return _header(prompts.required(value), "x")[0]

    headers: dict[str, str] = {}
    while True:
        name = prompts.text("Header name:", header_name)
        _, headers[name] = prompts.secret(
            f"Value for {name}:", lambda value, name=name: _header(name, value)
        )
        if not prompts.confirm("Would you like to add another header?", default=False):
            prompts.gap()
            return tuple(headers.items())


def _header(name: str, value: str, prefix: str = "") -> tuple[str, str]:
    return otel_cmd.parse_header(f"{name}={prefix}{prompts.required(value)}")


def _ask_agents(settings: OtelSettings, agents: Mapping[str, str]) -> tuple[str, ...]:
    chosen = prompts.checkbox(
        "Which agents' sessions would you like to send?",
        [Option(name, label) for name, label in agents.items()],
        checked=settings.platforms or tuple(agents),
        required=True,
    )
    prompts.gap()
    # Every agent means all of them, including ones added later.
    return () if len(chosen) == len(agents) else tuple(chosen)


def _ask_attributes(settings: OtelSettings) -> tuple[tuple[str, str], ...]:
    current = settings.resource_attributes
    if current:
        shown = ", ".join(f"{name}={value}" for name, value in current)
        question = f"Would you like to replace the resource attributes ({shown})?"
    else:
        question = "Would you like to add resource attributes, such as deployment.environment.name?"
    if not prompts.confirm(question, default=False):
        prompts.gap()
        return current
    click.echo("Enter one NAME=VALUE at a time. Leave it empty to finish.")
    attributes: dict[str, str] = {}
    while True:
        pair = prompts.text(
            "Attribute:",
            lambda raw: otel_cmd.parse_pair(raw, "attribute") if raw.strip() else None,
        )
        if pair is None:
            prompts.gap()
            return tuple(attributes.items())
        attributes[pair[0]] = pair[1]
