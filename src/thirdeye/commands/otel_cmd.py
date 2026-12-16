from __future__ import annotations

import json
import re
from dataclasses import replace
from urllib.parse import urlsplit

import click

from thirdeye.commands.add import PLATFORMS
from thirdeye.config import (
    DEFAULT_OTEL_NAME,
    OTEL_CONTENT_FULL,
    OTEL_CONTENT_METADATA,
    OTEL_PREFIX,
    Config,
    OtelSettings,
)
from thirdeye.otlp import OtlpExportError, display_url, send_test_span
from thirdeye.paths import usage_log_path

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}
_LOG_TAIL_BYTES = 512 * 1024
_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,31}")


def check_name(value: str) -> str:
    if not _NAME.fullmatch(value):
        raise click.BadParameter("use lowercase letters, digits, - and _ (up to 32)")
    return value


def _pick(endpoints: dict[str, OtelSettings], name: str | None) -> list[OtelSettings]:
    """The named endpoint, or every one when no name was given."""
    if not endpoints:
        raise click.ClickException("no endpoint is set. Run: thirdeye otel enable --endpoint URL")
    if name is None:
        return list(endpoints.values())
    if name not in endpoints:
        raise click.ClickException(f"no endpoint named {name!r}. Saved: {', '.join(endpoints)}")
    return [endpoints[name]]


def check_endpoint(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
        host = parts.hostname
        _ = parts.port
    except ValueError as exc:
        raise click.BadParameter(f"not a valid URL: {exc}", param_hint="--endpoint") from exc
    if parts.scheme not in {"http", "https"} or not host:
        raise click.BadParameter(
            "must start with http:// or https://, for example http://localhost:4318",
            param_hint="--endpoint",
        )
    if parts.username or parts.password:
        raise click.BadParameter(
            "must not contain a username or password; use --header Authorization",
            param_hint="--endpoint",
        )
    return url.strip()


def is_unencrypted(url: str) -> bool:
    parts = urlsplit(url)
    return parts.scheme == "http" and parts.hostname not in LOCAL_HOSTS


def parse_pair(raw: str, option: str) -> tuple[str, str]:
    name, separator, value = raw.partition("=")
    name, value = name.strip(), value.strip()
    if not separator or not name:
        raise click.BadParameter("must be NAME=VALUE", param_hint=option)
    return name, value


def parse_header(raw: str) -> tuple[str, str]:
    """``NAME=VALUE``, or just ``NAME`` to type the value without showing it."""
    if "=" not in raw:
        raw = f"{raw}={click.prompt(f'Value for header {raw.strip()}', hide_input=True)}"
    name, value = parse_pair(raw, "--header")
    if any(c in "\r\n" for c in value) or not (name + value).isascii() or " " in name:
        raise click.BadParameter(f"{name!r} is not a valid HTTP header", param_hint="--header")
    return name, value


def _log_tail(config: Config) -> list[str]:
    try:
        with usage_log_path(config.root).open("rb") as log:
            size = log.seek(0, 2)
            log.seek(max(0, size - _LOG_TAIL_BYTES))
            return log.read().decode("utf-8", errors="replace").splitlines()
    except OSError:
        return []


def _last_failure(settings: OtelSettings, log: list[str]) -> str | None:
    """The newest logged failure for this endpoint at its current URL."""
    url = settings.traces_url
    if not url:
        return None
    for line in reversed(log):
        try:
            entry = json.loads(line)
            summary = str(entry.get("traceback") or "").strip().splitlines()[-1]
        except (ValueError, AttributeError, IndexError):
            continue
        # One line can report several destinations: "otel:a: ...; otel:b: ...".
        _, found, rest = summary.partition(f"{settings.destination}: ")
        cause = rest.partition(f"; {OTEL_PREFIX}")[0]
        if found and display_url(url) in cause:
            return f"{entry.get('ts')}  {cause}"
    return None


@click.group(name="otel", help="Export thirdeye sessions to any OpenTelemetry endpoint, live.")
def otel_group() -> None:
    pass


@otel_group.command(
    "enable",
    help=(
        "Send sessions to an OTLP/HTTP endpoint. Works alongside Logfire or without it. "
        "Options you leave out keep their saved values."
    ),
)
@click.option(
    "--name",
    default=DEFAULT_OTEL_NAME,
    show_default=True,
    callback=lambda _ctx, _param, value: check_name(value),
    help="Which endpoint to add or change. Give each extra endpoint its own name.",
)
@click.option(
    "--endpoint",
    help="OTLP/HTTP URL, for example http://localhost:4318. /v1/traces is added if missing.",
)
@click.option(
    "--header",
    "headers",
    multiple=True,
    metavar="NAME[=VALUE]",
    help="Request header, usually an API key. Give only NAME to be prompted. Repeatable.",
)
@click.option(
    "--platform",
    "platforms",
    multiple=True,
    type=click.Choice(["all", *PLATFORMS]),
    help="Only export this agent's sessions. Repeatable. Default: all.",
)
@click.option(
    "--content",
    type=click.Choice([OTEL_CONTENT_FULL, OTEL_CONTENT_METADATA]),
    help=(
        "full sends prompts, replies and tool data. metadata sends only models, tool names, "
        "tokens, cost, timing, status, ids and the repository name."
    ),
)
@click.option(
    "--attribute",
    "attributes",
    multiple=True,
    metavar="NAME=VALUE",
    help="Resource attribute on every span, for example deployment.environment.name=dev.",
)
def enable(
    name: str,
    endpoint: str | None,
    headers: tuple[str, ...],
    platforms: tuple[str, ...],
    content: str | None,
    attributes: tuple[str, ...],
) -> None:
    config = Config.load()
    saved = config.persisted_otel_endpoints()
    settings = saved.get(name, OtelSettings(name=name))
    if endpoint:
        endpoint = check_endpoint(endpoint)
        if endpoint != settings.endpoint and settings.headers:
            # They hold the old endpoint's credentials.
            settings = replace(settings, headers=())
            click.echo("Dropped the saved headers, which belonged to the previous endpoint.")
        settings = replace(settings, endpoint=endpoint)
    if not settings.endpoint:
        raise click.UsageError(
            f"--endpoint is required the first time you set up {name!r}. "
            "For a guided setup, run: thirdeye setup"
        )
    if headers:
        settings = replace(settings, headers=tuple(dict(map(parse_header, headers)).items()))
    if platforms:
        chosen = () if "all" in platforms else tuple(dict.fromkeys(platforms))
        settings = replace(settings, platforms=chosen)
    if content:
        settings = replace(settings, content=content)
    if attributes:
        pairs = dict(parse_pair(raw, "--attribute") for raw in attributes)
        settings = replace(settings, resource_attributes=tuple(pairs.items()))
    saved[name] = replace(settings, enabled=True)
    config.write_otel_endpoints(saved.values())

    click.echo(f"otel export enabled ({name}): {display_url(settings.traces_url or '')}")
    if is_unencrypted(settings.endpoint):
        click.echo("Warning: this endpoint is http://, so sessions and headers are unencrypted.")
    click.echo("Check it with: thirdeye otel test")


_name_option = click.option("--name", default=None, help="Only this endpoint. Default: all.")


@otel_group.command("disable", help="Turn off export to every endpoint. Keeps the saved settings.")
@_name_option
def disable(name: str | None) -> None:
    config = Config.load()
    saved = config.persisted_otel_endpoints()
    for settings in _pick(saved, name):
        saved[settings.name] = replace(settings, enabled=False)
        click.echo(f"otel export disabled ({settings.name})")
    config.write_otel_endpoints(saved.values())


@otel_group.command("remove", help="Delete one endpoint and its saved headers.")
@click.argument("name")
def remove(name: str) -> None:
    config = Config.load()
    saved = config.persisted_otel_endpoints()
    _pick(saved, name)
    del saved[name]
    config.write_otel_endpoints(saved.values())
    click.echo(f"otel endpoint removed ({name})")


def _describe(settings: OtelSettings) -> list[tuple[str, str]]:
    url = settings.traces_url
    attributes = (f"{name}={value}" for name, value in settings.resource_attributes)
    return [
        ("enabled", str(settings.enabled)),
        ("endpoint", display_url(url) if url else "(none)"),
        ("headers", ", ".join(f"{name}=********" for name, _ in settings.headers) or "(none)"),
        ("platforms", ", ".join(settings.platforms) or "all"),
        ("content", settings.content),
        ("attributes", ", ".join(attributes) or "(none)"),
    ]


@otel_group.command("status", help="Show each endpoint's settings and last failure.")
def show_status() -> None:
    config = Config.load()
    if not config.otel:
        click.echo("no OpenTelemetry endpoint is set")
        return
    log = _log_tail(config)
    for index, settings in enumerate(config.otel):
        if index:
            click.echo()
        click.echo(settings.name)
        rows = _describe(settings)
        failure = _last_failure(settings, log)
        if failure:
            rows.append(("last failure", failure))
        for label, value in rows:
            click.echo(f"  {label:<12} : {value}")


@otel_group.command("test", help="Send one test span to each endpoint and report its answer.")
@_name_option
@click.pass_context
def test(ctx: click.Context, name: str | None) -> None:
    failed = False
    for settings in _pick({each.name: each for each in Config.load().otel}, name):
        try:
            send_test_span(settings)
        except OtlpExportError as exc:
            failed = True
            click.echo(f"{settings.name}: FAILED: {exc}", err=True)
            continue
        off = "" if settings.enabled else " (export is off for this endpoint)"
        click.echo(
            f"{settings.name}: {display_url(settings.traces_url or '')} accepted a test span{off}"
        )
    if failed:
        ctx.exit(1)
