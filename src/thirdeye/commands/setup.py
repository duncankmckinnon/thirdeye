from __future__ import annotations

from pathlib import Path
from typing import cast

import click

from thirdeye._compat.service import ServiceError
from thirdeye.commands import add as add_commands
from thirdeye.commands import claude as claude_commands
from thirdeye.commands import cloud as cloud_commands
from thirdeye.commands import logfire_cmd, prompts, skill
from thirdeye.commands.export_setup import configure_exports
from thirdeye.commands.prompts import Option
from thirdeye.config import Config
from thirdeye.platforms.antigravity.install import AntigravityPlatform
from thirdeye.platforms.base import Platform
from thirdeye.platforms.claude.cloud_service import install_watch_service, watch_service_status
from thirdeye.platforms.claude.cloud_sync import read_default_owner
from thirdeye.platforms.claude.project_install import (
    ProjectSettingsError,
    install_project_hooks,
    project_hooks_status,
)
from thirdeye.platforms.codex.install import CodexPlatform
from thirdeye.platforms.cursor.cloud.cli_helpers import enable_cloud_watch
from thirdeye.platforms.cursor.cloud.service import (
    cloud_watch_service_status,
    install_cloud_watch_service,
)
from thirdeye.platforms.opencode.install import INSTALL_NOTE as OPENCODE_INSTALL_NOTE
from thirdeye.platforms.pi.install import INSTALL_NOTE as PI_INSTALL_NOTE

_PLATFORM_LABELS = {
    "claude": "Claude Code",
    "codex": "Codex",
    "cursor": "Cursor",
    "copilot": "Copilot",
    "antigravity": "Antigravity",
    "grok": "Grok Build",
    "opencode": "OpenCode",
    "pi": "Pi",
}

_SKILL_TARGET_LABELS = {
    skill.CLAUDE_TARGET: "Claude Code",
    skill.CODEX_TARGET: "Codex",
    skill.GROK_TARGET: "Grok Build",
    skill.DEFAULT_TARGET: "shared agent skills",
}


def _skill_target_label(target: Path) -> str:
    if target in _SKILL_TARGET_LABELS:
        return _SKILL_TARGET_LABELS[target]
    if target == skill.antigravity_target():
        return "Antigravity plugin"
    return str(target)


def _install_tracing(platform_name: str, platform: Platform | None = None) -> bool:
    platform = platform or add_commands._resolve_platform(platform_name)
    if platform_name == "codex":
        incumbent = cast(CodexPlatform, platform).notify_conflict()
        if incumbent:
            click.echo(f"  Codex notify is already used by {incumbent!r}.")
            click.echo(
                "  Codex supports one notify program; replacing it may disable "
                "features that depend on the current notifier."
            )
            if not prompts.confirm(
                "Replace the existing Codex notifier and install thirdeye?",
                default=False,
            ):
                click.echo("  Skipped Codex tracing; existing notifier was not changed")
                return False
            platform = add_commands._resolve_platform(platform_name, force=True)
    platform.install()
    click.echo(f"  Installed tracing for {platform.display_name}")
    if isinstance(platform, AntigravityPlatform) and platform.is_disabled_in_config():
        click.echo(
            "  Note: the thirdeye plugin is currently disabled in Antigravity config. "
            "Re-enable it in Antigravity Settings -> Plugins or with "
            "`agy plugin enable thirdeye`."
        )
    if platform_name == "opencode":
        click.echo(f"  {OPENCODE_INSTALL_NOTE}")
    if platform_name == "pi":
        click.echo(f"  {PI_INSTALL_NOTE}")
    return True


def _skill_targets(platforms: list[str]) -> list[Path]:
    targets: list[Path] = []
    if "claude" in platforms:
        targets.append(skill.CLAUDE_TARGET)
    if "codex" in platforms:
        targets.append(skill.CODEX_TARGET)
    if "antigravity" in platforms:
        targets.append(skill.antigravity_target())
    if "grok" in platforms:
        targets.append(skill.GROK_TARGET)
    if {"cursor", "opencode", "pi"} & set(platforms) or not targets:
        targets.append(skill.DEFAULT_TARGET)
    return targets


def _install_new_skills(platforms: list[str]) -> str:
    names = skill._list_bundled_skills()
    if not names:
        raise click.ClickException("no bundled skills found")

    missing_by_key: dict[str, tuple[Path, list[str]]] = {}
    conflicts: list[Path] = []
    for target in _skill_targets(platforms):
        missing: list[str] = []
        for name in names:
            state = skill._install_state(name, target / name)
            if state == "missing":
                missing.append(name)
            elif state == "conflict":
                conflicts.append(target / name)
        if missing:
            missing_by_key[str(target)] = (target, missing)
        elif not any((target / name) in conflicts for name in names):
            click.echo(f"  {_skill_target_label(target)}: already up to date")

    for path in conflicts:
        click.echo(f"  Skipping {path}: an existing non-thirdeye entry is in the way")

    if not missing_by_key:
        return "up to date" if not conflicts else "no new skills installed"

    choices = [
        Option(key, _skill_target_label(target), f"{len(missing)} new")
        for key, (target, missing) in missing_by_key.items()
    ]
    selected = prompts.checkbox(
        "Where would you like to install new skills?", choices, checked=missing_by_key
    )
    if not selected:
        click.echo("  Skipped new agent skills")
        return "skipped"

    installed = 0
    for key in selected:
        target, missing = missing_by_key[key]
        for name in missing:
            click.echo(f"  {skill._install_one(name, target / name, force=False)}")
            installed += 1
    return f"installed {installed} new"


def _configure_cloud_agents() -> str:
    config = Config.load()
    svc = cloud_watch_service_status(config)
    if svc.installed and svc.running:
        click.echo(f"  Cloud background watcher: already running ({svc.backend})")
        return f"already running ({svc.backend})"

    if svc.installed and not svc.running:
        click.echo(f"  Cloud background watcher is installed ({svc.backend}) but stopped")
        if not prompts.confirm("Start the Cloud background watcher?", default=True):
            return "installed (stopped)"
        try:
            if config.persisted_cursor_settings().api_key:
                started = install_cloud_watch_service(config)
            else:
                _, started = enable_cloud_watch(config, interactive=True)
        except (ValueError, ServiceError) as exc:
            raise click.ClickException(str(exc)) from exc
        click.echo(f"  Cloud background watcher started ({started.backend})")
        return f"enabled ({started.backend})"

    if not prompts.confirm(
        "Enable automatic background monitoring for Grok Build / Cursor Cloud Agents?",
        default=False,
    ):
        click.echo("  Skipped Cloud Agents monitoring")
        return "skipped"

    try:
        settings, installed = enable_cloud_watch(config, interactive=True)
    except (ValueError, ServiceError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo("  Saved Cloud API credentials (********)")
    if settings.admin_api_key:
        click.echo("  Saved Admin API key (********)")
    click.echo(f"  Cloud background watcher enabled ({installed.backend})")
    if installed.log_path:
        click.echo(f"  Watcher log: {installed.log_path}")
    return f"enabled ({installed.backend})"


def _start_claude_cloud_watcher(config: Config) -> str:
    owner = read_default_owner(config)
    token = config.persisted_logfire_settings().read_token
    try:
        if token:
            started = install_watch_service(config, owner=owner)
        else:
            token = prompts.secret("Logfire read token:", prompts.required).strip()
            started = claude_commands.enable_cloud_capture(config, token, owner=owner)
    except (ValueError, OSError, ServiceError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Claude Code cloud watcher started ({started.backend})")
    return f"enabled ({started.backend})"


def _offer_claude_cloud_hooks() -> None:
    """Offer the repository hooks when setup runs at the top of a git repository."""
    repo = Path.cwd()
    init_hint = (
        "  Run `thirdeye cloud add --claude` in each repository whose cloud sessions "
        "you want captured."
    )
    try:
        at_repo_root = (repo / ".git").exists()
        installed = at_repo_root and project_hooks_status(repo)["installed"]
    except (ProjectSettingsError, OSError):
        click.echo(init_hint)
        return
    if installed:
        click.echo("  This repository already has thirdeye's cloud hooks")
        return
    if not at_repo_root or not prompts.confirm(
        "Add thirdeye's hooks to this repository so its cloud sessions are captured?",
        default=False,
    ):
        click.echo(init_hint)
        return
    try:
        written = install_project_hooks(repo)
    except (ProjectSettingsError, OSError) as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(f"  Wrote {written['settings']} and {written['shim']}")
    click.echo()
    click.echo(cloud_commands.environment_notes(["claude"]))


def _configure_claude_cloud(configured: list[str]) -> str:
    if "claude" not in configured:
        return "skipped (Claude Code tracing is not set up)"
    click.echo("\nClaude Code cloud sessions")
    config = Config.load()
    svc = watch_service_status(config)
    if svc.installed and svc.running:
        click.echo(f"  Cloud session watcher: already running ({svc.backend})")
        return f"already running ({svc.backend})"

    if svc.installed:
        click.echo(f"  Cloud session watcher is installed ({svc.backend}) but stopped")
        if not prompts.confirm("Start the Claude Code cloud session watcher?", default=True):
            return "installed (stopped)"
        return _start_claude_cloud_watcher(config)

    if not prompts.confirm(
        "Copy Claude Code cloud sessions to this machine automatically (through Logfire)?",
        default=False,
    ):
        click.echo("  Skipped Claude Code cloud sessions")
        return "skipped"
    status = _start_claude_cloud_watcher(config)
    _offer_claude_cloud_hooks()
    return status


@click.command(help="Interactively configure tracing, agent skills, and live export.")
def setup() -> None:
    """Walk through the complete thirdeye setup flow."""
    click.echo("Set up thirdeye\n")
    click.echo("Agent tracing")

    platform_objects = {name: add_commands._resolve_platform(name) for name in _PLATFORM_LABELS}
    configured = [name for name, platform in platform_objects.items() if platform.is_installed()]
    for name in configured:
        click.echo(f"  {_PLATFORM_LABELS[name]}: already configured")

    available = [name for name in _PLATFORM_LABELS if name not in configured]
    if available:
        selected = prompts.checkbox(
            "Which agents would you like to trace?",
            [Option(name, _PLATFORM_LABELS[name]) for name in available],
        )
    else:
        selected = []
        click.echo("  All supported agents are already configured")

    newly_configured: list[str] = []
    for name in selected:
        if _install_tracing(name, platform_objects[name]):
            newly_configured.append(name)
    all_configured = configured + newly_configured

    click.echo("\nAgent skills")
    skills_status = _install_new_skills(all_configured)

    if logfire_cmd.is_available():
        click.echo("\nLive export\n")
        logfire_status, otel_status = configure_exports(_PLATFORM_LABELS)
    else:
        logfire_status = otel_status = "dependencies unavailable"

    click.echo("\nCloud Agents")
    cloud_status = _configure_cloud_agents()
    claude_cloud_status = _configure_claude_cloud(all_configured)

    click.echo("\nSetup complete.")
    if all_configured:
        labels = ", ".join(_PLATFORM_LABELS[name] for name in all_configured)
        click.echo(f"  Tracing: {labels}")
    else:
        click.echo("  Tracing: no platforms configured")
    click.echo(f"  Skills: {skills_status}")
    click.echo(f"  Logfire: {logfire_status}")
    click.echo(f"  OpenTelemetry: {otel_status}")
    click.echo(f"  Cloud Agents: {cloud_status}")
    click.echo(f"  Claude Code cloud sessions: {claude_cloud_status}")
