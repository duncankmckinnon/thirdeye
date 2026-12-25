"""Recognise Claude Code cloud sessions and decide when repo hooks stand down.

A repository can carry its own thirdeye hooks so cloud sessions are captured.
On a developer's machine those would fire alongside the user-level hooks, so
they skip themselves there.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from thirdeye.platforms.claude.install import ClaudePlatform
from thirdeye.platforms.claude.project_install import project_hook_scripts

REMOTE_ENV = "CLAUDE_CODE_REMOTE"
REMOTE_SESSION_ENV = "CLAUDE_CODE_REMOTE_SESSION_ID"
PROJECT_ENV = "THIRDEYE_CLAUDE_PROJECT"
OWNER_ENV = "THIRDEYE_CLOUD_OWNER"
PROJECT_DIR_ENV = "CLAUDE_PROJECT_DIR"
CLOUD_TAG = "cloud"

_TRUTHY = frozenset({"1", "true", "yes"})


def is_cloud(env: Mapping[str, str] | None = None) -> bool:
    env = os.environ if env is None else env
    return env.get(REMOTE_ENV, "").lower() in _TRUTHY


def remote_session(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """The cloud session's id and web URL, or ``{}`` when there is no id."""
    env = os.environ if env is None else env
    session_id = env.get(REMOTE_SESSION_ENV)
    if not session_id:
        return {}
    web_id = session_id
    if web_id.startswith("cse_"):
        web_id = "session_" + web_id.removeprefix("cse_")
    return {"remote_session_id": session_id, "remote_url": f"https://claude.ai/code/{web_id}"}


def should_skip_project_hook(
    script: str, env: Mapping[str, str] | None = None, *, user_settings: Path | None = None
) -> bool:
    """True for a repo-scoped hook whose user-level counterpart runs on this machine.

    Decided per script, since a user-level install may predate some hook events.
    """
    env = os.environ if env is None else env
    if env.get(PROJECT_ENV) != "1" or is_cloud(env):
        return False
    return script in ClaudePlatform(user_settings).installed_scripts()


def should_skip_user_hook(script: str, env: Mapping[str, str] | None = None) -> bool:
    """True for a user-level hook in a cloud VM whose repository runs the same hook.

    A VM can have user-level hooks from the environment's setup script as well
    as the repository's. The repository's are the ones Claude Code is documented
    to run there, so they record and the user-level one stands down.
    """
    env = os.environ if env is None else env
    project_dir = env.get(PROJECT_DIR_ENV)
    if env.get(PROJECT_ENV) == "1" or not is_cloud(env) or not project_dir:
        return False
    return script in project_hook_scripts(Path(project_dir))


def should_stand_down(script: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether another thirdeye hook records this event, so this one must not."""
    return should_skip_project_hook(script, env) or should_skip_user_hook(script, env)
