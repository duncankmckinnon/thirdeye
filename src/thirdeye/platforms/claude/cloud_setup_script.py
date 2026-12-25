"""The setup script for a Claude Code cloud environment.

A cloud environment runs its setup script once, before Claude Code starts, and
reuses the resulting filesystem for later sessions. This one installs thirdeye
where every user of the VM can run it and adds the user-level hooks, so a
session is captured without hooks committed to its repository.
"""

from __future__ import annotations

import shlex

DEFAULT_PACKAGE = "thrdi"

_TEMPLATE = """#!/bin/sh
# thirdeye: capture Claude Code cloud sessions in this environment.
# Paste into the environment's "Setup script". It never fails the session start.
set +e
PACKAGE={package}
export PATH="/usr/local/bin:$PATH"
if command -v uv >/dev/null 2>&1; then
    UV_TOOL_DIR=/opt/thirdeye/tools UV_TOOL_BIN_DIR=/usr/local/bin \\
        uv tool install --force "$PACKAGE"
else
    python3 -m venv /opt/thirdeye/venv \\
        && /opt/thirdeye/venv/bin/pip install "$PACKAGE" \\
        && ln -sf /opt/thirdeye/venv/bin/thirdeye* /usr/local/bin/
fi
if command -v thirdeye >/dev/null 2>&1; then
    thirdeye add --claude
else
    echo "thirdeye: install failed; cloud sessions will not be captured" >&2
fi
exit 0
"""


def render_setup_script(package: str = DEFAULT_PACKAGE) -> str:
    """Return the script, installing ``package`` (a pip requirement or URL)."""
    package = package.strip()
    if not package or any(ch in package for ch in "\r\n\0"):
        raise ValueError("the package must be a single non-empty line")
    return _TEMPLATE.format(package=shlex.quote(package))
