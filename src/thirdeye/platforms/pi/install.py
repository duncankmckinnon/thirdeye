"""Install the thirdeye extension into Pi's global extensions directory."""

from __future__ import annotations

from pathlib import Path

from thirdeye.platforms.pi.constants import (
    DISPLAY_NAME,
    HOOK_BIN_NAME,
    PLATFORM_NAME,
    default_extension_file,
)
from thirdeye.platforms.plugin_file import PluginFilePlatform, render

# Shown after installing, by both `thirdeye add` and `thirdeye setup`.
INSTALL_NOTE = (
    "Restart Pi, or run /reload in it, to start capturing. "
    "Run `thirdeye pi sync` to import the sessions you already have."
)

_MARKER = "// thirdeye-pi-extension"

# It contains no capture logic. Every handler swallows its own errors, because
# an exception here would surface inside the user's agent.
_EXTENSION_SOURCE = (
    _MARKER
    + r"""
// Written by `thirdeye add --pi`; remove it with `thirdeye remove --pi`.
// Tells thirdeye when a session moves. thirdeye then reads Pi's session file.
import { spawn } from "node:child_process"

const HOOK = __THIRDEYE_HOOK__

function notify(ctx, idle) {
  try {
    // Undefined for sessions Pi does not save (--no-session).
    const file = ctx.sessionManager.getSessionFile()
    if (!file) return
    // An argument, not stdin: Pi may exit before a pipe is drained.
    const child = spawn(HOOK, [JSON.stringify({ file, idle, at: Date.now() })], {
      detached: true,
      stdio: "ignore",
      windowsHide: true,
    })
    child.on("error", () => {})
    child.unref()
  } catch {}
}

export default function (pi) {
  pi.on("turn_end", (_event, ctx) => notify(ctx, false))
  pi.on("agent_settled", (_event, ctx) => notify(ctx, true))
  pi.on("session_compact", (_event, ctx) => notify(ctx, false))
  // Also closes the last turn on versions before 0.80.4, which never settle.
  pi.on("session_shutdown", (_event, ctx) => notify(ctx, true))
}
"""
)


def extension_source(command: str) -> str:
    return render(_EXTENSION_SOURCE, command)


class PiPlatform(PluginFilePlatform):
    name = PLATFORM_NAME
    display_name = DISPLAY_NAME
    marker = _MARKER
    source = _EXTENSION_SOURCE
    hook_bin = HOOK_BIN_NAME

    def __init__(self, extension_file: Path | None = None) -> None:
        super().__init__(extension_file if extension_file is not None else default_extension_file())
