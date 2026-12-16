"""Install the thirdeye plugin into OpenCode's global plugin directory."""

from __future__ import annotations

from pathlib import Path

from thirdeye.platforms.opencode.constants import (
    DISPLAY_NAME,
    HOOK_BIN_NAME,
    PLATFORM_NAME,
    default_plugin_file,
)
from thirdeye.platforms.plugin_file import PluginFilePlatform, render

# Shown after installing, by both `thirdeye add` and `thirdeye setup`. OpenCode 1
# fetches its plugin SDK the first time it finds any plugin, and waits for it.
INSTALL_NOTE = (
    "Restart OpenCode to start capturing. OpenCode 1 may take about 30 seconds to start "
    "the first time, while it downloads its plugin support. "
    "Run `thirdeye opencode sync` to import the sessions you already have."
)

_MARKER = "// thirdeye-opencode-plugin"

# One file serves both major versions: OpenCode 1 calls `server`, OpenCode 2
# calls `setup`. It contains no capture logic. Every handler swallows its own
# errors, because an exception here would surface inside the user's agent.
_PLUGIN_SOURCE = (
    _MARKER
    + r"""
// Written by `thirdeye add --opencode`; remove it with `thirdeye remove --opencode`.
// Tells thirdeye when a session moves. thirdeye then reads OpenCode's database.
import { spawn } from "node:child_process"

const HOOK = __THIRDEYE_HOOK__

// Shared by every project OpenCode has open, since each loads its own copy of
// this plugin and they can all receive the same event.
const handled = (globalThis[Symbol.for("thirdeye.opencode.handled")] ??= new Set())

function notify(key, payload) {
  try {
    if (!payload.sessionID || handled.has(key)) return
    if (handled.size > 4096) handled.clear()
    handled.add(key)
    const child = spawn(HOOK, [], {
      detached: true,
      stdio: ["pipe", "ignore", "ignore"],
      windowsHide: true,
    })
    child.on("error", () => {})
    child.stdin.on("error", () => {})
    child.stdin.end(JSON.stringify({ ...payload, at: Date.now() }))
    child.unref()
  } catch {}
}

const V2_IDLE = new Set([
  "session.execution.succeeded",
  "session.execution.failed",
  "session.execution.interrupted",
])

export default {
  id: "thirdeye",

  // OpenCode 1
  async server() {
    return {
      event: async ({ event }) => {
        try {
          const data = event?.properties ?? {}
          if (event?.type === "session.idle") {
            notify(event.id ?? `idle:${data.sessionID}:${Date.now()}`, {
              api: 1,
              idle: true,
              sessionID: data.sessionID,
            })
          } else if (event?.type === "message.updated") {
            const info = data.info ?? {}
            if (info.role === "assistant" && info.time?.completed) {
              notify(`step:${info.id}`, { api: 1, sessionID: info.sessionID })
            }
          }
        } catch {}
      },
    }
  },

  // OpenCode 2. Late OpenCode 1 releases also call this, without `event`.
  setup(ctx) {
    if (typeof ctx?.event?.subscribe !== "function") return
    const controller = new AbortController()
    void (async () => {
      try {
        for await (const event of ctx.event.subscribe({ signal: controller.signal })) {
          if (event.type === "session.step.ended") {
            notify(event.id, { api: 2, sessionID: event.data?.sessionID })
          } else if (V2_IDLE.has(event.type)) {
            notify(event.id, { api: 2, idle: true, sessionID: event.data?.sessionID })
          }
        }
      } catch {}
    })()
    return () => controller.abort()
  },
}
"""
)


def plugin_source(command: str) -> str:
    return render(_PLUGIN_SOURCE, command)


class OpenCodePlatform(PluginFilePlatform):
    name = PLATFORM_NAME
    display_name = DISPLAY_NAME
    marker = _MARKER
    source = _PLUGIN_SOURCE
    hook_bin = HOOK_BIN_NAME

    def __init__(self, plugin_file: Path | None = None) -> None:
        super().__init__(plugin_file if plugin_file is not None else default_plugin_file())
