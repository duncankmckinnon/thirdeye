"""Subagent parent-child correlation for Antigravity ``invoke_subagent`` and ``swarm``."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, TypedDict

from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.antigravity.constants import PLATFORM_NAME
from thirdeye.platforms.antigravity.transcript import (
    find_step_by_index,
    parse_generic_step_content,
    resolve_transcript_path,
)

SUBAGENT_TOOL_NAMES = frozenset({"invoke_subagent", "swarm"})
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)


class ParentLink(TypedDict):
    parent_session_id: str
    parent_tool_call_id: str
    subagent_role: str
    subagent_type: str


def parent_link_path(sd: Path) -> Path:
    return sd / "antigravity-parent.json"


def read_parent_link(sd: Path) -> ParentLink | None:
    path = parent_link_path(sd)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    parent_sid = data.get("parent_session_id")
    tool_id = data.get("parent_tool_call_id")
    if (
        not isinstance(parent_sid, str)
        or not parent_sid
        or not isinstance(tool_id, str)
        or not tool_id
    ):
        return None
    return {
        "parent_session_id": parent_sid,
        "parent_tool_call_id": tool_id,
        "subagent_role": str(data.get("subagent_role") or ""),
        "subagent_type": str(data.get("subagent_type") or ""),
    }


def write_parent_link(sd: Path, link: ParentLink) -> None:
    path = parent_link_path(sd)
    if path.is_file():
        return
    sd.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(link), encoding="utf-8", newline="\n")


def _is_safe_session_id(value: str) -> bool:
    return bool(value) and value not in {".", ".."} and "/" not in value and "\\" not in value


def extract_child_conversation_ids(
    result_body: object, *, exclude_session_id: str = ""
) -> list[str]:
    """Extract unique child conversation UUIDs returned by ``invoke_subagent`` / ``swarm``."""
    if not isinstance(result_body, str) or not result_body:
        return []
    seen: list[str] = []
    for match in _UUID_RE.findall(result_body):
        cid = match.lower()
        if cid == exclude_session_id.lower() or cid in seen:
            continue
        seen.append(cid)
    return seen


def sibling_transcript_path(
    parent_transcript_path: str | None, child_session_id: str
) -> Path | None:
    """Resolve ``<brain_dir>/<child_id>/.system_generated/logs/transcript[_full].jsonl``."""
    if not parent_transcript_path or not _is_safe_session_id(child_session_id):
        return None
    resolved, _ = resolve_transcript_path(parent_transcript_path)
    base = resolved if resolved is not None else Path(parent_transcript_path)
    # Expected layout: <brain_dir>/<parent_id>/.system_generated/logs/transcript*.jsonl
    if base.parent.name != "logs" or base.parent.parent.name != ".system_generated":
        return None
    brain_dir = base.parent.parent.parent.parent
    child_logs = brain_dir / child_session_id / ".system_generated" / "logs"
    full = child_logs / "transcript_full.jsonl"
    if full.is_file():
        return full
    compact = child_logs / "transcript.jsonl"
    if compact.is_file():
        return compact
    return None


def record_parent_links_for_tool(
    *,
    config: Config,
    parent_session_id: str,
    parent_transcript_path: str | None,
    tool_name: str,
    tool_use_id: str,
    tool_input: dict[str, Any],
    step_idx: int | None,
    transcript_offset: int = 0,
    transcript_source: str | None = None,
) -> list[str]:
    """Persist ``antigravity-parent.json`` in each spawned subagent's session directory."""
    if tool_name not in SUBAGENT_TOOL_NAMES or not tool_use_id or step_idx is None:
        return []
    step = find_step_by_index(
        parent_transcript_path,
        step_idx,
        offset=transcript_offset,
        source_name=transcript_source,
    )
    if step is None:
        return []
    _, _, body = parse_generic_step_content(step.get("content"))
    child_ids = extract_child_conversation_ids(body, exclude_session_id=parent_session_id)
    if not child_ids:
        return []

    subagent_role = str(tool_input.get("Role") or tool_input.get("name") or "")
    subagent_type = str(tool_input.get("TypeName") or ("swarm" if tool_name == "swarm" else ""))
    link: ParentLink = {
        "parent_session_id": parent_session_id,
        "parent_tool_call_id": tool_use_id,
        "subagent_role": subagent_role,
        "subagent_type": subagent_type,
    }
    for cid in child_ids:
        try:
            write_parent_link(session_dir(config.root, PLATFORM_NAME, cid), link)
        except OSError:
            continue
    return child_ids


def child_already_handled(
    *,
    thirdeye_home: Path,
    parent_session_dir: Path,
    child_session_id: str,
) -> bool:
    """True if the child session has active hooks or already exported spans."""
    child_sd = session_dir(thirdeye_home, PLATFORM_NAME, child_session_id)
    if (child_sd / "antigravity-open-turn.json").is_file():
        return True
    child_claims = child_sd / "otel-turns-sent"
    if child_claims.is_dir() and any(child_claims.iterdir()):
        return True
    parent_claims = parent_session_dir / "otel-turns-sent"
    if parent_claims.is_dir():
        prefix = f"subagent:{child_session_id}:"
        for claim in parent_claims.iterdir():
            if claim.name.startswith(prefix):
                return True
    return False
