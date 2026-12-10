"""Hermetic tests for VS Code Copilot Chat OTel settings and JSONL ingestion."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from click.testing import CliRunner

from thirdeye.cli import main
from thirdeye.config import Config
from thirdeye.paths import session_dir
from thirdeye.platforms.copilot.otel_ingest import (
    ingest_vscode_otel_file,
    read_otel_jsonl_lines,
)
from thirdeye.platforms.copilot.vscode import (
    VSCODE_OTEL_CAPTURE_CONTENT_KEY,
    VSCODE_OTEL_ENABLED_KEY,
    VSCODE_OTEL_EXPORTER_TYPE_KEY,
    VSCODE_OTEL_OUTFILE_KEY,
    install_vscode_otel,
    parse_jsonc_object,
    uninstall_vscode_otel,
    vscode_otel_status,
)
from thirdeye.tags import TagStore
from thirdeye.usage.store import UsageStore


def test_parse_jsonc_preserves_strings_and_strips_comments() -> None:
    raw = """
    // top comment
    {
      /* block
         comment */
      "editor.fontSize": 14,
      "http.proxy": "https://example.com:8080/a/*b*/c",
      "list": [1, 2,],
    }
    """
    parsed = parse_jsonc_object(raw)
    assert parsed == {
        "editor.fontSize": 14,
        "http.proxy": "https://example.com:8080/a/*b*/c",
        "list": [1, 2],
    }


def test_vscode_install_uninstall_and_status_preserve_unrelated_settings(
    tmp_path: Path,
) -> None:
    config = Config.load()
    settings = tmp_path / "Code" / "User" / "settings.json"
    settings.parent.mkdir(parents=True)
    settings.write_text(
        '// existing config\n{"editor.tabSize": 4, "workbench.colorTheme": "Default Dark",}\n',
        encoding="utf-8",
    )
    outfile = tmp_path / "telemetry" / "copilot.jsonl"

    res = install_vscode_otel(config, settings_path=settings, outfile=outfile)
    assert res["installed"] is True

    written = parse_jsonc_object(settings.read_text(encoding="utf-8"))
    assert written["editor.tabSize"] == 4
    assert written["workbench.colorTheme"] == "Default Dark"
    assert written[VSCODE_OTEL_ENABLED_KEY] is True
    assert written[VSCODE_OTEL_EXPORTER_TYPE_KEY] == "file"
    assert written[VSCODE_OTEL_OUTFILE_KEY] == str(outfile)
    assert written[VSCODE_OTEL_CAPTURE_CONTENT_KEY] is True

    status = vscode_otel_status(config, settings_path=settings)
    assert status["installed"] is True
    assert status["outfile"] == str(outfile)

    uninstalled = uninstall_vscode_otel(config, settings_path=settings)
    assert uninstalled["installed"] is False
    after = parse_jsonc_object(settings.read_text(encoding="utf-8"))
    assert after == {"editor.tabSize": 4, "workbench.colorTheme": "Default Dark"}
    assert vscode_otel_status(config, settings_path=settings)["installed"] is False


def test_read_otel_jsonl_lines_handles_partial_writes_and_truncation(tmp_path: Path) -> None:
    outfile = tmp_path / "otel.jsonl"
    outfile.write_bytes(b'{"a": 1}\n{"b": ')

    items, offset, fid = read_otel_jsonl_lines(outfile)
    assert items == [{"a": 1}]
    assert offset == len(b'{"a": 1}\n')
    assert fid is not None

    with open(outfile, "ab") as handle:
        handle.write(b"2}\n")

    more, offset2, fid2 = read_otel_jsonl_lines(outfile, offset=offset, file_id=fid)
    assert more == [{"b": 2}]
    assert offset2 > offset

    # Truncating file resets offset cleanly.
    outfile.write_bytes(b'{"c": 3}\n')
    reset_items, reset_offset, _ = read_otel_jsonl_lines(outfile, offset=offset2, file_id=fid2)
    assert reset_items == [{"c": 3}]
    assert reset_offset == len(b'{"c": 3}\n')


def test_ingest_vscode_otel_file_otlp_and_flat_dedup(tmp_path: Path, monkeypatch) -> None:
    exported: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "thirdeye.platforms.copilot.otel_ingest.otel_export.export_turn",
        lambda _cfg, _sdir, sid, platform, cwd, turn: exported.append(
            {"sid": sid, "platform": platform, "cwd": cwd, "turn": turn}
        ),
    )

    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "pylf_v1_test_token")
    config = Config.load()
    outfile = tmp_path / "copilot-vscode.jsonl"

    otlp_line = {
        "resourceSpans": [
            {
                "resource": {
                    "attributes": [
                        {
                            "key": "copilot.workspace_folder",
                            "value": {"stringValue": str(tmp_path)},
                        },
                    ]
                },
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "trace-1",
                                "spanId": "agent-1",
                                "name": "invoke_agent",
                                "startTimeUnixNano": "1789060100000000000",
                                "endTimeUnixNano": "1789060105000000000",
                                "attributes": [
                                    {
                                        "key": "gen_ai.conversation.id",
                                        "value": {"stringValue": "conv:abc/123"},
                                    },
                                    {
                                        "key": "gen_ai.operation.name",
                                        "value": {"stringValue": "invoke_agent"},
                                    },
                                    {
                                        "key": "gen_ai.request.model",
                                        "value": {"stringValue": "gpt-4o"},
                                    },
                                ],
                                "events": [
                                    {
                                        "name": "gen_ai.user.message",
                                        "attributes": [
                                            {"key": "content", "value": {"stringValue": "Say hi"}}
                                        ],
                                    }
                                ],
                            },
                            {
                                "traceId": "trace-1",
                                "spanId": "chat-1",
                                "parentSpanId": "agent-1",
                                "name": "chat gpt-4o",
                                "startTimeUnixNano": "1789060101000000000",
                                "endTimeUnixNano": "1789060104000000000",
                                "attributes": [
                                    {
                                        "key": "gen_ai.conversation.id",
                                        "value": {"stringValue": "conv:abc/123"},
                                    },
                                    {
                                        "key": "gen_ai.operation.name",
                                        "value": {"stringValue": "chat"},
                                    },
                                    {
                                        "key": "gen_ai.provider.name",
                                        "value": {"stringValue": "openai"},
                                    },
                                    {
                                        "key": "gen_ai.response.model",
                                        "value": {"stringValue": "gpt-4o"},
                                    },
                                    {
                                        "key": "gen_ai.usage.input_tokens",
                                        "value": {"intValue": "120"},
                                    },
                                    {
                                        "key": "gen_ai.usage.output_tokens",
                                        "value": {"intValue": "45"},
                                    },
                                ],
                                "events": [
                                    {
                                        "name": "gen_ai.assistant.message",
                                        "attributes": [
                                            {"key": "content", "value": {"stringValue": "Hello!"}}
                                        ],
                                    }
                                ],
                            },
                            {
                                "traceId": "trace-1",
                                "spanId": "tool-1",
                                "parentSpanId": "chat-1",
                                "name": "execute_tool read_file",
                                "startTimeUnixNano": "1789060102000000000",
                                "endTimeUnixNano": "1789060103000000000",
                                "attributes": [
                                    {
                                        "key": "gen_ai.conversation.id",
                                        "value": {"stringValue": "conv:abc/123"},
                                    },
                                    {
                                        "key": "gen_ai.operation.name",
                                        "value": {"stringValue": "execute_tool"},
                                    },
                                    {
                                        "key": "gen_ai.tool.name",
                                        "value": {"stringValue": "read_file"},
                                    },
                                    {
                                        "key": "gen_ai.tool.call.id",
                                        "value": {"stringValue": "call-t1"},
                                    },
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }
    flat_line = {
        "traceId": "trace-2",
        "spanId": "chat-2",
        "name": "chat claude-sonnet-4",
        "startTime": "2026-09-10T18:00:00.000Z",
        "endTime": "2026-09-10T18:00:02.000Z",
        "attributes": {
            "gen_ai.conversation.id": "conv:abc/123",
            "gen_ai.operation.name": "chat",
            "gen_ai.response.model": "claude-sonnet-4",
            "gen_ai.usage.input_tokens": 50,
            "gen_ai.usage.output_tokens": 10,
        },
        "status": {"code": 2, "message": "rate limited"},
    }
    outfile.write_text(
        json.dumps(otlp_line) + "\n" + json.dumps(flat_line) + "\n", encoding="utf-8"
    )

    summary = ingest_vscode_otel_file(config, outfile, export=True)
    assert summary["spans_read"] == 4
    assert summary["turns_exported"] == 2
    assert summary["usage_rows"] == 2
    assert summary["sessions"] == ["vscode-conv_abc_123"]
    assert ":" not in summary["sessions"][0]

    sdir = session_dir(config.root, "copilot", "vscode-conv_abc_123")
    assert "vscode" in TagStore(sdir).unique_tags()
    rows = list(UsageStore(sdir).iter_rows())
    assert len(rows) == 2
    assert exported[0]["turn"]["input_message"] == "Say hi"
    assert exported[0]["turn"]["output_message"] == "Hello!"
    assert exported[0]["turn"]["llm_calls"][0]["tool_calls"][0]["name"] == "read_file"
    assert exported[1]["turn"]["status"] == "errored"

    # Second ingest of unchanged file is a no-op and does not duplicate tags/rows/exports.
    repeat = ingest_vscode_otel_file(config, outfile, export=True)
    assert repeat["spans_read"] == 0
    assert repeat["turns_exported"] == 0
    assert len(list(UsageStore(sdir).iter_rows())) == 2


def test_cli_copilot_vscode_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    settings = tmp_path / "settings.json"
    outfile = tmp_path / "otel.jsonl"
    outfile.write_text(
        json.dumps(
            {
                "traceId": "cli-t1",
                "spanId": "cli-s1",
                "name": "chat",
                "startTime": "2026-09-10T18:10:00.000Z",
                "endTime": "2026-09-10T18:10:01.000Z",
                "attributes": {
                    "gen_ai.conversation.id": "cli-conv",
                    "gen_ai.operation.name": "chat",
                    "gen_ai.request.model": "gpt-4o",
                    "gen_ai.usage.input_tokens": 10,
                    "gen_ai.usage.output_tokens": 5,
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )

    install_res = runner.invoke(
        main,
        [
            "copilot",
            "vscode",
            "install",
            "--settings-path",
            str(settings),
            "--outfile",
            str(outfile),
            "--json",
        ],
    )
    assert install_res.exit_code == 0, install_res.output
    assert json.loads(install_res.output)["installed"] is True

    sync_res = runner.invoke(
        main,
        ["copilot", "vscode", "sync", "--outfile", str(outfile), "--no-export", "--json"],
    )
    assert sync_res.exit_code == 0, sync_res.output
    assert json.loads(sync_res.output)["spans_read"] == 1

    status_res = runner.invoke(
        main,
        ["copilot", "vscode", "status", "--settings-path", str(settings), "--json"],
    )
    assert status_res.exit_code == 0, status_res.output
    assert json.loads(status_res.output)["installed"] is True

    remove_res = runner.invoke(
        main,
        ["copilot", "vscode", "remove", "--settings-path", str(settings), "--json"],
    )
    assert remove_res.exit_code == 0, remove_res.output
    assert json.loads(remove_res.output)["installed"] is False


def test_jsonc_preservation_variant_state_and_missing_outfile_status(tmp_path: Path) -> None:
    config = Config.load()
    code_settings = tmp_path / "Code" / "settings.json"
    insiders_settings = tmp_path / "Code-Insiders" / "settings.json"
    code_settings.parent.mkdir(parents=True)
    code_settings.write_text(
        '{\n  // Keep this comment\n  "editor.fontSize": 15 /* inline */\n}\n',
        encoding="utf-8",
    )
    code_out = tmp_path / "code.jsonl"
    insiders_out = tmp_path / "insiders.jsonl"

    install_vscode_otel(config, settings_path=code_settings, outfile=code_out, variant="Code")
    updated_text = code_settings.read_text(encoding="utf-8")
    assert "// Keep this comment" in updated_text
    assert "/* inline */" in updated_text
    assert parse_jsonc_object(updated_text)[VSCODE_OTEL_OUTFILE_KEY] == str(code_out)

    # Variant-scoped uninstall must not erase another variant's configured outfile.
    install_vscode_otel(
        config, settings_path=insiders_settings, outfile=insiders_out, variant="Code - Insiders"
    )
    uninstall_vscode_otel(config, settings_path=insiders_settings, variant="Code - Insiders")
    assert (
        vscode_otel_status(config, settings_path=code_settings, variant="Code")["installed"] is True
    )

    # Missing outfile key in settings.json must report installed=False even if enabled=True.
    incomplete_settings = tmp_path / "incomplete" / "settings.json"
    incomplete_settings.parent.mkdir(parents=True)
    incomplete_settings.write_text(
        json.dumps({VSCODE_OTEL_ENABLED_KEY: True, VSCODE_OTEL_EXPORTER_TYPE_KEY: "file"}),
        encoding="utf-8",
    )
    assert vscode_otel_status(config, settings_path=incomplete_settings)["installed"] is False


def test_multi_poll_trace_buffering_multi_chat_tool_parenting_and_logfire_disabled(
    tmp_path: Path, monkeypatch
) -> None:
    exported: list[dict[str, Any]] = []
    monkeypatch.setattr(
        "thirdeye.platforms.copilot.otel_ingest.otel_export.export_turn",
        lambda _cfg, _sdir, sid, platform, cwd, turn: exported.append(
            {"sid": sid, "platform": platform, "cwd": cwd, "turn": turn}
        ),
    )

    config = Config.load()
    outfile = tmp_path / "stream.jsonl"

    # Poll 1: child chat-1 + sibling tool-1 arrive before root agent-1 finishes.
    poll1 = [
        {
            "traceId": "tr-multi",
            "spanId": "chat-1",
            "parentSpanId": "agent-root",
            "name": "chat gpt-4o",
            "startTime": "2026-09-10T10:00:01.000Z",
            "endTime": "2026-09-10T10:00:02.000Z",
            "attributes": {
                "gen_ai.conversation.id": "multi-1",
                "gen_ai.operation.name": "chat",
                "gen_ai.response.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 20,
                "gen_ai.usage.output_tokens": 5,
            },
        },
        {
            "traceId": "tr-multi",
            "spanId": "tool-1",
            "parentSpanId": "agent-root",
            "name": "execute_tool grep",
            "startTime": "2026-09-10T10:00:02.100Z",
            "endTime": "2026-09-10T10:00:02.900Z",
            "attributes": {
                "gen_ai.conversation.id": "multi-1",
                "gen_ai.operation.name": "execute_tool",
                "gen_ai.tool.name": "grep",
            },
        },
    ]
    outfile.write_text("\n".join(json.dumps(x) for x in poll1) + "\n", encoding="utf-8")

    # Logfire disabled: turns_exported must stay 0 and unfinished trace stays buffered.
    res1 = ingest_vscode_otel_file(config, outfile, export=True, pending_idle_s=60.0)
    assert res1["spans_read"] == 2
    assert res1["pending_traces"] == 1
    assert res1["turns_exported"] == 0
    assert exported == []

    # Poll 2: second chat (OpenAI message shape) + root invoke_agent complete the trace.
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "pylf_v1_test_token")
    config_enabled = Config.load()
    poll2 = [
        {
            "traceId": "tr-multi",
            "spanId": "chat-2",
            "parentSpanId": "agent-root",
            "name": "chat gpt-4o",
            "startTime": "2026-09-10T10:00:03.000Z",
            "endTime": "2026-09-10T10:00:04.000Z",
            "attributes": {
                "gen_ai.conversation.id": "multi-1",
                "gen_ai.operation.name": "chat",
                "gen_ai.response.model": "gpt-4o",
                "gen_ai.usage.input_tokens": 30,
                "gen_ai.usage.output_tokens": 8,
                "gen_ai.output.messages": [{"role": "assistant", "content": "All done."}],
            },
        },
        {
            "traceId": "tr-multi",
            "spanId": "agent-root",
            "name": "invoke_agent",
            "startTime": "2026-09-10T10:00:00.000Z",
            "endTime": "2026-09-10T10:00:05.000Z",
            "attributes": {
                "gen_ai.conversation.id": "multi-1",
                "gen_ai.operation.name": "invoke_agent",
                "gen_ai.input.messages": [{"role": "user", "content": "Search repo"}],
            },
        },
    ]
    with open(outfile, "a", encoding="utf-8") as handle:
        for item in poll2:
            handle.write(json.dumps(item) + "\n")

    res2 = ingest_vscode_otel_file(config_enabled, outfile, export=True, pending_idle_s=60.0)
    assert res2["spans_read"] == 2
    assert res2["pending_traces"] == 0
    assert res2["turns_exported"] == 1
    assert len(exported) == 1

    turn = exported[0]["turn"]
    assert turn["input_message"] == "Search repo"
    assert turn["output_message"] == "All done."
    assert len(turn["llm_calls"]) == 2
    assert [c["call_id"] for c in turn["llm_calls"]] == ["chat-1", "chat-2"]
    assert [t["name"] for t in turn["llm_calls"][0]["tool_calls"]] == ["grep"]

    sdir = session_dir(config.root, "copilot", "vscode-multi-1")
    rows = sorted(UsageStore(sdir).iter_rows(), key=lambda r: r.seq)
    assert [r.call_id for r in rows] == ["chat-1", "chat-2"]
    assert rows[0].seq != rows[1].seq
