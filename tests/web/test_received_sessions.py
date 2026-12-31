"""Received (OTLP) sessions, whose platform is the sender's name, in the existing UI."""

from __future__ import annotations

import re
import shutil

import pytest

from thirdeye.config import Config
from thirdeye.platforms.otlp.spanlog import append_spans
from thirdeye.platforms.otlp.sync import sync_trace
from thirdeye.store import Store

from ..platforms.otlp.conftest import TRACE, genai_trace

_BUILTINS = ("claude", "codex", "cursor", "copilot", "antigravity", "grok", "opencode", "pi")


@pytest.fixture()
def received(web_config: Config) -> None:
    # Ends now, so it falls inside the list's and usage page's default time windows.
    append_spans(web_config.root, genai_trace(now=True), received_ms=1)
    sync_trace(web_config, TRACE, export="none")


def test_received_session_is_listed_on_the_index(client, received):
    html = client.get("/").text
    assert 'href="/sessions/conv-1"' in html
    assert "<td>my-sdk-agent</td>" in html


def test_received_session_page_renders_all_event_types(client, received):
    page = client.get("/sessions/conv-1")
    assert page.status_code == 200
    assert "(my-sdk-agent)" in page.text

    tree = client.get("/sessions/conv-1/tree")
    assert tree.status_code == 200
    for event_type in (
        "user_message",
        "assistant_step",
        "tool_result",
        "span",
        "assistant_message",
    ):
        assert f'class="evt evt-{event_type}"' in tree.text
        assert f'<span class="type">{event_type}</span>' in tree.text


def test_span_row_shows_its_name_and_duration(client, received):
    tree = client.get("/sessions/conv-1/tree").text
    assert '<span class="hint">GET /x · 100 ms</span>' in tree


def test_failed_span_row_shows_its_error(client, web_config):
    with Store(web_config).open_session("s1", platform="my-sdk-agent", cwd="") as writer:
        writer.append("span", {"name": "db <query>", "duration_ms": 7, "error": "timed out"})
    tree = client.get("/sessions/s1/tree").text
    assert '<span class="hint">db &lt;query&gt; · 7 ms · error: timed out</span>' in tree


def test_span_rows_are_muted(client):
    assert ".evt-span" in client.get("/static/events.css").text


def test_received_session_is_found_by_search(client, received):
    html = client.get("/search?q=build").text
    assert 'href="/sessions/conv-1"' in html
    assert "my-sdk-agent" in html


def test_usage_filter_lists_received_platform(client, received):
    html = client.get("/usage").text
    for platform in ("my-sdk-agent", *_BUILTINS):
        assert f'<option value="{platform}"' in html


def test_usage_filter_without_a_traces_directory(client, web_config):
    shutil.rmtree(web_config.traces_dir)
    page = client.get("/usage")
    assert page.status_code == 200
    for platform in _BUILTINS:
        assert f'<option value="{platform}"' in page.text


def test_usage_page_counts_received_tokens(client, received):
    html = client.get("/usage?platform=my-sdk-agent").text
    assert re.search(r'<option value="my-sdk-agent"\s+selected>', html)
    assert re.search(r'input tokens</div>\s*<div class="aggregate-value">30</div>', html)
