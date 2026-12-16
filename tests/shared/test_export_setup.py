from __future__ import annotations

from collections.abc import Iterator

import click
import pytest
from click.testing import CliRunner, Result

from tests.shared.otlp_collector import Collector, running_collector
from thirdeye.commands.export_setup import configure_exports
from thirdeye.config import Config, LogfireSettings, OtelSettings

AGENTS = {"claude": "Claude Code", "codex": "Codex CLI", "pi": "Pi"}


@pytest.fixture
def collector() -> Iterator[Collector]:
    with running_collector() as running:
        yield running


def _walk(*answers: str) -> Result:
    @click.command()
    def command() -> None:
        click.echo(f"STATUS {configure_exports(AGENTS)}")

    result = CliRunner().invoke(command, input="".join(f"{answer}\n" for answer in answers))
    assert result.exit_code == 0, result.output
    return result


def _save(*endpoints: OtelSettings) -> None:
    Config.load().write_otel_endpoints(endpoints)


# Answers that accept every default after the connection questions:
# all agents, full content, no attributes.
DEFAULTS = ("", "", "")


def test_default_changes_nothing():
    result = _walk("")
    assert "4. Nowhere (keep them on this machine only)" in result.output
    assert "Selected option [1/2/3/4] (4):" in result.output
    assert "STATUS ('skipped', 'skipped')" in result.output
    assert not Config.load().config_file.exists()


def test_invalid_choice_asks_again():
    assert "Please select one of the available options" in _walk("9", "x", "4").output


def test_accepting_defaults_sets_up_a_tested_endpoint(collector: Collector):
    result = _walk("2", collector.url, "", *DEFAULTS, "n")
    assert "Successfully connected!" in result.output
    assert "Your OpenTelemetry settings are stored in" in result.output
    assert "STATUS ('skipped', 'enabled (default)')" in result.output
    assert collector.names == ["thirdeye connection test"]
    assert Config.load().otel == (OtelSettings(enabled=True, endpoint=collector.url),)


def test_every_option_can_be_chosen_and_secrets_stay_hidden(collector: Collector):
    result = _walk(
        *("2", collector.url, "3"),
        *("bad name", "x-api-key", "s3cret-one", "y", "x-team", "s3cret-two", "n"),
        *("7", "1,3", "2"),
        *("y", "novalue", "env=dev", "", "n"),
    )
    assert "s3cret" not in result.output
    assert "Invalid selection: 7" in result.output
    (saved,) = Config.load().otel
    assert saved.headers == (("x-api-key", "s3cret-one"), ("x-team", "s3cret-two"))
    assert saved.platforms == ("claude", "pi")
    assert saved.content == "metadata"
    assert saved.resource_attributes == (("env", "dev"),)
    assert collector.requests[0]["headers"]["x-api-key"] == "s3cret-one"
    assert collector.spans[0]["resource"]["env"] == "dev"


def test_bearer_token(collector: Collector):
    _walk("2", collector.url, "2", "tok", *DEFAULTS, "n")
    assert collector.requests[0]["headers"]["Authorization"] == "Bearer tok"


def test_bad_url_is_explained_and_asked_again(collector: Collector):
    result = _walk("2", "localhost:4318", collector.url, "", *DEFAULTS, "n")
    assert "must start with http:// or https://" in result.output


def test_all_agents_by_number_also_covers_future_ones(collector: Collector):
    _walk("2", collector.url, "", "1,2,3", "", "", "n")
    assert Config.load().otel[0].platforms == ()


class TestFailedConnection:
    def test_fixing_the_header_and_trying_again(self, collector: Collector):
        collector.replies = [(401, {}, b"")]
        result = _walk(
            *("2", collector.url, "2", "wrong", *DEFAULTS),
            *("1", "", "2", "right", "n"),
        )
        assert "That didn't work: " in result.output and "HTTP 401" in result.output
        assert Config.load().otel[0].headers == (("Authorization", "Bearer right"),)

    def test_saving_anyway(self):
        _walk("2", "http://127.0.0.1:1", "", *DEFAULTS, "2", "n")
        assert Config.load().exports("claude")

    def test_skipping_saves_nothing(self):
        result = _walk("2", "http://127.0.0.1:1", "", *DEFAULTS, "3", "n")
        assert "STATUS ('skipped', 'skipped')" in result.output
        assert Config.load().otel == ()


class TestSavedEndpoints:
    def _default(self, collector: Collector) -> OtelSettings:
        return OtelSettings(
            enabled=False,
            endpoint=collector.url,
            headers=(("k", "hidden-value"),),
            platforms=("pi",),
            content="metadata",
            resource_attributes=(("a", "b"),),
        )

    def test_menu_says_no_changes_and_default_keeps_everything(self, collector: Collector):
        _save(self._default(collector))
        result = _walk("")
        assert "4. No changes" in result.output
        assert "Already set up: default (" in result.output
        assert Config.load().otel == (self._default(collector),)

    def test_pressing_enter_keeps_each_saved_option(self, collector: Collector):
        _save(self._default(collector))
        result = _walk("2", "1", "", "", *DEFAULTS, "n")
        assert "hidden-value" not in result.output
        assert "Keep the current headers (k)" in result.output
        (saved,) = Config.load().otel
        assert saved == OtelSettings(**{**vars(self._default(collector)), "enabled": True})

    def test_new_url_does_not_offer_the_old_headers(self, collector: Collector):
        _save(OtelSettings(endpoint="https://old.example", headers=(("k", "v"),)))
        result = _walk("2", "1", collector.url, "", *DEFAULTS, "n")
        assert "Keep the current headers" not in result.output
        assert "k" not in collector.requests[0]["headers"]

    def test_adding_a_second_endpoint_keeps_the_first(self, collector: Collector):
        first = self._default(collector)
        _save(first)
        result = _walk(
            *("2", "2", "default", "Bad Name", "team", collector.url, "", *DEFAULTS, "n")
        )
        assert "'default' is already used" in result.output
        assert [each.name for each in Config.load().otel] == ["default", "team"]
        assert Config.load().otel[0] == first


def test_both_runs_logfire_then_the_endpoint(collector: Collector, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("thirdeye.commands.logfire_cmd.mint_write_token", lambda: "lf-secret")
    result = _walk("3", collector.url, "", *DEFAULTS, "n")
    assert "lf-secret" not in result.output
    assert "STATUS ('enabled', 'enabled (default)')" in result.output
    assert Config.load().export_destinations("claude") == ("logfire", "otel:default")


def test_choosing_an_endpoint_leaves_logfire_alone(collector: Collector):
    Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="lf"))
    result = _walk("2", collector.url, "", *DEFAULTS, "n")
    assert "STATUS ('already configured', 'enabled (default)')" in result.output
    assert Config.load().logfire == LogfireSettings(enabled=True, token="lf")
