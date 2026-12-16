from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner, Result

from tests.shared.otlp_collector import running_collector
from thirdeye.cli import main
from thirdeye.config import Config, LogfireSettings, OtelSettings
from thirdeye.usage.errlog import log_capture_error

URL = "https://collector.example"


def _run(*args: str, **kwargs) -> Result:
    return CliRunner().invoke(main, ["otel", *args], **kwargs)


def _enable(*args: str, **kwargs) -> Result:
    result = _run("enable", *args, **kwargs)
    assert result.exit_code == 0, result.output
    return result


def test_enable_saves_everything_and_leaves_logfire_alone():
    Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="lf"))
    result = _enable(
        *("--endpoint", URL, "--header", "x-key=a=b", "--platform", "claude", "--platform", "pi"),
        *("--content", "metadata", "--attribute", "env=dev"),
    )
    assert f"{URL}/v1/traces" in result.output
    assert "a=b" not in result.output

    config = Config.load()
    assert config.otel == (
        OtelSettings(
            name="default",
            enabled=True,
            endpoint=URL,
            headers=(("x-key", "a=b"),),
            platforms=("claude", "pi"),
            content="metadata",
            resource_attributes=(("env", "dev"),),
        ),
    )
    assert config.export_destinations("claude") == ("logfire", "otel:default")
    assert config.export_destinations("codex") == ("logfire",)
    if sys.platform != "win32":
        assert config.config_file.stat().st_mode & 0o777 == 0o600


def test_later_enable_changes_only_what_is_given():
    _enable("--endpoint", URL, "--header", "k=v", "--platform", "pi")
    _run("disable")
    assert not Config.load().exports("pi")
    _enable("--platform", "all")
    (saved,) = Config.load().otel
    assert (saved.enabled, saved.platforms, saved.headers) == (True, (), (("k", "v"),))


def test_new_endpoint_never_gets_the_old_ones_headers():
    _enable("--endpoint", URL, "--header", "k=v")
    result = _enable("--endpoint", "https://other.example")
    assert "Dropped the saved headers" in result.output
    assert Config.load().otel[0].headers == ()


def test_header_value_can_be_typed_hidden():
    result = _enable("--endpoint", URL, "--header", "x-key", input="typed\n")
    assert "typed" not in result.output
    assert Config.load().otel[0].headers == (("x-key", "typed"),)


@pytest.mark.parametrize(
    "args",
    [
        (),
        ("--endpoint", "localhost:4318"),
        ("--endpoint", "https://user:pass@host"),
        ("--endpoint", "https://host:port"),
        ("--endpoint", URL, "--header", "=secret"),
        ("--endpoint", URL, "--header", "bad name=secret"),
        ("--endpoint", URL, "--header", "k=secret\nx: y"),
        ("--endpoint", URL, "--platform", "nope"),
        ("--endpoint", URL, "--name", "Not Valid"),
        ("--endpoint", URL, "--attribute", "novalue"),
    ],
)
def test_bad_input_saves_nothing(args: tuple[str, ...]):
    result = _run("enable", *args)
    assert result.exit_code != 0
    assert "secret" not in result.output and "pass" not in result.output.replace("password", "")
    assert not Config.load().otel


def test_plain_http_warns_unless_local():
    assert "unencrypted" in _enable("--endpoint", "http://collector.example").output
    assert "unencrypted" not in _enable("--endpoint", "http://localhost:4318").output


@pytest.mark.parametrize(
    ("endpoint", "expected"),
    [
        ("http://localhost:4318", "http://localhost:4318/v1/traces"),
        ("http://localhost:4318/", "http://localhost:4318/v1/traces"),
        ("https://h/api/public/otel", "https://h/api/public/otel/v1/traces"),
        ("https://h/v1/traces", "https://h/v1/traces"),
        ("https://h/otel?k=v", "https://h/otel/v1/traces?k=v"),
    ],
)
def test_traces_url(endpoint: str, expected: str):
    assert OtelSettings(endpoint=endpoint).traces_url == expected


def test_status_masks_headers_and_shows_the_last_failure_for_this_endpoint():
    _enable("--endpoint", f"{URL}?token=hidden", "--header", "x-key=hidden")
    home = Config.load().root
    log_capture_error(
        thirdeye_home=home, phase="p", error=RuntimeError(f"otel:other: {URL}/v1/traces bad")
    )
    log_capture_error(thirdeye_home=home, phase="p", error=RuntimeError("something unrelated"))
    log_capture_error(thirdeye_home=home, phase="p", message="no error attached")
    output = _run("status").output
    assert "hidden" not in output
    assert "x-key=********" in output
    assert "last failure" not in output

    log_capture_error(
        thirdeye_home=home,
        phase="p",
        error=RuntimeError(
            f"logfire: not flushed; otel:default: {URL}/v1/traces?... answered HTTP 401; "
            f"otel:other: {URL}/v1/traces?... answered HTTP 500"
        ),
    )
    output = _run("status").output
    assert "answered HTTP 401" in output
    assert "HTTP 500" not in output and "not flushed" not in output


def test_test_command_reports_acceptance_and_refusal():
    assert _run("test").exit_code != 0
    with running_collector() as collector:
        _enable("--endpoint", collector.url)
        assert "accepted a test span" in _run("test").output
        collector.replies = [(401, {}, b"")]
        refused = _run("test")
    assert refused.exit_code == 1
    assert "HTTP 401 Unauthorized" in refused.output


class TestNamedEndpoints:
    def _two(self) -> None:
        _enable("--endpoint", URL, "--header", "k=one")
        _enable("--name", "team", "--endpoint", "https://team.example", "--header", "k=two")

    def _state(self) -> dict[str, bool]:
        return {each.name: each.enabled for each in Config.load().otel}

    def test_endpoints_are_added_and_changed_independently(self):
        self._two()
        _enable("--name", "team", "--content", "metadata", "--platform", "claude")
        default, team = Config.load().otel
        assert (default.headers, default.content) == ((("k", "one"),), "full")
        assert (team.headers, team.content) == ((("k", "two"),), "metadata")
        assert Config.load().export_destinations("claude") == ("otel:default", "otel:team")
        assert Config.load().export_destinations("codex") == ("otel:default",)
        output = _run("status").output
        assert URL in output and "https://team.example" in output

    def test_disable_covers_everything_unless_named(self):
        self._two()
        _run("disable", "--name", "team")
        assert self._state() == {"default": True, "team": False}
        _run("disable")
        assert self._state() == {"default": False, "team": False}

    def test_remove_deletes_only_that_endpoint(self):
        self._two()
        assert _run("remove", "team").exit_code == 0
        assert self._state() == {"default": True}
        assert "team.example" not in Config.load().config_file.read_text()
        unknown = _run("remove", "team")
        assert unknown.exit_code != 0 and "Saved: default" in unknown.output

    def test_test_checks_each_and_fails_if_any_does(self):
        with running_collector() as good, running_collector() as bad:
            bad.replies = [(403, {}, b"")] * 2
            _enable("--endpoint", good.url)
            _enable("--name", "team", "--endpoint", bad.url)
            result = _run("test")
            assert result.exit_code == 1
            assert "default: " in result.output and "team: FAILED" in result.output
            assert _run("test", "--name", "default").exit_code == 0

    def test_variables_change_only_the_default_but_can_turn_all_off(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        self._two()
        monkeypatch.setenv("THIRDEYE_OTEL_ENDPOINT", "https://env.example")
        default, team = Config.load().otel
        assert (default.endpoint, default.headers) == ("https://env.example", ())
        assert (team.endpoint, team.headers) == ("https://team.example", (("k", "two"),))
        monkeypatch.setenv("THIRDEYE_OTEL_ENABLED", "0")
        assert self._state() == {"default": False, "team": False}


class TestEnvironment:
    def test_endpoint_variable_turns_export_on(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("THIRDEYE_OTEL_ENDPOINT", URL)
        monkeypatch.setenv("THIRDEYE_OTEL_HEADERS", "a=1, b=two%20words")
        monkeypatch.setenv("THIRDEYE_OTEL_CONTENT", "metadata")
        (otel,) = Config.load().otel
        assert otel.headers == (("a", "1"), ("b", "two words"))
        assert (otel.enabled, otel.content) == (True, "metadata")
        monkeypatch.setenv("THIRDEYE_OTEL_ENABLED", "0")
        assert not Config.load().exports("claude")

    def test_saved_headers_stay_with_the_saved_endpoint(self, monkeypatch: pytest.MonkeyPatch):
        _enable("--endpoint", URL, "--header", "k=v")
        monkeypatch.setenv("THIRDEYE_OTEL_ENDPOINT", "https://other.example")
        assert Config.load().otel[0].headers == ()
        monkeypatch.setenv("THIRDEYE_OTEL_ENDPOINT", URL)
        assert Config.load().otel[0].headers == (("k", "v"),)

    def test_standard_otel_variables_do_not_turn_export_on(self, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", URL)
        assert not Config.load().exports("claude")


@pytest.mark.parametrize("section", ["text", [1], {"endpoints": "x"}, {"endpoints": [1]}])
def test_damaged_section_means_no_endpoints(tmp_path: Path, section):
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"otel": section}))
    assert Config.load(tmp_path).otel == ()


def test_damaged_endpoint_is_off_and_never_widens_content(tmp_path: Path):
    damaged = {"a": {"headers": "x", "platforms": 3, "content": 9}, "b": None}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump({"otel": {"endpoints": damaged}}))
    a, b = Config.load(tmp_path).otel
    assert (a.enabled, a.content, a.headers) == (False, "metadata", ())
    assert not b.enabled
