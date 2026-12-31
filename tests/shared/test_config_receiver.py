from __future__ import annotations

import pytest

from thirdeye.config import (
    Config,
    LogfireSettings,
    OtelSettings,
    ReceiverSettings,
    UnreadableConfig,
)


def test_receiver_port_defaults_and_persists(tmp_path):
    cfg = Config.load(tmp_path)
    assert cfg.receiver.port == 4318
    written = Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=4400))
    assert written.receiver.port == 4400
    assert Config.load(tmp_path).receiver.port == 4400
    assert Config.load(tmp_path).persisted_receiver_settings().port == 4400


def test_writing_the_port_keeps_other_settings(tmp_path):
    Config.load(tmp_path).write_logfire_settings(LogfireSettings(enabled=True, token="t"))
    Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=4400))
    assert Config.load(tmp_path).logfire.token == "t"


@pytest.mark.parametrize("port", ['"abc"', "70000", "0", "-1", "true", "null"])
def test_invalid_saved_port_falls_back(tmp_path, port):
    (tmp_path / "config.yaml").write_text(f"receiver:\n  port: {port}\n", encoding="utf-8")
    assert Config.load(tmp_path).receiver.port == 4318


def test_receiver_section_of_the_wrong_shape_falls_back(tmp_path):
    (tmp_path / "config.yaml").write_text("receiver: 4400\n", encoding="utf-8")
    assert Config.load(tmp_path).receiver.port == 4318


def test_an_unchanged_port_is_not_written(tmp_path):
    Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=4318))
    assert not (tmp_path / "config.yaml").exists()
    text = "# mine\nreceiver: {port: 4400}\n"
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=4400))
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == text


@pytest.mark.parametrize("text", ["logfire: [\n", "- a list\n"])
@pytest.mark.parametrize("port", [4318, 4400])
def test_an_unreadable_config_is_not_written(tmp_path, text, port):
    (tmp_path / "config.yaml").write_text(text, encoding="utf-8")
    with pytest.raises(UnreadableConfig):
        Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=port))
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == text


def test_env_only_destinations(tmp_path, monkeypatch):
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "t")
    monkeypatch.setenv("THIRDEYE_LOGFIRE_ENABLED", "1")
    monkeypatch.setenv("THIRDEYE_OTEL_ENDPOINT", "http://127.0.0.1:9999")
    assert Config.load(tmp_path).env_only_destinations() == ("logfire", "otel:default")


def test_saved_destination_is_not_env_only(tmp_path, monkeypatch):
    cfg = Config.load(tmp_path).write_logfire_settings(LogfireSettings(enabled=True, token="t"))
    # A platform filter does not make a saved endpoint look unsaved.
    cfg.write_otel_endpoints(
        [OtelSettings(enabled=True, endpoint="http://127.0.0.1:9999", platforms=("claude",))]
    )
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "other")
    assert Config.load(tmp_path).env_only_destinations() == ()
