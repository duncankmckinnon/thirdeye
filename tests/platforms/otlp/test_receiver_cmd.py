from __future__ import annotations

import pytest
import uvicorn
from click.testing import CliRunner

from thirdeye._compat.service import ServiceError, ServiceStatus
from thirdeye.cli import main
from thirdeye.config import Config, ReceiverSettings
from thirdeye.platforms.otlp import service

ENV_WARNING = (
    "Not exported to logfire: set only in this shell's environment. "
    "Save it with thirdeye logfire enable or thirdeye otel enable."
)


BROKEN_YAML = "logfire:\n  token: keep-me\n  bad: [\n"


def _status(running: bool = False, *, installed: bool | None = None) -> ServiceStatus:
    installed = running if installed is None else installed
    return ServiceStatus(backend="systemd", installed=installed, running=running)


def _in_terminal(monkeypatch):
    """A foreground `receiver run`: running, with no service installed."""
    monkeypatch.setattr(
        service, "receiver_service_status", lambda config: _status(True, installed=False)
    )


@pytest.fixture
def calls(tmp_path, monkeypatch):
    """Replace the OS service and the port check; records what the command did."""
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    made: list[tuple] = []
    state = {"running": False}

    def install(config, *, port):
        made.append(("install", port))
        return _status(running=True)

    monkeypatch.setattr(service, "install_receiver_service", install)
    monkeypatch.setattr(
        service, "uninstall_receiver_service", lambda config: made.append(("uninstall",))
    )
    monkeypatch.setattr(
        service, "receiver_service_status", lambda config: _status(state["running"])
    )
    monkeypatch.setattr(service, "check_port_free", lambda port: made.append(("check", port)))
    monkeypatch.setattr(service, "run_receiver", lambda config, *, port: made.append(("run", port)))
    made_state = type("Calls", (), {})()
    made_state.made = made
    made_state.state = state
    return made_state


def _invoke(*args):
    return CliRunner().invoke(main, ["receiver", *args])


def _taken(monkeypatch):
    def taken(port):
        raise service.PortInUse(port)

    monkeypatch.setattr(service, "check_port_free", taken)


def _env_only_logfire(monkeypatch):
    monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "secret-token")


def test_start_installs_and_saves_port(tmp_path, calls):
    result = _invoke("start", "--port", "4400")
    assert result.exit_code == 0, result.output
    assert calls.made == [("check", 4400), ("install", 4400)]
    assert Config.load(tmp_path).receiver.port == 4400
    assert "http://127.0.0.1:4400" in result.output


def test_start_uses_the_saved_port(tmp_path, calls):
    Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=4500))
    assert _invoke("start").exit_code == 0
    assert ("install", 4500) in calls.made


def test_start_stops_when_port_is_taken(tmp_path, calls, monkeypatch):
    _taken(monkeypatch)
    result = _invoke("start", "--port", "4400")
    assert result.exit_code == 1
    assert (
        "Port 4400 is already in use. Choose another with --port, "
        "and point your agent at that port." in result.output
    )
    assert calls.made == []
    assert Config.load(tmp_path).receiver.port == 4318


def test_start_restarts_a_running_receiver_that_holds_its_own_port(calls, monkeypatch):
    calls.state["running"] = True
    _taken(monkeypatch)
    result = _invoke("start")
    assert result.exit_code == 0, result.output
    assert calls.made == [("uninstall",), ("install", 4318)]


def test_start_keeps_the_running_receiver_when_the_new_port_is_taken(calls, monkeypatch):
    calls.state["running"] = True
    _taken(monkeypatch)
    assert _invoke("start", "--port", "4400").exit_code == 1
    assert calls.made == []


def test_start_reports_a_service_failure(tmp_path, calls, monkeypatch):
    def fail(config, *, port):
        raise ServiceError("no service manager")

    monkeypatch.setattr(service, "install_receiver_service", fail)
    result = _invoke("start", "--port", "4400")
    assert result.exit_code == 1
    assert "no service manager" in result.output
    assert Config.load(tmp_path).receiver.port == 4318


def test_start_warns_about_env_only_destination(calls, monkeypatch):
    _env_only_logfire(monkeypatch)
    result = _invoke("start")
    assert ENV_WARNING in result.output
    assert "secret-token" not in result.output


def test_start_refuses_while_a_receiver_runs_in_a_terminal(tmp_path, calls, monkeypatch):
    _in_terminal(monkeypatch)
    result = _invoke("start", "--port", "4400")
    assert result.exit_code == 1
    assert (
        "The receiver is already running in a terminal. Stop it there with Ctrl-C, "
        "then run: thirdeye receiver start" in result.output
    )
    assert "started on" not in result.output
    assert calls.made == []
    assert not (tmp_path / "config.yaml").exists()


def test_stop_uninstalls(calls):
    result = _invoke("stop")
    assert result.exit_code == 0, result.output
    assert result.output == "receiver: service stopped and removed\n"
    assert calls.made == [("uninstall",)]


def test_stop_says_when_a_receiver_still_runs_in_a_terminal(calls, monkeypatch):
    _in_terminal(monkeypatch)
    monkeypatch.setattr("thirdeye.commands.receiver._STOP_WAIT_S", 0.0)
    result = _invoke("stop")
    assert result.exit_code == 0, result.output
    assert result.output == (
        "A receiver is still running in a terminal. Stop it there with Ctrl-C.\n"
    )


def test_stop_waits_for_the_service_process_to_exit(calls, monkeypatch):
    statuses = [_status(True, installed=False), _status()]
    monkeypatch.setattr(service, "receiver_service_status", lambda config: statuses.pop(0))
    result = _invoke("stop")
    assert result.output == "receiver: service stopped and removed\n"
    assert statuses == []


@pytest.mark.parametrize("command", ["run", "start"])
def test_unreadable_config_is_not_overwritten(tmp_path, calls, command):
    (tmp_path / "config.yaml").write_text(BROKEN_YAML, encoding="utf-8")
    result = _invoke(command, "--port", "4400")
    assert result.exit_code == 0, result.output
    assert "Could not save the port: config.yaml is not readable." in result.output
    assert calls.made[-1] == ("run" if command == "run" else "install", 4400)
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == BROKEN_YAML


@pytest.mark.parametrize("failing", ["acquire_receiver_instance_lock", "write"])
def test_run_reports_an_os_error_on_one_line(calls, monkeypatch, failing):
    def fail(*args):
        raise PermissionError("permission denied")

    if failing == "write":
        monkeypatch.setattr(Config, "write_receiver_settings", fail)
    else:
        monkeypatch.setattr(service, failing, fail)
    result = _invoke("run", "--port", "4400")
    assert result.exit_code == 1
    assert result.output == "Error: permission denied\n"
    assert ("run", 4400) not in calls.made


def test_status_running_prints_the_two_variables(tmp_path, calls):
    calls.state["running"] = True
    Config.load(tmp_path).write_receiver_settings(ReceiverSettings(port=4400))
    result = _invoke("status")
    assert result.exit_code == 0, result.output
    assert result.output == (
        "receiver: running on http://127.0.0.1:4400\n"
        "received: 0 spans in 0 requests\n"
        "Point an agent at it with:\n"
        "  OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4400\n"
        "  OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf\n"
    )


def test_status_counts_received_and_ignored_spans(tmp_path, calls):
    calls.state["running"] = True
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "receiver-stats.json").write_text(
        '{"spans": 7, "dropped_own": 2, "requests": 3}', encoding="utf-8"
    )
    result = _invoke("status")
    assert "received: 7 spans in 3 requests\n" in result.output
    assert "ignored: 2 spans from thirdeye's own export\n" in result.output


def test_status_prints_zeros_when_stats_are_unreadable(tmp_path, calls):
    calls.state["running"] = True
    (tmp_path / "state" / "receiver-stats.json").mkdir(parents=True)
    result = _invoke("status")
    assert result.exit_code == 0, result.output
    assert "received: 0 spans in 0 requests" in result.output


def test_status_stopped(calls):
    result = _invoke("status")
    assert result.exit_code == 0, result.output
    assert result.output == "receiver: not running. Start it with: thirdeye receiver start\n"


def test_status_warns_about_env_only_destination(calls, monkeypatch):
    _env_only_logfire(monkeypatch)
    result = _invoke("status")
    assert ENV_WARNING in result.output
    assert "secret-token" not in result.output


def test_run_saves_the_port_and_serves(tmp_path, calls, monkeypatch):
    _env_only_logfire(monkeypatch)
    result = _invoke("run", "--port", "4400")
    assert result.exit_code == 0, result.output
    assert calls.made == [("check", 4400), ("run", 4400)]
    assert Config.load(tmp_path).receiver.port == 4400
    # This process has the variables, so it does export there.
    assert "Not exported" not in result.output


def test_run_as_a_service_does_not_write_the_config(tmp_path, calls):
    assert _invoke("run", "--service", "--port", "4400").exit_code == 0
    assert not (tmp_path / "config.yaml").exists()


def test_run_stops_when_port_is_taken(calls, monkeypatch):
    _taken(monkeypatch)
    result = _invoke("run")
    assert result.exit_code == 1
    assert "Port 4318 is already in use." in result.output
    assert calls.made == []


@pytest.mark.parametrize("flags", [(), ("--service",)])
def test_run_refuses_a_second_receiver(tmp_path, calls, flags):
    with service.acquire_receiver_instance_lock(Config.load(tmp_path)):
        result = _invoke("run", *flags)
    assert result.exit_code == 1
    assert (
        "The receiver is already running. Stop it with: thirdeye receiver stop "
        "(or Ctrl-C if it runs in a terminal)." in result.output
    )
    assert calls.made == []


def test_run_binds_loopback_only(tmp_path, monkeypatch):
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    monkeypatch.setattr(service, "check_port_free", lambda port: None)
    served: list[dict] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: served.append(kwargs))
    result = _invoke("run")
    assert result.exit_code == 0, result.output
    assert served == [
        {"host": "127.0.0.1", "port": 4318, "log_level": "warning", "access_log": False}
    ]


def test_service_flag_is_hidden():
    assert "--service" not in _invoke("run", "--help").output


def test_receiver_is_registered_on_the_cli():
    assert "receiver" in main.commands
