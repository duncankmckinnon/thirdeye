from __future__ import annotations

import socket

import pytest

from thirdeye._compat import IS_WINDOWS
from thirdeye._compat.locking import LockTimeout
from thirdeye.config import Config
from thirdeye.platforms.otlp.service import (
    PortInUse,
    acquire_receiver_instance_lock,
    build_receiver_spec,
    check_port_free,
)


def test_spec_runs_receiver_with_port(tmp_path):
    spec = build_receiver_spec(Config(root=tmp_path), port=4400)
    assert spec.argv[-5:] == ("receiver", "run", "--service", "--port", "4400")
    assert set(spec.env) == ({"THIRDEYE_HOME"} if IS_WINDOWS else {"THIRDEYE_HOME", "PATH"})
    assert spec.log_path == tmp_path / "logs" / "receiver.log"


def test_check_port_free_raises_when_bound():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        with pytest.raises(PortInUse):
            check_port_free(port)
    check_port_free(port)


def test_instance_lock_is_exclusive(tmp_path):
    config = Config(root=tmp_path)
    with acquire_receiver_instance_lock(config):
        assert (tmp_path / "state" / "receiver.pid").is_file()
        with pytest.raises(LockTimeout), acquire_receiver_instance_lock(config):
            pass
    with acquire_receiver_instance_lock(config):
        pass
