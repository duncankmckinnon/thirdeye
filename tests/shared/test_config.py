from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from thirdeye.config import Config, LogfireSettings


def test_load_without_capture_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
    config = Config.load()
    assert config.capture_env_patterns == ()


def test_load_with_capture_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "WB_*,OTHER")
    config = Config.load()
    assert config.capture_env_patterns == ("WB_*", "OTHER")


def test_load_tolerates_whitespace_and_empties(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "  WB_* , , OTHER ,")
    config = Config.load()
    assert config.capture_env_patterns == ("WB_*", "OTHER")


def test_config_positional_root_default_patterns() -> None:
    config = Config(root=Path("/tmp"))
    assert config.capture_env_patterns == ()


def test_config_is_hashable_with_patterns() -> None:
    config = Config(root=Path("/tmp"), capture_env_patterns=("X",))
    assert {config} == {config}


def test_logfire_settings_default_disabled() -> None:
    assert Config(root=Path("/tmp")).logfire == LogfireSettings()
    assert Config(root=Path("/tmp")).logfire.enabled is False


class TestLogfireSettingsPersistence:
    def test_config_write_has_no_carriage_returns(self, tmp_path: Path) -> None:
        config = Config(root=tmp_path)

        config.write_logfire_settings(LogfireSettings(enabled=True, token="tok"))

        assert b"\r" not in config.config_file.read_bytes()

    def test_load_reads_persisted_settings(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="tok"))
        reloaded = Config.load()
        assert reloaded.logfire == LogfireSettings(enabled=True, token="tok")

    def test_load_ignores_legacy_project_and_next_write_removes_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import yaml

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            yaml.safe_dump({"logfire": {"enabled": True, "token": "tok", "project": "legacy"}})
        )

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=True, token="tok")

        config.write_logfire_settings(config.logfire)
        assert "project" not in yaml.safe_load(config_file.read_text())["logfire"]

    def test_write_returns_updated_copy(self, tmp_path: Path) -> None:
        config = Config(root=tmp_path)
        updated = config.write_logfire_settings(LogfireSettings(enabled=True, token="t"))
        assert updated.logfire.enabled is True
        assert config.logfire.enabled is False  # original untouched (frozen)

    def test_write_preserves_other_config_keys(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import yaml

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        config = Config.load()
        config.config_file.parent.mkdir(parents=True, exist_ok=True)
        config.config_file.write_text(yaml.safe_dump({"unrelated": "value"}))
        config.write_logfire_settings(LogfireSettings(enabled=True, token="t"))
        on_disk = yaml.safe_load(config.config_file.read_text())
        assert on_disk["unrelated"] == "value"
        assert on_disk["logfire"]["enabled"] is True

    def test_missing_config_file_yields_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        assert Config.load().logfire == LogfireSettings()

    def test_malformed_config_file_yields_defaults(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        cfg_path = tmp_path / "config.yaml"
        cfg_path.write_text("not: valid: yaml: [")
        assert Config.load().logfire == LogfireSettings()


class TestCaptureEnvPatternsFromConfigFile:
    def test_load_falls_back_to_config_file_string(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
        (tmp_path / "config.yaml").write_text("capture_env: 'WB_*, BUILD_LABEL'\n")
        assert Config.load().capture_env_patterns == ("WB_*", "BUILD_LABEL")

    def test_load_falls_back_to_config_file_list(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
        (tmp_path / "config.yaml").write_text("capture_env:\n  - 'WB_*'\n  - OTHER\n")
        assert Config.load().capture_env_patterns == ("WB_*", "OTHER")

    def test_env_var_overrides_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.setenv("THIRDEYE_CAPTURE_ENV", "FROM_ENV_*")
        (tmp_path / "config.yaml").write_text("capture_env: 'WB_*'\n")
        assert Config.load().capture_env_patterns == ("FROM_ENV_*",)

    def test_no_env_no_config_key_yields_empty(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
        (tmp_path / "config.yaml").write_text("logfire:\n  enabled: true\n")
        assert Config.load().capture_env_patterns == ()


class TestCaptureEnvPatternsPersistence:
    def test_write_then_load_roundtrips(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
        Config.load().write_capture_env_patterns(("WB_*", "BUILD_LABEL"))
        assert Config.load().capture_env_patterns == ("WB_*", "BUILD_LABEL")

    def test_write_returns_updated_copy(self, tmp_path: Path) -> None:
        updated = Config(root=tmp_path).write_capture_env_patterns(["WB_*"])
        assert updated.capture_env_patterns == ("WB_*",)

    def test_write_preserves_logfire_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
        Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="tok"))
        Config.load().write_capture_env_patterns(("WB_*",))
        reloaded = Config.load()
        assert reloaded.logfire == LogfireSettings(enabled=True, token="tok")
        assert reloaded.capture_env_patterns == ("WB_*",)

    def test_write_empty_clears_the_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.delenv("THIRDEYE_CAPTURE_ENV", raising=False)
        Config.load().write_capture_env_patterns(("WB_*",))
        Config.load().write_capture_env_patterns(())
        assert Config.load().capture_env_patterns == ()
        assert "capture_env" not in yaml.safe_load((tmp_path / "config.yaml").read_text())


class TestLogfireEnvOverrides:
    def test_token_env_sets_token_and_enables_by_default(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "env-token")

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=True, token="env-token", api_key=None)

    def test_token_env_overrides_disabled_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": False, "token": "disk-token"}})
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "env-token")

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=True, token="env-token", api_key=None)

    @pytest.mark.parametrize("falsey", ["0", "false", "no", "FALSE", " No "])
    def test_enabled_env_falsey_overrides_token_env_and_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, falsey: str
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": True, "token": "disk-token"}})
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "env-token")
        monkeypatch.setenv("THIRDEYE_LOGFIRE_ENABLED", falsey)

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=False, token="env-token", api_key=None)

    @pytest.mark.parametrize("truthy", ["1", "true", "yes", "TRUE", " Yes "])
    def test_enabled_env_truthy_overrides_disabled_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, truthy: str
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": False, "token": "disk-token"}})
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_ENABLED", truthy)

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=True, token="disk-token", api_key=None)

    def test_api_key_env_overrides_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": True, "token": "t", "api_key": "disk-key"}})
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_API_KEY", "env-key")

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=True, token="t", api_key="env-key")

    def test_empty_and_unrecognized_envs_do_not_override_config_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": False, "token": "disk-tok", "api_key": "dk"}})
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "   ")
        monkeypatch.setenv("THIRDEYE_LOGFIRE_ENABLED", "maybe")
        monkeypatch.setenv("THIRDEYE_LOGFIRE_API_KEY", "")

        config = Config.load()
        assert config.logfire == LogfireSettings(enabled=False, token="disk-tok", api_key="dk")

    def test_bare_logfire_token_is_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        monkeypatch.setenv("LOGFIRE_TOKEN", "bare-token")

        assert Config.load().logfire == LogfireSettings(enabled=False, token=None, api_key=None)


class TestPersistedLogfireSettingsAndEnvLeakGuard:
    def test_persisted_logfire_settings_ignores_env_overrides(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": False, "token": "disk-tok", "api_key": "disk"}}),
            encoding="utf-8",
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "env-secret-tok")
        monkeypatch.setenv("THIRDEYE_LOGFIRE_ENABLED", "1")
        monkeypatch.setenv("THIRDEYE_LOGFIRE_API_KEY", "env-secret-api")

        cfg = Config.load()
        assert cfg.logfire == LogfireSettings(
            enabled=True, token="env-secret-tok", api_key="env-secret-api"
        )
        assert cfg.persisted_logfire_settings() == LogfireSettings(
            enabled=False, token="disk-tok", api_key="disk"
        )

    def test_logfire_disable_does_not_persist_env_token_or_api_key(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from click.testing import CliRunner

        from thirdeye.commands.logfire_cmd import logfire_group

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump({"logfire": {"enabled": True, "token": "disk-tok"}}),
            encoding="utf-8",
        )
        monkeypatch.setenv("THIRDEYE_LOGFIRE_TOKEN", "env-secret-tok")
        monkeypatch.setenv("THIRDEYE_LOGFIRE_API_KEY", "env-secret-api")

        result = CliRunner().invoke(logfire_group, ["disable"])
        assert result.exit_code == 0

        on_disk = yaml.safe_load((tmp_path / "config.yaml").read_text(encoding="utf-8"))["logfire"]
        assert on_disk == {"enabled": False, "token": "disk-tok", "api_key": None}
        assert "env-secret-tok" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")
        assert "env-secret-api" not in (tmp_path / "config.yaml").read_text(encoding="utf-8")


class TestCursorSettings:
    def test_defaults_and_secret_repr_redacted(self, tmp_path: Path) -> None:
        from thirdeye.config import CursorSettings

        settings = CursorSettings(api_key="cur-secret", admin_api_key="adm-secret")
        assert "cur-secret" not in repr(settings)
        assert "adm-secret" not in repr(settings)
        cfg = Config(root=tmp_path)
        assert cfg.cursor == CursorSettings()

    def test_load_env_precedence_and_yaml_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        (tmp_path / "config.yaml").write_text(
            yaml.safe_dump(
                {
                    "cursor": {
                        "api_key": "yaml-key",
                        "admin_api_key": "yaml-admin",
                        "api_base": "https://yaml.cursor.test/",
                    }
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setenv("CURSOR_API_KEY", "cursor-env-key")
        monkeypatch.setenv("THIRDEYE_CURSOR_API_KEY", "te-env-key")
        monkeypatch.setenv("CURSOR_ADMIN_API_KEY", "cursor-env-admin")

        cfg = Config.load()
        assert cfg.cursor.api_key == "te-env-key"
        assert cfg.cursor.admin_api_key == "cursor-env-admin"
        assert cfg.cursor.api_base == "https://yaml.cursor.test"

    def test_cursor_cli_registers_sync_watch_status(self) -> None:
        from click.testing import CliRunner

        from thirdeye.cli import main

        res = CliRunner().invoke(main, ["cursor", "--help"])
        assert res.exit_code == 0
        for sub in ("cloud", "sync", "watch", "status"):
            assert sub in res.output
