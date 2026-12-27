from __future__ import annotations

import os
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


def test_logfire_read_token_from_yaml(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("logfire:\n  read_token: rt-yaml\n")
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    assert Config.load().logfire.read_token == "rt-yaml"


def test_logfire_read_token_env_wins(tmp_path, monkeypatch):
    (tmp_path / "config.yaml").write_text("logfire:\n  read_token: rt-yaml\n")
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    monkeypatch.setenv("THIRDEYE_LOGFIRE_READ_TOKEN", " rt-env ")
    assert Config.load().logfire.read_token == "rt-env"
    assert Config.load().persisted_logfire_settings().read_token == "rt-yaml"


def test_logfire_read_token_absent_is_none(tmp_path, monkeypatch):
    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    assert Config.load().logfire.read_token is None
    assert LogfireSettings().to_dict()["read_token"] is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
def test_logfire_read_token_alone_restricts_config_mode(tmp_path):
    Config(root=tmp_path).write_logfire_settings(LogfireSettings(read_token="rt"))
    assert (tmp_path / "config.yaml").stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize("args", [["disable"], ["enable"]])
def test_logfire_commands_keep_saved_read_token(tmp_path, monkeypatch, args):
    from click.testing import CliRunner

    from thirdeye.commands import logfire_cmd

    monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
    monkeypatch.setattr(logfire_cmd, "is_available", lambda: True)
    Config.load().write_logfire_settings(LogfireSettings(token="tok", read_token="rt-disk"))
    monkeypatch.setenv("THIRDEYE_LOGFIRE_READ_TOKEN", "rt-env")

    result = CliRunner().invoke(logfire_cmd.logfire_group, args, input="y\n")

    assert result.exit_code == 0
    assert Config.load().persisted_logfire_settings().read_token == "rt-disk"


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
        assert on_disk == {
            "enabled": False,
            "token": "disk-tok",
            "api_key": None,
            "read_token": None,
        }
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

        monkeypatch.setenv("THIRDEYE_GROK_CLOUD_API_KEY", "grok-env-key")
        monkeypatch.setenv("THIRDEYE_GROK_ADMIN_API_KEY", "grok-env-admin")
        monkeypatch.setenv("THIRDEYE_GROK_CLOUD_API_BASE", "https://grok.example.test/")
        cfg_grok = Config.load()
        assert cfg_grok.cursor.api_key == "grok-env-key"
        assert cfg_grok.cursor.admin_api_key == "grok-env-admin"
        assert cfg_grok.cursor.api_base == "https://grok.example.test"

    def test_write_and_clear_cursor_settings_preserves_other_keys_and_mode(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from thirdeye._compat import IS_WINDOWS
        from thirdeye.config import CursorSettings, LogfireSettings

        monkeypatch.setenv("THIRDEYE_HOME", str(tmp_path))
        cfg = Config.load().write_logfire_settings(LogfireSettings(enabled=True, token="pylf_keep"))
        updated = cfg.write_cursor_settings(
            CursorSettings(
                api_key="crsr_saved",
                admin_api_key="adm_saved",
                api_base="https://api.example.test/",
            )
        )
        assert updated.cursor.api_key == "crsr_saved"
        assert updated.cursor.admin_api_key == "adm_saved"
        assert updated.cursor.api_base == "https://api.example.test"
        assert updated.persisted_cursor_settings() == CursorSettings(
            api_key="crsr_saved",
            admin_api_key="adm_saved",
            api_base="https://api.example.test",
        )
        assert updated.persisted_logfire_settings().token == "pylf_keep"
        if not IS_WINDOWS:
            assert (updated.config_file.stat().st_mode & 0o777) == 0o600

        cleared = updated.write_cursor_settings(CursorSettings())
        assert cleared.persisted_cursor_settings() == CursorSettings()
        assert cleared.persisted_logfire_settings().token == "pylf_keep"

    def test_cursor_and_grok_cli_register_cloud_commands(self) -> None:
        from click.testing import CliRunner

        from thirdeye.cli import main

        for group_name in ("cursor", "grok"):
            res = CliRunner().invoke(main, [group_name, "--help"])
            assert res.exit_code == 0
            for sub in ("sync", "watch", "sync-usage", "status"):
                assert sub in res.output
            # Cloud setup is `thirdeye cloud`, the same for every platform.
            assert CliRunner().invoke(main, [group_name, "cloud", "--help"]).exit_code == 2
        cloud_res = CliRunner().invoke(main, ["cloud", "--help"])
        assert cloud_res.exit_code == 0
        for sub in ("add", "remove", "status", "sync", "list", "watch", "setup"):
            assert sub in cloud_res.output
