
from pathlib import Path

import pytest
import yaml

from oncoomics.core import config
from oncoomics.core.exceptions import ConfigError


def test_find_project_root_uses_environment_variable(monkeypatch, tmp_path):
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "project.yaml").write_text("directories: {}")

    monkeypatch.setenv(config.ROOT_ENV_VAR, str(tmp_path))

    assert config._find_project_root() == tmp_path.resolve()


def test_find_project_root_rejects_invalid_environment_path(
    monkeypatch, tmp_path
):
    monkeypatch.setenv(config.ROOT_ENV_VAR, str(tmp_path))

    with pytest.raises(ConfigError):
        config._find_project_root()


def test_load_config_reads_yaml(monkeypatch, tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    (config_dir / "test_config.yaml").write_text(
        "name: OncoOmics\nversion: 1\n"
    )

    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    config.load_config.cache_clear()

    try:
        result = config.load_config("test_config")
        assert result == {"name": "OncoOmics", "version": 1}
    finally:
        config.load_config.cache_clear()


def test_load_config_rejects_missing_file(monkeypatch, tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    config.load_config.cache_clear()

    try:
        with pytest.raises(ConfigError, match="Missing configuration file"):
            config.load_config("missing")
    finally:
        config.load_config.cache_clear()


@pytest.mark.parametrize("yaml_content", ["- item1\n- item2\n", "null\n", "42\n"])
def test_load_config_rejects_non_mapping_yaml(
    monkeypatch, tmp_path, yaml_content
):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    (config_dir / "invalid.yaml").write_text(yaml_content)

    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    config.load_config.cache_clear()

    try:
        with pytest.raises(ConfigError, match="must contain a mapping"):
            config.load_config("invalid")
    finally:
        config.load_config.cache_clear()


def test_load_config_caches_result(monkeypatch, tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()

    file_path = config_dir / "cached.yaml"
    file_path.write_text("version: 1\n")

    monkeypatch.setattr(config, "CONFIG_DIR", config_dir)
    config.load_config.cache_clear()

    try:
        first = config.load_config("cached")

        file_path.write_text("version: 2\n")

        second = config.load_config("cached")

        assert first is second
        assert second["version"] == 1
    finally:
        config.load_config.cache_clear()
