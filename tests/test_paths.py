from pathlib import Path

import pytest

from oncoomics.core import paths


def test_resolve_returns_absolute_path():
    result = paths.resolve("data/example.csv")

    assert result.is_absolute()
    assert result == paths.PROJECT_ROOT / "data/example.csv"


def test_resolve_preserves_absolute_path(tmp_path):
    result = paths.resolve(tmp_path)

    assert result == tmp_path


def test_report_dir_uses_configured_path(monkeypatch):
    monkeypatch.delenv(paths.REPORT_OUTPUT_ENV_VAR, raising=False)

    result = paths.report_dir("tissue", "benchmarks")

    assert result == paths.resolve(
        paths.project_config()["reports"]["tissue"]["benchmarks"]
    )


def test_report_dir_uses_environment_override(monkeypatch, tmp_path):
    monkeypatch.setenv(paths.REPORT_OUTPUT_ENV_VAR, str(tmp_path))

    result = paths.report_dir("tissue", "benchmarks")

    assert result == tmp_path / "tissue" / "benchmarks"


def test_report_dir_rejects_unknown_location():
    with pytest.raises(KeyError):
        paths.report_dir("invalid_engine", "invalid_category")