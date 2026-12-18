"""Locate the repository root and load YAML configuration files."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from oncoomics.core.exceptions import ConfigError

ROOT_ENV_VAR = "ONCOOMICS_ROOT"
_ROOT_MARKER = Path("configs") / "project.yaml"


def _find_project_root() -> Path:
    """Return the repository root.

    Order: the ``ONCOOMICS_ROOT`` environment variable, the directory that
    contains this source file (editable install), then the current working
    directory and its parents.
    """
    env_root = os.environ.get(ROOT_ENV_VAR)
    if env_root:
        root = Path(env_root).expanduser().resolve()
        if not (root / _ROOT_MARKER).is_file():
            raise ConfigError(f"{ROOT_ENV_VAR}={root} does not contain {_ROOT_MARKER}")
        return root

    for start in (Path(__file__).resolve(), Path.cwd().resolve()):
        for candidate in (start, *start.parents):
            if (candidate / _ROOT_MARKER).is_file():
                return candidate

    raise ConfigError(
        f"Could not find the repository root (a directory containing {_ROOT_MARKER}). "
        f"Run from inside the repository or set {ROOT_ENV_VAR}."
    )


PROJECT_ROOT: Path = _find_project_root()
CONFIG_DIR: Path = PROJECT_ROOT / "configs"


@lru_cache(maxsize=None)
def load_config(name: str) -> dict[str, Any]:
    """Load ``configs/<name>.yaml`` and return it as a dictionary.

    Results are cached, so treat the returned dictionary as read-only.
    """
    path = CONFIG_DIR / f"{name}.yaml"
    if not path.is_file():
        raise ConfigError(f"Missing configuration file: {path}")
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return data


def project_config() -> dict[str, Any]:
    """Return ``configs/project.yaml``."""
    return load_config("project")


def tissue_config() -> dict[str, Any]:
    """Return ``configs/tissue.yaml``."""
    return load_config("tissue")


def datasets_config() -> dict[str, Any]:
    """Return ``configs/datasets.yaml``."""
    return load_config("datasets")


def liquid_biopsy_config() -> dict[str, Any]:
    """Return ``configs/liquid_biopsy.yaml``."""
    return load_config("liquid_biopsy")
