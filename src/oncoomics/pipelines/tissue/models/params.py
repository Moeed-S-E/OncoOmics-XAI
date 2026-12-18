"""Tissue model hyperparameters from ``configs/tissue.yaml``.

Each function returns a fresh dict that includes ``random_state``. Values
that depend on the training labels, such as XGBoost's ``scale_pos_weight``,
are passed separately by the caller, as in the original scripts.
"""

from __future__ import annotations

from typing import Any

from oncoomics.core.config import tissue_config


def _params(model: str) -> dict[str, Any]:
    cfg = tissue_config()
    return {**cfg["models"][model], "random_state": cfg["random_state"]}


def xgboost_params() -> dict[str, Any]:
    """XGBClassifier keyword arguments, without ``scale_pos_weight``."""
    return _params("xgboost")


def lightgbm_params() -> dict[str, Any]:
    """LGBMClassifier keyword arguments."""
    return _params("lightgbm")


def random_forest_params() -> dict[str, Any]:
    """RandomForestClassifier keyword arguments."""
    return _params("random_forest")
