"""Importable custom scikit-learn transformers used inside serialized prediction pipelines.

Pipelines pickled with joblib reference these classes by module path, so keep names and module stable.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_array, check_is_fitted, validate_data

# Same default as configs/tissue.yaml external_validation.rna_row_zscore_min_std.
DEFAULT_MIN_STD = 1.0e-6


class RowZScore(TransformerMixin, BaseEstimator):
    """Per-sample (row-wise) z-score across all input columns.

    Matches ``row_zscore`` in ``pipelines/tissue/evaluation/external_gse44076.py`` and
    ``external_gse39582.py``: ``(x - mean(x)) / std(x)`` with population std (ddof=0) per row, and
    std below ``min_std`` replaced by 1.0. It is stateless (nothing learned from training data), so
    it cannot leak. The result depends on the set of columns supplied: the training and prediction
    column sets must be identical, which the pipeline's ``features.json`` contract guarantees.
    NaN values are not imputed; a row with NaN yields NaN and is rejected downstream by the estimator.
    """

    def __init__(self, min_std: float = DEFAULT_MIN_STD):
        self.min_std = min_std

    def fit(self, X, y=None):
        validate_data(self, X, ensure_all_finite="allow-nan", reset=True)
        return self

    def transform(self, X):
        check_is_fitted(self)
        X = validate_data(self, X, ensure_all_finite="allow-nan", reset=False, dtype=np.float64)
        mean = X.mean(axis=1, keepdims=True)
        std = X.std(axis=1, keepdims=True)
        std = np.where(std < self.min_std, 1.0, std)
        return ((X - mean) / std).astype(np.float32)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.requires_fit = True
        return tags
