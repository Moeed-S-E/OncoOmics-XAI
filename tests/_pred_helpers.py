"""Synthetic model artifacts for Prediction Lab tests (no real data)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from oncoomics.prediction.schemas import ModelEntry

FEATURES = [f"g{i}" for i in range(10)]


def make_data(n: int = 80, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    y = np.array([0, 1] * (n // 2))
    X = rng.normal(loc=5.0, scale=2.0, size=(n, len(FEATURES)))
    X[:, 0] += 2.5 * y
    X[:, 1] -= 2.0 * y
    X[:, 2] += 1.0 * y
    ids = [f"S{i:03d}" for i in range(n)]
    return pd.DataFrame(X, columns=FEATURES, index=ids), y


def build_pipeline(kind: str = "logreg") -> Pipeline:
    if kind == "logreg":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=5)),
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=500)),
        ])
    if kind == "rf":
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("select", SelectKBest(f_classif, k=5)),
            ("clf", RandomForestClassifier(n_estimators=20, random_state=0)),
        ])
    raise ValueError(kind)


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_model(tmp_path: Path, kind: str = "logreg", eligibility: str = "ready", threshold: float | None = 0.5,
               score_type: str = "model_score", metrics_external: list | None = None,
               model_id: str = "synthetic_v1", external_validation: str = "none", training_ids: bool = True):
    """Write a model directory under tmp_path/models and return (entry, models_dir, X, y)."""
    X, y = make_data()
    pipe = build_pipeline(kind).fit(X, y)
    d = tmp_path / "models" / "tissue" / model_id
    d.mkdir(parents=True)
    joblib.dump(pipe, d / "pipeline.joblib")
    (d / "features.json").write_text(json.dumps(FEATURES))
    if training_ids:
        (d / "training_samples.json").write_text(json.dumps(list(X.index[:60])))
    entry = ModelEntry(
        model_id=model_id, name="Synthetic", engine="tissue", target="B vs A",
        class_labels={"0": "Normal", "1": "Tumor"}, positive_class=1, training_dataset="synthetic",
        feature_schema={"n_features": len(FEATURES), "features_file": "features.json",
                        "features_sha256": _sha(d / "features.json"), "feature_type": "x", "value_scale": "x"},
        preprocessing={"version": "pp-1", "description": "t", "steps": []},
        artifact={"pipeline_file": "pipeline.joblib", "sha256": _sha(d / "pipeline.joblib"), "format": "joblib",
                  "library_versions": {"scikit-learn": sklearn.__version__}},
        model_version="1.0", eligibility=eligibility, eligibility_reason="synthetic test model",
        score_type=score_type, threshold=threshold,
        metrics={"internal_cv": {"roc_auc": 0.9}, "held_out": None, "external": metrics_external or [],
                 "calibration": {}},
        validation={"methodology": "cv", "grouping": "none", "external_validation": external_validation,
                    "reproduced": False},
        limitations=["synthetic"], training_sample_ids_file="training_samples.json" if training_ids else None,
    )
    return entry, tmp_path / "models", X, y
