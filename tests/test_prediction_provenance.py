"""Tests for provenance helpers. Synthetic data only."""
from __future__ import annotations

import json
import uuid
from datetime import datetime

import numpy as np
import pandas as pd

from oncoomics.prediction.provenance import (
    build_provenance,
    feature_schema_hash,
    input_fingerprint,
    new_prediction_id,
    utc_now,
)
from oncoomics.prediction.schemas import SCHEMA_VERSION, ModelEntry, ValidationReport


def synthetic_entry() -> ModelEntry:
    return ModelEntry(
        model_id="synthetic_model_v1", name="n", engine="tissue", target="t",
        class_labels={"0": "a", "1": "b"}, positive_class=1, training_dataset="synthetic",
        feature_schema={"n_features": 2, "features_file": "features.json", "features_sha256": "f" * 64},
        preprocessing={"version": "synthetic-1"},
        artifact={"pipeline_file": "pipeline.joblib", "sha256": "a" * 64, "format": "joblib"},
        model_version="1.2.3", eligibility="ready", eligibility_reason="synthetic",
        score_type="model_score", threshold=0.5, metrics={}, validation={}, limitations=[],
        schema_version=SCHEMA_VERSION,
    )


def test_prediction_ids_unique_uuid():
    ids = {new_prediction_id() for _ in range(50)}
    assert len(ids) == 50
    for i in ids:
        uuid.UUID(i)


def test_utc_timestamp():
    ts = datetime.fromisoformat(utc_now())
    assert ts.utcoffset().total_seconds() == 0


def test_fingerprint_deterministic_and_sensitive():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, np.nan]})
    fp = input_fingerprint(df)
    assert fp == input_fingerprint(df.copy())
    assert len(fp) == 64
    changed = df.copy()
    changed.iloc[0, 0] = 1.1
    assert fp != input_fingerprint(changed)
    assert fp != input_fingerprint(df.rename(columns={"a": "z"}))
    assert fp != input_fingerprint(df[["b", "a"]])


def test_fingerprint_ignores_sample_ids():
    df = pd.DataFrame({"a": [1.0]}, index=["patient_x"])
    assert input_fingerprint(df) == input_fingerprint(df.reset_index(drop=True))


def test_build_provenance_fields_and_no_raw_data():
    rep = ValidationReport(ok=True, n_rows=3, n_missing_values=1, rejected_rows={"secret_id": "bad"})
    p = build_provenance(synthetic_entry(), "upload", rep, explanation_method="shap_linear")
    assert p["model_id"] == "synthetic_model_v1"
    assert p["model_version"] == "1.2.3"
    assert p["artifact_sha256"] == "a" * 64
    assert p["preprocessing_version"] == "synthetic-1"
    assert p["feature_schema_hash"] == "f" * 64
    assert p["source"] == "upload"
    assert p["explanation_method"] == "shap_linear"
    assert p["validation"]["ok"] is True and p["validation"]["n_rejected_rows"] == 1
    assert "secret_id" not in json.dumps(p)


def test_build_provenance_without_validation():
    assert build_provenance(synthetic_entry(), "existing_sample", None)["validation"] == {"ok": None}


def test_feature_schema_hash_order_sensitive():
    assert feature_schema_hash(["a", "b"]) != feature_schema_hash(["b", "a"])
