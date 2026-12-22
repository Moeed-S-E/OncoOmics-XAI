"""Prediction ids, timestamps, input fingerprints and provenance records.

No raw input values are stored; fingerprints are one-way hashes.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from oncoomics.prediction.schemas import ModelEntry, ValidationReport


def new_prediction_id() -> str:
    return str(uuid.uuid4())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def feature_schema_hash(features: list[str]) -> str:
    return hashlib.sha256(json.dumps(list(features)).encode("utf-8")).hexdigest()


def input_fingerprint(df: pd.DataFrame) -> str:
    """sha256 over the ordered column names and the numeric values (row order matters).

    Values are hashed as float64 so identical data hashes identically regardless of dtype.
    """
    h = hashlib.sha256()
    h.update(json.dumps([str(c) for c in df.columns]).encode("utf-8"))
    values = np.ascontiguousarray(df.to_numpy(dtype="float64", na_value=np.nan))
    h.update(str(values.shape).encode("utf-8"))
    h.update(values.tobytes())
    return h.hexdigest()


def build_provenance(
    entry: ModelEntry,
    source: str,
    validation: ValidationReport | None,
    explanation_method: str | None = None,
) -> dict[str, Any]:
    """Provenance record to attach to results. Contains no raw data."""
    if validation is None:
        outcome: dict[str, Any] = {"ok": None}
    else:
        outcome = {
            "ok": validation.ok,
            "n_rows": validation.n_rows,
            "n_errors": len(validation.errors),
            "n_warnings": len(validation.warnings),
            "n_missing_values": validation.n_missing_values,
            "n_rejected_rows": len(validation.rejected_rows),
        }
    return {
        "model_id": entry.model_id,
        "model_version": entry.model_version,
        "artifact_sha256": entry.artifact.get("sha256"),
        "preprocessing_version": (entry.preprocessing or {}).get("version"),
        "feature_schema_hash": entry.feature_schema.get("features_sha256"),
        "n_features": entry.feature_schema.get("n_features"),
        "eligibility": entry.eligibility,
        "source": source,
        "validation": outcome,
        "explanation_method": explanation_method,
        "generated_utc": utc_now(),
    }
