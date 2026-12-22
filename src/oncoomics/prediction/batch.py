"""Tabular export of BatchResult. Raw feature values are never included."""
from __future__ import annotations

import csv
import io
from typing import Callable

import pandas as pd

from oncoomics.prediction.schemas import DISCLAIMER, BatchResult

COLUMNS = [
    "sample_id", "status", "error", "predicted_class", "predicted_label", "class_note", "score", "score_type",
    "threshold", "research_preview", "in_training_data", "prediction_id", "timestamp_utc", "model_id", "model_version",
    "model_sha256", "preprocessing_version", "feature_schema_hash", "validation_status",
]


def _first(d: dict, *keys: str):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def results_to_frame(batch: BatchResult, id_formatter: Callable[[str], str] | None = None) -> pd.DataFrame:
    """One row per submitted sample, in submission order.

    ``id_formatter`` maps each sample id for export (the portal passes its pseudonymiser for
    repository samples); ``None`` keeps ids as submitted.
    """
    vstatus = "passed" if batch.validation.ok else "failed"
    # Defensive: results are matched to rows by sample id; validation rejects duplicates.
    ids = [r.sample_id for r in batch.results]
    assert len(set(ids)) == len(ids), "duplicate sample ids in batch results"
    rows = []
    for r in batch.results:
        p = r.provenance or {}
        rows.append({
            "sample_id": id_formatter(r.sample_id) if id_formatter else r.sample_id,
            "status": r.status,
            "error": r.error,
            "predicted_class": r.predicted_class,
            "predicted_label": r.predicted_label,
            "class_note": r.class_note,
            "score": r.score,
            "score_type": r.score_type,
            "threshold": r.threshold,
            "research_preview": p.get("research_preview"),
            "in_training_data": r.in_training_data,
            "prediction_id": r.prediction_id,
            "timestamp_utc": r.timestamp_utc,
            "model_id": r.model_id,
            "model_version": r.model_version,
            "model_sha256": _first(p, "artifact_sha256", "model_sha256", "sha256"),
            "preprocessing_version": _first(p, "preprocessing_version"),
            "feature_schema_hash": _first(p, "feature_schema_hash", "features_sha256", "schema_hash"),
            "validation_status": "rejected_row" if r.status == "rejected" else vstatus,
        })
    return pd.DataFrame(rows, columns=COLUMNS)


def results_to_csv(batch: BatchResult, id_formatter: Callable[[str], str] | None = None) -> bytes:
    """CSV bytes: disclaimer as leading '# ' comment lines, then the result table.

    Read back with ``pd.read_csv(..., comment="#")``.
    """
    buf = io.StringIO()
    for line in (batch.disclaimer or DISCLAIMER).splitlines() or [DISCLAIMER]:
        buf.write(f"# {line}\n")
    results_to_frame(batch, id_formatter).to_csv(buf, index=False, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    return buf.getvalue().encode("utf-8")
