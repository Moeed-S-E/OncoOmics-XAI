"""Batch/single-sample inference for registered models.

Every submitted row appears in the result (rejected rows carry a reason). Scores are P(positive class)
from the pipeline. A class is assigned only for ``ready`` models that define a threshold;
research-preview models return the score with ``class_note`` explaining why no class is given.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from oncoomics.prediction.schemas import (
    CLASS_WITHHELD_NOTE,
    DISCLAIMER,
    BatchResult,
    PredictionResult,
    ValidationReport,
)

EXISTING_SAMPLE_SOURCES = {"existing_sample", "existing", "sample"}
REPO_ROOT = Path(__file__).resolve().parents[3]


def _get(entry: Any, name: str, default: Any = None) -> Any:
    if isinstance(entry, dict):
        return entry.get(name, default)
    return getattr(entry, name, default)


def load_training_sample_ids(entry: Any, base_dir: Path | None = None) -> set[str] | None:
    """Return the set of sample ids used for training, or None when unknown/unavailable."""
    rel = _get(entry, "training_sample_ids_file")
    if not rel:
        return None
    candidates = [Path(rel)]
    if not Path(rel).is_absolute():
        bases = [base_dir] if base_dir else []
        try:
            from oncoomics.prediction.registry import model_dir

            bases.append(model_dir(entry))
        except Exception:  # noqa: BLE001 - entry may be a partial dict
            pass
        bases += [REPO_ROOT, REPO_ROOT / "models"]
        candidates = [Path(b) / rel for b in bases if b is not None]
    for path in candidates:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            return set()
        if path.suffix == ".json":
            data = json.loads(text)
            if isinstance(data, dict):
                data = data.get("sample_ids", data.get("ids", list(data)))
            return {str(x) for x in data}
        lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
        if path.suffix == ".csv" and lines:
            lines = [ln.split(",")[0].strip().strip('"') for ln in lines[1:]]
        return set(lines)
    return None


def _submitted_ids(df: pd.DataFrame, sample_id_col: str | None) -> list[str]:
    """Sample ids exactly as validation.validate_frame derives them (row_<i> when absent/empty)."""
    if sample_id_col is not None and sample_id_col in df.columns:
        raw = list(df[sample_id_col])
    elif sample_id_col is None and not isinstance(df.index, pd.RangeIndex):
        raw = list(df.index)
    else:
        raw = [None] * len(df)
    out = []
    for i, v in enumerate(raw):
        blank = v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == ""
        out.append(f"row_{i}" if blank else str(v).strip())
    return out


def _positive_column(pipeline: Any, positive_class: int) -> int:
    classes = list(getattr(pipeline, "classes_", [0, 1]))
    if positive_class not in classes:
        raise ValueError(f"positive_class {positive_class} not in pipeline classes {classes}")
    return classes.index(positive_class)


def predict_frame(
    entry: Any,
    df: pd.DataFrame,
    source: str = "upload",
    sample_id_col: str | None = None,
    allow_research_preview: bool = False,
    models_dir: Path | None = None,
) -> BatchResult:
    """Score every row of ``df``. Raises PermissionError if the model may not predict."""
    from oncoomics.prediction import model_loader, provenance, registry, validation

    ok, reason = _can_predict(registry, entry, allow_research_preview)
    if not ok:
        raise PermissionError(f"Model '{_get(entry, 'model_id')}' cannot predict: {reason}")

    pipeline, features = model_loader.load_pipeline(entry, models_dir, allow_research_preview=allow_research_preview)

    ids = _submitted_ids(df, sample_id_col)

    # Validation never imputes; it aligns columns by name and returns only accepted rows, indexed by id.
    aligned, report = validation.validate_frame(df, features, sample_id_col)
    rejected: dict[str, str] = {str(k): v for k, v in (report.rejected_rows or {}).items()}
    frame_error = "; ".join(report.errors) if not report.ok else None

    valid_scores: dict[str, float] = {}
    if report.ok and len(aligned):
        col = _positive_column(pipeline, int(_get(entry, "positive_class", 1)))
        proba = np.asarray(pipeline.predict_proba(aligned[features]))
        for sid, p in zip(aligned.index.astype(str), proba[:, col]):
            valid_scores[sid] = float(p)

    entry_threshold = _get(entry, "threshold")
    calibrated = _get(entry, "score_type") == "probability_calibrated"
    score_type = "probability_calibrated" if calibrated else "model_score"
    labels = {int(k): v for k, v in (_get(entry, "class_labels") or {}).items()}
    pos = int(_get(entry, "positive_class", 1))
    neg_candidates = [k for k in labels if k != pos]
    neg = neg_candidates[0] if neg_candidates else None

    training_ids = None
    existing = source in EXISTING_SAMPLE_SOURCES
    if existing:
        try:
            from oncoomics.prediction.registry import model_dir

            training_ids = load_training_sample_ids(entry, model_dir(entry, models_dir))
        except Exception:  # noqa: BLE001
            training_ids = load_training_sample_ids(entry)

    prov_base = provenance.build_provenance(entry, source, report)
    research_preview = _get(entry, "eligibility") != "ready"
    prov_base["research_preview"] = research_preview
    # Hash of the aligned numeric input actually scored; binds results to input without storing it.
    prov_base["input_sha256"] = provenance.input_fingerprint(aligned[features]) if report.ok and len(aligned) else None
    prov_base["score_type"] = score_type
    now = datetime.now(timezone.utc).isoformat()
    results: list[PredictionResult] = []
    for sid in ids:
        in_train = None
        if existing and training_ids is not None:
            in_train = sid in training_ids
        score = valid_scores.get(sid)
        base = dict(
            prediction_id=provenance.new_prediction_id(),
            sample_id=sid,
            model_id=_get(entry, "model_id"),
            model_version=_get(entry, "model_version"),
            score_type=score_type,
            threshold=entry_threshold,
            timestamp_utc=now,
            in_training_data=in_train,
            provenance=dict(prov_base),
            disclaimer=DISCLAIMER,
        )
        if score is None:
            err = rejected.get(sid) or frame_error or "row not accepted by validation"
            results.append(PredictionResult(predicted_class=None, predicted_label=None, score=None,
                                            status="rejected", error=err, **base))
            continue
        if entry_threshold is None:
            cls, note = None, "No decision threshold is registered for this model; score only."
        elif research_preview:
            cls, note = None, CLASS_WITHHELD_NOTE
        else:
            cls, note = (pos if score >= float(entry_threshold) else neg), None
        label = labels.get(cls) if cls is not None else None
        results.append(PredictionResult(predicted_class=cls, predicted_label=label, score=score,
                                        status="ok", error=None, class_note=note, **base))

    n_ok = sum(r.status == "ok" for r in results)
    return BatchResult(
        results=results,
        validation=report,
        n_submitted=len(results),
        n_succeeded=n_ok,
        n_rejected=len(results) - n_ok,
        provenance=dict(prov_base),
        disclaimer=DISCLAIMER,
    )


def _can_predict(registry: Any, entry: Any, allow_research_preview: bool) -> tuple[bool, str]:
    try:
        return registry.can_predict(entry, allow_research_preview=allow_research_preview)
    except TypeError:
        ok, reason = registry.can_predict(entry)
        if not ok and allow_research_preview and _get(entry, "eligibility") == "requires_validation":
            return True, "research preview explicitly allowed"
        return ok, reason
