"""Shared data contracts for the Prediction Lab. All agents build against this file.

Artifact layout (one directory per model):
    models/<engine>/<model_id>/pipeline.joblib      complete sklearn Pipeline (preprocess + selection + estimator)
    models/<engine>/<model_id>/features.json        ordered list of required input feature names
    models/<engine>/<model_id>/entry.json           ModelEntry serialized (see below)
models/registry.json is an index generated from every models/*/*/entry.json.

The pipeline takes a pandas DataFrame whose columns are exactly ``features.json`` (in that
order) and implements predict_proba (class 1 = positive_class). Unseen-row missing values (NaN)
are handled only by the pipeline itself.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

SCHEMA_VERSION = 1

DISCLAIMER = (
    "This output is an experimental machine-learning research classification. It is not a medical "
    "diagnosis, screening result, or clinical risk estimate and must not be used for medical decisions."
)

# A class call needs a decision threshold that has been validated. Only ``ready`` models have
# one; research-preview models return a score with this note instead of a class.
CLASS_WITHHELD_NOTE = (
    "Class call withheld: this model is a research preview and its decision threshold has not been "
    "validated outside the training cohort (for the tissue model, 0.5 called 1 of 98 GSE44076 tumours "
    "positive). The score can only be compared with other scores from the same model."
)


class Eligibility(str, Enum):
    READY = "ready"
    REQUIRES_RETRAINING = "requires_retraining"
    REQUIRES_VALIDATION = "requires_validation"
    BLOCKED = "blocked"
    UNAVAILABLE = "unavailable"


@dataclass
class ModelEntry:
    model_id: str                      # e.g. "tissue_rna_logreg_v1"
    name: str
    engine: str                        # "tissue" | "liquid_biopsy"
    target: str                        # e.g. "Primary Tumor vs Solid Tissue Normal"
    class_labels: dict[str, str]       # {"0": "Solid Tissue Normal", "1": "Primary Tumor"}
    positive_class: int
    training_dataset: str
    feature_schema: dict[str, Any]     # {"n_features", "features_file", "features_sha256", "feature_type", "value_scale"}
    preprocessing: dict[str, Any]      # {"version", "description", "steps": [...]}
    artifact: dict[str, Any]           # {"pipeline_file", "sha256", "format": "joblib", "library_versions": {...}}
    model_version: str
    eligibility: str                   # Eligibility value
    eligibility_reason: str            # required, human readable; why this status
    score_type: str                    # "probability_calibrated" | "model_score"
    threshold: float | None
    metrics: dict[str, Any]            # {"internal_cv": {...}, "held_out": {...}|None, "external": [...], "calibration": {...}}
    validation: dict[str, Any]         # {"methodology": str, "grouping": str, "external_validation": "none"|"performed"|..., "reproduced": bool}
    limitations: list[str]
    training_date: str | None = None
    training_sample_ids_file: str | None = None   # relative path; used to flag in-sample predictions
    explanation: dict[str, Any] = field(default_factory=lambda: {"supported": False, "method": None, "note": ""})
    sample_sources: list[dict[str, Any]] = field(default_factory=list)  # eligible datasets for "existing sample" mode
    schema_version: int = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    n_rows: int = 0
    missing_features: list[str] = field(default_factory=list)
    unexpected_features: list[str] = field(default_factory=list)
    duplicate_columns: list[str] = field(default_factory=list)
    non_numeric_columns: list[str] = field(default_factory=list)
    n_missing_values: int = 0
    rejected_rows: dict[str, str] = field(default_factory=dict)   # sample_id -> reason


@dataclass
class PredictionResult:
    prediction_id: str
    sample_id: str
    model_id: str
    model_version: str
    predicted_class: int | None
    predicted_label: str | None
    score: float | None                # P(positive) from pipeline
    score_type: str
    threshold: float | None
    status: str                        # "ok" | "rejected"
    error: str | None
    timestamp_utc: str
    in_training_data: bool | None      # True/False if known, None if upload (unknown)
    provenance: dict[str, Any]
    disclaimer: str = DISCLAIMER
    class_note: str | None = None      # why no class was assigned (threshold missing or not validated)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class BatchResult:
    results: list[PredictionResult]
    validation: ValidationReport
    n_submitted: int
    n_succeeded: int
    n_rejected: int
    provenance: dict[str, Any]
    disclaimer: str = DISCLAIMER


@dataclass
class Explanation:
    supported: bool
    method: str | None
    reason: str | None                 # why unsupported / caveats
    base_value: float | None
    features: list[dict[str, Any]]     # [{"feature","value","contribution","direction":"toward_positive"|"toward_negative"}], sorted by |contribution|
    output_space: str                  # e.g. "log-odds" / "probability"
    limitations: list[str] = field(default_factory=list)
    disclaimer: str = DISCLAIMER
    other_contribution: float | None = None   # summed contribution of features outside the top-k
    model_output: float | None = None         # model output in output_space; base_value + all contributions

# ---- Public API each module must expose (agents implement exactly these) ----
# registry.py:      load_registry(models_dir=None) -> dict[str, ModelEntry]; get_model(model_id); list_models();
#                   validate_entry(entry_dict) -> list[str] (errors); build_registry_index(models_dir=None) -> path;
#                   can_predict(entry) -> tuple[bool, str]   # only Eligibility.READY (or REQUIRES_VALIDATION if explicitly allow_research_preview) 
# model_loader.py:  load_pipeline(entry, models_dir=None) -> (pipeline, features: list[str])   # verifies sha256 + features sha256 + library versions + eligibility; raises ModelLoadError
# validation.py:    validate_frame(df, features, sample_id_col=None) -> tuple[pd.DataFrame, ValidationReport]  # aligns by name, never imputes
#                   read_csv_safe(file_or_bytes, max_bytes=...) -> pd.DataFrame
# provenance.py:    new_prediction_id(); build_provenance(entry, source, validation, explanation_method=None) -> dict; input_fingerprint(df)->str (hash, no raw data)
# inference.py:     predict_frame(entry, df, source="upload", sample_id_col=None) -> BatchResult   (single-sample = 1-row frame)
# batch.py:         results_to_frame(batch) -> pd.DataFrame ; results_to_csv(batch) -> bytes (disclaimer header lines + provenance columns)
# explanation.py:   explain_sample(entry, df_row_frame, top_k=15) -> Explanation
# sample_sources.py (Agent D): list_samples(entry) / load_sample_frame(entry, sample_ids) -> DataFrame indexed by sample id
