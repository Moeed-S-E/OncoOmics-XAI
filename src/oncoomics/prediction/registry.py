"""Model registry: discovers ``models/<engine>/<model_id>/entry.json`` and validates metadata.

Eligibility is taken only from ``entry.json``. Loading an artifact successfully never
upgrades a model to ``ready``.
"""
from __future__ import annotations

import json
import logging
from dataclasses import MISSING, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from oncoomics.prediction.schemas import SCHEMA_VERSION, Eligibility, ModelEntry

logger = logging.getLogger(__name__)

REGISTRY_FILENAME = "registry.json"
ENTRY_FILENAME = "entry.json"
SCORE_TYPES = ("probability_calibrated", "model_score")
ENGINES = ("tissue", "liquid_biopsy")
# Fields without defaults in the dataclass are required in entry.json.
_REQUIRED = [
    f.name for f in fields(ModelEntry) if f.default is MISSING and f.default_factory is MISSING
]
_REQUIRED_DICT_KEYS = {
    "feature_schema": ("n_features", "features_file", "features_sha256"),
    "artifact": ("pipeline_file", "sha256", "format"),
}
# Statuses for which an artifact is expected to exist on disk.
_ARTIFACT_EXPECTED = {Eligibility.READY.value, Eligibility.REQUIRES_VALIDATION.value}


def default_models_dir() -> Path:
    from oncoomics.core import paths

    return Path(paths.MODELS_DIR)


def _models_dir(models_dir: str | Path | None) -> Path:
    return Path(models_dir) if models_dir is not None else default_models_dir()


def model_dir(entry: ModelEntry | dict, models_dir: str | Path | None = None) -> Path:
    """Directory holding the artifacts of ``entry`` (``<models_dir>/<engine>/<model_id>``)."""
    d = entry.to_dict() if isinstance(entry, ModelEntry) else entry
    return _models_dir(models_dir) / str(d["engine"]) / str(d["model_id"])


def validate_entry(entry_dict: dict[str, Any], model_directory: Path | None = None) -> list[str]:
    """Return a list of error strings (empty if valid).

    If ``model_directory`` is given, artifact files are checked to exist for models that
    are ready or requires_validation.
    """
    if not isinstance(entry_dict, dict):
        return ["entry is not a JSON object"]
    errors: list[str] = []
    version = entry_dict.get("schema_version")
    if version != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version {version!r}; expected {SCHEMA_VERSION}")
        return errors
    for name in _REQUIRED:
        if name not in entry_dict:
            errors.append(f"missing required field: {name}")
    if errors:
        return errors

    for key in ("model_id", "name", "engine", "target", "training_dataset", "model_version"):
        if not isinstance(entry_dict[key], str) or not entry_dict[key].strip():
            errors.append(f"{key} must be a non-empty string")
    if isinstance(entry_dict["engine"], str) and entry_dict["engine"] not in ENGINES:
        errors.append(f"engine must be one of {ENGINES}, got {entry_dict['engine']!r}")

    elig = entry_dict["eligibility"]
    if elig not in {e.value for e in Eligibility}:
        errors.append(f"eligibility {elig!r} is not one of {[e.value for e in Eligibility]}")
    reason = entry_dict["eligibility_reason"]
    if not isinstance(reason, str) or not reason.strip():
        errors.append("eligibility_reason must be a non-empty string")
    if entry_dict["score_type"] not in SCORE_TYPES:
        errors.append(f"score_type must be one of {SCORE_TYPES}, got {entry_dict['score_type']!r}")

    thr = entry_dict["threshold"]
    if thr is not None:
        if isinstance(thr, bool) or not isinstance(thr, (int, float)) or not (0.0 <= thr <= 1.0):
            errors.append(f"threshold must be null or a number in [0, 1], got {thr!r}")
    elif elig in _ARTIFACT_EXPECTED:
        errors.append("threshold is required when eligibility is ready or requires_validation")

    labels = entry_dict["class_labels"]
    if not isinstance(labels, dict) or not labels:
        errors.append("class_labels must be a non-empty object")
    elif str(entry_dict["positive_class"]) not in {str(k) for k in labels}:
        errors.append("positive_class must be a key of class_labels")
    if not isinstance(entry_dict["limitations"], list):
        errors.append("limitations must be a list")

    for key, subkeys in _REQUIRED_DICT_KEYS.items():
        sub = entry_dict[key]
        if not isinstance(sub, dict):
            errors.append(f"{key} must be an object")
            continue
        for sk in subkeys:
            if sk not in sub:
                errors.append(f"{key}.{sk} is missing")
    for key in ("preprocessing", "metrics", "validation"):
        if not isinstance(entry_dict[key], dict):
            errors.append(f"{key} must be an object")
    prep = entry_dict["preprocessing"]
    if isinstance(prep, dict) and not prep.get("version"):
        errors.append("preprocessing.version is required")

    if errors:
        return errors

    if model_directory is not None and elig in _ARTIFACT_EXPECTED:
        for label, rel in (
            ("pipeline file", entry_dict["artifact"]["pipeline_file"]),
            ("features file", entry_dict["feature_schema"]["features_file"]),
        ):
            p = Path(rel)
            if p.is_absolute() or ".." in p.parts:
                errors.append(f"{label} path must be relative inside the model directory: {rel}")
            elif not (model_directory / p).is_file():
                errors.append(f"missing {label}: {model_directory / p}")
    return errors


def _entry_from_dict(d: dict[str, Any]) -> ModelEntry:
    known = {f.name for f in fields(ModelEntry)}
    return ModelEntry(**{k: v for k, v in d.items() if k in known})


def load_registry_with_errors(
    models_dir: str | Path | None = None,
) -> tuple[dict[str, ModelEntry], dict[str, list[str]]]:
    """Return (valid entries by model_id, errors keyed by entry.json path)."""
    root = _models_dir(models_dir)
    entries: dict[str, ModelEntry] = {}
    errors: dict[str, list[str]] = {}
    for path in sorted(root.glob(f"*/*/{ENTRY_FILENAME}")):
        key = str(path)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            errors[key] = [f"cannot read entry.json: {err}"]
            continue
        errs = validate_entry(data, path.parent)
        if not errs:
            if data["model_id"] != path.parent.name or data["engine"] != path.parent.parent.name:
                errs.append("model_id/engine do not match the directory <engine>/<model_id>")
            elif data["model_id"] in entries:
                errs.append(f"duplicate model_id {data['model_id']}")
        if errs:
            errors[key] = errs
            continue
        entries[data["model_id"]] = _entry_from_dict(data)
    for path, errs in errors.items():
        logger.warning("Invalid model entry %s: %s", path, "; ".join(errs))
    return entries, errors


def load_registry(models_dir: str | Path | None = None) -> dict[str, ModelEntry]:
    """Load all valid entries. Invalid entries are skipped and logged; use
    :func:`load_registry_with_errors` to see the errors."""
    return load_registry_with_errors(models_dir)[0]


def get_model(model_id: str, models_dir: str | Path | None = None) -> ModelEntry:
    entries = load_registry(models_dir)
    if model_id not in entries:
        raise KeyError(f"Unknown or invalid model_id: {model_id!r}")
    return entries[model_id]


def list_models(models_dir: str | Path | None = None) -> list[ModelEntry]:
    return sorted(load_registry(models_dir).values(), key=lambda e: (e.engine, e.model_id))


def build_registry_index(models_dir: str | Path | None = None) -> Path:
    """Write ``<models_dir>/registry.json`` (metadata only, no binaries) and return its path."""
    root = _models_dir(models_dir)
    entries, errors = load_registry_with_errors(root)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "models": [e.to_dict() for e in sorted(entries.values(), key=lambda e: (e.engine, e.model_id))],
        "errors": errors,
    }
    root.mkdir(parents=True, exist_ok=True)
    out = root / REGISTRY_FILENAME
    out.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    return out


def can_predict(
    entry: ModelEntry | dict[str, Any], allow_research_preview: bool = False
) -> tuple[bool, str]:
    """Decide whether predictions may be produced. Based only on declared eligibility.

    ``requires_validation`` is allowed only with ``allow_research_preview=True``; callers
    must label such results as research previews.
    """
    d = entry.to_dict() if isinstance(entry, ModelEntry) else entry
    elig = d.get("eligibility")
    reason = d.get("eligibility_reason") or "no reason recorded"
    if elig == Eligibility.READY.value:
        return True, reason
    if elig == Eligibility.REQUIRES_VALIDATION.value:
        if allow_research_preview:
            return True, f"Research preview only (not validated): {reason}"
        return False, f"Model requires validation before use: {reason}"
    if elig in {e.value for e in Eligibility}:
        return False, f"Model is {elig}: {reason}"
    return False, f"Unknown eligibility {elig!r}"
