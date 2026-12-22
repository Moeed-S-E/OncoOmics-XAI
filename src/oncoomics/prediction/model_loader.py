"""Load a model pipeline after verifying integrity, library versions and eligibility.

``joblib`` files are pickles and can execute code on load, so the file's sha256 is checked
against ``entry.json`` BEFORE unpickling. Only load models from a trusted repository.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import warnings
from pathlib import Path
from typing import Any

from oncoomics.prediction.registry import can_predict, model_dir
from oncoomics.prediction.schemas import ModelEntry

logger = logging.getLogger(__name__)

_CACHE: dict[tuple[str, str], tuple[Any, list[str]]] = {}
_LOCK = threading.Lock()


class ModelLoadError(RuntimeError):
    """The model artifact cannot be loaded safely."""


class ModelLibraryVersionWarning(UserWarning):
    """Library minor/patch version differs from the one used for training."""


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def clear_cache() -> None:
    with _LOCK:
        _CACHE.clear()


def _major(version: str) -> str:
    return str(version).split(".")[0]


def _check_versions(entry: ModelEntry) -> None:
    declared = (entry.artifact or {}).get("library_versions") or {}
    sk_declared = declared.get("scikit-learn", declared.get("sklearn"))
    if not sk_declared:
        return
    import sklearn

    if _major(sk_declared) != _major(sklearn.__version__):
        raise ModelLoadError(
            f"scikit-learn major version mismatch for {entry.model_id}: trained with "
            f"{sk_declared}, installed {sklearn.__version__}. Retrain or install a matching version."
        )
    if sk_declared != sklearn.__version__:
        msg = (
            f"scikit-learn version differs for {entry.model_id}: trained with {sk_declared}, "
            f"installed {sklearn.__version__}."
        )
        logger.warning(msg)
        warnings.warn(msg, ModelLibraryVersionWarning, stacklevel=3)


def load_pipeline(
    entry: ModelEntry,
    models_dir: str | Path | None = None,
    allow_research_preview: bool = False,
) -> tuple[Any, list[str]]:
    """Return ``(pipeline, features)`` for ``entry``.

    Raises :class:`ModelLoadError` on ineligible status, missing files, checksum mismatch,
    invalid features file, scikit-learn major version mismatch, or unpickling failure.
    Successful loading never changes eligibility.
    """
    ok, reason = can_predict(entry, allow_research_preview=allow_research_preview)
    if not ok:
        raise ModelLoadError(f"Model {entry.model_id} cannot be loaded for prediction: {reason}")

    key = (entry.model_id, str(entry.artifact.get("sha256")))
    with _LOCK:
        cached = _CACHE.get(key)
    if cached is not None:
        return cached[0], list(cached[1])

    base = model_dir(entry, models_dir)
    pipe_path = base / entry.artifact["pipeline_file"]
    feat_path = base / entry.feature_schema["features_file"]
    for p in (pipe_path, feat_path):
        if not p.is_file():
            raise ModelLoadError(f"Missing artifact file: {p}")

    expected_feat = entry.feature_schema.get("features_sha256")
    if sha256_file(feat_path) != expected_feat:
        raise ModelLoadError(f"features.json checksum mismatch for {entry.model_id}")
    try:
        features = json.loads(feat_path.read_text(encoding="utf-8"))
    except ValueError as err:
        raise ModelLoadError(f"features file is not valid JSON: {err}") from err
    if (
        not isinstance(features, list)
        or not features
        or not all(isinstance(f, str) and f for f in features)
    ):
        raise ModelLoadError("features file must be a non-empty JSON list of strings")
    if len(set(features)) != len(features):
        raise ModelLoadError("features file contains duplicate feature names")
    n = entry.feature_schema.get("n_features")
    if n is not None and n != len(features):
        raise ModelLoadError(f"n_features={n} in entry but {len(features)} in features file")

    if sha256_file(pipe_path) != entry.artifact.get("sha256"):
        raise ModelLoadError(f"Pipeline checksum mismatch for {entry.model_id}; refusing to load")
    if entry.artifact.get("format", "joblib") != "joblib":
        raise ModelLoadError(f"Unsupported artifact format {entry.artifact.get('format')!r}")

    _check_versions(entry)

    try:
        import joblib

        pipeline = joblib.load(pipe_path)
    except Exception as err:  # noqa: BLE001 - any unpickling failure is a load error
        raise ModelLoadError(f"Failed to load pipeline for {entry.model_id}: {err}") from err
    if not hasattr(pipeline, "predict_proba"):
        raise ModelLoadError(f"Pipeline for {entry.model_id} does not implement predict_proba")

    with _LOCK:
        _CACHE[key] = (pipeline, list(features))
    return pipeline, list(features)
