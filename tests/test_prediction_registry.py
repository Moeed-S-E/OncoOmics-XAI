"""Tests for the model registry and loader. All fixtures are SYNTHETIC (tiny random models)."""
from __future__ import annotations

import copy
import hashlib
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from oncoomics.prediction import model_loader
from oncoomics.prediction.model_loader import ModelLoadError, load_pipeline
from oncoomics.prediction.registry import (
    build_registry_index,
    can_predict,
    get_model,
    list_models,
    load_registry,
    load_registry_with_errors,
    validate_entry,
)
from oncoomics.prediction.schemas import SCHEMA_VERSION, ModelEntry

FEATURES = ["synthetic_f1", "synthetic_f2", "synthetic_f3"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_synthetic_model(
    models_dir: Path, model_id="synthetic_model_v1", eligibility="ready", **overrides
) -> dict:
    import sklearn

    d = models_dir / "tissue" / model_id
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 3))
    y = (X[:, 0] > 0).astype(int)
    pipe = Pipeline([("imp", SimpleImputer()), ("clf", LogisticRegression())]).fit(X, y)
    joblib.dump(pipe, d / "pipeline.joblib")
    (d / "features.json").write_text(json.dumps(FEATURES))
    entry = {
        "model_id": model_id,
        "name": "Synthetic test model",
        "engine": "tissue",
        "target": "synthetic",
        "class_labels": {"0": "neg", "1": "pos"},
        "positive_class": 1,
        "training_dataset": "synthetic random data",
        "feature_schema": {
            "n_features": 3,
            "features_file": "features.json",
            "features_sha256": _sha(d / "features.json"),
            "feature_type": "synthetic",
            "value_scale": "none",
        },
        "preprocessing": {"version": "synthetic-1", "description": "imputer", "steps": ["imp"]},
        "artifact": {
            "pipeline_file": "pipeline.joblib",
            "sha256": _sha(d / "pipeline.joblib"),
            "format": "joblib",
            "library_versions": {"scikit-learn": sklearn.__version__},
        },
        "model_version": "1.0.0",
        "eligibility": eligibility,
        "eligibility_reason": "synthetic fixture",
        "score_type": "model_score",
        "threshold": 0.5,
        "metrics": {},
        "validation": {"methodology": "none", "grouping": "none", "external_validation": "none", "reproduced": False},
        "limitations": ["synthetic"],
        "schema_version": SCHEMA_VERSION,
    }
    entry.update(overrides)
    (d / "entry.json").write_text(json.dumps(entry))
    return entry


@pytest.fixture(autouse=True)
def _clear_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


def test_load_registry_and_get(tmp_path):
    make_synthetic_model(tmp_path)
    reg = load_registry(tmp_path)
    assert list(reg) == ["synthetic_model_v1"]
    assert isinstance(get_model("synthetic_model_v1", tmp_path), ModelEntry)
    assert [e.model_id for e in list_models(tmp_path)] == ["synthetic_model_v1"]
    with pytest.raises(KeyError):
        get_model("nope", tmp_path)


def test_empty_models_dir(tmp_path):
    assert load_registry(tmp_path) == {}


@pytest.mark.parametrize(
    "mutation, text",
    [
        ({"schema_version": 99}, "unsupported schema_version"),
        ({"eligibility": "maybe"}, "eligibility"),
        ({"eligibility_reason": "  "}, "eligibility_reason"),
        ({"threshold": 1.5}, "threshold"),
        ({"threshold": -0.1}, "threshold"),
        ({"score_type": "magic"}, "score_type"),
        ({"engine": "other"}, "engine"),
        ({"positive_class": 7}, "positive_class"),
    ],
)
def test_validate_entry_rejects(tmp_path, mutation, text):
    entry = make_synthetic_model(tmp_path)
    entry.update(mutation)
    errs = validate_entry(entry)
    assert errs and any(text in e for e in errs)


def test_validate_entry_missing_field(tmp_path):
    entry = make_synthetic_model(tmp_path)
    del entry["target"]
    assert any("missing required field: target" in e for e in validate_entry(entry))


def test_validate_entry_valid(tmp_path):
    assert validate_entry(make_synthetic_model(tmp_path), tmp_path / "tissue" / "synthetic_model_v1") == []


def test_missing_artifact_reported(tmp_path):
    make_synthetic_model(tmp_path)
    (tmp_path / "tissue" / "synthetic_model_v1" / "pipeline.joblib").unlink()
    entries, errors = load_registry_with_errors(tmp_path)
    assert entries == {}
    (errs,) = errors.values()
    assert any("missing pipeline file" in e for e in errs)


def test_blocked_model_needs_no_artifact(tmp_path):
    make_synthetic_model(tmp_path, eligibility="blocked", threshold=None)
    (tmp_path / "tissue" / "synthetic_model_v1" / "pipeline.joblib").unlink()
    assert "synthetic_model_v1" in load_registry(tmp_path)


def test_invalid_json_and_bad_version_do_not_break_others(tmp_path):
    make_synthetic_model(tmp_path)
    bad = tmp_path / "tissue" / "broken"
    bad.mkdir()
    (bad / "entry.json").write_text("{not json")
    make_synthetic_model(tmp_path, model_id="synthetic_old", schema_version=0)
    entries, errors = load_registry_with_errors(tmp_path)
    assert list(entries) == ["synthetic_model_v1"]
    assert len(errors) == 2


def test_directory_must_match_model_id(tmp_path):
    make_synthetic_model(tmp_path)
    p = tmp_path / "tissue" / "synthetic_model_v1" / "entry.json"
    data = json.loads(p.read_text())
    data["model_id"] = "other"
    p.write_text(json.dumps(data))
    assert load_registry(tmp_path) == {}


def test_build_registry_index(tmp_path):
    make_synthetic_model(tmp_path)
    out = build_registry_index(tmp_path)
    assert out == tmp_path / "registry.json"
    data = json.loads(out.read_text())
    assert [m["model_id"] for m in data["models"]] == ["synthetic_model_v1"]
    assert "generated_utc" in data
    assert "joblib" not in json.dumps(data["models"]).replace('"format": "joblib"', "").replace(
        "pipeline.joblib", ""
    )


@pytest.mark.parametrize(
    "elig, preview, expected",
    [
        ("ready", False, True),
        ("ready", True, True),
        ("requires_validation", False, False),
        ("requires_validation", True, True),
        ("requires_retraining", False, False),
        ("requires_retraining", True, False),
        ("blocked", True, False),
        ("unavailable", True, False),
    ],
)
def test_can_predict(tmp_path, elig, preview, expected):
    make_synthetic_model(tmp_path, eligibility=elig, threshold=0.5)
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    ok, reason = can_predict(entry, allow_research_preview=preview)
    assert ok is expected
    assert reason


def test_loading_does_not_change_eligibility(tmp_path):
    make_synthetic_model(tmp_path, eligibility="requires_validation")
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    load_pipeline(entry, tmp_path, allow_research_preview=True)
    assert entry.eligibility == "requires_validation"
    assert can_predict(entry)[0] is False


def test_load_pipeline_ok_and_cached(tmp_path):
    make_synthetic_model(tmp_path)
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    pipe, feats = load_pipeline(entry, tmp_path)
    assert feats == FEATURES
    assert pipe.predict_proba(np.zeros((1, 3))).shape == (1, 2)
    pipe2, _ = load_pipeline(entry, tmp_path)
    assert pipe2 is pipe


def test_load_refuses_ineligible(tmp_path):
    make_synthetic_model(tmp_path, eligibility="requires_validation")
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    with pytest.raises(ModelLoadError):
        load_pipeline(entry, tmp_path)


def test_pipeline_checksum_mismatch(tmp_path):
    make_synthetic_model(tmp_path)
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    with (tmp_path / "tissue" / "synthetic_model_v1" / "pipeline.joblib").open("ab") as fh:
        fh.write(b"tamper")
    with pytest.raises(ModelLoadError, match="checksum"):
        load_pipeline(entry, tmp_path)


def test_features_checksum_mismatch(tmp_path):
    make_synthetic_model(tmp_path)
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    (tmp_path / "tissue" / "synthetic_model_v1" / "features.json").write_text(json.dumps(FEATURES[::-1]))
    with pytest.raises(ModelLoadError, match="features.json checksum"):
        load_pipeline(entry, tmp_path)


def test_sklearn_major_mismatch_raises(tmp_path):
    entry_d = make_synthetic_model(tmp_path)
    entry = ModelEntry(**copy.deepcopy(entry_d))
    entry.artifact["library_versions"] = {"scikit-learn": "0.20.0"}
    with pytest.raises(ModelLoadError, match="major version"):
        load_pipeline(entry, tmp_path)


def test_sklearn_minor_mismatch_warns(tmp_path):
    import sklearn

    entry = ModelEntry(**make_synthetic_model(tmp_path))
    entry.artifact["library_versions"] = {"scikit-learn": sklearn.__version__.split(".")[0] + ".0.0-x"}
    if entry.artifact["library_versions"]["scikit-learn"] == sklearn.__version__:
        pytest.skip("versions identical")
    with pytest.warns(model_loader.ModelLibraryVersionWarning):
        load_pipeline(entry, tmp_path)


def test_missing_file_raises(tmp_path):
    make_synthetic_model(tmp_path)
    entry = load_registry(tmp_path)["synthetic_model_v1"]
    (tmp_path / "tissue" / "synthetic_model_v1" / "pipeline.joblib").unlink()
    with pytest.raises(ModelLoadError, match="Missing"):
        load_pipeline(entry, tmp_path)


def test_no_warning_when_versions_match(tmp_path):
    entry = ModelEntry(**make_synthetic_model(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("error", model_loader.ModelLibraryVersionWarning)
        load_pipeline(entry, tmp_path)
