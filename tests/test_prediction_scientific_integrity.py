import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from _pred_helpers import make_data, make_model
from oncoomics.pipelines.tissue.splits import build_patient_groups, validate_patient_split
from oncoomics.prediction import model_loader
from oncoomics.prediction.inference import predict_frame


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


def _manifest():
    # 4 donors, two samples each (tumor + paired normal) for donors A and B
    return pd.DataFrame({
        "sampleID": ["A-01", "A-11", "B-01", "B-11", "C-01", "D-01"],
        "bcr_patient_barcode": ["A", "A", "B", "B", "C", "D"],
    })


def test_patient_split_rejects_donor_overlap():
    groups = build_patient_groups(_manifest())
    with pytest.raises(ValueError, match="leakage"):
        validate_patient_split(groups, np.array([0, 2, 4]), np.array([1, 5]))  # A-11 vs A-01 share donor A


def test_patient_split_accepts_disjoint_donors():
    groups = build_patient_groups(_manifest())
    validate_patient_split(groups, np.array([0, 1, 4]), np.array([2, 3, 5]))


def test_grouped_cv_has_no_donor_overlap():
    groups = build_patient_groups(_manifest())
    for tr, va in GroupKFold(n_splits=3).split(np.zeros(6), groups=groups):
        validate_patient_split(groups, tr, va)


class SpyScaler(BaseEstimator, TransformerMixin):
    fit_calls: list = []

    def fit(self, X, y=None):
        SpyScaler.fit_calls.append(np.asarray(X).copy())
        self.mean_ = np.asarray(X).mean(axis=0)
        return self

    def transform(self, X):
        return np.asarray(X) - self.mean_


def test_preprocessing_fit_only_on_training_rows():
    from sklearn.model_selection import cross_val_predict

    X, y = make_data(40)
    SpyScaler.fit_calls = []
    pipe = Pipeline([("spy", SpyScaler()), ("clf", LogisticRegression(max_iter=300))])
    train = np.arange(0, 30)
    test = np.arange(30, 40)
    pipe.fit(X.iloc[train], y[train])
    assert len(SpyScaler.fit_calls) == 1 and SpyScaler.fit_calls[0].shape[0] == 30
    # predicting never refits, and the fitted statistic equals the training-only mean
    pipe.predict_proba(X.iloc[test])
    assert len(SpyScaler.fit_calls) == 1
    np.testing.assert_allclose(pipe.named_steps["spy"].mean_, X.iloc[train].to_numpy().mean(axis=0))
    assert not np.allclose(pipe.named_steps["spy"].mean_, X.to_numpy().mean(axis=0))
    # in CV each fit sees only its training fold
    SpyScaler.fit_calls = []
    cross_val_predict(pipe, X, y, cv=4, method="predict_proba")
    assert [c.shape[0] for c in SpyScaler.fit_calls] == [30] * 4


def test_inference_never_refits_pipeline(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    import joblib

    pipe = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib")
    before = pipe.named_steps["scaler"].mean_.copy()
    predict_frame(entry, X.iloc[:3] + 100.0, models_dir=md)
    after = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib").named_steps["scaler"].mean_
    np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize("elig", ["blocked", "unavailable", "requires_retraining"])
def test_blocked_like_models_cannot_predict_even_with_preview(tmp_path, elig):
    entry, md, X, _ = make_model(tmp_path, eligibility=elig)
    with pytest.raises(Exception):
        predict_frame(entry, X.iloc[:2], models_dir=md, allow_research_preview=True)


def test_requires_validation_blocked_by_default(tmp_path):
    entry, md, X, _ = make_model(tmp_path, eligibility="requires_validation")
    with pytest.raises(Exception):
        predict_frame(entry, X.iloc[:2], models_dir=md)


def test_disclaimer_present_on_every_output(tmp_path):
    from oncoomics.prediction.schemas import DISCLAIMER

    entry, md, X, _ = make_model(tmp_path)
    b = predict_frame(entry, X.iloc[:2].astype(object).assign(g0="x"), models_dir=md)  # all rejected
    assert b.disclaimer == DISCLAIMER and all(r.disclaimer == DISCLAIMER for r in b.results)


def _claims_external(d: dict) -> list[str]:
    hits = []
    for field in ("name", "target", "eligibility_reason"):
        if "external validation" in str(d.get(field, "")).lower() and "no external" not in str(d.get(field, "")).lower():
            hits.append(field)
    ev = str(d.get("validation", {}).get("external_validation", "none")).strip().lower()
    negated = ev in {"", "none", "not_performed", "not_evaluated", "not performed", "not evaluated", "n/a", "no"} or ev.startswith(
        ("none", "not ", "not_", "no ")
    )
    if not negated and ev:
        hits.append("validation.external_validation")
    return hits


def test_synthetic_entry_claim_checker_detects_claims():
    assert _claims_external({"validation": {"external_validation": "performed"}})
    assert not _claims_external({"validation": {"external_validation": "none"}, "name": "x"})


@pytest.mark.parametrize("v", ["none", "None", "", "not_performed", "not_evaluated", "none (external cohorts lack required genes)"])
def test_claim_checker_ignores_negative_values(v):
    assert not _claims_external({"validation": {"external_validation": v}})


@pytest.mark.parametrize("v", ["performed", "partial (same hospital)", "completed"])
def test_claim_checker_flags_affirmative_values(v):
    assert _claims_external({"validation": {"external_validation": v}})


def test_real_registry_no_external_validation_claim_without_external_metrics():
    from oncoomics.prediction.registry import load_registry

    entries = load_registry()
    if not entries:
        pytest.skip("no real model entries yet")
    for mid, e in entries.items():
        d = e.to_dict()
        if not (d["metrics"].get("external") or []):
            assert not _claims_external(d), f"{mid} claims external validation without external metrics"
            assert not any("externally validated" in s.lower() and "not" not in s.lower() for s in d["limitations"])


def test_real_registry_ready_models_have_reason_and_threshold():
    from oncoomics.prediction.registry import can_predict, load_registry

    entries = load_registry()
    if not entries:
        pytest.skip("no real model entries yet")
    for mid, e in entries.items():
        ok, reason = can_predict(e)
        assert reason
        if e.eligibility in {"blocked", "unavailable", "requires_retraining"}:
            assert not ok, mid
        if ok:
            assert e.threshold is not None, mid
