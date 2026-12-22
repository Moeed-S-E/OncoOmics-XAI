import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from _pred_helpers import FEATURES, build_pipeline, make_data, make_model
from oncoomics.prediction import model_loader
from oncoomics.prediction.explanation import explain_full, explain_sample


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


@pytest.fixture
def fitted():
    X, y = make_data()
    return build_pipeline("logreg").fit(X, y), X, y


def test_linear_additivity_equals_logodds(tmp_path):
    entry, md, X, y = make_model(tmp_path)
    import joblib

    pipe = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib")
    for i in (0, 7, 33):
        row = X.iloc[[i]]
        exp, det = explain_full(entry, row, pipe, FEATURES)
        assert exp.supported and exp.output_space == "log-odds"
        total = det["base_value"] + det["contributions"].sum()
        np.testing.assert_allclose(total, pipe.decision_function(row)[0], atol=1e-8)
        p = 1 / (1 + np.exp(-total))
        np.testing.assert_allclose(p, pipe.predict_proba(row)[0, 1], atol=1e-8)


def test_top_k_features_fields_sorted_and_original_scale(fitted):
    pipe, X, _ = fitted
    row = X.iloc[[4]]
    exp = explain_sample({"positive_class": 1}, row, top_k=3, pipeline=pipe, features=FEATURES)
    assert exp.supported and len(exp.features) == 3
    mags = [f["magnitude"] for f in exp.features]
    assert mags == sorted(mags, reverse=True)
    selected = set(np.array(FEATURES)[pipe.named_steps["select"].get_support()])
    for f in exp.features:
        assert f["feature"] in selected
        assert f["value"] == pytest.approx(row[f["feature"]].iloc[0])  # original scale, not standardized
        assert f["direction"] == ("toward_positive" if f["contribution"] >= 0 else "toward_negative")
        assert f["magnitude"] == pytest.approx(abs(f["contribution"]))
    assert exp.method and "linear" in exp.method and exp.base_value is not None


def test_matches_shap_linear_explainer(fitted):
    shap = pytest.importorskip("shap")
    pipe, X, _ = fitted
    row = X.iloc[[10]]
    exp, det = explain_full({"positive_class": 1}, row, pipe, FEATURES)
    Z = pipe[:-1].transform(X)
    clf = pipe.named_steps["clf"]
    sv = shap.LinearExplainer(clf, Z.mean(axis=0, keepdims=True) * 0).shap_values(pipe[:-1].transform(row))
    np.testing.assert_allclose(det["contributions"], np.asarray(sv)[0], atol=1e-8)


def test_tree_model_additivity(tmp_path):
    pytest.importorskip("shap")
    entry, md, X, y = make_model(tmp_path, kind="rf", model_id="rf_v1")
    import joblib

    pipe = joblib.load(md / "tissue" / "rf_v1" / "pipeline.joblib")
    row = X.iloc[[5]]
    exp, det = explain_full(entry, row, pipe, FEATURES)
    assert exp.supported and exp.output_space == "probability" and "TreeExplainer" in exp.method
    total = det["base_value"] + det["contributions"].sum()
    np.testing.assert_allclose(total, pipe.predict_proba(row)[0, 1], atol=1e-4)


def test_limitations_always_present(fitted):
    pipe, X, _ = fitted
    exp = explain_sample({"positive_class": 1}, X.iloc[[0]], pipeline=pipe, features=FEATURES)
    text = " ".join(exp.limitations).lower()
    for word in ("causal", "specific to this model", "correlated", "mechanism"):
        assert word in text


def test_unsupported_classifier_is_reported_not_faked(fitted):
    X, y = make_data()
    pipe = Pipeline([("clf", SVC(probability=True, random_state=0))]).fit(X, y)
    exp = explain_sample({"positive_class": 1}, X.iloc[[0]], pipeline=pipe, features=FEATURES)
    assert exp.supported is False and exp.reason and exp.features == [] and exp.base_value is None


def test_unsupported_without_background(fitted):
    X, y = make_data()
    pipe = Pipeline([("clf", LogisticRegression(max_iter=500))]).fit(X, y)  # no scaler, no background
    exp = explain_sample({"positive_class": 1}, X.iloc[[0]], pipeline=pipe, features=FEATURES)
    assert exp.supported is False and "background" in exp.reason


def test_unsupported_multiple_rows_and_missing_features(fitted):
    pipe, X, _ = fitted
    assert not explain_sample({"positive_class": 1}, X.iloc[:2], pipeline=pipe, features=FEATURES).supported
    assert not explain_sample({"positive_class": 1}, X.iloc[[0]].drop(columns=["g0"]), pipeline=pipe,
                              features=FEATURES).supported


def test_non_pipeline_unsupported():
    X, y = make_data()
    clf = LogisticRegression(max_iter=300).fit(X, y)
    assert not explain_sample({"positive_class": 1}, X.iloc[[0]], pipeline=clf, features=FEATURES).supported


def test_nan_value_reported_as_none_but_still_additive():
    X, y = make_data()
    pipe = build_pipeline("logreg").fit(X, y)
    row = X.iloc[[0]].copy()
    row.iloc[0, 0] = np.nan
    exp, det = explain_full({"positive_class": 1}, row, pipe, FEATURES)
    assert exp.supported
    np.testing.assert_allclose(det["base_value"] + det["contributions"].sum(),
                               pipe.decision_function(row)[0], atol=1e-8)


def test_loader_path_via_entry(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    import oncoomics.prediction.model_loader as ml

    orig = ml.load_pipeline
    ml.load_pipeline = lambda e, *a, **k: orig(e, md, *a[1:], **k)
    try:
        exp = explain_sample(entry, X.iloc[[0]])
    finally:
        ml.load_pipeline = orig
    assert exp.supported
