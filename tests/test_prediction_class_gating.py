"""Class calls are given only by ``ready`` models; research previews return scores only.

All models here are fitted on synthetic data from ``_pred_helpers`` (software tests only).
"""
import io
from dataclasses import asdict

import numpy as np
import pandas as pd
import pytest

from _pred_helpers import FEATURES, make_model
from oncoomics.prediction import model_loader, provenance
from oncoomics.prediction.batch import results_to_csv
from oncoomics.prediction.explanation import explain_sample
from oncoomics.prediction.inference import predict_frame
from oncoomics.prediction.schemas import CLASS_WITHHELD_NOTE, DISCLAIMER

REQUIRED_DISCLAIMER = (
    "This output is an experimental machine-learning research classification. It is not a medical "
    "diagnosis, screening result, or clinical risk estimate and must not be used for medical decisions."
)


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


def test_disclaimer_is_the_required_wording():
    assert DISCLAIMER == REQUIRED_DISCLAIMER


def test_research_preview_withholds_class_but_keeps_real_score(tmp_path):
    import joblib

    entry, md, X, _ = make_model(tmp_path, eligibility="requires_validation")
    b = predict_frame(entry, X.iloc[:4], models_dir=md, allow_research_preview=True)
    pipe = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib")
    expected = pipe.predict_proba(X.iloc[:4])[:, list(pipe.classes_).index(1)]
    np.testing.assert_allclose([r.score for r in b.results], expected)
    for r in b.results:
        assert r.predicted_class is None and r.predicted_label is None
        assert r.class_note == CLASS_WITHHELD_NOTE


def test_ready_model_still_assigns_class(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    for r in predict_frame(entry, X.iloc[:4], models_dir=md).results:
        assert r.predicted_class == (1 if r.score >= 0.5 else 0) and r.class_note is None


def test_input_fingerprint_recorded_and_matches_scored_input(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    b = predict_frame(entry, X.iloc[:3], models_dir=md)
    assert b.provenance["input_sha256"] == provenance.input_fingerprint(X.iloc[:3][FEATURES])
    assert b.results[0].provenance["input_sha256"] == b.provenance["input_sha256"]


def test_preview_csv_carries_disclaimer_flag_and_note_per_row(tmp_path):
    entry, md, X, _ = make_model(tmp_path, eligibility="requires_validation")
    b = predict_frame(entry, X.iloc[:3], models_dir=md, allow_research_preview=True)
    text = results_to_csv(b).decode()
    assert REQUIRED_DISCLAIMER in text.splitlines()[0]
    back = pd.read_csv(io.StringIO(text), comment="#")
    assert back["research_preview"].tolist() == [True] * 3
    assert back["predicted_label"].isna().all()
    assert (back["class_note"] == CLASS_WITHHELD_NOTE).all()
    for v in X.iloc[0].values[:3]:
        assert f"{v:.6f}" not in text


def test_explanation_extra_fields_survive_asdict(tmp_path):
    import joblib

    entry, md, X, _ = make_model(tmp_path)
    pipe = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib")
    exp = explain_sample(entry, X.iloc[[0]], top_k=3, pipeline=pipe, features=FEATURES)
    assert exp.supported and len(exp.features) == 3
    d = asdict(exp)
    np.testing.assert_allclose(d["model_output"], pipe.decision_function(X.iloc[[0]])[0], atol=1e-8)
    total = d["base_value"] + sum(f["contribution"] for f in d["features"]) + d["other_contribution"]
    np.testing.assert_allclose(total, d["model_output"], atol=1e-8)
