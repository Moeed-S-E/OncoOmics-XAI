"""Exports and visitor-facing text added in the pre-commit review.

Models are fitted on synthetic data from ``_pred_helpers`` (software tests only). The
TCGA-style identifiers below are synthetic strings in barcode format, not real samples.
"""
import io

import pandas as pd
import pytest

from _pred_helpers import FEATURES, make_model
from oncoomics.portal.components.prediction_result import plain_summary
from oncoomics.portal.privacy import PATTERNS, redact_text
from oncoomics.prediction import model_loader
from oncoomics.prediction.batch import results_to_csv
from oncoomics.prediction.explanation import explain_sample, explanation_to_csv
from oncoomics.prediction.inference import predict_frame
from oncoomics.prediction.schemas import DISCLAIMER

SYNTHETIC_IDS = [f"TCGA-ZZ-{i:04d}-01" for i in range(3)]


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


def test_synthetic_ids_are_recognised_identifiers():
    assert all(PATTERNS["tcga_sample_barcode"].search(s) for s in SYNTHETIC_IDS)


def test_csv_pseudonymises_repository_ids_when_asked(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    df = X.iloc[:3].copy()
    df.index = SYNTHETIC_IDS
    b = predict_frame(entry, df, models_dir=md)
    redacted = results_to_csv(b, redact_text).decode()
    assert not any(s in redacted for s in SYNTHETIC_IDS)
    back = pd.read_csv(io.StringIO(redacted), comment="#")
    assert back["sample_id"].tolist() == [redact_text(s) for s in SYNTHETIC_IDS]
    # Uploads keep the submitted ids so users can match rows.
    assert all(s in results_to_csv(b).decode() for s in SYNTHETIC_IDS)


def test_explanation_csv_has_disclaimer_provenance_and_no_values(tmp_path):
    import joblib

    entry, md, X, _ = make_model(tmp_path)
    pipe = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib")
    exp = explain_sample(entry, X.iloc[[0]], top_k=4, pipeline=pipe, features=FEATURES)
    text = explanation_to_csv(exp, entry, "S0").decode()
    lines = text.splitlines()
    assert DISCLAIMER in lines[0]
    assert any(entry.artifact["sha256"] in ln for ln in lines if ln.startswith("# "))
    assert any(ln.startswith("# limitation:") for ln in lines)
    back = pd.read_csv(io.StringIO(text), comment="#")
    assert list(back.columns) == ["feature", "contribution", "magnitude", "direction"]
    assert back["feature"].tolist() == [f["feature"] for f in exp.features]
    for v in X.iloc[0].values:
        assert f"{v:.6f}" not in text


@pytest.mark.parametrize("elig", ["ready", "requires_validation", "blocked", "unavailable"])
def test_plain_summary_never_calls_score_a_risk(tmp_path, elig):
    entry, _, _, _ = make_model(tmp_path, eligibility=elig)
    text = plain_summary(entry).lower()
    assert text.startswith("in plain terms")
    assert "risk" not in text and "probability" not in text
    if elig == "requires_validation":
        assert "no group call" in text and "not a chance of having cancer" in text
