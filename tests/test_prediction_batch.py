import io

import numpy as np
import pandas as pd
import pytest

from _pred_helpers import make_model
from oncoomics.prediction import model_loader
from oncoomics.prediction.batch import results_to_csv, results_to_frame
from oncoomics.prediction.inference import predict_frame
from oncoomics.prediction.schemas import DISCLAIMER


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


@pytest.fixture
def batch(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    df = X.iloc[:5].copy().astype(object)
    df.iloc[2, 1] = "bad"
    return entry, X, df, predict_frame(entry, df, models_dir=md)


def test_frame_preserves_order_and_all_rows(batch):
    entry, X, df, b = batch
    f = results_to_frame(b)
    assert list(f["sample_id"]) == list(df.index) and len(f) == 5
    row = f[f.sample_id == df.index[2]].iloc[0]
    assert row["status"] == "rejected" and row["error"] and pd.isna(row["score"])
    assert (f[f.status == "ok"]["score"].between(0, 1)).all()


def test_frame_has_provenance_columns(batch):
    entry, _, _, b = batch
    f = results_to_frame(b)
    for c in ["model_id", "model_version", "model_sha256", "preprocessing_version", "feature_schema_hash",
              "prediction_id", "timestamp_utc", "validation_status", "score_type"]:
        assert c in f.columns
    r = f.iloc[0]
    assert r.model_id == entry.model_id and r.model_version == "1.0"
    assert r.model_sha256 == entry.artifact["sha256"]
    assert r.preprocessing_version == "pp-1"
    assert r.feature_schema_hash == entry.feature_schema["features_sha256"]
    assert f["prediction_id"].is_unique


def test_csv_leading_disclaimer_and_roundtrip(batch):
    _, _, df, b = batch
    raw = results_to_csv(b)
    assert isinstance(raw, bytes)
    lines = raw.decode().splitlines()
    assert lines[0].startswith("# ") and DISCLAIMER in lines[0]
    n_comment = sum(1 for ln in lines if ln.startswith("# "))
    back = pd.read_csv(io.StringIO(raw.decode()), comment="#")
    assert len(back) == 5 and list(back["sample_id"]) == list(df.index)
    assert all(ln.startswith("# ") for ln in lines[:n_comment])


def test_csv_contains_no_raw_feature_values_or_names(batch):
    _, X, df, b = batch
    text = results_to_csv(b).decode()
    cols = results_to_frame(b).columns
    assert not any(c.startswith("g") and c[1:].isdigit() for c in cols)
    for v in X.iloc[0].values[:3]:
        assert f"{v:.6f}" not in text


def test_correspondence_after_shuffle(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    sub = X.iloc[:6].sample(frac=1, random_state=3)
    f = results_to_frame(predict_frame(entry, sub, models_dir=md)).set_index("sample_id")
    g = results_to_frame(predict_frame(entry, X.iloc[:6], models_dir=md)).set_index("sample_id")
    assert list(f.index) == list(sub.index)
    np.testing.assert_allclose(f.loc[g.index, "score"], g["score"])
