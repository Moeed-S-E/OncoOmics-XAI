import numpy as np
import pytest

from _pred_helpers import FEATURES, make_model
from oncoomics.prediction.inference import predict_frame
from oncoomics.prediction import model_loader
from oncoomics.prediction.schemas import DISCLAIMER


@pytest.fixture(autouse=True)
def _fresh_cache():
    model_loader.clear_cache()
    yield
    model_loader.clear_cache()


def test_basic_prediction_and_class_mapping(tmp_path):
    entry, md, X, y = make_model(tmp_path)
    b = predict_frame(entry, X.iloc[:6], models_dir=md)
    assert b.n_submitted == 6 and b.n_succeeded == 6 and b.n_rejected == 0
    assert [r.sample_id for r in b.results] == list(X.index[:6])
    for r in b.results:
        assert r.status == "ok" and 0 <= r.score <= 1
        assert r.predicted_class == (1 if r.score >= 0.5 else 0)
        assert r.predicted_label == {0: "Normal", 1: "Tumor"}[r.predicted_class]
        assert r.disclaimer == DISCLAIMER and r.in_training_data is None
        assert r.provenance["artifact_sha256"] == entry.artifact["sha256"]
    assert b.disclaimer == DISCLAIMER


def test_score_matches_pipeline_positive_column(tmp_path):
    import joblib

    entry, md, X, _ = make_model(tmp_path)
    pipe = joblib.load(md / "tissue" / entry.model_id / "pipeline.joblib")
    b = predict_frame(entry, X.iloc[:5], models_dir=md)
    expected = pipe.predict_proba(X.iloc[:5])[:, list(pipe.classes_).index(1)]
    np.testing.assert_allclose([r.score for r in b.results], expected)


def test_score_type_defaults_to_model_score_and_respects_calibrated(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    assert predict_frame(entry, X.iloc[:2], models_dir=md).results[0].score_type == "model_score"
    entry2, md2, X2, _ = make_model(tmp_path / "c", score_type="probability_calibrated")
    assert predict_frame(entry2, X2.iloc[:2], models_dir=md2).results[0].score_type == "probability_calibrated"


def test_threshold_none_assigns_no_class(tmp_path):
    entry, md, X, _ = make_model(tmp_path, threshold=None)
    r = predict_frame(entry, X.iloc[:3], models_dir=md).results
    assert all(x.score is not None and x.predicted_class is None and x.predicted_label is None for x in r)


def test_rejected_rows_kept_with_reason(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    df = X.iloc[:4].copy().astype(object)
    df.iloc[1, 0] = "abc"
    df.iloc[2, 3] = np.inf
    b = predict_frame(entry, df, models_dir=md)
    assert b.n_submitted == 4 and b.n_rejected == 2 and b.n_succeeded == 2
    assert [r.sample_id for r in b.results] == list(df.index)
    st = {r.sample_id: r for r in b.results}
    for sid in (df.index[1], df.index[2]):
        assert st[sid].status == "rejected" and st[sid].error and st[sid].score is None
    assert st[df.index[0]].status == "ok"


def test_missing_feature_rejects_all_rows_not_dropped(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    b = predict_frame(entry, X.iloc[:3].drop(columns=[FEATURES[0]]), models_dir=md)
    assert b.n_submitted == 3 and b.n_rejected == 3 and not b.validation.ok
    assert all(r.status == "rejected" and "missing" in r.error for r in b.results)


def test_duplicate_ids_rejected_not_silently_dropped(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    df = X.iloc[:3].copy()
    df.index = ["a", "a", "b"]
    b = predict_frame(entry, df, models_dir=md)
    assert b.n_submitted == 3 and b.n_succeeded == 0


def test_nan_values_handled_by_pipeline_not_inference(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    df = X.iloc[:2].copy()
    df.iloc[0, 0] = np.nan
    b = predict_frame(entry, df, models_dir=md)
    assert b.n_succeeded == 2 and b.validation.n_missing_values == 1


def test_in_training_data_flag_existing_vs_upload(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    sub = X.iloc[[0, 70]]
    ex = predict_frame(entry, sub, source="existing_sample", models_dir=md)
    assert [r.in_training_data for r in ex.results] == [True, False]
    up = predict_frame(entry, sub, source="upload", models_dir=md)
    assert [r.in_training_data for r in up.results] == [None, None]


def test_sample_id_col(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    df = X.iloc[:3].reset_index(drop=True)
    df["sid"] = ["x", "y", "z"]
    b = predict_frame(entry, df, sample_id_col="sid", models_dir=md)
    assert [r.sample_id for r in b.results] == ["x", "y", "z"] and b.n_succeeded == 3


def test_deterministic_scores(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    a = [r.score for r in predict_frame(entry, X.iloc[:10], models_dir=md).results]
    b = [r.score for r in predict_frame(entry, X.iloc[:10], models_dir=md).results]
    assert a == b


def test_row_order_independent_scores(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    fwd = {r.sample_id: r.score for r in predict_frame(entry, X.iloc[:8], models_dir=md).results}
    rev = {r.sample_id: r.score for r in predict_frame(entry, X.iloc[:8][::-1], models_dir=md).results}
    assert fwd == pytest.approx(rev)


def test_extra_and_shuffled_columns_aligned_by_name(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    base = predict_frame(entry, X.iloc[:3], models_dir=md).results
    df = X.iloc[:3][FEATURES[::-1]].copy()
    df["junk"] = 1.0
    b = predict_frame(entry, df, models_dir=md)
    np.testing.assert_allclose([r.score for r in b.results], [r.score for r in base])


@pytest.mark.parametrize("elig", ["blocked", "unavailable", "requires_retraining", "requires_validation"])
def test_ineligible_models_cannot_predict(tmp_path, elig):
    entry, md, X, _ = make_model(tmp_path, eligibility=elig)
    with pytest.raises(Exception):
        predict_frame(entry, X.iloc[:2], models_dir=md)


def test_requires_validation_only_with_explicit_preview(tmp_path):
    entry, md, X, _ = make_model(tmp_path, eligibility="requires_validation")
    b = predict_frame(entry, X.iloc[:2], models_dir=md, allow_research_preview=True)
    assert b.n_succeeded == 2 and b.provenance["research_preview"] is True


def test_tampered_artifact_refused(tmp_path):
    entry, md, X, _ = make_model(tmp_path)
    p = md / "tissue" / entry.model_id / "pipeline.joblib"
    p.write_bytes(p.read_bytes() + b"x")
    with pytest.raises(Exception):
        predict_frame(entry, X.iloc[:2], models_dir=md)


# ---- sample_sources against real interim parquet files (skipped when data is absent) ----
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _src_entry(tmp_path, matrix, manifest, id_column=None, labels=None):
    import json

    entry, md, X, _ = make_model(tmp_path)
    src = {"dataset": "real", "matrix_file": str(REPO / matrix), "manifest_file": str(REPO / manifest)}
    if id_column:
        src["id_column"] = id_column
    entry.sample_sources = [src]
    return entry


@pytest.mark.skipif(not (REPO / "data/interim/tissue/rna_expression.parquet").exists(), reason="no interim data")
def test_sample_sources_tissue_real_files(tmp_path):
    from oncoomics.prediction import sample_sources as ss

    entry = _src_entry(tmp_path, "data/interim/tissue/rna_expression.parquet", "data/interim/tissue/sample_manifest.parquet", "sampleID")
    entry.training_sample_ids_file = None
    s = ss.list_samples(entry)
    assert len(s) == 297 and set(s.columns) >= {"sample_id", "label", "dataset", "in_training_data"}
    assert set(s["label"].dropna()) == {"Normal", "Tumor"}
    ids = list(s["sample_id"][[5, 1, 100]])
    feats = ["ARHGEF10L", "HIF3A", "SELP"]
    f = ss.load_sample_frame(entry, ids, features=feats)
    assert list(f.index) == ids and list(f.columns) == feats and f.notna().all().all()
    assert "label" not in f.columns and list(f.attrs["sample_info"].index) == ids
    assert f.attrs["sample_info"]["dataset"].iloc[0] == "real"
    with pytest.raises(KeyError):
        ss.load_sample_frame(entry, ["nope"], features=feats)


@pytest.mark.skipif(not (REPO / "data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet").exists(), reason="no interim data")
def test_sample_sources_cfdna_real_files_with_training_flag(tmp_path):
    from oncoomics.prediction import sample_sources as ss

    entry = _src_entry(tmp_path, "data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet",
                       "data/interim/liquid_biopsy/gse124600_manifest.parquet")
    s = ss.list_samples(entry)
    assert len(s) == 268
    first = s["sample_id"].iloc[:2].tolist()
    (tmp_path / "models/tissue/synthetic_v1/training_samples.json").write_text(__import__("json").dumps(first[:1]))
    s = ss.list_samples(entry, models_dir=tmp_path / "models")
    assert s["in_training_data"].iloc[0] == True and s["in_training_data"].iloc[1] == False  # noqa: E712
    names = __import__("pyarrow.parquet", fromlist=["x"]).ParquetFile(
        REPO / "data/interim/liquid_biopsy/gse124600_log1p_umepm.parquet").schema_arrow.names[:3]
    f = ss.load_sample_frame(entry, first, features=names)
    assert list(f.columns) == names and len(f) == 2
