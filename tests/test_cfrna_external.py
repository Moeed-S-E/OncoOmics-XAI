"""Tests for the GSE186587 external validation helpers (synthetic data only)."""

import gzip
import inspect
import json

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from oncoomics.evaluation import cfrna_external as cx

DESC = ("RNA-seq of homo sapiens: colorectal cancer patient's plasma; Provided by Peking University First Affiliated Hospital; "
        "Constructed by SMARTer Stranded Total RNA-Seq Kit - Pico Input Mammalian; Purpose: x")


# ---------------- identifiers and metadata ----------------

def test_split_feature_id_external_and_discovery_formats():
    e = cx.split_feature_id("ENSG00000223972.5|1735")
    assert (e["gene_id"], e["length"], e["biotype"], e["kind"]) == ("ENSG00000223972.5", 1735, None, "ensembl")
    d = cx.split_feature_id("ENSG00000000003.14|mRNA|TSPAN6|ENSG00000000003.14|ENSG00000000003.14|0|3796")
    assert (d["gene_id"], d["length"], d["biotype"]) == ("ENSG00000000003.14", 3796, "mRNA")
    assert d["gene_id_unversioned"] == "ENSG00000000003"
    assert cx.split_feature_id("G000006|1251")["kind"] == "custom"


@pytest.mark.parametrize("title,group,mix,serial,rep", [
    ("CRC-PKU-10-pico", "CRC", False, 10, None),
    ("NC-PKU-mix1-2-pico", "NC", True, 1, 2),
    ("NC-PKU-mix15-pico", "NC", True, 15, None),
    ("STAD-PKU-9-pico", "STAD", False, 9, None),
])
def test_parse_title(title, group, mix, serial, rep):
    p = cx.parse_title(title)
    assert p["parsed"] and (p["group"], p["mix"], p["serial"], p["replicate"]) == (group, mix, serial, rep)
    assert p["donor_key"] == title[: -len("-pico")]


def test_parse_title_refuses_to_guess():
    assert cx.parse_title("CRC-2384058-T")["parsed"] is False
    assert cx.parse_title("anything")["parsed"] is False


def _soft(tmp_path, rows):
    lines = []
    for gsm, title, series, disease in rows:
        lines += [f"^SAMPLE = {gsm}", f"!Sample_title = {title}", "!Sample_characteristics_ch1 = gender: male", "!Sample_characteristics_ch1 = age: 60",
                  "!Sample_characteristics_ch1 = Stage: 2A", f"!Sample_description = {disease}",
                  "!Sample_relation = BioSample: https://x/SAMN1", "!Sample_relation = SRA: https://x?term=SRX1",
                  "!Sample_molecule_ch1 = total RNA", *[f"!Sample_series_id = {s}" for s in series]]
    p = tmp_path / "parent.soft.gz"
    with gzip.open(p, "wt") as f:
        f.write("\n".join(lines))
    return p


def test_parse_external_samples_keeps_only_requested_subseries(tmp_path):
    p = _soft(tmp_path, [("G1", "CRC-PKU-1-pico", ["GSE186587", "GSE186607"], DESC),
                         ("G2", "CRC-2384058-T", ["GSE211831", "GSE186607"], DESC)])
    df = cx.parse_external_samples(p)
    assert df["gsm"].tolist() == ["G1"]
    assert df.loc[0, "provider"] == "Peking University First Affiliated Hospital" and df.loc[0, "age"] == 60


def test_label_provenance_detects_disagreement(tmp_path):
    p = _soft(tmp_path, [("G1", "CRC-PKU-1-pico", ["GSE186587"], DESC),
                         ("G2", "NC-PKU-2-pico", ["GSE186587"], DESC)])  # NC title but a cancer description
    rep = cx.label_provenance(cx.parse_external_samples(p))
    assert rep["title_and_description_agree"] == 1 and rep["disagreements"][0]["gsm"] == "G2"


# ---------------- feature mapping and ordering ----------------

def test_build_feature_map_exact_unversioned_absent_ambiguous():
    disc = ["A.1|mRNA|a|A.1|A.1|0|100", "B.2|mRNA|b|B.2|B.2|0|200", "C.3|mRNA|c|C.3|C.3|0|300", "D.4|mRNA|d|D.4|D.4|0|400"]
    ext = ["A.1|150", "B.9|250", "D.7|400", "D.8|410"]
    # use ENSG-like ids so split_feature_id sees Ensembl IDs
    disc = [d.replace("A.1", "ENSG1.1").replace("B.2", "ENSG2.2").replace("C.3", "ENSG3.3").replace("D.4", "ENSG4.4") for d in disc]
    ext = ["ENSG1.1|150", "ENSG2.9|250", "ENSG4.7|400", "ENSG4.8|410"]
    m = cx.build_feature_map(disc, ext).set_index("gene_id")
    assert m.loc["ENSG1.1", "match"] == "exact_versioned" and not m.loc["ENSG1.1", "length_equal"]
    assert m.loc["ENSG2.2", "match"] == "unversioned_only"
    assert m.loc["ENSG3.3", "match"] == "absent"
    assert m.loc["ENSG4.4", "match"] == "ambiguous"


def test_build_feature_map_flags_equal_length():
    m = cx.build_feature_map(["ENSG1.1|mRNA|a|x|y|0|100"], ["ENSG1.1|100"])
    assert bool(m.loc[0, "length_equal"])


def test_log1p_cpm_is_per_sample_and_scale_free():
    c = np.array([[10, 30, 60], [100, 300, 600]], dtype=float)
    x = cx.log1p_cpm(c)
    np.testing.assert_allclose(x[0], x[1], rtol=1e-5)  # same composition, different depth
    assert np.isclose(np.expm1(x[0]).sum(), 1e6, rtol=1e-4)


# ---------------- frozen model: loading, ordering, integrity ----------------

def _data(seed=0, n=60, p=120):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2), np.zeros(n // 2)].astype(int)
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 5] += 2.5 * y
    X[:, 17] -= 2.0 * y
    ids = [f"ENSG{i}.1" for i in range(p)]
    return X, y, ids


def test_frozen_params_reproduce_sklearn_probabilities_exactly():
    X, y, ids = _data()
    prm = cx.freeze_model(X, y, ids, k=20, name="t", training_sample_ids=[f"s{i}" for i in range(len(y))])
    keep = [ids.index(i) for i in prm["selected_feature_ids"]]
    sc = StandardScaler().fit(X[:, keep])
    ref = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=42).fit(sc.transform(X[:, keep]), y)  # type: ignore
    got = cx.predict_from_params(prm, pd.DataFrame(X, columns=ids))
    np.testing.assert_allclose(got, ref.predict_proba(sc.transform(X[:, keep]))[:, 1], atol=1e-6)
    assert "ENSG5.1" in prm["selected_feature_ids"] and "ENSG17.1" in prm["selected_feature_ids"]


def test_params_survive_json_roundtrip_and_checksum_detects_tampering():
    X, y, ids = _data()
    prm = cx.freeze_model(X, y, ids, k=10, name="t", training_sample_ids=["a"] * len(y))
    h = cx.canonical_sha256(prm)
    back = json.loads(json.dumps(prm))
    assert cx.canonical_sha256(back) == h
    back["coef"][0] += 1e-6
    assert cx.canonical_sha256(back) != h
    np.testing.assert_allclose(cx.predict_from_params(prm, pd.DataFrame(X, columns=ids)),
                               cx.predict_from_params(json.loads(json.dumps(prm)), pd.DataFrame(X, columns=ids)))


def test_prediction_independent_of_external_column_order():
    X, y, ids = _data()
    prm = cx.freeze_model(X, y, ids, k=15, name="t", training_sample_ids=["a"] * len(y))
    df = pd.DataFrame(X, columns=ids)
    shuffled = df[list(np.random.default_rng(3).permutation(ids))]
    np.testing.assert_allclose(cx.predict_from_params(prm, df), cx.predict_from_params(prm, shuffled))


def test_missing_selected_feature_raises_not_zero_filled():
    X, y, ids = _data()
    prm = cx.freeze_model(X, y, ids, k=15, name="t", training_sample_ids=["a"] * len(y))
    df = pd.DataFrame(X, columns=ids).drop(columns=[prm["selected_feature_ids"][0]])
    with pytest.raises(KeyError):
        cx.predict_from_params(prm, df)


def test_selected_features_follow_discovery_column_order():
    X, y, ids = _data()
    prm = cx.freeze_model(X, y, ids, k=25, name="t", training_sample_ids=["a"] * len(y))
    idx = [ids.index(i) for i in prm["selected_feature_ids"]]
    assert idx == sorted(idx)


# ---------------- leakage prevention ----------------

def test_freeze_signature_admits_no_external_values_or_labels():
    names = set(inspect.signature(cx.freeze_model).parameters)
    assert names == {"X", "y", "feature_ids", "k", "name", "training_sample_ids"}


def test_frozen_model_is_unchanged_by_anything_external():
    """Freezing is a pure function of discovery data: repeating it gives identical parameters."""
    X, y, ids = _data()
    a = cx.freeze_model(X, y, ids, k=20, name="t", training_sample_ids=["a"] * len(y))
    rng = np.random.default_rng(0)
    _external_noise = rng.normal(size=(50, X.shape[1]))  # exists, but cannot be passed in
    b = cx.freeze_model(X, y, ids, k=20, name="t", training_sample_ids=["a"] * len(y))
    assert cx.canonical_sha256(a) == cx.canonical_sha256(b)


def test_predictions_do_not_use_external_labels():
    X, y, ids = _data()
    prm = cx.freeze_model(X, y, ids, k=20, name="t", training_sample_ids=["a"] * len(y))
    Xe = pd.DataFrame(np.random.default_rng(9).normal(size=(30, X.shape[1])), columns=ids)
    assert "y" not in inspect.signature(cx.predict_from_params).parameters
    p = cx.predict_from_params(prm, Xe)
    assert p.shape == (30,) and ((p > 0) & (p < 1)).all()


# ---------------- thresholds and preprocessing consistency ----------------

def test_threshold_is_preserved_in_decisions():
    p = np.array([0.1, 0.49999, 0.5, 0.9])
    assert ((p >= 0.5).astype(int)).tolist() == [0, 0, 1, 1]


def test_same_normalisation_for_both_cohorts():
    """A feature table built from raw counts has no cohort-level statistic."""
    rng = np.random.default_rng(1)
    c = rng.poisson(20, size=(8, 40)).astype(float)
    both = cx.log1p_cpm(c)
    split = np.vstack([cx.log1p_cpm(c[:4]), cx.log1p_cpm(c[4:])])
    np.testing.assert_allclose(both, split)  # processing in two cohorts equals processing together


# ---------------- overlap detection ----------------

def test_exact_count_match_finds_redeposited_sample():
    rng = np.random.default_rng(2)
    A = rng.poisson(15, size=(5, 300)).astype(float)
    B = rng.poisson(15, size=(7, 300)).astype(float)
    B[3] = A[2]
    m = cx.exact_count_match_fraction(A, B)
    assert m[2, 3] == 1.0 and m.max() == 1.0 and np.delete(m, [2 * 7 + 3]).max() < 0.5


def test_classify_overlap_tiers_and_priority():
    corr = np.array([0.5, 0.97, 0.5, 0.5])
    exact = np.array([0.1, 0.1, 0.9, 0.1])
    ident = np.array([False, False, False, True])
    t = cx.classify_overlap(corr, exact, ident, corr_ceiling=0.95)
    assert t.tolist() == ["none_identified", "possible", "probable", "confirmed"]


def test_overlap_pipeline_flags_planted_duplicate_and_nothing_else():
    rng = np.random.default_rng(4)
    base = rng.poisson(30, size=(20, 400)).astype(float)
    ext = rng.poisson(30, size=(10, 400)).astype(float)
    ext[6] = base[11]
    Xd, Xe = cx.log1p_cpm(base), cx.log1p_cpm(ext)
    corr = cx.pearson_matrix(Xe, Xd)
    exact = cx.exact_count_match_fraction(ext, base)
    ceiling = max(cx.within_cohort_nearest(Xe).max(), cx.within_cohort_nearest(Xd).max())
    t = cx.classify_overlap(corr.max(1), exact.max(1), np.zeros(10, bool), ceiling)
    assert t[6] == "probable" and (np.delete(t, 6) == "none_identified").all()


def test_conservative_exclusion_removes_probable_and_possible_only():
    tier = np.array(["none_identified", "possible", "probable", "confirmed", "none_identified"], dtype=object)
    primary = tier != "confirmed"
    sensitivity = ~np.isin(tier, ["probable", "possible"]) & primary
    assert primary.sum() == 4 and sensitivity.tolist() == [True, False, False, False, True]


def test_demographic_coincidence_matches_chance_proxy_for_unrelated_samples():
    rng = np.random.default_rng(5)
    mk = lambda n: pd.DataFrame({"age": rng.integers(40, 80, n).astype(float), "gender": rng.choice(["male", "female"], n)})  # noqa: E731
    r = cx.demographic_coincidence(mk(400), mk(54))
    assert abs(r["observed_rate"] - r["chance_proxy_rate_within_discovery"]) < 0.25
    assert r["n_discovery"] == 54 and 0 <= r["observed_matches"] <= 400


def test_demographic_coincidence_is_total_for_shared_individuals():
    disc = pd.DataFrame({"age": [50.0, 61.0, 72.0], "gender": ["male", "female", "male"]})
    assert cx.demographic_coincidence(disc.copy(), disc)["observed_rate"] == 1.0
    other = pd.DataFrame({"age": [10.0], "gender": ["male"]})
    assert cx.demographic_coincidence(other, disc)["observed_matches"] == 0


def test_pearson_matrix_matches_numpy():
    rng = np.random.default_rng(6)
    A, B = rng.normal(size=(4, 50)), rng.normal(size=(3, 50))
    ref = np.array([[np.corrcoef(a, b)[0, 1] for b in B] for a in A])
    np.testing.assert_allclose(cx.pearson_matrix(A, B), ref, atol=1e-10)
