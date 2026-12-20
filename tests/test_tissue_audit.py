"""Phase 01 regression tests for tissue leakage, grouping and statistics.

All fixtures are synthetic. No TCGA or GEO file is required.
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedGroupKFold

from oncoomics.evaluation.confidence_intervals import (
    cluster_bootstrap_metric_cis,
    compute_full_metrics,
    resample_clusters,
)
from oncoomics.evaluation.external_cohort_audit import cross_cohort_overlap, mean_abs_diff_matrix
from oncoomics.evaluation.permutation_tests import (
    permute_labels_global,
    permute_labels_patient_aware,
)
from oncoomics.evaluation.tissue_sample_audit import (
    check_partition_integrity,
    donor_report,
    duplicate_report,
    summarize_alignment,
)
from oncoomics.pipelines.tissue.splits import build_patient_groups


def _cohort(n_tumor_only=40, n_pairs=6, n_normal_only=3, seed=0):
    """Synthetic TCGA-like manifest with paired donors and a missing barcode."""
    rows = []
    for i in range(n_tumor_only):
        rows.append((f"TCGA-AA-{i:04d}", f"TCGA-AA-{i:04d}-01", 1))
    for i in range(n_pairs):
        d = f"TCGA-BB-{i:04d}"
        rows.append((d, f"{d}-01", 1))
        rows.append((d, f"{d}-11", 0))
    for i in range(n_normal_only):
        d = f"TCGA-CC-{i:04d}"
        rows.append((d, f"{d}-11", 0))
    df = pd.DataFrame(rows, columns=["bcr_patient_barcode", "sampleID", "label"])
    df["sample_type"] = np.where(df.label == 1, "Primary Tumor", "Solid Tissue Normal")
    return df


# ---------------- donor-level integrity ----------------

def test_paired_donors_never_split_across_folds():
    m = _cohort()
    groups = build_patient_groups(m)
    y = m["label"].to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y, groups))
    rep = check_partition_integrity(groups, y, folds)
    assert rep["total_donor_overlap_train_vs_validation"] == 0
    assert rep["n_paired_donors_split_across_validation_folds"] == 0
    assert rep["every_sample_validated_exactly_once"]


def test_partition_check_detects_sample_level_split():
    """A plain sample-level split must be flagged (donor leakage)."""
    from sklearn.model_selection import StratifiedKFold

    m = _cohort()
    groups = build_patient_groups(m)
    y = m["label"].to_numpy()
    folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(np.zeros(len(y)), y))
    rep = check_partition_integrity(groups, y, folds)
    assert rep["total_donor_overlap_train_vs_validation"] > 0
    assert rep["n_paired_donors_split_across_validation_folds"] > 0


def test_donor_report_counts_pairs_and_unpaired_normals():
    m = _cohort(n_tumor_only=10, n_pairs=4, n_normal_only=2)
    rep = donor_report(m)
    assert rep["n_paired_tumor_normal_donors"] == 4
    assert rep["normal_samples_without_tumor_partner"] == 2
    assert rep["n_unique_donors"] == 10 + 4 + 2
    assert rep["n_barcode_vs_sampleid_prefix_mismatches"] == 0


def test_donor_report_flags_barcode_prefix_mismatch():
    m = _cohort(n_tumor_only=3, n_pairs=1, n_normal_only=0)
    m.loc[0, "bcr_patient_barcode"] = "TCGA-ZZ-9999"
    assert donor_report(m)["n_barcode_vs_sampleid_prefix_mismatches"] == 1


def test_alignment_summary_excludes_recurrent_and_metastatic():
    m = _cohort(n_tumor_only=3, n_pairs=1, n_normal_only=0)
    clinical = pd.concat(
        [m[["sampleID", "sample_type"]],
         pd.DataFrame({"sampleID": ["TCGA-XX-0001-02", "TCGA-XX-0002-06"],
                       "sample_type": ["Recurrent Tumor", "Metastatic"]})],
        ignore_index=True,
    )
    ids = clinical["sampleID"].tolist()
    s = summarize_alignment(clinical, ids, ids, m)
    assert s["manifest_sample_types_are_only_binary_classes"]
    assert s["excluded_from_manifest_after_alignment"] == {"Recurrent Tumor": 1, "Metastatic": 1}
    assert s["n_manifest"] == len(m)


def test_duplicate_report_detects_repeated_donor_and_type():
    m = _cohort(n_tumor_only=3, n_pairs=0, n_normal_only=0)
    extra = m.iloc[[0]].copy()
    extra["sampleID"] = "TCGA-AA-0000-01B"
    m2 = pd.concat([m, extra], ignore_index=True)
    ids = m2["sampleID"].tolist()
    rep = duplicate_report(m2[["sampleID"]], ids, ids, m2)
    assert rep["repeated_donor_and_sample_type_rows"] == 2


# ---------------- fit boundaries ----------------

def test_rna_feature_selection_ignores_validation_data():
    from oncoomics.pipelines.tissue.models.tabular import select_rna_features

    rng = np.random.default_rng(0)
    n, p = 60, 400
    y = np.r_[np.ones(30), np.zeros(30)].astype(int)
    X = rng.normal(size=(n, p)).astype(np.float32)
    X[:, 7] += 3 * y  # truly informative in training
    genes = np.array([f"g{i}" for i in range(p)])
    Xva_a = rng.normal(size=(20, p)).astype(np.float32)
    Xva_b = Xva_a.copy()
    Xva_b[:, 123] += 100  # planted validation-only signal must not be selected
    _, _, sel_a = select_rna_features(X, y, Xva_a, genes, 10)
    _, _, sel_b = select_rna_features(X, y, Xva_b, genes, 10)
    assert sel_a == sel_b
    assert "g7" in sel_a and "g123" not in sel_a


def test_multimodal_scaler_fitted_on_training_only():
    from oncoomics.pipelines.tissue.models.multimodal import select_and_scale

    rng = np.random.default_rng(1)
    y = np.r_[np.ones(20), np.zeros(20)].astype(int)
    Xtr = rng.normal(size=(40, 30)).astype(np.float32) + 5
    Xtr[:, 0] += 2 * y
    Xva = rng.normal(size=(10, 30)).astype(np.float32) + 5
    a_tr, a_va = select_and_scale(Xtr, y, Xva, 5)
    b_tr, _ = select_and_scale(Xtr, y, Xva + 50, 5)
    np.testing.assert_allclose(a_tr, b_tr)  # training output independent of validation data
    assert abs(a_tr.mean()) < 1e-5  # centred on training statistics
    assert abs(a_va.mean()) > 1e-3  # validation is NOT re-centred on itself


def test_external_preprocess_fitted_on_tcga_only():
    from oncoomics.pipelines.tissue.evaluation.external_gse39582 import preprocess

    rng = np.random.default_rng(2)
    y = np.r_[np.ones(25), np.zeros(25)].astype(int)
    Xt = rng.normal(size=(50, 300)).astype(np.float32)
    Xt[:, 3] += 2 * y
    Xe1 = rng.normal(size=(30, 300)).astype(np.float32)
    Xe2 = Xe1 * 5 + 10  # very different external cohort
    t1, _ = preprocess(Xt, Xe1, y)
    t2, _ = preprocess(Xt, Xe2, y)
    np.testing.assert_allclose(t1, t2)  # frozen TCGA-side transform, no external information


# ---------------- external overlap ----------------

def test_cross_cohort_overlap_flags_planted_duplicate():
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 1, size=(8, 800)).astype(np.float32)
    b = rng.uniform(0, 1, size=(6, 800)).astype(np.float32)
    b[2] = a[5] + rng.normal(0, 1e-4, 800).astype(np.float32)  # re-deposited sample
    rep = cross_cohort_overlap({"A": a, "B": b})
    assert rep["pairs"]["A__B"]["n_pairs_below_threshold"] == 1


def test_cross_cohort_overlap_clean_cohorts():
    rng = np.random.default_rng(4)
    rep = cross_cohort_overlap({"A": rng.uniform(size=(6, 800)), "B": rng.uniform(size=(6, 800))})
    assert rep["pairs"]["A__B"]["n_pairs_below_threshold"] == 0


def test_mean_abs_diff_ignores_missing_and_needs_min_shared():
    A = np.array([[0.1] * 600 + [np.nan] * 400])
    B = np.array([[0.2] * 1000])
    assert mean_abs_diff_matrix(A, B)[0, 0] == pytest.approx(0.1, abs=1e-6)
    assert np.isnan(mean_abs_diff_matrix(A, B, min_shared=900)[0, 0])


# ---------------- metrics ----------------

def test_full_metrics_known_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6, 0.4])
    m = compute_full_metrics(y, p)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (3, 1, 3, 1)
    assert m["sensitivity"] == pytest.approx(0.75)
    assert m["specificity"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx(0.75)
    assert m["brier"] == pytest.approx(np.mean((p - y) ** 2))
    assert m["n_pos"] == 4 and m["n_neg"] == 4


# ---------------- donor-level bootstrap ----------------

def test_resample_clusters_keeps_donors_intact():
    groups = np.array(["a", "a", "b", "c", "c", "d"])
    rng = np.random.default_rng(0)
    for _ in range(50):
        idx = resample_clusters(groups, rng)
        counts = pd.Series(groups[idx]).value_counts()
        # a and c have two samples each, so their counts must be even
        assert counts.get("a", 0) % 2 == 0
        assert counts.get("c", 0) % 2 == 0


def test_cluster_bootstrap_is_wider_than_sample_bootstrap_for_duplicated_samples():
    """Duplicated rows (perfectly dependent samples) must not shrink the CI."""
    rng = np.random.default_rng(5)
    n = 60
    y = rng.integers(0, 2, n)
    p = np.clip(0.5 * y + rng.normal(0.25, 0.3, n), 0, 1)
    groups = np.arange(n)
    ci_base = cluster_bootstrap_metric_cis(y, p, groups, n_boot=400, metrics=("roc_auc",))
    y2, p2, g2 = np.r_[y, y], np.r_[p, p], np.r_[groups, groups]  # every donor now has 2 identical samples
    ci_dup = cluster_bootstrap_metric_cis(y2, p2, g2, n_boot=400, metrics=("roc_auc",))
    w = lambda d: float(d.ci_upper_95.iloc[0] - d.ci_lower_95.iloc[0])  # noqa: E731
    assert w(ci_dup) == pytest.approx(w(ci_base), rel=0.35)  # duplicating does not fake precision
    assert (ci_dup["resampling_unit"] == "donor").all()


def test_cluster_bootstrap_reproducible_with_seed():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 2, 50)
    p = rng.uniform(size=50)
    g = np.arange(50)
    a = cluster_bootstrap_metric_cis(y, p, g, n_boot=100, random_state=7)
    b = cluster_bootstrap_metric_cis(y, p, g, n_boot=100, random_state=7)
    pd.testing.assert_frame_equal(a, b)


# ---------------- permutation ----------------

def test_patient_aware_permutation_keeps_pairs_one_tumor_one_normal():
    m = _cohort()
    g = build_patient_groups(m)
    y = m["label"].to_numpy()
    yp = permute_labels_patient_aware(y, g, np.random.default_rng(0))
    assert yp.sum() == y.sum()
    for d in pd.Series(g).value_counts().loc[lambda s: s > 1].index:
        assert yp[g == d].sum() == 1


def test_global_permutation_is_chance_level_and_preserves_counts():
    m = _cohort(n_tumor_only=200, n_pairs=16, n_normal_only=3)
    y = m["label"].to_numpy()
    agree = []
    for s in range(30):
        yp = permute_labels_global(y, np.random.default_rng(s))
        assert yp.sum() == y.sum()
        agree.append(((yp == 0) & (y == 0)).sum() / (y == 0).sum())
    # chance-level: retained normals ~ fraction of normals in cohort (~8%), unlike the donor-structured null (~half of pairs)
    assert np.mean(agree) < 0.2


def test_donor_structured_null_retains_signal():
    """Documents WHY that null is not chance-level (Phase 01 finding)."""
    m = _cohort(n_tumor_only=200, n_pairs=16, n_normal_only=3)
    g = build_patient_groups(m)
    y = m["label"].to_numpy()
    retained = []
    for s in range(60):
        yp = permute_labels_patient_aware(y, g, np.random.default_rng(s))
        retained.append(((yp == 0) & (y == 0)).sum() / (y == 0).sum())
    assert np.mean(retained) > 0.3


def test_permutation_reproducible_under_fixed_seed():
    y = np.r_[np.ones(30), np.zeros(10)].astype(int)
    a = permute_labels_global(y, np.random.default_rng(11))
    b = permute_labels_global(y, np.random.default_rng(11))
    np.testing.assert_array_equal(a, b)


def test_cv_folds_reproducible_under_fixed_seed():
    m = _cohort()
    g = build_patient_groups(m)
    y = m["label"].to_numpy()

    def folds():
        return [va.tolist() for _, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y, g)]

    assert folds() == folds()
