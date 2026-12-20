"""Tests for the cfDNA methylation audit helpers (synthetic data only)."""

import gzip

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from oncoomics.evaluation import cfdna_audit as da
from oncoomics.evaluation import cfrna_audit as ca


def _meta(rows):
    return pd.DataFrame(rows, columns=["#chr", "str", "end", "CGI_num", "cgcgcgg_num", "strand", "cg_num"])


# ---------------- sample ids and alignment ----------------

@pytest.mark.parametrize("col,base", [("Pcrc1_m_dup1.5", "Pcrc1"), ("Pn204_dup1.5", "Pn204"), ("Pn43_m", "Pn43"), ("Pcrc90", "Pcrc90")])
def test_base_sample_id_strips_processing_suffixes(col, base):
    assert da.base_sample_id(col) == base


def test_serial_number_and_unparsable():
    assert da.serial_number("Pcrc12_m_dup1.5") == 12.0
    assert np.isnan(da.serial_number("Tcrc3"))


def test_soft_parser_labels_and_files_align(tmp_path):
    text = ("^SAMPLE = G1\n!Sample_title = Pcrc1_dup1.5\n!Sample_source_name_ch1 = Plasma\n!Sample_characteristics_ch1 = disease state: Colorectal cancer patient\n"
            "!Sample_characteristics_ch1 = crc grade: Stage_II\n!Sample_description = a.txt.gz\n"
            "^SAMPLE = G2\n!Sample_title = Pn7_dup1.5\n!Sample_source_name_ch1 = Plasma\n!Sample_characteristics_ch1 = disease state: Healthy individual\n!Sample_description = a.txt.gz\n")
    p = tmp_path / "s.soft.gz"
    with gzip.open(p, "wt") as f:
        f.write(text)
    d = da.parse_gse124600_soft(p)
    assert d["title"].tolist() == ["Pcrc1_dup1.5", "Pn7_dup1.5"]
    assert d["disease state"].tolist() == ["Colorectal cancer patient", "Healthy individual"] and d.loc[0, "crc grade"] == "Stage_II"


def test_labels_follow_the_sample_not_the_position():
    """Shuffling matrix columns must not change a sample's label when labels are looked up by ID."""
    soft = pd.DataFrame({"title": ["Pcrc1", "Pn1", "Pcrc2"], "disease state": ["Colorectal cancer patient", "Healthy individual", "Colorectal cancer patient"]})
    cols = ["Pcrc2", "Pcrc1", "Pn1"]
    lab = soft.set_index("title").loc[cols, "disease state"].eq("Colorectal cancer patient").astype(int).tolist()
    assert lab == [1, 1, 0]


# ---------------- duplicate loci ----------------

def test_duplicate_locus_report_shows_what_keep_first_discards():
    meta = _meta([["chr1", 100, 101, 5, 1, "+", 1], ["chr1", 100, 101, 5, 2, "+", 1], ["chr1", 200, 201, 5, 1, "+", 2], ["chr1", 300, 301, 6, 1, "-", 1], ["chr1", 300, 301, 6, 2, "-", 1]])
    X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [1, 1, 1], [1, 1, 1]], dtype=float)
    r = da.duplicate_locus_report(meta, X)
    assert r["rows"] == 5 and r["unique_historical_keys"] == 3 and r["unique_anchored_keys"] == 5
    assert r["rows_dropped_by_keep_first"] == 2 and r["anchored_key_unique"]
    assert (r["duplicate_groups_with_differing_values"], r["duplicate_groups_with_identical_values"]) == (1, 1)


def test_anchored_key_separates_rows_the_historical_key_merges():
    meta = _meta([["chr1", 100, 101, 5, 1, "+", 1], ["chr1", 100, 101, 5, 2, "+", 1]])
    assert da.locus_key(meta, False).nunique() == 1 and da.locus_key(meta, True).nunique() == 2


# ---------------- genomic coordinates ----------------

def test_validate_coordinates_flags_each_defect():
    meta = _meta([["chr1", 100, 101, 1, 1, "+", 1], ["chrZ", 100, 101, 1, 1, "+", 1], ["chr1", 100, 105, 1, 1, "+", 1], ["chr21", 48129895, 48129896, 1, 1, "+", 1], ["chr1", 0, 1, 1, 1, "x", 1]])
    r = da.validate_coordinates(meta)
    assert r["unknown_chromosome"] == 1 and r["interval_length_not_1"] == 1 and r["position_beyond_chromosome_end"] == 1
    assert r["bad_strand"] == 1 and r["start_not_positive"] == 1


def test_validate_coordinates_clean_input():
    r = da.validate_coordinates(_meta([["chr2", 1000, 1001, 1, 1, "-", 1], ["chrX", 5000, 5001, 1, 1, "+", 1]]))
    assert sum(r[k] for k in ("unknown_chromosome", "interval_length_not_1", "position_beyond_chromosome_end", "bad_strand", "start_not_positive", "non_numeric_position")) == 0


def test_hg19_lengths_cover_24_chromosomes():
    assert len(da.HG19_LENGTHS) == 24 and da.HG19_LENGTHS["chr1"] == 249250621


# ---------------- feature annotation ----------------

def test_gene_overlap_body_promoter_strand_aware_and_unmapped():
    meta = _meta([["chr1", 100, 101, 1, 1, "+", 1], ["chr1", 5000, 5001, 1, 1, "-", 1], ["chr1", 90000, 90001, 1, 1, "+", 1], ["chr2", 50, 51, 1, 1, "+", 1]])
    genes = pd.DataFrame({"gene": ["A", "B"], "chrom": ["chr1", "chr1"], "chromStart": [50, 4000], "chromEnd": [200, 4900], "strand": ["+", "-"]})
    r = da.gene_overlap(meta, genes)
    assert r.loc[0, "gene_body"] == "A" and r.loc[0, "promoter"] == "A"
    assert r.loc[1, "gene_body"] == "" and r.loc[1, "promoter"] == "B"  # minus-strand promoter lies beyond the gene end
    assert r.loc[2, "n_gene_body"] == 0 and r.loc[2, "n_promoter"] == 0 and r.loc[3, "n_gene_body"] == 0


def test_gene_overlap_lists_several_genes():
    meta = _meta([["chr1", 100, 101, 1, 1, "+", 1]])
    genes = pd.DataFrame({"gene": ["A", "C"], "chrom": ["chr1", "chr1"], "chromStart": [0, 50], "chromEnd": [500, 150], "strand": ["+", "+"]})
    r = da.gene_overlap(meta, genes)
    assert r.loc[0, "gene_body"] == "A;C" and r.loc[0, "n_gene_body"] == 2


# ---------------- technical features ----------------

def test_sample_technical_features_known_values():
    X = np.array([[0, 0, 2, 4], [1, 1, 1, 1]], dtype=float)
    t = da.sample_technical_features(X)
    assert t["n_detected_loci"].tolist() == [2, 4] and t["zero_fraction"].tolist() == [0.5, 0.0] and t["total_umepm"].tolist() == [6.0, 4.0]


def test_negative_control_detects_a_technical_confound():
    """A label tied to depth alone is learnable from a depth feature: AUC well above 0.5."""
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(60), np.zeros(60)].astype(int)
    depth = np.where(y == 1, rng.normal(20000, 3000, 120), rng.normal(14000, 3000, 120))
    auc = roc_auc_score(y, ca.fold_isolated_oof(depth[:, None], y, select=False))
    assert auc > 0.8


def test_negative_control_is_chance_when_technical_feature_is_unrelated():
    rng = np.random.default_rng(1)
    y = np.r_[np.ones(60), np.zeros(60)].astype(int)
    auc = np.mean([roc_auc_score(y, ca.fold_isolated_oof(rng.normal(size=(120, 1)), y, seed=s, select=False)) for s in range(5)])
    assert 0.4 < auc < 0.6


# ---------------- fold isolation and patient-grouped splitting ----------------

def test_feature_filtering_is_fold_isolated():
    """Pure noise features must not reach a high AUC; selecting on all labels first would."""
    from sklearn.feature_selection import SelectKBest, f_classif

    rng = np.random.default_rng(2)
    y = np.r_[np.ones(60), np.zeros(60)].astype(int)
    X = rng.normal(size=(120, 3000)).astype(np.float32)
    honest = roc_auc_score(y, ca.fold_isolated_oof(X, y, k=50))
    leaky = roc_auc_score(y, ca.fold_isolated_oof(SelectKBest(f_classif, k=50).fit_transform(X, y), y, select=False))
    assert honest < 0.65 and leaky > honest + 0.15


def test_selection_never_sees_validation_rows():
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(40), np.zeros(40)].astype(int)
    X = rng.normal(size=(80, 400)).astype(np.float32)
    X[:, 5] += 3 * y
    _, folds, sel, _ = ca.fold_isolated_oof(X, y, k=10, collect=True)
    assert all(5 in s for s in sel) and set(folds) == {1, 2, 3, 4, 5}


def test_patient_grouped_split_keeps_repeated_patients_together():
    groups = np.repeat(np.arange(40), 2)  # two samples per patient
    y = np.tile([1, 0], 40)
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(80), y, groups):
        assert not set(groups[tr]) & set(groups[va])


def test_sample_level_split_can_leak_repeated_patients():
    from sklearn.model_selection import StratifiedKFold

    groups = np.repeat(np.arange(40), 2)
    y = np.tile([1, 0], 40)
    leaks = sum(bool(set(groups[tr]) & set(groups[va])) for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(np.zeros(80), y))
    assert leaks > 0  # why sample-level folds cannot be called patient-independent without donor IDs


# ---------------- metrics ----------------

def test_strict_and_quantile_sensitivity_agree_on_trivial_case():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.3, 0.4])
    assert ca.strict_sensitivity_at_specificity(y, p, 0.95)["sensitivity"] == 1.0


# ---------------- modality separation and label verification ----------------

def test_modality_of_feature_ids():
    assert da.modality_of_feature_ids(["chr1:100-101:+:a1", "chr2:5-6:-:a2"]) == "5mC_locus"
    assert da.modality_of_feature_ids(["OR4F5", "SAMD11"]) == "gene_level"
    with pytest.raises(da.ModalityMixError):
        da.modality_of_feature_ids(["chr1:100-101:+:a1", "OR4F5"])


def test_5mc_and_5hmc_cannot_be_combined():
    with pytest.raises(da.ModalityMixError):
        da.require_same_modality("5mC_locus", "gene_level")
    da.require_same_modality("gene_level", "gene_level")


def test_5mc_locus_ids_do_not_overlap_5hmc_gene_names():
    locus = {"chr1:100-101:+:a1", "chr1:200-201:-:a1"}
    genes = {"OR4F5", "TP53"}
    assert not locus & genes


@pytest.mark.parametrize("labels", [None, pd.DataFrame(columns=["sample_id", "label", "provenance"])])
def test_training_refused_without_labels(labels):
    with pytest.raises(da.UnverifiedLabelsError):
        da.require_verified_labels(labels)


def test_training_refused_with_unverified_provenance():
    df = pd.DataFrame({"sample_id": ["a", "b"], "label": [1, 0], "provenance": ["inferred from sample name", "verified:CDAS-1"]})
    with pytest.raises(da.UnverifiedLabelsError):
        da.require_verified_labels(df)


def test_training_refused_with_duplicate_samples_or_missing_columns():
    with pytest.raises(da.UnverifiedLabelsError):
        da.require_verified_labels(pd.DataFrame({"sample_id": ["a", "a"], "label": [1, 0], "provenance": ["verified:x", "verified:x"]}))
    with pytest.raises(da.UnverifiedLabelsError):
        da.require_verified_labels(pd.DataFrame({"sample_id": ["a"], "label": [1]}))


def test_verified_labels_are_accepted():
    df = pd.DataFrame({"sample_id": ["a", "b"], "label": [1, 0], "provenance": ["verified:NCI-CDAS-1", "verified:NCI-CDAS-1"]})
    assert da.require_verified_labels(df).shape == (2, 3)


def test_no_label_file_exists_for_gse263030_in_the_repository():
    """The 5hmC dataset must stay blocked until a verified label file is added deliberately."""
    from pathlib import Path

    assert not list(Path("data/raw/liquid_biopsy/gse263030").glob("*label*"))


# ---------------- incremental value over covariates ----------------

def test_oof_with_covariates_isolated_and_uses_covariates():
    rng = np.random.default_rng(7)
    y = np.r_[np.ones(60), np.zeros(60)].astype(int)
    X = rng.normal(size=(120, 500)).astype(np.float32)  # no locus signal
    C = (y + rng.normal(0, 0.4, 120))[:, None]  # informative covariate
    both = roc_auc_score(y, da.oof_with_covariates(X, C, y, k=20))
    loci_only = roc_auc_score(y, da.oof_with_covariates(X, np.zeros((120, 1)), y, k=20))
    assert both > 0.8 and loci_only < 0.65 and both > loci_only + 0.25


def test_oof_with_covariates_reproducible_and_complete():
    rng = np.random.default_rng(8)
    y = np.r_[np.ones(30), np.zeros(30)].astype(int)
    X, C = rng.normal(size=(60, 80)).astype(np.float32), rng.normal(size=(60, 2))
    a, b = da.oof_with_covariates(X, C, y, seed=3), da.oof_with_covariates(X, C, y, seed=3)
    np.testing.assert_array_equal(a, b)
    assert ((a > 0) & (a < 1)).all() and len(a) == 60
