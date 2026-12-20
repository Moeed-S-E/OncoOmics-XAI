"""Regression tests for the GSE174302 cfRNA audit helpers (synthetic data only)."""

import gzip

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from oncoomics.evaluation import cfrna_audit as ca

DESC_PKU = ("cell-free RNA RNA-seq of homo sapiens: Colorectal Cancer patient's plasma; "
            "Provided by Peking University First Affiliated Hospital; Constructed by "
            "SMARTer Stranded Total RNA-Seq Kit - Pico Input Mammalian; Purpose: x")


# ---------------- metadata parsing ----------------

@pytest.mark.parametrize(
    "title,prefix,tag,number",
    [
        ("CRC-2280766", "CRC", None, "2280766"),
        ("NC_ChQ-10", "NC", "ChQ", "10"),
        ("NC_PKU-2392860", "NC", "PKU", "2392860"),
        ("ESCA_569608", "ESCA", None, "569608"),
        ("HCC_ShHW-3", "HCC", "ShHW", "3"),
    ],
)
def test_parse_title(title, prefix, tag, number):
    p = ca.parse_title(title)
    assert p["parsed"] and (p["prefix"], p["tag"], p["number"]) == (prefix, tag, number)
    assert p["number_len"] == len(number)


def test_parse_title_refuses_to_guess():
    assert ca.parse_title("12345")["parsed"] is False
    assert ca.parse_title("CRC_x_y_z")["parsed"] is False


def test_provider_parsed_from_description_only():
    assert ca.parse_provider(DESC_PKU) == "Peking University First Affiliated Hospital"
    assert ca.provider_code(ca.parse_provider(DESC_PKU)) == "PKU1H"


def test_provider_trailing_period_removed():
    d = "x; Provided by Chinese Academy of Medical Sciences and Peking Union Medical College. ; y"
    assert ca.provider_code(ca.parse_provider(d)) == "CAMS_PUMC"


def test_centre_is_never_inferred():
    """No provider phrase means no centre, even if the title carries a tag."""
    assert ca.parse_provider("RNA-seq of homo sapiens: Healthy donor's plasma; Purpose: y") is None
    assert ca.provider_code(None) is None
    t = ca.build_sample_table(pd.DataFrame({
        "gsm": ["G1"], "title": ["NC_ChQ-1"], "disease": ["Healthy donor"], "age": ["50"],
        "description": ["RNA-seq of homo sapiens: Healthy donor's plasma; Purpose: y"]}))
    assert pd.isna(t.loc[0, "centre"]) and t.loc[0, "title_tag"] == "ChQ"


def test_unknown_provider_kept_verbatim():
    assert ca.provider_code("Some New Hospital") == "Some New Hospital"


def test_library_standard_flag():
    assert ca.parse_library(DESC_PKU) == ca.STANDARD_LIBRARY
    other = "a; Constructed by NEBNext Multiplex Small RNA Library Prep Set for Illumina; z"
    t = ca.build_sample_table(pd.DataFrame({"gsm": ["G"], "title": ["NC_ChQ-1"], "disease": ["Healthy donor"], "age": ["1"], "description": [other]}))
    assert not bool(t.loc[0, "library_is_standard"])


# ---------------- label provenance ----------------

def _table(rows):
    return ca.build_sample_table(pd.DataFrame(rows))


def test_label_provenance_all_agree_and_detects_disagreement():
    good = {"gsm": "G1", "title": "CRC-1", "disease": "Colorectal Cancer patient", "age": "60", "description": DESC_PKU}
    bad = {"gsm": "G2", "title": "NC_PKU-2", "disease": "Colorectal Cancer patient", "age": "60",
           "description": DESC_PKU.replace("Colorectal Cancer patient", "Healthy donor")}
    rep = ca.label_provenance(_table([good, bad]))
    assert rep["n_samples"] == 2 and rep["all_three_agree"] == 1
    assert rep["disagreements"][0]["gsm"] == "G2"


def test_soft_parser_reads_samples(tmp_path):
    text = (
        "^SERIES = GSE1\n!Series_title = x\n"
        "^SAMPLE = GSM1\n!Sample_title = CRC-1\n!Sample_characteristics_ch1 = age: 60\n"
        "!Sample_characteristics_ch1 = disease: Colorectal Cancer patient\n!Sample_description = cell-free RNA\n"
        f"!Sample_description = {DESC_PKU}\n!Sample_relation = BioSample: https://x/SAMN1\n!Sample_relation = SRA: https://x?term=SRX1\n"
        "^SAMPLE = GSM2\n!Sample_title = NC_PKU-9\n!Sample_characteristics_ch1 = disease: Healthy donor\n"
    )
    p = tmp_path / "x.soft.gz"
    with gzip.open(p, "wt") as f:
        f.write(text)
    df = ca.parse_soft_samples(p)
    assert df["gsm"].tolist() == ["GSM1", "GSM2"]
    assert df.loc[0, "disease"] == "Colorectal Cancer patient" and df.loc[0, "biosample"] == "SAMN1"


# ---------------- duplicates ----------------

def test_duplicate_report_flags_repeats_but_allows_serial_reuse():
    rows = [
        {"gsm": "A", "title": "NC_ChQ-10", "disease": "Healthy donor", "age": "1", "description": "x"},
        {"gsm": "B", "title": "ESCA_KZ-10", "disease": "Esophagus Cancer patient", "age": "1", "description": "x"},
        {"gsm": "C", "title": "NC_ChQ-11", "disease": "Healthy donor", "age": "1", "description": "x"},
    ]
    rep = ca.duplicate_report(_table(rows))
    assert rep["duplicate_prefix_tag_number_triples"] == 0 and rep["numeric_ids_shared_by_several_samples"] == 1
    rows.append({"gsm": "D", "title": "NC_ChQ-10", "disease": "Healthy donor", "age": "1", "description": "x"})
    rep = ca.duplicate_report(_table(rows))
    assert rep["duplicate_titles"] == 1 and rep["duplicate_prefix_tag_number_triples"] == 1


# ---------------- identifier leakage control ----------------

def test_title_tag_flag_predicts_label_perfectly_by_construction():
    """Documents why the historical 'prefix/centre-tag' AUC of 1.0 is identifier leakage."""
    titles = [f"CRC-{2000000 + i}" for i in range(30)] + [f"NC_ChQ-{i}" for i in range(20)] + [f"NC_PKU-{i}" for i in range(10)]
    t = ca.build_sample_table(pd.DataFrame({"gsm": range(60), "title": titles,
                                            "disease": ["Colorectal Cancer patient"] * 30 + ["Healthy donor"] * 30,
                                            "age": ["50"] * 60, "description": ["x"] * 60}))
    y = (t["disease"] == "Colorectal Cancer patient").astype(int).to_numpy()
    X = t[["title_tag"]].notna().astype(float).to_numpy()
    assert roc_auc_score(y, ca.fold_isolated_oof(X, y, select=False)) == pytest.approx(1.0)


# ---------------- metrics ----------------

def test_strict_sens_at_spec_never_below_target_and_quantile_can_be():
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(54), np.zeros(46)].astype(int)
    p = np.r_[rng.uniform(0.3, 1.0, 54), rng.uniform(0.0, 0.8, 46)]
    s = ca.strict_sensitivity_at_specificity(y, p, 0.95)
    q = ca.quantile_sensitivity_at_specificity(y, p, 0.95)
    assert s["specificity"] >= 0.95 - 1e-9
    assert q["specificity"] < 0.95  # 46 negatives: the percentile shortcut lands at 93.5%


def test_strict_sens_at_spec_known_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.3, 0.1, 0.2, 0.4, 0.5])
    r = ca.strict_sensitivity_at_specificity(y, p, 0.75)
    # Sensitivity 0.75 is already reached with no false positives, so the strictest point is returned.
    assert r == {"sensitivity": 0.75, "specificity": 1.0}
    r2 = ca.strict_sensitivity_at_specificity(y, p, 0.5)
    assert r2["sensitivity"] == 1.0 and r2["specificity"] >= 0.5


# ---------------- split integrity and leave-one-centre-out ----------------

def test_loco_is_infeasible_when_all_positives_share_one_centre():
    centre = pd.Series(["PKU1H"] * 54 + ["PKU1H"] * 19 + ["SWH"] * 24 + ["SMMU"] * 3)
    y = np.r_[np.ones(54), np.zeros(46)].astype(int)
    rep = ca.loco_feasibility(centre, y)
    assert rep["feasible"] is False and rep["n_feasible_folds"] == 0
    held_pku = next(f for f in rep["folds"] if f["held_out_centre"] == "PKU1H")
    assert held_pku["train_pos"] == 0
    held_swh = next(f for f in rep["folds"] if f["held_out_centre"] == "SWH")
    assert held_swh["test_pos"] == 0


def test_loco_feasible_when_positives_span_centres():
    centre = pd.Series(["A"] * 40 + ["B"] * 40 + ["C"] * 40)
    y = np.tile(np.r_[np.ones(20), np.zeros(20)], 3).astype(int)
    rep = ca.loco_feasibility(centre, y)
    assert rep["feasible"] and rep["n_feasible_folds"] == 3


def test_loco_unknown_centre_not_merged_into_known():
    centre = pd.Series(["A", None, "A", None])
    rep = ca.loco_feasibility(centre, np.array([1, 0, 0, 1]), 1, 1)
    assert {f["held_out_centre"] for f in rep["folds"]} == {"A", "unknown"}


def test_centre_strata_keeps_unknown_separate():
    s = ca.centre_strata(pd.Series(["D", "D"]), pd.Series(["X", None]))
    assert s.tolist() == ["D|X", "D|unknown"]


# ---------------- fold-isolated preprocessing ----------------

def test_selection_cannot_see_validation_labels_or_values():
    """A feature that is informative only in the validation rows must not help prediction."""
    rng = np.random.default_rng(1)
    n, p = 100, 300
    y = np.r_[np.ones(50), np.zeros(50)].astype(int)
    X = rng.normal(size=(n, p)).astype(np.float32)  # pure noise: honest AUC is about 0.5
    aucs = [roc_auc_score(y, ca.fold_isolated_oof(X, y, seed=s)) for s in range(6)]
    assert np.mean(aucs) < 0.65  # selection before CV would give a much higher value


def test_selection_before_cv_would_leak_demonstration():
    """Control showing the effect the isolation prevents: selecting on all labels inflates noise AUC."""
    from sklearn.feature_selection import SelectKBest, f_classif

    rng = np.random.default_rng(2)
    y = np.r_[np.ones(50), np.zeros(50)].astype(int)
    X = rng.normal(size=(100, 2000)).astype(np.float32)
    Xl = SelectKBest(f_classif, k=50).fit_transform(X, y)  # leaky: uses all labels
    leaky = roc_auc_score(y, ca.fold_isolated_oof(Xl, y, select=False))
    honest = roc_auc_score(y, ca.fold_isolated_oof(X, y, k=50))
    assert leaky > honest + 0.15


def test_oof_reproducible_with_fixed_seed():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 80)).astype(np.float32)
    y = rng.integers(0, 2, 60)
    a = ca.fold_isolated_oof(X, y, seed=7)
    b = ca.fold_isolated_oof(X, y, seed=7)
    np.testing.assert_array_equal(a, b)


def test_every_sample_gets_exactly_one_oof_prediction():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(50, 30)).astype(np.float32)
    y = np.r_[np.ones(25), np.zeros(25)].astype(int)
    _, folds, sel, _ = ca.fold_isolated_oof(X, y, collect=True)
    assert set(folds) == {1, 2, 3, 4, 5} and len(sel) == 5 and (folds > 0).all()


def test_planted_signal_is_recovered_and_selected():
    rng = np.random.default_rng(5)
    y = np.r_[np.ones(40), np.zeros(40)].astype(int)
    X = rng.normal(size=(80, 100)).astype(np.float32)
    X[:, 3] += 3 * y
    oof, _, sel, _ = ca.fold_isolated_oof(X, y, k=5, collect=True)
    assert roc_auc_score(y, oof) > 0.9 and all(3 in s for s in sel)


def test_permutation_null_is_centred_near_chance_and_reproducible():
    rng = np.random.default_rng(6)
    X = rng.normal(size=(40, 60)).astype(np.float32)
    y = np.r_[np.ones(20), np.zeros(20)].astype(int)
    a = ca.permutation_auc_null(X, y, n_perm=15, seed=1)
    b = ca.permutation_auc_null(X, y, n_perm=15, seed=1)
    assert a == b and 0.35 < a["null_mean"] < 0.65 and a["min_possible_p"] == pytest.approx(1 / 16)


# ---------------- feature tests ----------------

def test_bh_fdr_matches_known_values():
    q = ca.bh_fdr(np.array([0.01, 0.02, 0.03, 0.5]))
    np.testing.assert_allclose(q, [0.04, 0.04, 0.04, 0.5])
    assert (q >= np.array([0.01, 0.02, 0.03, 0.5])).all() and q.max() <= 1


def test_two_group_feature_test_finds_planted_feature():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(60, 50))
    a = np.r_[np.ones(30), np.zeros(30)].astype(bool)
    X[a, 4] += 3
    t = ca.two_group_feature_test(X, a, ~a)
    assert t["q"].idxmin() == 4 and t.loc[4, "delta"] > 2 and t.loc[4, "q"] < 0.01


def test_annotation_flags():
    fm = pd.DataFrame({"gene_symbol": ["TP53", "TP53", "RP11-123A1.2", "ENSG0000001", "ACTB"]})
    f = ca.annotation_flags(fm)
    assert f["symbol_duplicated"].tolist() == [True, True, False, False, False]
    assert f.loc[2, "clone_based_name"] and f.loc[3, "symbol_is_ensembl_id"] and not f.loc[4, "unreliable"]
