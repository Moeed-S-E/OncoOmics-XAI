"""Tests for the plasma multiomics integration package (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from oncoomics.integration.plasma_multiomics import donors as dn
from oncoomics.integration.plasma_multiomics import evidence as ev
from oncoomics.integration.plasma_multiomics import fusion as fu
from oncoomics.integration.plasma_multiomics import mapping as mp
from oncoomics.integration.plasma_multiomics import registry as rg


def _spec(ds, modality="cfRNA", status="implemented", ready="evidence_only", cohort="C1", reason=""):
    return rg.ModalitySpec(ds, modality, "plasma", "x", "hg38", "gene", status, ready, cohort, reason)


REG = {
    "A": _spec("A", "cfRNA", "internally_evaluated", "ready_for_evidence_integration", "C1"),
    "B": _spec("B", "MeDIP", "implemented", "evidence_only", "C2"),
    "C": _spec("C", "CNV", "implemented", "evidence_only", "C2"),
    "H": _spec("H", "5hmC", "blocked", "blocked", "C3", "no labels"),
    "D": _spec("D", "miRNA", "deferred", "deferred", "C2", "deferred"),
}


# ---------------- registry and modality separation ----------------

def test_blocked_or_deferred_dataset_cannot_be_ready():
    with pytest.raises(ValueError):
        _spec("X", status="blocked", ready="evidence_only")
    with pytest.raises(ValueError):
        _spec("X", status="deferred", ready="ready_for_evidence_integration")


def test_unknown_status_rejected():
    with pytest.raises(ValueError):
        _spec("X", status="validated")
    with pytest.raises(ValueError):
        _spec("X", ready="fusion")


def test_status_and_readiness_are_different_vocabularies():
    """They share only the words 'blocked' and 'deferred'; the rest are specific to one meaning."""
    assert set(rg.DATASET_STATUSES) & set(rg.READINESS) == {"blocked", "deferred"}
    assert {"internally_evaluated", "externally_validated", "implemented"}.isdisjoint(rg.READINESS)
    assert {"evidence_only", "ready_for_evidence_integration", "ready_for_matched_donor_fusion"}.isdisjoint(rg.DATASET_STATUSES)
    s = _spec("X", status="internally_evaluated", ready="evidence_only")
    assert s.dataset_status != s.integration_readiness


def test_resolve_contributors_reports_missing_and_blocked():
    r = rg.resolve_contributors(["A", "B", "H", "D", "Z"], REG)
    assert r["contributing"] == ["A", "B"] and set(r["excluded"]) == {"H", "D", "Z"} and r["complete"] is False
    assert "no labels" in r["excluded"]["H"]


def test_missing_modality_never_gives_a_complete_result():
    assert rg.resolve_contributors(["A", "H"], REG)["complete"] is False
    assert rg.resolve_contributors(["A", "B"], REG)["complete"] is True
    assert rg.resolve_contributors([], REG)["complete"] is False


def test_strict_mode_raises_for_blocked():
    with pytest.raises(rg.BlockedModalityError):
        rg.resolve_contributors(["A", "H"], REG, strict=True)


def test_modality_types_are_distinct_and_preserved():
    assert rg.modality_types(REG, ["A", "B", "C"]) == {"cfRNA", "MeDIP", "CNV"}


# ---------------- sample and donor alignment ----------------

def _records():
    return pd.DataFrame({
        "dataset": ["R", "M", "W", "R", "M", "R", "M", "R", "M", "W"],
        "title": ["CRC-PKU-1-pico", "CRC-PKU-1-me", "CRC-PKU-1-wgs", "NC-PKU-9-pico", "NC-PKU-9-me", "NC-PKU-mix3-pico", "NC-PKU-mix3-me", "CRC-PKU-5-pico", "CRC-PKU-7-me", "CRC-PKU-5-wgs"],
        "gender": ["male", "Male", "male", "female", "female", "female", "female", "male", "male", "female"],
        "age": [60, 60, 60, 39, 39, 55, 55, 70, 61, 70],
        "stage": ["3A", "3a", "3A", "No stage (healthy donor)", "No stage (healthy donor)", "No stage (healthy donor)", "No stage (healthy donor)", "2A", "1", "2A"],
    })


def test_parse_depositor_key():
    p = dn.parse_depositor_key("CRC-PKU-10-pico")
    assert (p["key"], p["assay"], p["group"], p["kind"], p["is_pool"]) == ("CRC-PKU-10", "pico", "CRC", "serial", False)
    q = dn.parse_depositor_key("NC-PKU-mix1-2-me")
    assert q["is_pool"] and q["kind"] == "pool" and q["key"] == "NC-PKU-mix1-2"
    assert dn.parse_depositor_key("CRC-2384058-T")["kind"] == "hospital_number"


def test_normalisation_makes_case_and_text_differences_irrelevant():
    assert dn.normalise_stage("3A") == dn.normalise_stage("3a") == "3a"
    assert dn.normalise_stage("No stage (healthy donor)") == "none" and dn.normalise_stage("Null") is None
    assert dn.normalise_gender("Male") == dn.normalise_gender("male") == "male" and dn.normalise_gender("unknown") is None


def test_key_concordance_detects_conflicts():
    t = dn.build_sample_table(_records())
    c = dn.key_concordance(t)
    assert bool(c.loc["CRC-PKU-1", "concordant"]) and bool(c.loc["NC-PKU-9", "concordant"])
    t2 = t.copy()
    t2.loc[t2["title"] == "CRC-PKU-1-wgs", "age"] = 61
    t2["age_n"] = pd.to_numeric(t2["age"])
    assert not bool(dn.key_concordance(t2).loc["CRC-PKU-1", "concordant"])


def test_build_sample_table_replaces_preexisting_alignment_columns():
    rec = _records().assign(key="old", assay="old", group="old", kind="old", is_pool=True)
    t = dn.build_sample_table(rec)
    assert "key" in t and t["key"].nunique() > 1
    assert t["key"].tolist().count("CRC-PKU-1") == 3


def test_pair_alignment_tiers_and_no_manufactured_matches():
    t = dn.build_sample_table(_records())
    r = dn.pair_alignment(t, "R", "M", study_design_documents_matching=True)
    assert r["keys"]["CRC-PKU-1"] == "confirmed" and r["keys"]["NC-PKU-9"] == "confirmed"
    assert r["keys"]["NC-PKU-mix3"] == "pool_level"  # a pool is never a confirmed individual
    assert "CRC-PKU-5" not in r["keys"] and "CRC-PKU-7" not in r["keys"]  # different keys are never matched by similarity
    assert r["unmatched_a"] == 1 and r["unmatched_b"] == 1


def test_without_documentation_matches_are_only_probable():
    t = dn.build_sample_table(_records())
    r = dn.pair_alignment(t, "R", "M", study_design_documents_matching=False)
    assert r["tiers"]["confirmed"] == 0 and r["tiers"]["probable"] == 3


def test_discordant_metadata_downgrades_to_possible():
    rec = _records()
    rec.loc[rec["title"] == "NC-PKU-9-me", "gender"] = "male"
    t = dn.build_sample_table(rec)
    assert dn.pair_alignment(t, "R", "M", True)["keys"]["NC-PKU-9"] == "possible"


def test_duplicate_donor_detection_within_a_dataset():
    rec = pd.concat([_records(), _records().iloc[[0]].assign(title="CRC-PKU-1-pico")], ignore_index=True)
    d = dn.duplicate_keys_within_dataset(dn.build_sample_table(rec))
    assert d.to_dict("records") == [{"dataset": "R", "key": "CRC-PKU-1", "n": 2}]
    assert dn.duplicate_keys_within_dataset(dn.build_sample_table(_records())).empty


def test_donor_overlap_assertion():
    dn.assert_no_donor_overlap(["a", "b"], ["c"])
    with pytest.raises(ValueError, match="donor leakage"):
        dn.assert_no_donor_overlap(["a", "b"], ["b", "c"])


# ---------------- genomic compatibility and feature mapping ----------------

def test_genome_compatibility():
    assert mp.genome_compatibility("hg38", "hg38") == "compatible"
    assert mp.genome_compatibility("hg19", "hg38") == "liftover_required"
    assert mp.genome_compatibility(None, "hg38") == "unknown"
    with pytest.raises(ValueError):
        mp.require_same_build("hg19", "hg38")
    mp.require_same_build("hg38", "hg38")


def test_mapping_record_has_all_required_fields_and_unmapped_flag():
    r = mp.mapping_record("f1", None, "rule", "src", "v1", "hg19", "unmapped", coordinate="chr1:1-2")
    for k in ("original_feature_id", "original_coordinate", "reference_genome", "annotation_source", "annotation_version", "mapping_rule", "mapped_entity", "mapping_confidence", "unmapped"):
        assert k in r
    assert r["unmapped"] is True and r["original_coordinate"] == "chr1:1-2"
    with pytest.raises(ValueError):
        mp.mapping_record("f", "G", "r", "s", "v", "hg19", "certain")


def test_ensembl_to_symbol_flags_unmapped_and_ambiguous_symbols():
    table = pd.DataFrame({"gene_id": ["E1.1", "E2.1", "E3.1"], "gene_symbol": ["TP53", "DUP", "DUP"]})
    r = mp.ensembl_to_symbol(["E1.1", "E2.1", "E3.1", "E9.1"], table, "src", "v", "hg38").set_index("original_feature_id")
    assert r.loc["E1.1", "mapping_confidence"] == "direct_identifier" and r.loc["E1.1", "mapped_entity"] == "TP53"
    assert r.loc["E2.1", "mapping_confidence"] == "multiple_genes"
    assert bool(r.loc["E9.1", "unmapped"]) and pd.isna(r.loc["E9.1", "mapped_entity"])


def test_loci_to_gene_records_priority_and_unmapped():
    meta = pd.DataFrame({"#chr": ["chr1", "chr1", "chr1"], "str": [10, 20, 30], "end": [11, 21, 31]}, index=[0, 1, 2])
    ov = pd.DataFrame({"gene_body": ["G1", "", ""], "promoter": ["P1", "G2;G3", ""]}, index=[0, 1, 2])
    meta["id"] = ["a", "b", "c"]
    r = mp.loci_to_gene_records(meta, ov, "id", "src", "v", "hg19").set_index("original_feature_id")
    assert r.loc["a", "mapped_entity"] == "P1" and r.loc["a", "mapping_confidence"] == "promoter_overlap"
    assert r.loc["b", "mapping_confidence"] == "multiple_genes" and bool(r.loc["c", "unmapped"])
    assert r.loc["a", "original_coordinate"] == "chr1:10-11"


def test_gene_level_collapse_never_counts_multigene_features_for_one_gene():
    stats = pd.DataFrame({"feature": ["f1", "f2", "f3"], "q": [0.01, 0.2, 0.001], "p": [0.001, 0.05, 0.0001], "delta": [1.0, -1.0, 2.0]})
    m = pd.DataFrame({"original_feature_id": ["f1", "f2", "f3"], "mapped_entity": ["G", "G", "H;I"], "mapping_confidence": ["promoter_overlap"] * 2 + ["multiple_genes"], "unmapped": [False, False, False]})
    g = mp.gene_level_from_features(stats, m)
    assert g["gene"].tolist() == ["G"] and g.loc[0, "q"] == 0.01 and g.loc[0, "n_features"] == 2


# ---------------- evidence aggregation, disagreement, confidence ----------------

def _rows(gene, items):
    return pd.DataFrame([{"gene": gene, "dataset": d, "effect": e, "p": q / 2, "q": q, "n_case": 30, "n_control": 25, "mapping_confidence": "direct_identifier", "confounding_flags": f} for d, e, q, f in items])


def test_concordant_support_from_two_modalities():
    r = ev.aggregate_gene(_rows("G", [("A", 1.2, 0.01, []), ("B", 0.8, 0.02, [])]), REG, ["A", "B"])
    assert r["agreement_class"] == "multiple_modalities_support_same_signs" and r["supporting_datasets"] == ["A", "B"]


def test_mixed_signs_are_reported_not_resolved():
    r = ev.aggregate_gene(_rows("G", [("A", 1.2, 0.01, []), ("B", -0.8, 0.02, [])]), REG, ["A", "B"])
    assert r["agreement_class"] == "multiple_modalities_support_mixed_signs" and r["directions_by_dataset"] == {"A": "up", "B": "down"}


def test_single_modality_support_with_others_not_significant_is_a_disagreement():
    r = ev.aggregate_gene(_rows("G", [("A", 1.2, 0.01, []), ("B", 0.1, 0.6, [])]), REG, ["A", "B"])
    assert r["agreement_class"] == "single_modality_support_others_not_significant"
    s = pd.DataFrame([{"gene": "G", "agreement_class": r["agreement_class"]}, {"gene": "H", "agreement_class": "no_modality_supports"}])
    assert ev.classify_disagreements(s)["gene"].tolist() == ["G"]


def test_blocked_modality_is_listed_and_never_contributes():
    r = ev.aggregate_gene(_rows("G", [("A", 1.0, 0.01, []), ("H", 5.0, 1e-9, [])]), REG, ["A", "H"])
    assert r["contributing_modalities"] == ["A"] and "H" in r["excluded_modalities"] and r["complete_for_requested"] is False
    assert r["supporting_datasets"] == ["A"]  # the blocked dataset's strong result is not used


def test_same_cohort_support_does_not_allow_replication_claim():
    r = ev.aggregate_gene(_rows("G", [("B", 1.0, 0.01, []), ("C", 1.0, 0.02, [])]), REG, ["B", "C"], cohort_relation={frozenset({"C2"}): "same_donors"})
    assert r["supporting_cohorts"] == ["C2"] and r["independent_replication_claim_allowed"] is False


def test_replication_needs_every_pair_documented_independent():
    assert ev.replication_allowed(["C1", "C3"], {frozenset({"C1", "C3"}): "independent"})
    assert not ev.replication_allowed(["C1", "C3"], {frozenset({"C1", "C3"}): "unresolved"})
    assert not ev.replication_allowed(["C1", "C3"], {})
    assert not ev.replication_allowed(["C1"], {})
    assert not ev.replication_allowed(["C1", "C2", "C3"], {frozenset({"C1", "C2"}): "independent", frozenset({"C1", "C3"}): "independent"})


def test_confidence_components_are_preserved_separately_without_a_composite():
    r = ev.aggregate_gene(_rows("G", [("A", 1.0, 0.01, ["pooled_controls"])]), REG, ["A"])
    c = r["components"][0]
    for k in ("data_quality", "cohort_independence", "sample_size", "statistical_support", "annotation_confidence", "technical_confounding", "effect"):
        assert k in c
    assert c["technical_confounding"] == ["pooled_controls"] and c["statistical_support"]["fdr_significant"] is True
    assert not any("score" in k for k in c)


def test_sample_size_bands_use_the_smaller_arm():
    assert ev.sample_size_band(100, 6) == "very_small(<20)" and ev.sample_size_band(30, 40) == "small(20-49)" and ev.sample_size_band(60, 80) == "moderate(>=50)"


def test_pairwise_concordance_reports_enrichment_and_sign_agreement():
    rng = np.random.default_rng(0)
    genes = [f"g{i}" for i in range(200)]
    eff = rng.normal(size=200)
    a = pd.DataFrame({"gene": genes, "effect": eff, "q": np.where(np.abs(eff) > 1.5, 0.01, 0.5)})
    b = pd.DataFrame({"gene": genes, "effect": eff + rng.normal(0, 0.2, 200), "q": np.where(np.abs(eff) > 1.5, 0.01, 0.5)})
    r = ev.pairwise_gene_concordance({"a": a, "b": b}, "a", "b")
    assert r["significant_in_both"] == r["significant_in_a"] > 0 and r["same_sign_among_both"] >= r["opposite_sign_among_both"]
    assert r["overlap_enrichment_p"] < 0.05 and r["spearman_effect_all_shared_genes"] > 0.8


# ---------------- matched-donor fusion eligibility and grouped splitting ----------------

def _donor_rows(n_crc, n_nc_ind, n_pool, datasets=("R", "M", "W")):
    rows = []
    for d in datasets:
        rows += [{"dataset": d, "key": f"CRC-{i}", "group": "CRC", "is_pool": False} for i in range(n_crc)]
        rows += [{"dataset": d, "key": f"NC-{i}", "group": "NC", "is_pool": False} for i in range(n_nc_ind)]
        rows += [{"dataset": d, "key": f"NC-mix{i}", "group": "NC", "is_pool": True} for i in range(n_pool)]
    return pd.DataFrame(rows)


def test_fusion_refused_when_controls_are_mostly_pools():
    r = fu.fusion_eligibility(_donor_rows(40, 6, 40), ["R", "M", "W"], True, True, True, True)
    assert r["eligible"] is False and "6_enough_individual_donors_per_class" in r["failed"]
    assert r["criteria"]["6_enough_individual_donors_per_class"]["individual_donors_per_class"] == {"CRC": 40, "NC": 6}


def test_fusion_eligible_only_when_every_criterion_passes():
    ok = fu.fusion_eligibility(_donor_rows(40, 40, 0), ["R", "M", "W"], True, True, True, True)
    assert ok["eligible"] is True and ok["failed"] == []
    for flag in range(4):
        args = [True, True, True, True]
        args[flag] = False
        bad = fu.fusion_eligibility(_donor_rows(40, 40, 0), ["R", "M", "W"], *args)
        assert bad["eligible"] is False and bad["failed"]


def test_fusion_refused_without_shared_donors():
    rows = pd.concat([_donor_rows(40, 40, 0, ("R",)), _donor_rows(40, 40, 0, ("M",)).assign(key=lambda d: d["key"] + "x")])
    assert fu.fusion_eligibility(rows, ["R", "M"], True, True, True, True)["eligible"] is False


def test_fusion_refused_when_a_donor_has_conflicting_labels():
    rows = _donor_rows(40, 40, 0, ("R", "M"))
    rows.loc[(rows["dataset"] == "M") & (rows["key"] == "CRC-0"), "group"] = "NC"
    r = fu.fusion_eligibility(rows, ["R", "M"], True, True, True, True)
    assert r["eligible"] is False and "3_labels_compatible" in r["failed"]


def test_patient_grouped_splits_never_share_a_donor():
    groups = np.repeat([f"d{i}" for i in range(40)], 2)
    y = np.repeat(np.r_[np.ones(20), np.zeros(20)].astype(int), 2)
    for tr, va in fu.grouped_splits(groups, y):
        assert not set(groups[tr]) & set(groups[va])


def test_grouped_splits_are_reproducible_under_a_fixed_seed():
    groups = np.repeat([f"d{i}" for i in range(30)], 2)
    y = np.repeat(np.r_[np.ones(15), np.zeros(15)].astype(int), 2)
    a, b = fu.grouped_splits(groups, y, seed=3), fu.grouped_splits(groups, y, seed=3)
    assert all((x[1] == z[1]).all() for x, z in zip(a, b))


def test_split_leakage_is_caught():
    with pytest.raises(ValueError):
        dn.assert_no_donor_overlap(np.array(["a", "b"]), np.array(["b"]))
