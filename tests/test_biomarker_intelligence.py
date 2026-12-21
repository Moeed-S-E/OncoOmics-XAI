import json
from pathlib import Path

import pytest

from oncoomics.biomarker_intelligence.discovery import (
    discover_all,
    plasma_cfrna_candidates,
    plasma_methylation_candidates,
    tissue_shap_candidates,
)
from oncoomics.biomarker_intelligence.evidence import candidate_dimensions, rank_category
from oncoomics.biomarker_intelligence.run_biomarker_intelligence import (
    cross_modality_report,
    patient_report,
)
from oncoomics.biomarker_intelligence.schema import (
    CandidateEvidence,
    EvidenceStatus,
    validate_candidate,
)


def _candidate(status=EvidenceStatus.PREDICTIVE_FEATURE, modality="tissue_rna", confounding="none"):
    return CandidateEvidence(
        biomarker_id="TEST:G1",
        identity={
            "gene_symbol": "G1",
            "molecular_modality": modality,
            "original_feature_identifiers": ["feature-1"],
        },
        predictive_evidence={"model_id": "test", "selection_frequency": 3},
        reliability={"technical_confounding_risk": confounding},
        evidence_status=status,
        provenance=[{"dataset": "TEST", "report": "test", "kind": "test"}],
    )


def test_candidate_schema_requires_identity_modality_and_provenance():
    candidate = _candidate()
    assert validate_candidate(candidate).biomarker_id == "TEST:G1"

    missing = CandidateEvidence(
        biomarker_id="",
        identity={},
        evidence_status=EvidenceStatus.UNRESOLVED,
    )
    with pytest.raises(ValueError, match="biomarker_id"):
        validate_candidate(missing)

    missing_provenance = _candidate()
    missing_provenance.provenance = []
    with pytest.raises(ValueError, match="provenance"):
        validate_candidate(missing_provenance)


def test_candidate_status_is_closed_vocabulary():
    candidate = _candidate()
    candidate.evidence_status = "clinically_validated"
    with pytest.raises(ValueError, match="unknown evidence status"):
        validate_candidate(candidate)


def test_historical_candidate_discovery_uses_verified_reports():
    tissue = tissue_shap_candidates()
    plasma = plasma_cfrna_candidates()
    methylation = plasma_methylation_candidates()
    assert tissue
    assert plasma
    assert methylation
    assert all(c.identity["molecular_modality"] in {
        "tissue_rna",
        "tissue_methylation",
    } for c in tissue)
    assert all(c.identity["molecular_modality"] == "plasma_cfrna" for c in plasma)
    assert all(c.identity["molecular_modality"] == "plasma_cfdna_mcta_5mc" for c in methylation)


def test_blocked_and_deferred_modalities_are_not_discovered():
    candidates = discover_all()
    modalities = {c.identity["molecular_modality"] for c in candidates}
    assert "plasma_5hmc_seal" not in modalities
    assert "plasma_medip_seq" not in modalities
    assert "plasma_dna_cnv" not in modalities


def test_plasma_and_methylation_candidates_remain_confounded():
    plasma = plasma_cfrna_candidates()
    methylation = plasma_methylation_candidates()
    assert plasma and all(c.evidence_status == EvidenceStatus.CONFOUNDED for c in plasma)
    assert methylation and all(c.evidence_status == EvidenceStatus.CONFOUNDED for c in methylation)


def test_no_independent_replication_is_claimed():
    candidates = discover_all()
    report = cross_modality_report(candidates)
    assert report["independent_replication_claim_allowed"] is False
    assert all(not item["independent_replication_claim_allowed"] for item in report["evidence"])


def test_ranking_never_creates_independent_replication():
    candidate = _candidate()
    assert candidate_dimensions(candidate)["independent_replication"] is False
    assert rank_category(candidate) == "preliminary_evidence"
    confounded = _candidate(confounding="high: centre-confounded")
    assert rank_category(confounded) == "confounded_or_unreliable"


def test_patient_report_redacts_identifiers_and_states_ood_unknown():
    report = patient_report()
    assert report["sample_identifiers_exposed"] is False
    if report["state"] == "available_research_preview":
        assert report["out_of_distribution_warning"].startswith("unavailable")
        assert "not a clinical diagnosis" in report["restrictions"]


def test_required_phase06_reports_exist_and_are_valid_json():
    required = [
        "architecture_audit.json",
        "evidence_schema.json",
        "candidate_discovery_report.json",
        "cross_modality_biomarker_evidence.json",
        "biomarker_ranking_report.json",
        "pathway_evidence_report.json",
        "patient_explanation_audit.json",
        "biomarker_intelligence_summary.json",
    ]
    root = Path("reports/biomarker_intelligence")
    for name in required:
        path = root / name
        assert path.is_file(), name
        json.loads(path.read_text())
