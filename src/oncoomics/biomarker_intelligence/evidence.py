"""Cross-modality evidence and transparent candidate ranking."""

from __future__ import annotations

import pandas as pd

from .schema import CandidateEvidence, EvidenceStatus


def candidate_dimensions(candidate: CandidateEvidence) -> dict[str, bool | None]:
    identity = candidate.identity
    predictive = candidate.predictive_evidence
    statistical = candidate.statistical_evidence
    reliability = candidate.reliability
    return {
        "statistical_support": bool(
            statistical.get("adjusted_p_value") is not None
            and float(statistical.get("adjusted_p_value", 1.0)) < 0.05
            or statistical.get("p_value_crc_vs_healthy") is not None
        ),
        "predictive_relevance": bool(predictive),
        "feature_stability": bool(reliability.get("feature_stability")),
        "independent_replication": False,
        "cross_modality_support": False,
        "biological_annotation": bool(
            identity.get("gene_symbol") or identity.get("genomic_coordinates")
        ),
        "technical_reliable": "high" not in str(reliability.get("technical_confounding_risk", "")).lower(),
        "cohort_independent": None,
        "evidence_uncertain": True,
    }


def rank_category(candidate: CandidateEvidence) -> str:
    dimensions = candidate_dimensions(candidate)
    if "high" in str(candidate.reliability.get("technical_confounding_risk", "")).lower():
        return "confounded_or_unreliable"
    if dimensions["independent_replication"]:
        if dimensions["statistical_support"] and dimensions["predictive_relevance"] and dimensions["feature_stability"]:
            return "strong_research_evidence"
        return "moderate_research_evidence"
    if dimensions["predictive_relevance"] or dimensions["statistical_support"]:
        return "preliminary_evidence"
    return "insufficient_evidence"


def rank_candidates(candidates: list[CandidateEvidence]) -> list[dict]:
    rows = []
    for candidate in candidates:
        dims = candidate_dimensions(candidate)
        rows.append({
            "biomarker_id": candidate.biomarker_id,
            "gene_symbol": candidate.identity.get("gene_symbol"),
            "molecular_modality": candidate.identity.get("molecular_modality"),
            "original_feature_identifiers": candidate.identity["original_feature_identifiers"],
            "evidence_status": candidate.evidence_status,
            "ranking_category": rank_category(candidate),
            "dimensions": dims,
            "provenance": candidate.provenance,
            "limitations": candidate.reliability,
        })
    category_order = {
        "strong_research_evidence": 0,
        "moderate_research_evidence": 1,
        "preliminary_evidence": 2,
        "insufficient_evidence": 3,
        "confounded_or_unreliable": 4,
    }
    return sorted(rows, key=lambda r: (category_order[r["ranking_category"]], r["biomarker_id"]))
