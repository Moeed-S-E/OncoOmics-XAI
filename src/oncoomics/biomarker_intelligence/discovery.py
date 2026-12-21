"""Discover candidate observations from verified historical reports."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from .schema import CandidateEvidence, EvidenceStatus, validate_candidate


def read_csv(path: str | Path) -> pd.DataFrame:
    p = Path(path)
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


def tissue_shap_candidates() -> list[CandidateEvidence]:
    df = read_csv("reports/shap_biomarker_rankings.csv")
    out = []
    for row in df.itertuples(index=False):
        feature = str(row.feature)
        is_methylation = str(row.modality).lower() == "methylation"
        identity = {
            "canonical_gene_id": None if is_methylation else feature,
            "gene_symbol": None if is_methylation else feature,
            "genomic_coordinates": None,
            "chromosome": None,
            "reference_genome": "hg38" if not is_methylation else "hg19",
            "original_feature_identifiers": [feature],
            "feature_type": "CpG probe" if is_methylation else "gene expression",
            "molecular_modality": "tissue_methylation" if is_methylation else "tissue_rna",
        }
        candidate = CandidateEvidence(
            biomarker_id=f"TCGA-COAD:{feature}",
            identity=identity,
            predictive_evidence={
                "model_id": "TCGA-COAD tissue multimodal XGBoost",
                "mean_abs_shap": float(row.mean_abs_shap),
                "mean_signed_shap": float(row.mean_signed_shap),
                "selection_frequency": int(row.folds_selected),
                "n_splits": 5,
                "evaluation_strategy": "donor-grouped out-of-fold",
            },
            reliability={
                "technical_confounding_risk": "known_only_if_probe_annotation_confirms" if is_methylation else "unresolved",
                "feature_stability": {"folds_selected": int(row.folds_selected), "n_splits": 5},
                "missing_evidence": ["statistical_association", "independent_validation"],
            },
            evidence_status=EvidenceStatus.PREDICTIVE_FEATURE,
            provenance=[{
                "dataset": "TCGA-COAD",
                "report": "reports/shap_biomarker_rankings.csv",
                "kind": "out_of_fold_shap",
            }],
        )
        out.append(validate_candidate(candidate))
    return out


def plasma_cfrna_candidates() -> list[CandidateEvidence]:
    df = read_csv("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")
    out = []
    for row in df.itertuples(index=False):
        p_healthy = float(row.mwu_p_vs_healthy)
        p_other = float(row.mwu_p_vs_other_cancers)
        confounded = True
        status = EvidenceStatus.CONFOUNDED
        if confounded:
            status = EvidenceStatus.CONFOUNDED
        candidate = CandidateEvidence(
            biomarker_id=f"GSE174302:{row.gene_symbol}",
            identity={
                "canonical_gene_id": str(row.gene_id),
                "gene_symbol": str(row.gene_symbol),
                "genomic_coordinates": None,
                "chromosome": None,
                "reference_genome": "hg38",
                "original_feature_identifiers": [str(row.feature_id)],
                "feature_type": "gene expression",
                "molecular_modality": "plasma_cfrna",
            },
            statistical_evidence={
                "effect_size_log_cpm_crc_minus_healthy": float(row.delta_log_cpm_vs_healthy),
                "effect_direction_crc_vs_healthy": str(row.direction_crc_vs_healthy),
                "p_value_crc_vs_healthy": p_healthy,
                "p_value_crc_vs_other_cancers": p_other,
                "multiple_testing_correction": "report-specific method not re-derived in Phase 06",
                "independent_donor_count": None,
            },
            predictive_evidence={
                "model_id": "GSE174302 logistic regression mRNA 5-fold",
                "mean_absolute_coefficient": float(row.mean_abs_coef),
                "selection_frequency": int(row.fold_count),
                "n_splits": 5,
                "evaluation_strategy": "stratified sample-level 5-fold CV",
            },
            reliability={
                "technical_confounding_risk": "high: all CRC and controls are centre-confounded",
                "feature_stability": {"folds_selected": int(row.fold_count), "n_splits": 5},
                "missing_evidence": ["donor-level independence", "external plasma validation"],
            },
            evidence_status=status,
            provenance=[{
                "dataset": "GSE174302",
                "report": "reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv",
                "kind": "statistical_and_stability",
            }],
        )
        out.append(validate_candidate(candidate))
    return out


def plasma_methylation_candidates() -> list[CandidateEvidence]:
    df = read_csv("reports/liquid_biopsy/cfdna/audit/gse124600_stable_loci.csv")
    out = []
    for row in df.itertuples(index=False):
        locus = str(row.locus)
        genes = ";".join(x for x in [str(row.gene_body), str(row.promoter)] if x and x != "nan")
        candidate = CandidateEvidence(
            biomarker_id=f"GSE124600:{locus}",
            identity={
                "canonical_gene_id": None,
                "gene_symbol": genes or None,
                "genomic_coordinates": locus,
                "chromosome": locus.split(":")[0] if ":" in locus else None,
                "reference_genome": "hg19",
                "original_feature_identifiers": [locus],
                "feature_type": "MCTA-Seq anchored CpG locus",
                "molecular_modality": "plasma_cfdna_mcta_5mc",
            },
            statistical_evidence={
                "effect_size": float(row.mean_log_diff_crc_minus_normal),
                "p_value": float(row.mwu_p),
                "adjusted_p_value": float(row.bh_q),
                "method": "Mann-Whitney plus BH-FDR",
            },
            predictive_evidence={
                "model_id": "GSE124600 historical MCTA-Seq classifier",
                "stable_locus": True,
                "evaluation_strategy": "sample-level cross-validation",
            },
            biological_evidence={
                "gene_body_annotation": str(row.gene_body) if str(row.gene_body) != "nan" else None,
                "promoter_annotation": str(row.promoter) if str(row.promoter) != "nan" else None,
                "mapping_confidence": "positional_overlap_only",
            },
            reliability={
                "technical_confounding_risk": "high: all stable loci track detected-locus count",
                "feature_stability": {"locus_in_stable_audit": True},
                "missing_evidence": ["disease-specific methylation", "donor independence", "external validation"],
            },
            evidence_status=EvidenceStatus.CONFOUNDED,
            provenance=[{
                "dataset": "GSE124600",
                "report": "reports/liquid_biopsy/cfdna/audit/gse124600_stable_loci.csv",
                "kind": "descriptive_stable_locus",
            }],
        )
        out.append(validate_candidate(candidate))
    return out


def discover_all() -> list[CandidateEvidence]:
    return tissue_shap_candidates() + plasma_cfrna_candidates() + plasma_methylation_candidates()
