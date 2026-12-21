"""Generate traceable biomarker intelligence reports."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from .discovery import discover_all, read_csv
from .evidence import candidate_dimensions, rank_candidates
from .schema import EVIDENCE_STATUSES, SCHEMA_VERSION, json_schema

OUT = Path("reports/biomarker_intelligence")


def write_json(name: str, value: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(value, indent=2, default=str))


def architecture_audit() -> dict:
    return {
        "phase": "06",
        "status": "audited",
        "existing_components": [
            {
                "component": "TCGA tissue OOF SHAP",
                "path": "src/oncoomics/explainability/shap_analysis.py",
                "strength": "donor-grouped 5-fold SHAP, selection frequency and fold-level values",
                "limitation": "SHAP importance is predictive evidence, not statistical association",
            },
            {
                "component": "GSE174302 patient explanations",
                "path": "src/oncoomics/explainability/plasma_explanations.py",
                "strength": "OOF probabilities, exact linear log-odds contributions and uncertainty summary",
                "limitation": "sample-level 5-fold model; centre confounding and no patient identifier",
            },
            {
                "component": "Cross-compartment evidence",
                "path": "src/oncoomics/integration/evidence/evidence_builder.py",
                "strength": "gene-level tissue-plasma integration",
                "limitation": "uses a legacy heuristic 0-100 score and is not a biological confidence score",
            },
            {
                "component": "Cross-compartment scoring",
                "path": "src/oncoomics/integration/evidence/evidence_scoring.py",
                "strength": "separate tissue, plasma and integration components",
                "limitation": "arbitrary formula; must not be relabeled as clinical or biological confidence",
            },
            {
                "component": "Phase 05 evidence integration",
                "path": "src/oncoomics/integration/plasma_multiomics/",
                "strength": "modality separation, donor alignment, mapping and fusion guards",
                "limitation": "cohort-level evidence only; matched fusion is ineligible",
            },
            {
                "component": "Pathway evidence",
                "path": "src/oncoomics/integration/pathways/",
                "strength": "existing plasma/tissue enrichment and background sensitivity",
                "limitation": "background universes and enrichment direction require case-specific interpretation",
            },
        ],
        "duplicates_or_conflicts": [
            "Multiple biomarker ranking concepts exist: SHAP rank, plasma coefficient rank and legacy 0-100 evidence score.",
            "Patient explanation code uses linear log-odds contributions, while tissue SHAP uses TreeExplainer; they are not interchangeable.",
            "Pathway reports and biomarker reports use gene symbols but preserve no common evidence provenance object.",
            "The legacy evidence score is visually prominent but its formula must remain labeled as historical prioritization only.",
        ],
        "phase06_resolution": [
            "Keep historical implementations unchanged.",
            "Add a separate validated evidence schema and modality-aware candidate records.",
            "Use transparent ranking categories, not a new confidence total.",
            "Retain original feature identifiers and report provenance.",
        ],
        "placeholders": [
            "src/oncoomics/reporting/ has generic table/figure helpers but no biomarker evidence portal.",
            "GSE263030 has no eligible findings.",
            "GSE186587 has no saved per-gene Phase 03 differential result.",
        ],
    }


def candidate_report(candidates) -> dict:
    records = [candidate.to_dict() for candidate in candidates]
    modality_counts = pd.Series([r["identity"]["molecular_modality"] for r in records]).value_counts().to_dict()
    statuses = pd.Series([r["evidence_status"] for r in records]).value_counts().to_dict()
    return {
        "schema_version": SCHEMA_VERSION,
        "n_candidates": len(records),
        "n_unique_biomarker_ids": len({r["biomarker_id"] for r in records}),
        "candidate_counts_by_modality": {str(k): int(v) for k, v in modality_counts.items()},
        "candidate_counts_by_status": {str(k): int(v) for k, v in statuses.items()},
        "eligible_source_datasets": ["TCGA-COAD", "GSE174302", "GSE124600"],
        "blocked_or_unavailable": {
            "GSE263030": "blocked: no verified labels",
            "GSE186587": "no eligible per-gene discovery result saved",
            "GSE186575": "no BH-FDR significant genes in Phase 05",
            "GSE186573": "no BH-FDR significant genes in Phase 05",
        },
        "candidates": records,
    }


def cross_modality_report(candidates) -> dict:
    grouped: dict[str, list[dict]] = {}
    for candidate in candidates:
        symbol = candidate.identity.get("gene_symbol")
        if symbol:
            grouped.setdefault(str(symbol), []).append({
                "dataset": candidate.provenance[0]["dataset"],
                "modality": candidate.identity["molecular_modality"],
                "evidence_status": candidate.evidence_status,
                "original_features": candidate.identity["original_feature_identifiers"],
            })
    cross = []
    for symbol, observations in grouped.items():
        modalities = sorted({o["modality"] for o in observations})
        datasets = sorted({o["dataset"] for o in observations})
        cross.append({
            "gene_symbol": symbol,
            "supporting_modalities": modalities,
            "supporting_datasets": datasets,
            "observations": observations,
            "cohort_relationship": "unresolved_or_confounded" if len(datasets) == 1 else "cross-compartment_datasets_not_shown_independent",
            "independent_replication_claim_allowed": False,
            "agreement": "not_comparable_without_modality-specific_effect_models",
            "disagreement": "retained_as_separate_observations",
        })
    return {
        "schema_version": SCHEMA_VERSION,
        "n_gene_entities_with_observations": len(cross),
        "independent_replication_claim_allowed": False,
        "evidence": cross,
        "limitations": [
            "GSE186607 same-donor evidence is not independent replication.",
            "GSE174302 is centre-confounded.",
            "GSE124600 stable loci track detected-locus count and remain confounded.",
            "GSE263030 is blocked.",
        ],
    }


def pathway_report() -> dict:
    tissue = read_csv("reports/gseapy_pathways.csv")
    plasma = read_csv("reports/integration/pathway_analysis/gse174302_plasma_pathways.csv")
    rows = []
    for source, df in [("GSE174302 cfRNA", plasma), ("TCGA-COAD tissue", tissue)]:
        if df.empty:
            continue
        for row in df.head(200).itertuples(index=False):
            genes = getattr(row, "Genes", "")
            rows.append({
                "source": source,
                "pathway_database": getattr(row, "Gene_set", "unknown"),
                "pathway_name": getattr(row, "Term", "unknown"),
                "supporting_genes": [g for g in str(genes).split(";") if g],
                "p_value": getattr(row, "P_value", None),
                "adjusted_p_value": getattr(row, "Adjusted_P_value", None),
                "odds_ratio": getattr(row, "Odds_Ratio", None),
                "direction": "unknown",
                "method": "over-representation enrichment",
                "limitations": "Enrichment does not establish pathway activation/inhibition or causality.",
            })
    return {
        "schema_version": SCHEMA_VERSION,
        "n_pathways": len(rows),
        "pathways": rows,
        "claim_limitations": [
            "No pathway activation or inhibition is inferred.",
            "Tissue and plasma feature universes differ.",
            "Confounded plasma findings can inflate apparent pathway support.",
        ],
    }


def patient_report() -> dict:
    path = Path("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
    if not path.exists():
        return {
            "schema_version": SCHEMA_VERSION,
            "state": "unavailable",
            "reason": "No patient explanation artifact found",
            "sample_identifiers_exposed": False,
        }
    payload = __import__("json").loads(path.read_text())
    examples = payload.get("patient_examples", [])
    outcome_counts = payload.get("outcome_counts", {})
    return {
        "schema_version": SCHEMA_VERSION,
        "state": "available_research_preview",
        "model": payload.get("model"),
        "cohort_caveats": payload.get("cohort_caveats"),
        "n_redacted_representative_examples": len(examples),
        "outcome_counts": outcome_counts,
        "sample_identifiers_exposed": False,
        "patient_level_capabilities": [
            "prediction probability",
            "outcome-group uncertainty",
            "top log-odds drivers",
            "existing gene evidence labels",
        ],
        "restrictions": [
            "model behaviour only",
            "not a clinical diagnosis",
            "no treatment recommendation",
            "prediction confidence is distinct from biomarker evidence confidence",
        ],
        "out_of_distribution_warning": "unavailable: no explicit OOD assessment in the artifact",
    }


def save_visualizations(candidates, rankings: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    category_counts = pd.Series([r["ranking_category"] for r in rankings]).value_counts()
    if not category_counts.empty:
        fig, ax = plt.subplots(figsize=(8, 5))
        category_counts.plot(kind="bar", ax=ax, color="#4C72B0")
        ax.set_title("Phase 06 Candidate Evidence Categories")
        ax.set_ylabel("Number of observations")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)
        fig.tight_layout()
        fig.savefig(OUT / "candidate_evidence_categories.png", dpi=200)
        plt.close(fig)

    tissue = read_csv("reports/shap_biomarker_rankings.csv")
    plasma = read_csv("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")
    if not tissue.empty or not plasma.empty:
        labels = []
        values = []
        if not tissue.empty:
            top = tissue.head(15)
            labels += top["feature"].astype(str).tolist()
            values += top["folds_selected"].astype(float).tolist()
        if not plasma.empty:
            top = plasma.head(15)
            labels += top["gene_symbol"].astype(str).tolist()
            values += top["fold_count"].astype(float).tolist()
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.barh(list(reversed(labels)), list(reversed(values)), color="#0072B2")
        ax.set_xlabel("Fold selection frequency (out of 5)")
        ax.set_title("Tissue and Plasma Feature Stability — Existing 5-Fold Evidence")
        fig.tight_layout()
        fig.savefig(OUT / "feature_stability.png", dpi=200)
        plt.close(fig)


def main() -> None:
    candidates = discover_all()
    write_json("architecture_audit.json", architecture_audit())
    write_json("evidence_schema.json", {
        "schema_version": SCHEMA_VERSION,
        "allowed_evidence_statuses": list(EVIDENCE_STATUSES),
        "json_schema": json_schema(),
        "python_model": "oncoomics.biomarker_intelligence.schema.CandidateEvidence",
        "unknown_values": "remain explicit nulls or explicit unknown fields",
    })
    write_json("candidate_discovery_report.json", candidate_report(candidates))
    write_json("cross_modality_biomarker_evidence.json", cross_modality_report(candidates))

    rankings = rank_candidates(candidates)
    write_json("biomarker_ranking_report.json", {
        "schema_version": SCHEMA_VERSION,
        "method": "transparent component categories; no numerical clinical or biological confidence score",
        "category_rules": {
            "strong_research_evidence": "independent replication plus statistical, predictive and stability support",
            "moderate_research_evidence": "independent replication without all components",
            "preliminary_evidence": "predictive or statistical support from a single context",
            "insufficient_evidence": "no supported predictive or statistical component",
            "confounded_or_unreliable": "known high technical or cohort confounding",
        },
        "sensitivity_analysis": "The current reports contain no independent replicated candidate with both predictive and statistical support; category is invariant at the coarse level.",
        "rankings": rankings,
    })
    write_json("pathway_evidence_report.json", pathway_report())
    write_json("patient_explanation_audit.json", patient_report())
    write_json("biomarker_intelligence_summary.json", {
        "phase": "06",
        "schema_version": SCHEMA_VERSION,
        "n_candidate_observations": len(candidates),
        "n_predictive_tissue_features": sum(c.identity["molecular_modality"].startswith("tissue_") for c in candidates),
        "n_plasma_cfrna_candidates": sum(c.identity["molecular_modality"] == "plasma_cfrna" for c in candidates),
        "n_plasma_mcta_5mc_loci": sum(c.identity["molecular_modality"] == "plasma_cfdna_mcta_5mc" for c in candidates),
        "ranking_category_counts": pd.Series([r["ranking_category"] for r in rankings]).value_counts().to_dict(),
        "independent_replicated_candidate_count": 0,
        "clinically_validated_candidate_count": 0,
        "blocked_modalities": ["GSE263030"],
        "deferred_modalities": ["GSE186595", "GSE211831", "GSE218999"],
        "claims_not_made": [
            "clinical validation",
            "causal mechanism",
            "independent biomarker replication",
            "unsupported pathway activation",
        ],
    })
    save_visualizations(candidates, rankings)
    print(json.dumps({
        "candidate_observations": len(candidates),
        "ranking_categories": pd.Series([r["ranking_category"] for r in rankings]).value_counts().to_dict(),
        "reports": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
