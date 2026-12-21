"""Cross-modality evidence aggregation. No composite score: every component is kept and traceable."""

from __future__ import annotations

import numpy as np
import pandas as pd

from oncoomics.integration.plasma_multiomics.registry import ModalitySpec, resolve_contributors

EVIDENCE_COLUMNS = ["gene", "dataset", "direction", "effect", "p", "q", "n_case", "n_control", "mapping_confidence", "confounding_flags"]


def direction_of(effect: float) -> str | None:
    if effect is None or (isinstance(effect, float) and np.isnan(effect)) or effect == 0:
        return None
    return "up" if effect > 0 else "down"


def sample_size_band(n_case: int, n_control: int) -> str:
    """Descriptive bands on the smaller arm. They label size, they do not claim statistical power."""
    n = min(n_case, n_control)
    return "very_small(<20)" if n < 20 else ("small(20-49)" if n < 50 else "moderate(>=50)")


def confidence_components(row: pd.Series, spec: ModalitySpec, alpha: float = 0.05) -> dict:
    """Separate, inspectable components for one gene in one dataset."""
    q = row.get("q")
    return {
        "dataset": spec.dataset, "modality": spec.modality,
        "data_quality": {"dataset_status": spec.dataset_status, "integration_readiness": spec.integration_readiness},
        "cohort_independence": {"cohort_id": spec.cohort_id},
        "sample_size": {"n_case": int(row["n_case"]), "n_control": int(row["n_control"]), "band": sample_size_band(int(row["n_case"]), int(row["n_control"]))},
        "statistical_support": {"p": float(row["p"]), "q": float(q), "alpha": alpha, "fdr_significant": bool(q < alpha), "correction": "Benjamini-Hochberg within the dataset"},
        "annotation_confidence": row.get("mapping_confidence"),
        "technical_confounding": list(row.get("confounding_flags") or []),
        "effect": {"value": float(row["effect"]), "direction": direction_of(float(row["effect"])), "meaning": "difference in the dataset's own measurement, CRC minus control"},
    }


def replication_allowed(cohorts: list[str], relation: dict[frozenset, str]) -> bool:
    """True only when at least two cohorts support the gene and every pair is documented as independent.

    ``relation`` maps ``frozenset({cohort_a, cohort_b})`` to ``independent``, ``unresolved`` or ``same_donors``.
    A missing pair counts as unresolved.
    """
    if len(cohorts) < 2:
        return False
    pairs = [frozenset({a, b}) for i, a in enumerate(cohorts) for b in cohorts[i + 1:]]
    return all(relation.get(p, "unresolved") == "independent" for p in pairs)


def aggregate_gene(rows: pd.DataFrame, registry: dict[str, ModalitySpec], requested: list[str], alpha: float = 0.05, cohort_relation: dict[frozenset, str] | None = None) -> dict:
    """Combine one gene's rows (one per dataset) into an evidence record.

    Agreement is described, never forced: directions are compared only within the same measurement
    type, and cross-assay sign combinations are recorded without declaring which should occur.
    """
    contrib = resolve_contributors(requested, registry)
    tested = rows[rows["dataset"].isin(contrib["contributing"])]
    sig = tested[tested["q"] < alpha]
    sup = sorted(sig["dataset"])
    cohorts = sorted({registry[d].cohort_id for d in sup})
    mods = sorted({registry[d].modality for d in sup})
    dirs = {d: direction_of(float(tested.loc[tested["dataset"] == d, "effect"].iloc[0])) for d in tested["dataset"]}
    same_mod_pairs = {m: [d for d in sup if registry[d].modality == m] for m in mods}
    within_modality_dirs = {m: sorted({dirs[d] for d in ds}) for m, ds in same_mod_pairs.items() if len(ds) > 1}
    if len(sup) == 0:
        cls = "no_modality_supports" if len(tested) else "not_tested"
    elif len(sup) == 1:
        cls = "single_modality_support_others_not_significant" if len(tested) > 1 else "single_modality_tested_only"
    else:
        cls = "multiple_modalities_support_same_signs" if len({dirs[d] for d in sup}) == 1 else "multiple_modalities_support_mixed_signs"
    return {
        "gene": str(rows["gene"].iloc[0]), "n_datasets_tested": int(len(tested)), "supporting_datasets": sup, "supporting_cohorts": cohorts,
        "n_independent_cohorts_supporting": len(cohorts), "supporting_modality_types": mods, "directions_by_dataset": dirs,
        "within_modality_direction_sets": within_modality_dirs, "agreement_class": cls,
        "independent_replication_claim_allowed": replication_allowed(cohorts, cohort_relation or {}),
        "contributing_modalities": contrib["contributing"], "excluded_modalities": contrib["excluded"], "complete_for_requested": contrib["complete"],
        "components": [confidence_components(r, registry[r["dataset"]], alpha) for _, r in tested.iterrows()],
    }


def classify_disagreements(summary: pd.DataFrame) -> pd.DataFrame:
    """Rows where modalities disagree, with the reason. Disagreement is reported, not removed."""
    m = summary["agreement_class"].isin(["single_modality_support_others_not_significant", "multiple_modalities_support_mixed_signs"])
    return summary[m].copy()


def pairwise_gene_concordance(frames: dict[str, pd.DataFrame], a: str, b: str, alpha: float = 0.05) -> dict:
    """Agreement between two datasets over the genes both tested.

    Reports sign agreement among genes significant in both, enrichment of overlap against the tested
    universe (hypergeometric), and the rank correlation of effects. A strong correlation between two
    assays measured on the same donors can reflect shared age, sex or batch effects, not shared biology.
    """
    from scipy.stats import hypergeom, spearmanr

    fa, fb = frames[a].drop_duplicates("gene").set_index("gene"), frames[b].drop_duplicates("gene").set_index("gene")
    g = fa.index.intersection(fb.index)
    ea, eb = fa.loc[g, "effect"], fb.loc[g, "effect"]
    sa, sb = fa.loc[g, "q"] < alpha, fb.loc[g, "q"] < alpha
    both = sa & sb
    N, K, n, k = len(g), int(sa.sum()), int(sb.sum()), int(both.sum())
    p_over = float(hypergeom.sf(k - 1, N, K, n)) if N and K and n else None
    same = int((np.sign(ea[both]) == np.sign(eb[both])).sum()) if k else 0
    rho = float(spearmanr(ea, eb).statistic) if N > 2 else None
    return {"a": a, "b": b, "genes_tested_in_both": int(N), "significant_in_a": K, "significant_in_b": n, "significant_in_both": k, "expected_overlap_by_chance": (K * n / N) if N else None,
            "overlap_enrichment_p": p_over, "same_sign_among_both": same, "opposite_sign_among_both": k - same, "spearman_effect_all_shared_genes": rho}
