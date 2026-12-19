from __future__ import annotations

from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from oncoomics.integration.evidence.evidence_scoring import score_cross_compartment_evidence

TISSUE_SHAP_PATH = Path("reports/shap_biomarker_rankings.csv")
CPG_MAP_PATH = Path("reports/cpg_to_gene_mapping.csv")
PLASMA_PATH = Path("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")
TISSUE_PW_PATH = Path("reports/gseapy_pathways.csv")
PLASMA_PW_PATH = Path("reports/integration/pathway_analysis/gse174302_plasma_pathways.csv")
OUT_PATH = Path("reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv")


def load_tissue_gene_table() -> pd.DataFrame:
    shap_df = pd.read_csv(TISSUE_SHAP_PATH)
    cpg_map: dict[str, str] = {}
    if CPG_MAP_PATH.exists():
        cpg_df = pd.read_csv(CPG_MAP_PATH)
        pcol = next((c for c in ["probe", "cpg", "IlmnID", "feature"] if c in cpg_df.columns), None)
        gcol = next((c for c in ["gene", "gene_symbol", "UCSC_RefGene_Name"] if c in cpg_df.columns), None)
        if pcol and gcol:
            for p, g in zip(cpg_df[pcol].astype(str), cpg_df[gcol].astype(str)):
                if g and g != "nan":
                    cpg_map[p] = g.split(";")[0].strip()

    shap_df["gene_symbol"] = [
        cpg_map.get(f, "") if f.startswith("cg") else f.split("|")[0].strip()
        for f in shap_df["feature"].astype(str)
    ]
    shap_df = shap_df[shap_df["gene_symbol"].ne("") & shap_df["gene_symbol"].ne("nan")]

    agg = (
        shap_df.groupby("gene_symbol", as_index=False)
        .agg(
            tissue_modalities=("modality", lambda x: ";".join(sorted(set(x)))),
            tissue_mean_abs_shap=("mean_abs_shap", "max"),
            tissue_mean_signed_shap=("mean_signed_shap", "first"),
            tissue_folds_selected=("folds_selected", "max"),
        )
    )
    return agg


def count_sig_pathways() -> dict[str, int]:
    counts: Counter[str] = Counter()
    for p in [TISSUE_PW_PATH, PLASMA_PW_PATH]:
        if p.exists():
            df = pd.read_csv(p)
            sig = df[df["Adjusted P-value"] < 0.05]
            for gstr in sig["Genes"].dropna().astype(str):
                for g in gstr.split(";"):
                    g = g.strip()
                    if g:
                        counts[g] += 1
    return dict(counts)


def save_visualizations(scored: pd.DataFrame, out_dir: Path) -> None:
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Evidence Tier Breakdown
    tier_counts = scored["evidence_tier"].value_counts()
    tier_order = [
        "Cross-Compartment (Tissue + Plasma)",
        "Plasma CRC-Specific (Stable >=4/5)",
        "Tissue-Anchored (Stable >=4/5)",
        "Single-Compartment Candidate",
    ]
    tier_order = [t for t in tier_order if t in tier_counts.index]
    for t in tier_counts.index:
        if t not in tier_order:
            tier_order.append(t)

    tier_palette = {
        "Cross-Compartment (Tissue + Plasma)": "#009E73",
        "Plasma CRC-Specific (Stable >=4/5)": "#D55E00",
        "Tissue-Anchored (Stable >=4/5)": "#0072B2",
        "Single-Compartment Candidate": "#999999",
    }

    plt.figure(figsize=(9.5, 4.5))
    ax_tier = sns.barplot(
        x=tier_counts.loc[tier_order].values,
        y=tier_order,
        hue=tier_order,
        palette=[tier_palette.get(t, "#4C72B0") for t in tier_order],
        legend=False,
    )
    for container in ax_tier.containers:
        ax_tier.bar_label(container, fmt="%d", padding=4, fontsize=9, fontweight="bold")  # type: ignore
    ax_tier.set_title(
        f"Cross-Compartment Biomarker Evidence Tiers (n={len(scored):,} genes)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax_tier.set_xlabel("Number of Genes")
    ax_tier.set_ylabel("")
    ax_tier.set_xlim(0, max(tier_counts.values) * 1.15)
    plt.tight_layout()
    tier_path = out_dir / "cross_compartment_tier_breakdown.png"
    plt.savefig(tier_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Top 20 Ranked Biomarkers — Stacked Score Breakdown
    top20 = scored.head(20).copy()
    # Reverse order so #1 appears at the top of the horizontal bar chart
    top20 = top20.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 7.5))
    genes = top20["gene_symbol"].astype(str)
    tissue_s = top20["tissue_score"].fillna(0).to_numpy()
    plasma_s = top20["plasma_score"].fillna(0).to_numpy()
    bonus_s = top20["integration_bonus"].fillna(0).to_numpy()
    totals = top20["total_evidence_score"].to_numpy()

    ax.barh(genes, tissue_s, color="#0072B2", label="Tissue Score (0-40)")
    ax.barh(genes, plasma_s, left=tissue_s, color="#D55E00", label="Plasma Score (0-40)")
    ax.barh(
        genes,
        bonus_s,
        left=tissue_s + plasma_s,
        color="#009E73",
        label="Integration Bonus (0-20)",
    )

    for i, total in enumerate(totals):
        ax.text(total + 0.8, i, f"{total:.1f}", va="center", fontsize=8, fontweight="bold")

    ax.set_title(
        "Top 20 Cross-Compartment CRC Biomarkers (Score Breakdown)",
        fontsize=13,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Total Evidence Score (0–100)")
    ax.set_ylabel("Gene Symbol")
    ax.set_xlim(0, max(totals.max() * 1.12, 100))
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    fig.tight_layout()
    top20_path = out_dir / "cross_compartment_top20_scores.png"
    fig.savefig(top20_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        "\nSaved visualizations to:\n"
        f"  - {tier_path}\n"
        f"  - {top20_path}"
    )


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    tissue_df = load_tissue_gene_table()
    plasma_raw = pd.read_csv(PLASMA_PATH).rename(
        columns={
            "fold_count": "plasma_fold_count",
            "mean_abs_coef": "plasma_mean_abs_coef",
            "direction_crc_vs_healthy": "plasma_direction",
        }
    )
    plasma_df = plasma_raw[
        [
            "gene_symbol",
            "plasma_fold_count",
            "plasma_mean_abs_coef",
            "plasma_direction",
            "mwu_p_vs_healthy",
            "mwu_p_vs_other_cancers",
        ]
    ]

    merged = pd.merge(tissue_df, plasma_df, on="gene_symbol", how="outer")
    pw_counts = count_sig_pathways()
    merged["n_sig_pathways"] = merged["gene_symbol"].map(pw_counts).fillna(0).astype(int)

    scored = score_cross_compartment_evidence(merged)
    scored.to_csv(OUT_PATH, index=False)

    save_visualizations(scored, OUT_PATH.parent)

    print(f"\nSaved {len(scored)} scored biomarkers -> {OUT_PATH}")
    print("\nEvidence Tier Breakdown:")
    print(scored["evidence_tier"].value_counts().to_string())
    print("\nTop 15 Ranked Biomarkers:")
    print(
        scored[
            [
                "gene_symbol",
                "evidence_tier",
                "total_evidence_score",
                "tissue_folds_selected",
                "plasma_fold_count",
                "n_sig_pathways",
                "mwu_p_vs_other_cancers",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()