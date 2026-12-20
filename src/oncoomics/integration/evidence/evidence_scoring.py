from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

TIER_ORDER = [
    "Cross-Compartment (Tissue + Plasma)",
    "Plasma CRC-Specific (Stable >=4/5)",
    "Tissue-Anchored (Stable >=4/5)",
    "Single-Compartment Candidate",
]

TIER_PALETTE = {
    "Cross-Compartment (Tissue + Plasma)": "#009E73",
    "Plasma CRC-Specific (Stable >=4/5)": "#D55E00",
    "Tissue-Anchored (Stable >=4/5)": "#0072B2",
    "Single-Compartment Candidate": "#999999",
}


def score_cross_compartment_evidence(df: pd.DataFrame) -> pd.DataFrame:
    """Compute transparent multi-compartment evidence score (0-100) per gene."""
    out = df.copy()

    # 1. Tissue evidence (0-40 pts): fold stability + normalized |SHAP|
    tissue_folds = out["tissue_folds_selected"].fillna(0).clip(0, 5) / 5.0
    max_shap = max(float(out["tissue_mean_abs_shap"].fillna(0).max()), 1e-9)
    tissue_shap = out["tissue_mean_abs_shap"].fillna(0) / max_shap
    out["tissue_score"] = 25.0 * tissue_folds + 15.0 * tissue_shap

    # 2. Plasma evidence (0-40 pts): fold stability + CRC-vs-Healthy + CRC-vs-OtherCancers specificity
    plasma_folds = out["plasma_fold_count"].fillna(0).clip(0, 5) / 5.0
    p_hlt = out["mwu_p_vs_healthy"].fillna(1.0).clip(lower=1e-15, upper=1.0)
    p_oth = out["mwu_p_vs_other_cancers"].fillna(1.0).clip(lower=1e-15, upper=1.0)
    hlt_sig = (-np.log10(p_hlt) / 15.0).clip(0, 1)
    oth_sig = (-np.log10(p_oth) / 5.0).clip(0, 1)
    out["plasma_score"] = 20.0 * plasma_folds + 10.0 * hlt_sig + 10.0 * oth_sig

    # 3. Cross-compartment & pathway bonus (0-20 pts)
    both_compartments = (
        (out["tissue_folds_selected"].fillna(0) > 0)
        & (out["plasma_fold_count"].fillna(0) > 0)
    ).astype(float)
    in_sig_pathway = (out["n_sig_pathways"].fillna(0) > 0).astype(float)
    out["integration_bonus"] = 10.0 * both_compartments + 10.0 * in_sig_pathway

    out["total_evidence_score"] = (
        out["tissue_score"] + out["plasma_score"] + out["integration_bonus"]
    ).round(2)

    out["evidence_tier"] = np.select(
        [
            both_compartments == 1,
            (out["plasma_fold_count"].fillna(0) >= 4)
            & (out["mwu_p_vs_other_cancers"].fillna(1.0) < 0.01),
            out["tissue_folds_selected"].fillna(0) >= 4,
        ],
        [
            "Cross-Compartment (Tissue + Plasma)",
            "Plasma CRC-Specific (Stable >=4/5)",
            "Tissue-Anchored (Stable >=4/5)",
        ],
        default="Single-Compartment Candidate",
    )

    out["plasma_centre_confounded"] = out["plasma_fold_count"].fillna(0) > 0
    out["plasma_other_cancer_specific"] = (
        (out["plasma_fold_count"].fillna(0) >= 4)
        & (out["mwu_p_vs_other_cancers"].fillna(1.0) < 0.01)
    )
    out["evidence_qualification"] = np.select(
        [
            (out["tissue_folds_selected"].fillna(0) >= 4) & out["plasma_other_cancer_specific"],
            out["tissue_folds_selected"].fillna(0) >= 4,
            out["plasma_other_cancer_specific"],
            out["plasma_fold_count"].fillna(0) > 0,
        ],
        [
            "tissue_externally_validated + plasma_cfrna_confounded_internal",
            "tissue_externally_validated",
            "plasma_cfrna_confounded_internal_cancer_specific",
            "plasma_cfrna_confounded_internal",
        ],
        default="exploratory_low_stability",
    )

    return out.sort_values("total_evidence_score", ascending=False)


def plot_evidence_diagnostics(
    scored_df: pd.DataFrame,
    out_dir: str | Path = "reports/integration/biomarker_evidence",
) -> None:
    """Save diagnostic seaborn plots for cross-compartment evidence scoring."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    present_tiers = [t for t in TIER_ORDER if t in scored_df["evidence_tier"].values]
    palette = {t: TIER_PALETTE.get(t, "#4C72B0") for t in present_tiers}

    # 1. Total Evidence Score Distribution by Tier
    plt.figure(figsize=(9.5, 5))
    ax1 = sns.histplot(
        data=scored_df,
        x="total_evidence_score",
        hue="evidence_tier",
        hue_order=present_tiers,
        palette=palette,
        bins=25,
        multiple="stack",
        edgecolor="white",
        linewidth=0.5,
    )
    ax1.set_title(
        "Distribution of Total Evidence Scores by Tier",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax1.set_xlabel("Total Evidence Score (0–100)")
    ax1.set_ylabel("Number of Genes")
    sns.move_legend(ax1, "upper right", title="Evidence Tier", fontsize=8)
    plt.tight_layout()
    dist_path = out_path / "evidence_score_distribution.png"
    plt.savefig(dist_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Tissue Score vs. Plasma Score Quadrant Scatter
    plt.figure(figsize=(9.5, 6.5))
    ax2 = sns.scatterplot(
        data=scored_df,
        x="tissue_score",
        y="plasma_score",
        hue="evidence_tier",
        hue_order=present_tiers,
        palette=palette,
        size="integration_bonus",
        sizes=(35, 160),
        alpha=0.8,
        edgecolor="white",
        linewidth=0.4,
    )
    # Quadrant guide lines at midpoints
    ax2.axvline(20, linestyle="--", color="gray", lw=0.9, alpha=0.7)
    ax2.axhline(20, linestyle="--", color="gray", lw=0.9, alpha=0.7)

    # Label top 10 genes if gene_symbol column is present
    if "gene_symbol" in scored_df.columns:
        for _, row in scored_df.head(10).iterrows():
            ax2.text(
                row["tissue_score"] + 0.5,
                row["plasma_score"] + 0.6,
                str(row["gene_symbol"]),
                fontsize=8,
                fontweight="bold",
            )

    ax2.set_title(
        "Tissue Score vs. Plasma Score (Top 10 Genes Labeled)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax2.set_xlabel("Tissue Score (0–40 pts)")
    ax2.set_ylabel("Plasma Score (0–40 pts)")
    ax2.set_xlim(-1.5, 42)
    ax2.set_ylim(-1.5, 42)
    ax2.legend(loc="upper right", fontsize=8, frameon=True)
    plt.tight_layout()
    scatter_path = out_path / "evidence_tissue_vs_plasma_scatter.png"
    plt.savefig(scatter_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Component Score Boxplots by Tier
    melted = scored_df.melt(
        id_vars=["evidence_tier"],
        value_vars=["tissue_score", "plasma_score", "integration_bonus"],
        var_name="Score_Component",
        value_name="Points",
    )
    melted["Score_Component"] = melted["Score_Component"].map(
        {
            "tissue_score": "Tissue (0–40)",
            "plasma_score": "Plasma (0–40)",
            "integration_bonus": "Integration Bonus (0–20)",
        }
    )

    g = sns.catplot(
        data=melted,
        x="Points",
        y="evidence_tier",
        order=present_tiers,
        hue="evidence_tier",
        palette=palette,
        col="Score_Component",
        kind="box",
        sharex=False,
        height=4.0,
        aspect=1.15,
        legend=False,
    )
    g.set_titles("{col_name}", fontweight="bold", fontsize=11)
    g.set_axis_labels("Score Points", "")
    g.fig.suptitle(
        "Evidence Score Component Breakdown by Tier",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    comp_path = out_path / "evidence_component_boxplots.png"
    g.savefig(comp_path, dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    print(
        "Saved evidence diagnostic plots to:\n"
        f"  - {dist_path}\n"
        f"  - {scatter_path}\n"
        f"  - {comp_path}"
    )


if __name__ == "__main__":
    csv_path = Path("reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv")
    if csv_path.exists():
        scored = pd.read_csv(csv_path)
        plot_evidence_diagnostics(scored)
    else:
        print(f"File not found: {csv_path}. Run the evidence integration script first.")