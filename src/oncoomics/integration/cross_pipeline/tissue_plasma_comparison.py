from __future__ import annotations

import gc
import json
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import fisher_exact, mannwhitneyu
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

INTERIM_LB = Path("data/interim/liquid_biopsy")
LB_XAI_DIR = Path("reports/liquid_biopsy/explainability")
INTEGRATION_DIR = Path("reports/integration/cross_pipeline_validation")

TISSUE_SHAP_CANDIDATES = [
    Path("reports/tissue/explainability/shap_biomarker_rankings.csv"),
    Path("reports/shap_biomarker_rankings.csv"),
]
CPG_GENE_CANDIDATES = [
    Path("reports/tissue/biomarkers/cpg_to_gene_mapping.csv"),
    Path("reports/cpg_to_gene_mapping.csv"),
]

N_SPLITS = 5
K_FEATURES = 200
RANDOM_STATE = 42


def first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists():
            return p
    return None


def extract_plasma_mrna_biomarkers(
    X_df: pd.DataFrame,
    manifest: pd.DataFrame,
    fmeta: pd.DataFrame,
) -> pd.DataFrame:
    """Extract 5-fold stable plasma mRNA biomarkers for CRC_vs_Healthy."""
    mask = manifest["disease"].isin(["Colorectal Cancer patient", "Healthy donor"])
    sub_m = manifest.loc[mask]
    mrna_cols = fmeta.index[fmeta["biotype"] == "mRNA"]

    X = X_df.loc[sub_m.index, mrna_cols].to_numpy(dtype=np.float32)
    y = (sub_m["disease"] == "Colorectal Cancer patient").to_numpy(dtype=np.int32)

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    fold_counts: Counter[str] = Counter()
    coef_sums: Counter[str] = Counter()
    abs_coef_sums: Counter[str] = Counter()

    for tr_idx, _ in skf.split(X, y):
        X_tr, y_tr = X[tr_idx], y[tr_idx]

        vt = VarianceThreshold(threshold=1e-4)
        X_tr_vt = vt.fit_transform(X_tr)
        kept_vt = mrna_cols[vt.get_support()]

        skb = SelectKBest(score_func=f_classif, k=min(K_FEATURES, X_tr_vt.shape[1]))
        X_tr_sel = skb.fit_transform(X_tr_vt, y_tr)
        kept_skb = kept_vt[skb.get_support()]

        scaler = StandardScaler()
        X_tr_sc = scaler.fit_transform(X_tr_sel)

        clf = LogisticRegression(
            alpha=10.0,  # = 1/C; same fit as the former C=0.1 (sklearn>=1.10)
            class_weight="balanced",
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
        clf.fit(X_tr_sc, y_tr)

        for fid, w in zip(kept_skb, clf.coef_[0]):
            fold_counts[fid] += 1
            coef_sums[fid] += float(w)  # type: ignore
            abs_coef_sums[fid] += float(abs(w)) # type: ignore

    del X
    gc.collect()

    crc_idx = manifest["disease"] == "Colorectal Cancer patient"
    hlt_idx = manifest["disease"] == "Healthy donor"
    oth_idx = ~manifest["disease"].isin(["Colorectal Cancer patient", "Healthy donor"])

    rows = []
    for fid, count in fold_counts.items():
        crc_vals = X_df.loc[crc_idx, fid].to_numpy()
        hlt_vals = X_df.loc[hlt_idx, fid].to_numpy()
        oth_vals = X_df.loc[oth_idx, fid].to_numpy()

        _, p_hlt = mannwhitneyu(crc_vals, hlt_vals, alternative="two-sided")
        _, p_oth = mannwhitneyu(crc_vals, oth_vals, alternative="two-sided")

        rows.append(
            {
                "feature_id": fid,
                "gene_symbol": str(fmeta.loc[fid, "gene_symbol"]),
                "gene_id": str(fmeta.loc[fid, "gene_id"]),
                "fold_count": count,
                "mean_coef": coef_sums[fid] / count,
                "mean_abs_coef": abs_coef_sums[fid] / count,
                "direction_crc_vs_healthy": "up" if crc_vals.mean() > hlt_vals.mean() else "down",
                "delta_log_cpm_vs_healthy": float(crc_vals.mean() - hlt_vals.mean()),
                "mwu_p_vs_healthy": float(p_hlt), # type: ignore
                "delta_log_cpm_vs_other_cancers": float(crc_vals.mean() - oth_vals.mean()),
                "mwu_p_vs_other_cancers": float(p_oth), # type: ignore
            }
        )

    return pd.DataFrame(rows).sort_values(
        ["fold_count", "mean_abs_coef"], ascending=[False, False]
    )


def extract_tissue_gene_symbols(
    shap_path: Path | None, cpg_path: Path | None
) -> tuple[set[str], pd.DataFrame]:
    """Extract gene symbols from tissue SHAP rankings (and CpG-to-gene map if available)."""
    if shap_path is None:
        return set(), pd.DataFrame()

    shap_df = pd.read_csv(shap_path)
    feat_col = next(
        (c for c in ["feature", "gene", "gene_symbol", "biomarker"] if c in shap_df.columns),
        shap_df.columns[0],
    )
    shap_df["raw_feature"] = shap_df[feat_col].astype(str)

    cpg_map: dict[str, str] = {}
    if cpg_path is not None:
        cpg_df = pd.read_csv(cpg_path)
        probe_col = next((c for c in ["probe", "cpg", "IlmnID", "feature"] if c in cpg_df.columns), None)
        gene_col = next((c for c in ["gene", "gene_symbol", "UCSC_RefGene_Name"] if c in cpg_df.columns), None)
        if probe_col and gene_col:
            for p, g in zip(cpg_df[probe_col].astype(str), cpg_df[gene_col].astype(str)):
                if g and g != "nan":
                    cpg_map[p] = g.split(";")[0].strip()

    genes = []
    for raw in shap_df["raw_feature"]:
        if raw.startswith("cg"):
            genes.append(cpg_map.get(raw, ""))
        else:
            genes.append(raw.split("|")[0].strip())

    shap_df["mapped_gene_symbol"] = genes
    tissue_genes = {g for g in genes if g and g != "nan"}
    return tissue_genes, shap_df


def save_visualizations(
    plasma_df: pd.DataFrame,
    stable_plasma: pd.DataFrame,
    summary: dict,
    overlap_df: pd.DataFrame,
    lb_xai_dir: Path,
    integration_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    dir_palette = {"up": "#D55E00", "down": "#0072B2"}

    # 1. Top 20 Stable Plasma mRNA Biomarkers
    top_df = (stable_plasma if len(stable_plasma) > 0 else plasma_df).head(20).copy()
    plt.figure(figsize=(9.5, 6.5))
    ax = sns.barplot(
        data=top_df,
        x="mean_abs_coef",
        y="gene_symbol",
        hue="direction_crc_vs_healthy",
        palette=dir_palette,
        dodge=False,
    )
    ax.set_title(
        "Top 20 Stable Plasma mRNA Biomarkers (GSE174302, CRC vs Healthy)",
        fontsize=12,
        fontweight="bold",
        pad=10,
    )
    ax.set_xlabel("Mean |Logistic Regression Coefficient|")
    ax.set_ylabel("Gene Symbol")
    ax.legend(title="Direction in CRC", loc="lower right")
    plt.tight_layout()
    top_path = lb_xai_dir / "gse174302_top20_plasma_mrna.png"
    plt.savefig(top_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 2. Volcano-style Plot (Delta log-CPM vs -log10 Mann-Whitney p-value)
    vdf = plasma_df.copy()
    vdf["neg_log10_p"] = -np.log10(np.maximum(vdf["mwu_p_vs_healthy"], 1e-300))
    vdf["stability"] = np.where(vdf["fold_count"] >= 4, "Stable (4-5 folds)", "Unstable (1-3 folds)")

    plt.figure(figsize=(9.5, 6))
    ax_v = sns.scatterplot(
        data=vdf,
        x="delta_log_cpm_vs_healthy",
        y="neg_log10_p",
        hue="direction_crc_vs_healthy",
        style="stability",
        palette=dir_palette,
        alpha=0.8,
        s=55,
    )
    ax_v.axvline(0, linestyle="--", color="gray", lw=1)
    ax_v.axhline(-np.log10(0.05), linestyle=":", color="gray", lw=1, label="p = 0.05")
    for _, row in vdf.sort_values("neg_log10_p", ascending=False).head(10).iterrows():
        ax_v.text(
            row["delta_log_cpm_vs_healthy"],
            row["neg_log10_p"] + 0.15,
            row["gene_symbol"],
            fontsize=8,
            ha="center",
        )
    ax_v.set_title(
        "Plasma mRNA Effect Size vs Significance (CRC vs Healthy)",
        fontsize=12,
        fontweight="bold",
    )
    ax_v.set_xlabel("Δ Mean log1p(CPM) (CRC − Healthy)")
    ax_v.set_ylabel("-log10(Mann-Whitney p-value)")
    ax_v.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    volcano_path = lb_xai_dir / "gse174302_plasma_mrna_volcano.png"
    plt.savefig(volcano_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Fold Selection Stability Distribution
    fold_counts = plasma_df["fold_count"].value_counts().sort_index()
    plt.figure(figsize=(7.5, 4.5))
    ax_f = sns.barplot(
        x=fold_counts.index.astype(str),
        y=fold_counts.values,
        color="#0062ce",
    )
    for container in ax_f.containers:
        ax_f.bar_label(container, fmt="%d", padding=3, fontsize=9)  # type: ignore
    ax_f.set_title(
        "Plasma mRNA Feature Selection Stability (5-Fold CV)",
        fontsize=12,
        fontweight="bold",
    )
    ax_f.set_xlabel("Number of Folds Selected")
    ax_f.set_ylabel("Number of mRNA Features")
    plt.tight_layout()
    stab_path = lb_xai_dir / "gse174302_plasma_fold_stability.png"
    plt.savefig(stab_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 4. Tissue vs. Plasma Gene Overlap Summary
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5))
    categories = [
        "Tissue Genes\n(in Plasma BG)",
        "Plasma Selected\n(>=1 fold)",
        "Overlap\n(>=1 fold)",
        "Overlap\n(>=4/5 folds)",
    ]
    counts = [
        summary["tissue_genes_in_plasma_background"],
        summary["plasma_selected_mrna_any_fold"],
        summary["overlap_any_fold_count"],
        summary["overlap_stable_4of5_count"],
    ]
    sns.barplot(x=categories, y=counts, color="#4C72B0", ax=ax1)
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%d", padding=3, fontsize=9)  # type: ignore
    ax1.set_title(
        f"Tissue vs. Plasma Overlap\nFisher OR={summary['fisher_odds_ratio']:.2f}, "
        f"p={summary['fisher_p_value']:.3g}",
        fontsize=11,
        fontweight="bold",
    )
    ax1.set_ylabel("Gene Count")
    ax1.tick_params(axis="x", labelsize=9)

    if len(overlap_df) > 0:
        ov_top = overlap_df.head(15).copy()
        sns.barplot(
            data=ov_top,
            x="mean_abs_coef",
            y="gene_symbol",
            hue="direction_crc_vs_healthy",
            palette=dir_palette,
            dodge=False,
            ax=ax2,
        )
        ax2.set_title("Top Overlapping Genes (Tissue ∩ Plasma)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Mean |Plasma Coef|")
        ax2.set_ylabel("")
        ax2.legend(title="Direction in CRC", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "No overlapping genes found", ha="center", va="center", fontsize=11)
        ax2.set_axis_off()

    fig.suptitle(
        "Cross-Pipeline Integration: TCGA-COAD Tissue vs. GSE174302 Plasma",
        fontsize=13,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    ov_path = integration_dir / "tissue_plasma_overlap_summary.png"
    fig.savefig(ov_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(
        "\nSaved visualizations to:\n"
        f"  - {top_path}\n"
        f"  - {volcano_path}\n"
        f"  - {stab_path}\n"
        f"  - {ov_path}"
    )


def main() -> None:
    LB_XAI_DIR.mkdir(parents=True, exist_ok=True)
    INTEGRATION_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(INTERIM_LB / "gse174302_manifest.parquet")
    X_df = pd.read_parquet(INTERIM_LB / "gse174302_intron_spanning_log1p_cpm.parquet")
    fmeta = pd.read_parquet(INTERIM_LB / "gse174302_intron_spanning_features.parquet")

    plasma_df = extract_plasma_mrna_biomarkers(X_df, manifest, fmeta)
    plasma_df.to_csv(LB_XAI_DIR / "gse174302_plasma_mrna_biomarkers.csv", index=False)

    stable_plasma = plasma_df[plasma_df["fold_count"] >= 4].copy()
    print(f"Total selected plasma mRNAs (>=1 fold): {len(plasma_df)}")
    print(f"Stable plasma mRNAs (>=4/5 folds): {len(stable_plasma)}")
    print("\nTop 15 Stable Plasma mRNA Biomarkers:")
    print(
        stable_plasma[
            [
                "gene_symbol",
                "fold_count",
                "mean_abs_coef",
                "direction_crc_vs_healthy",
                "mwu_p_vs_healthy",
                "mwu_p_vs_other_cancers",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

    shap_path = first_existing(TISSUE_SHAP_CANDIDATES)
    cpg_path = first_existing(CPG_GENE_CANDIDATES)
    tissue_genes, _ = extract_tissue_gene_symbols(shap_path, cpg_path)

    all_mrna_genes = set(fmeta.loc[fmeta["biotype"] == "mRNA", "gene_symbol"].astype(str))
    plasma_genes_any = set(plasma_df["gene_symbol"].astype(str))
    plasma_genes_stable = set(stable_plasma["gene_symbol"].astype(str))

    overlap_any = sorted(plasma_genes_any & tissue_genes)
    overlap_stable = sorted(plasma_genes_stable & tissue_genes)

    # Fisher's exact test on >=1-fold plasma mRNA vs tissue genes within measured plasma mRNAs
    bg_tissue = tissue_genes & all_mrna_genes
    a = len(plasma_genes_any & bg_tissue)
    b = len(plasma_genes_any - bg_tissue)
    c = len(bg_tissue - plasma_genes_any)
    d = len(all_mrna_genes - (plasma_genes_any | bg_tissue))
    odds_ratio, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")

    overlap_df = plasma_df[plasma_df["gene_symbol"].isin(overlap_any)].copy()
    overlap_df.to_csv(INTEGRATION_DIR / "tissue_plasma_gene_overlap.csv", index=False)

    summary = {
        "tissue_shap_source": str(shap_path) if shap_path else None,
        "measured_plasma_mrna_genes": len(all_mrna_genes),
        "tissue_biomarker_genes": len(tissue_genes),
        "tissue_genes_in_plasma_background": len(bg_tissue),
        "plasma_selected_mrna_any_fold": len(plasma_genes_any),
        "plasma_selected_mrna_stable_4of5": len(plasma_genes_stable),
        "overlap_any_fold_count": len(overlap_any),
        "overlap_stable_4of5_count": len(overlap_stable),
        "overlap_genes_any_fold": overlap_any,
        "overlap_genes_stable_4of5": overlap_stable,
        "fisher_odds_ratio": float(odds_ratio), # type: ignore
        "fisher_p_value": float(fisher_p), # type: ignore
    }
    with open(INTEGRATION_DIR / "tissue_plasma_overlap_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    save_visualizations(
        plasma_df=plasma_df,
        stable_plasma=stable_plasma,
        summary=summary,
        overlap_df=overlap_df,
        lb_xai_dir=LB_XAI_DIR,
        integration_dir=INTEGRATION_DIR,
    )

    print("\n--- Tissue vs. Plasma Gene Overlap ---")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()