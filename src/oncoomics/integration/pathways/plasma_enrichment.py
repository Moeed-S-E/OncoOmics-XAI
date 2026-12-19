from __future__ import annotations

import json
from pathlib import Path

import gseapy as gp
import pandas as pd
from scipy.stats import fisher_exact

PLASMA_BIOMARKERS_PATH = Path("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")
TISSUE_PATHWAYS_PATH = Path("reports/gseapy_pathways.csv")
OUT_DIR = Path("reports/integration/pathway_analysis")

LIBRARIES = ["KEGG_2021_Human", "GO_Biological_Process_2023"]


def run_enrichr(genes: list[str], label: str) -> pd.DataFrame:
    if len(genes) < 5:
        return pd.DataFrame()
    enr = gp.enrichr(
        gene_list=genes,
        gene_sets=LIBRARIES,
        organism="human",
        outdir=None,
    )
    df = enr.results.copy()
    df["biomarker_source"] = label # type: ignore
    return df # type: ignore


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plasma_df = pd.read_csv(PLASMA_BIOMARKERS_PATH)
    stable = plasma_df[plasma_df["fold_count"] >= 4].copy()

    gene_sets_to_run = {
        "plasma_mrna_stable_4of5": sorted(
            stable["gene_symbol"].dropna().astype(str).unique()
        ),
        "plasma_mrna_up": sorted(
            stable.loc[stable["direction_crc_vs_healthy"] == "up", "gene_symbol"]
            .dropna()
            .astype(str)
            .unique()
        ),
        "plasma_mrna_down": sorted(
            stable.loc[stable["direction_crc_vs_healthy"] == "down", "gene_symbol"]
            .dropna()
            .astype(str)
            .unique()
        ),
    }

    frames = []
    for label, genes in gene_sets_to_run.items():
        print(f"Running Enrichr for {label} ({len(genes)} genes)...")
        res = run_enrichr(genes, label)
        if not res.empty:
            frames.append(res)

    plasma_pw = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    plasma_pw.to_csv(OUT_DIR / "gse174302_plasma_pathways.csv", index=False)

    sig_plasma = (
        plasma_pw[plasma_pw["Adjusted P-value"] < 0.05].copy()
        if not plasma_pw.empty
        else pd.DataFrame()
    )
    print(f"\nSignificant plasma pathways (FDR < 0.05): {len(sig_plasma)}")
    if not sig_plasma.empty:
        print(
            sig_plasma[
                ["biomarker_source", "Gene_set", "Term", "Overlap", "Adjusted P-value", "Genes"]
            ]
            .sort_values("Adjusted P-value")
            .head(15)
            .to_string(index=False)
        )

    # Compare against tissue pathways
    tissue_pw = pd.read_csv(TISSUE_PATHWAYS_PATH)
    sig_tissue = tissue_pw[tissue_pw["Adjusted P-value"] < 0.05].copy()

    tissue_terms = set(sig_tissue["Term"])
    plasma_terms = set(sig_plasma["Term"]) if not sig_plasma.empty else set()
    shared_terms = sorted(tissue_terms & plasma_terms)

    # Background of all tested terms across both runs
    all_tested_terms = set(tissue_pw["Term"]) | (
        set(plasma_pw["Term"]) if not plasma_pw.empty else set()
    )
    a = len(shared_terms)
    b = len(plasma_terms - tissue_terms)
    c = len(tissue_terms - plasma_terms)
    d = max(len(all_tested_terms - (plasma_terms | tissue_terms)), 0)
    odds_ratio, fisher_p = fisher_exact([[a, b], [c, d]], alternative="greater")

    if shared_terms:
        shared_df = sig_plasma[sig_plasma["Term"].isin(shared_terms)].merge(
            sig_tissue[["Term", "biomarker_source", "Adjusted P-value", "Genes"]],
            on="Term",
            suffixes=("_plasma", "_tissue"),
        )
    else:
        shared_df = pd.DataFrame()
    shared_df.to_csv(OUT_DIR / "tissue_plasma_shared_pathways.csv", index=False)

    summary = {
        "tissue_sig_pathways_fdr05": len(tissue_terms),
        "plasma_sig_pathways_fdr05": len(plasma_terms),
        "shared_sig_pathways_count": len(shared_terms),
        "shared_sig_pathways": shared_terms,
        "pathway_fisher_odds_ratio": float(odds_ratio), # type: ignore
        "pathway_fisher_p_value": float(fisher_p), # type: ignore
    }
    with open(OUT_DIR / "pathway_convergence_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- Tissue vs. Plasma Pathway Convergence ---")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()