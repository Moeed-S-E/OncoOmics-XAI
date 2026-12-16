import json
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import gseapy as gp
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

BIOMARKERS_PATH = Path("reports/selected_biomarkers_by_fold.json")
SHAP_PATH = Path("reports/shap_biomarker_rankings.csv")
GPL_CANDIDATES = [
    Path("data/raw/methylation/illuminaMethyl450_hg19_GPL16304_TCGAlegacy"),
    Path("data/raw/methylation/illuminaMethyl450_hg19_GPL16304_TCGAlegacy.gz"),
]
REPORTS_DIR = Path("reports")

GENE_SETS = ["KEGG_2021_Human", "GO_Biological_Process_2023"]
LIBRARY_PALETTE = {
    "KEGG_2021_Human": "#0072B2",
    "GO_Biological_Process_2023": "#009E73",
}
RNA_LABEL = "RNA_stable_5folds"
METH_LABEL = "Meth_mapped_stable_5folds"
COMBINED_LABEL = "Multiomic_combined"
ALPHA = 0.05
P_COL = "Adjusted P-value"


# Inputs

def find_gpl_file() -> Path:
    for path in GPL_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find GPL16304 annotation file in {[str(p) for p in GPL_CANDIDATES]}"
    )


def load_cpg_gene_map(gpl_path: Path) -> pd.DataFrame:
    df = pd.read_csv(gpl_path, sep="\t", low_memory=False)
    id_names = ["#id", "id", "ID", "Composite Element REF"]
    gene_names = ["gene", "UCSC_RefGene_Name", "Gene_Symbol"]
    id_col = next((c for c in id_names if c in df.columns), df.columns[0])
    gene_col = next((c for c in gene_names if c in df.columns), None)
    if gene_col is None:
        raise ValueError(
            f"Could not find gene column in {gpl_path}. Columns: {list(df.columns)}"
        )

    out = df[[id_col, gene_col]].rename(columns={id_col: "cpg_id", gene_col: "raw_gene"})
    out["cpg_id"] = out["cpg_id"].astype(str).str.strip()
    out["raw_gene"] = out["raw_gene"].fillna("").astype(str)
    return out


def map_stable_cpgs(stable_cpgs: set[str]) -> pd.DataFrame:
    """Map stable CpGs to genes and attach SHAP importance if available."""
    gpl_path = find_gpl_file()
    print(f"Loading CpG-to-gene map from {gpl_path}...")
    cpg_map = load_cpg_gene_map(gpl_path)
    mapped = cpg_map[cpg_map["cpg_id"].isin(stable_cpgs)]

    if SHAP_PATH.exists():
        shap_df = pd.read_csv(SHAP_PATH)
        mapped = mapped.merge(
            shap_df[["feature", "mean_abs_shap", "folds_selected"]],
            left_on="cpg_id",
            right_on="feature",
            how="left",
        ).drop(columns="feature")
    return mapped


def extract_unique_genes(raw_genes: pd.Series) -> list[str]:
    tokens = {
        token.strip()
        for entry in raw_genes
        for token in str(entry).replace(";", ",").split(",")
    }
    return sorted(tokens - {"", ".", "nan", "NA", "None"})


# Enrichment

def run_enrichr(genes: list[str], label: str) -> pd.DataFrame:
    if len(genes) < 5:
        print(f"Skipping Enrichr for {label}: only {len(genes)} genes.")
        return pd.DataFrame()

    frames = []
    for library in GENE_SETS:
        results = gp.enrichr(
            gene_list=genes, gene_sets=library, organism="human", outdir=None
        ).results.copy()
        if not results.empty: # type: ignore
            results["gene_set_library"] = library # type: ignore
            results["biomarker_source"] = label # type: ignore
            frames.append(results)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


# Figures

def neg_log10(p: pd.Series) -> pd.Series:
    return -np.log10(p.clip(lower=1e-300)) # type: ignore


def short_label(term: str) -> str:
    return textwrap.fill(term, width=55)


def save_figure(fig: plt.Figure, ax: plt.Axes, title: str, filename: str) -> None: # type: ignore
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")
    fig.savefig(REPORTS_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_top_pathways(top: pd.DataFrame) -> None:
    data = top.head(12).assign(
        score=lambda d: neg_log10(d[P_COL]), label=lambda d: d["Term"].map(short_label)
    )
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(
        data=data, x="score", y="label", hue="gene_set_library",
        palette=LIBRARY_PALETTE, dodge=False, saturation=1, ax=ax,
    )
    ax.axvline(
        -np.log10(ALPHA), color="#D55E00", linestyle="--", label=f"Adj. P = {ALPHA}"
    )
    ax.set_xlabel("-log10(Adjusted P-value)")
    ax.set_ylabel("")
    ax.legend(loc="lower right")
    sns.despine(ax=ax)
    save_figure(fig, ax, "Top Pathways: Stable Multiomic Biomarkers", "gseapy_top_pathways.png")


def plot_dotplot(top: pd.DataFrame) -> None:
    """Share of each pathway that was hit, with hit count and significance."""
    overlap = top["Overlap"].str.split("/", expand=True).astype(int)
    data = top.assign(
        **{"Genes hit": overlap[0]},
        fraction=overlap[0] / overlap[1],
        **{"-log10 adj. P": neg_log10(top[P_COL])},
        label=top["Term"].map(short_label),
    )
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.scatterplot(
        data=data, x="fraction", y="label", size="Genes hit", hue="-log10 adj. P",
        sizes=(40, 320), palette="viridis", ax=ax,
    )
    ax.set_xlabel("Fraction of pathway genes in biomarker list")
    ax.set_ylabel("")
    ax.margins(y=0.04)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", frameon=False)
    sns.despine(ax=ax)
    save_figure(fig, ax, "Pathway Overlap and Significance", "gseapy_dotplot.png")


def plot_source_comparison(results: pd.DataFrame, top: pd.DataFrame) -> None:
    """Which biomarker list supports each top combined pathway."""
    matrix = (
        results.assign(score=neg_log10(results[P_COL]))
        .pivot_table(index="Term", columns="biomarker_source", values="score")
        .reindex(index=top["Term"], columns=[RNA_LABEL, METH_LABEL, COMBINED_LABEL])
    )
    matrix.index = matrix.index.map(short_label)

    fig, ax = plt.subplots(figsize=(8, 9))
    sns.heatmap(
        matrix, cmap="viridis", vmin=0, annot=True, fmt=".1f", linewidths=0.5,
        cbar_kws={"label": "-log10(Adjusted P-value)"}, ax=ax,
    )
    ax.set_xticklabels(["RNA", "Methylation", "Combined"], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    save_figure(fig, ax, "Pathway Support by Biomarker Source", "gseapy_source_comparison.png")


def plot_gene_membership(
    top: pd.DataFrame, rna_genes: list[str], meth_genes: list[str]
) -> None:
    """Genes behind the top 10 pathways, coloured by the modality they came from."""
    long = (
        top.head(10)[["Term", "Genes"]]
        .assign(gene=lambda d: d["Genes"].str.split(";"))
        .explode("gene")
    )
    genes = long["gene"].value_counts().head(30).index

    rna = {g.upper() for g in rna_genes}
    meth = {g.upper() for g in meth_genes}
    # 1 = RNA, 2 = methylation, 3 = both
    long["source"] = long["gene"].str.upper().map(lambda g: (g in rna) + 2 * (g in meth))
    matrix = (
        long[long["gene"].isin(genes)]
        .pivot_table(index="Term", columns="gene", values="source", aggfunc="max")
        .reindex(index=top["Term"].head(10), columns=genes)
    )
    matrix.index = matrix.index.map(short_label)

    colors = ["#0072B2", "#D55E00", "#CC79A7"]
    fig, ax = plt.subplots(figsize=(13, 7))
    sns.heatmap(
        matrix, cmap=ListedColormap(colors), vmin=0.5, vmax=3.5, cbar=False,
        linewidths=0.5, linecolor="#dddddd", xticklabels=True, ax=ax,
    )
    ax.legend(
        handles=[Patch(color=c, label=l) for c, l in zip(colors, ["RNA", "Methylation", "Both"])],
        bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False,
    )
    ax.set_xlabel("")
    ax.set_ylabel("")
    save_figure(fig, ax, "Genes Driving the Top Pathways", "gseapy_gene_membership.png")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    with open(BIOMARKERS_PATH) as f:
        biomarkers = json.load(f)
    rna_genes = sorted(set(biomarkers["stable_rna_genes_all_5_folds"]))
    stable_cpgs = set(biomarkers["stable_meth_cpgs_all_5_folds"])

    mapped = map_stable_cpgs(stable_cpgs)
    mapped.to_csv(REPORTS_DIR / "cpg_to_gene_mapping.csv", index=False)
    meth_genes = extract_unique_genes(mapped["raw_gene"])
    combined_genes = sorted(set(rna_genes) | set(meth_genes))
    print(
        f"Gene counts -> Stable RNA: {len(rna_genes)} | "
        f"Mapped Methylation: {len(meth_genes)} | "
        f"Combined Multiomic: {len(combined_genes)}"
    )

    gene_lists = {RNA_LABEL: rna_genes, METH_LABEL: meth_genes, COMBINED_LABEL: combined_genes}
    results = pd.concat(
        [run_enrichr(genes, label) for label, genes in gene_lists.items()],
        ignore_index=True,
    )
    if results.empty:
        print("No enrichment results returned.")
        return

    results = results.sort_values(P_COL)
    results.to_csv(REPORTS_DIR / "gseapy_pathways.csv", index=False)
    print(f"\nTotal significant pathways (Adj P < {ALPHA}): {(results[P_COL] < ALPHA).sum()}")

    top = results[results["biomarker_source"] == COMBINED_LABEL].head(15)
    if top.empty:
        print("No results for the combined gene list; skipping figures.")
        return

    print("\n--- Top 15 Enriched Pathways (Multiomic Combined) ---")
    columns = ["gene_set_library", "Term", "Overlap", P_COL, "Genes"]
    print(top[columns].to_string(index=False))

    sns.set_theme(style="ticks")
    plot_top_pathways(top)
    plot_dotplot(top)
    plot_source_comparison(results, top)
    plot_gene_membership(top, rna_genes, meth_genes)


if __name__ == "__main__":
    main()