"""Map Illumina 450K CpG probes to gene symbols and genomic coordinates.

``find_gpl_file``, ``load_cpg_gene_map``, ``map_stable_cpgs`` and
``extract_unique_genes`` moved unchanged from ``src/pathway_enrichment.py``.

The annotation file is ``illuminaMethyl450_hg19_GPL16304_TCGAlegacy``
(UCSC Xena, hg19). Its columns are ``#id, gene, chrom, chromStart,
chromEnd, strand``. Unmapped probes have ``gene == "."``.
"""

import logging
from pathlib import Path

import pandas as pd

from oncoomics.core import paths

logger = logging.getLogger(__name__)

SHAP_PATH = paths.find_report("shap_biomarker_rankings.csv")
GPL_CANDIDATES = [
    paths.GPL16304_ANNOTATION,
    paths.GPL16304_ANNOTATION.with_name(paths.GPL16304_ANNOTATION.name + ".gz"),
]


def find_gpl_file() -> Path:
    """Return the first GPL16304 annotation file that exists."""
    for path in GPL_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(
        f"Could not find GPL16304 annotation file in {[str(p) for p in GPL_CANDIDATES]}"
    )


def load_cpg_gene_map(gpl_path: Path) -> pd.DataFrame:
    """Return a two-column frame: ``cpg_id`` and ``raw_gene`` (comma-separated symbols)."""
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
    logger.info(f"Loading CpG-to-gene map from {gpl_path}...")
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
    """Split comma- or semicolon-separated gene entries into a sorted unique list."""
    tokens = {
        token.strip()
        for entry in raw_genes
        for token in str(entry).replace(";", ",").split(",")
    }
    return sorted(tokens - {"", ".", "nan", "NA", "None"})
