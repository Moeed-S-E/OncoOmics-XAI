import json
import logging
from pathlib import Path

import gseapy as gp
import pandas as pd
import pyarrow.parquet as pq

from oncoomics.core import paths
from oncoomics.core.config import tissue_config
from oncoomics.core.logging import configure_logging
from oncoomics.integration.biomarker_mapping.cpg_to_gene import (
    extract_unique_genes,
    find_gpl_file,
    load_cpg_gene_map,
    map_stable_cpgs,
)

logger = logging.getLogger(__name__)

_pw = tissue_config()["pathways"]
GENE_SETS = list(_pw["gene_sets"])
ALPHA = float(_pw["alpha"])
MIN_GENES = int(_pw["min_genes"])
P_COL = "Adjusted P-value"


def _resolve_report(name: str, *fallbacks: Path) -> Path:
    candidate = paths.find_report(name)
    if candidate.exists():
        return candidate
    for p in (paths.REPORTS_DIR / name, *fallbacks):
        if p.exists():
            return p
    return candidate


BIOMARKERS_PATH = _resolve_report(
    "selected_biomarkers_by_fold.json",
    paths.report_dir("tissue", "benchmarks") / "selected_biomarkers_by_fold.json",
)
TISSUE_ORIGINAL_PATH = _resolve_report(
    "gseapy_pathways.csv",
    paths.report_dir("tissue", "biomarkers") / "gseapy_pathways.csv",
)
PLASMA_BIOMARKERS_PATH = paths.REPORTS_DIR / "liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv"
PLASMA_ORIGINAL_PATH = paths.REPORTS_DIR / "integration/pathway_analysis/gse174302_plasma_pathways.csv"
PLASMA_FEATURES_PATH = paths.INTERIM_DIR / "liquid_biopsy/gse174302_intron_spanning_features.parquet"
OUT_DIR = paths.REPORTS_DIR / "integration/pathway_analysis"


def _clean(genes) -> set[str]:
    return {str(g).strip().upper() for g in genes if str(g).strip() not in {"", "nan", "."}}


def rna_universe() -> set[str]:
    """Gene columns of the TCGA-COAD RNA matrix (samples x genes)."""
    names = pq.read_schema(paths.TISSUE_RNA_MATRIX).names
    return _clean(n for n in names if not n.startswith("__index_level"))


def meth_universe() -> set[str]:
    """Genes with at least one mapped 450K probe in GPL16304."""
    cpg_map = load_cpg_gene_map(find_gpl_file())
    return _clean(extract_unique_genes(cpg_map["raw_gene"]))


def plasma_universe() -> set[str]:
    fmeta = pd.read_parquet(PLASMA_FEATURES_PATH)
    return _clean(fmeta.loc[fmeta["biotype"] == "mRNA", "gene_symbol"])


def run_with_background(genes: list[str], universe: set[str], label: str) -> pd.DataFrame:
    """Enrichr-library ORA tested against ``universe`` instead of the genome."""
    genes_in = sorted(_clean(genes) & universe)
    dropped = len(set(_clean(genes)) - universe)
    if dropped:
        logger.warning(f"{label}: {dropped} biomarker genes are outside the universe and ignored.")
    if len(genes_in) < MIN_GENES:
        logger.info(f"Skipping {label}: only {len(genes_in)} genes in universe.")
        return pd.DataFrame()

    frames = []
    for library in GENE_SETS:
        res = gp.enrichr(
            gene_list=genes_in,
            gene_sets=library,
            background=sorted(universe),
            organism="human",
            outdir=None,
        ).results.copy()
        if not res.empty: # type: ignore
            res["gene_set_library"] = library # type: ignore
            res["biomarker_source"] = label # type: ignore
            res["background_size"] = len(universe) # type: ignore
            frames.append(res)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def compare(original: pd.DataFrame, restricted: pd.DataFrame) -> pd.DataFrame:
    """Join genome-wide and restricted-background results per term and source."""
    if restricted.empty:
        return pd.DataFrame()
    keys = ["biomarker_source", "Term"]
    orig_cols = [c for c in ["biomarker_source", "Term", P_COL, "Overlap"] if c in original.columns]
    orig = original[orig_cols].rename(
        columns={P_COL: "adj_p_genome", "Overlap": "overlap_genome"}
    )
    new_cols = [c for c in ["biomarker_source", "Term", "gene_set_library", P_COL, "Overlap", "background_size"] if c in restricted.columns]
    if "Term" not in restricted.columns or P_COL not in restricted.columns:
        logger.warning(f"Unexpected restricted columns: {list(restricted.columns)}")
        return pd.DataFrame()
    new = restricted[new_cols].rename(
        columns={P_COL: "adj_p_matched", "Overlap": "overlap_matched"}
    )
    merged = new.merge(orig.drop_duplicates(keys), on=keys, how="outer")
    sig_g = merged["adj_p_genome"] < ALPHA
    sig_m = merged["adj_p_matched"] < ALPHA
    merged["status"] = "not_significant"
    merged.loc[sig_g & sig_m, "status"] = "retained"
    merged.loc[sig_g & ~sig_m, "status"] = "lost_with_matched_background"
    merged.loc[~sig_g & sig_m, "status"] = "gained_with_matched_background"
    return merged.sort_values(["status", "adj_p_matched"])


def tissue_gene_lists() -> dict[str, list[str]]:
    with open(BIOMARKERS_PATH) as f:
        biomarkers = json.load(f)
    rna = sorted(set(biomarkers["stable_rna_genes_all_5_folds"]))
    mapped = map_stable_cpgs(set(biomarkers["stable_meth_cpgs_all_5_folds"]))
    meth = extract_unique_genes(mapped["raw_gene"])
    return {
        "RNA_stable_5folds": rna,
        "Meth_mapped_stable_5folds": meth,
        "Multiomic_combined": sorted(set(rna) | set(meth)),
    }


def plasma_gene_lists() -> dict[str, list[str]]:
    df = pd.read_csv(PLASMA_BIOMARKERS_PATH)
    stable = df[df["fold_count"] >= 4]

    def pick(mask=None) -> list[str]:
        sub = stable if mask is None else stable[mask]
        return sorted(sub["gene_symbol"].dropna().astype(str).unique())

    d = stable["direction_crc_vs_healthy"]
    return {
        "plasma_mrna_stable_4of5": pick(),
        "plasma_mrna_up": pick(d == "up"),
        "plasma_mrna_down": pick(d == "down"),
    }


def summarize(cmp: pd.DataFrame, name: str) -> dict:
    counts = cmp["status"].value_counts().to_dict() if not cmp.empty else {}
    return {"cohort": name, "alpha": ALPHA, "term_status_counts": counts}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rna_u, meth_u, plasma_u = rna_universe(), meth_universe(), plasma_universe()
    logger.info(f"Universe sizes: RNA={len(rna_u)}, Meth={len(meth_u)}, Plasma mRNA={len(plasma_u)}")

    tissue_universe = {
        "RNA_stable_5folds": rna_u,
        "Meth_mapped_stable_5folds": meth_u,
        "Multiomic_combined": rna_u | meth_u,
    }
    tissue_new = pd.concat(
        [run_with_background(g, tissue_universe[k], k) for k, g in tissue_gene_lists().items()],
        ignore_index=True,
    )
    plasma_new = pd.concat(
        [run_with_background(g, plasma_u, k) for k, g in plasma_gene_lists().items()],
        ignore_index=True,
    )

    tissue_cmp = compare(pd.read_csv(TISSUE_ORIGINAL_PATH), tissue_new)
    plasma_cmp = compare(pd.read_csv(PLASMA_ORIGINAL_PATH), plasma_new)
    tissue_cmp.to_csv(OUT_DIR / "tissue_background_sensitivity.csv", index=False)
    plasma_cmp.to_csv(OUT_DIR / "plasma_background_sensitivity.csv", index=False)

    summary = {
        "universe_sizes": {"tissue_rna": len(rna_u), "tissue_meth": len(meth_u), "plasma_mrna": len(plasma_u)},
        "results": [summarize(tissue_cmp, "tissue"), summarize(plasma_cmp, "plasma")],
    }
    with open(OUT_DIR / "background_sensitivity_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    configure_logging()
    main()