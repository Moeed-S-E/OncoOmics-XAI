"""Convert the TCGA-COAD HiSeqV2 matrix into a samples x genes float32 Parquet file.

Samples are put in manifest order. Moved from ``src/rna_preprocessing.py``.
"""

import csv
import logging
from pathlib import Path

import pandas as pd

from oncoomics.core import paths
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
RNA_RAW_PATH = paths.TCGA_RNA_RAW
RNA_OUT_PATH = paths.TISSUE_RNA_MATRIX


def main(output_path: Path = RNA_OUT_PATH) -> None:
    """Build the interim RNA matrix and write it to ``output_path``."""
    output_path = Path(output_path)
    # 1. Load ordered sample IDs from manifest
    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    sample_ids = manifest["sampleID"].tolist()
    logger.info(f"Manifest samples loaded: {len(sample_ids)}")

    # 2. Inspect RNA header first to get gene column name and verify overlap
    with open(RNA_RAW_PATH, "rt", encoding="utf-8") as f:
        header = next(csv.reader(f, delimiter="\t"))

    gene_col = header[0]
    available_samples = set(header[1:])
    missing_samples = [sid for sid in sample_ids if sid not in available_samples]
    if missing_samples:
        raise ValueError(f"Missing {len(missing_samples)} manifest samples in RNA file: {missing_samples[:5]}")

    logger.info(f"RNA raw columns: {len(header)} (gene column: '{gene_col}', total samples: {len(header) - 1})")

    # 3. Load only gene column + 297 matched sample columns
    usecols = [gene_col] + sample_ids
    rna_raw = pd.read_csv(
        RNA_RAW_PATH,
        sep="\t",
        usecols=usecols,
        low_memory=False,
    )
    logger.info(f"Loaded filtered RNA matrix (genes x samples): {rna_raw.shape}")

    # 4. Check for duplicate or missing gene identifiers
    dup_genes = rna_raw[gene_col].duplicated().sum()
    na_gene_ids = rna_raw[gene_col].isna().sum()
    logger.info(f"Duplicate gene IDs: {dup_genes} | Missing gene IDs: {na_gene_ids}")
    if na_gene_ids > 0:
        rna_raw = rna_raw.dropna(subset=[gene_col])
    if dup_genes > 0:
        # Average duplicate gene rows if any exist before transposing
        rna_raw = rna_raw.groupby(gene_col, sort=False).mean(numeric_only=True)
    else:
        rna_raw = rna_raw.set_index(gene_col)

    # 5. Transpose to (samples x genes), enforce exact manifest order, cast to float32
    rna = rna_raw.T.loc[sample_ids].astype("float32")
    rna.index.name = "sampleID"
    rna.columns.name = None

    # 6. Inspect missing values and expression distribution
    total_cells = rna.shape[0] * rna.shape[1]
    total_nans = int(rna.isna().sum().sum())
    genes_with_nans = int((rna.isna().sum(axis=0) > 0).sum())
    samples_with_nans = int((rna.isna().sum(axis=1) > 0).sum())

    logger.info("\n--- RNA Matrix Diagnostics ---")
    logger.info(f"Transposed shape (samples x genes): {rna.shape}")
    logger.info(f"Total NaNs: {total_nans} / {total_cells} ({total_nans / total_cells:.4%})")
    logger.info(f"Genes with >=1 NaN: {genes_with_nans}")
    logger.info(f"Samples with >=1 NaN: {samples_with_nans}")
    logger.info(
        f"Value range -> min: {rna.min().min():.4f}, "
        f"median: {rna.stack().median():.4f}, "
        f"max: {rna.max().max():.4f}"
    )

    # 7. Alignment check and save
    assert rna.index.tolist() == sample_ids, "Sample order mismatch against manifest!"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rna.to_parquet(output_path, index=True)

    # 8. Read-back verification
    rna_check = pd.read_parquet(output_path)
    assert rna_check.shape == rna.shape
    assert rna_check.index.tolist() == sample_ids
    logger.info(f"\nSaved and verified: {output_path} | shape={rna_check.shape} | dtype={rna_check.dtypes.iloc[0]}")

if __name__ == "__main__":
    configure_logging()
    main()
