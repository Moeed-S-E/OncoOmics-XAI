import csv
from pathlib import Path
import pandas as pd

MANIFEST_PATH = Path("data/interim/sample_manifest.parquet")
RNA_RAW_PATH = Path("data/raw/rna/HiSeqV2")
RNA_OUT_PATH = Path("data/interim/rna_expression.parquet")

def main() -> None:
    # 1. Load ordered sample IDs from manifest
    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    sample_ids = manifest["sampleID"].tolist()
    print(f"Manifest samples loaded: {len(sample_ids)}")

    # 2. Inspect RNA header first to get gene column name and verify overlap
    with open(RNA_RAW_PATH, "rt", encoding="utf-8") as f:
        header = next(csv.reader(f, delimiter="\t"))

    gene_col = header[0]
    available_samples = set(header[1:])
    missing_samples = [sid for sid in sample_ids if sid not in available_samples]
    if missing_samples:
        raise ValueError(f"Missing {len(missing_samples)} manifest samples in RNA file: {missing_samples[:5]}")

    print(f"RNA raw columns: {len(header)} (gene column: '{gene_col}', total samples: {len(header) - 1})")

    # 3. Load only gene column + 297 matched sample columns
    usecols = [gene_col] + sample_ids
    rna_raw = pd.read_csv(
        RNA_RAW_PATH,
        sep="\t",
        usecols=usecols,
        low_memory=False,
    )
    print(f"Loaded filtered RNA matrix (genes x samples): {rna_raw.shape}")

    # 4. Check for duplicate or missing gene identifiers
    dup_genes = rna_raw[gene_col].duplicated().sum()
    na_gene_ids = rna_raw[gene_col].isna().sum()
    print(f"Duplicate gene IDs: {dup_genes} | Missing gene IDs: {na_gene_ids}")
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

    print("\n--- RNA Matrix Diagnostics ---")
    print(f"Transposed shape (samples x genes): {rna.shape}")
    print(f"Total NaNs: {total_nans} / {total_cells} ({total_nans / total_cells:.4%})")
    print(f"Genes with >=1 NaN: {genes_with_nans}")
    print(f"Samples with >=1 NaN: {samples_with_nans}")
    print(
        f"Value range -> min: {rna.min().min():.4f}, "
        f"median: {rna.stack().median():.4f}, "
        f"max: {rna.max().max():.4f}"
    )

    # 7. Alignment check and save
    assert rna.index.tolist() == sample_ids, "Sample order mismatch against manifest!"
    RNA_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    rna.to_parquet(RNA_OUT_PATH, index=True)

    # 8. Read-back verification
    rna_check = pd.read_parquet(RNA_OUT_PATH)
    assert rna_check.shape == rna.shape
    assert rna_check.index.tolist() == sample_ids
    print(f"\nSaved and verified: {RNA_OUT_PATH} | shape={rna_check.shape} | dtype={rna_check.dtypes.iloc[0]}")

if __name__ == "__main__":
    main()
