from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw/liquid_biopsy/gse174302")
MANIFEST_PATH = Path("data/manifests/dataset_manifest.csv")
INTERIM_DIR = Path("data/interim/liquid_biopsy")

MATRIX_FILES = {
    "intron_spanning": RAW_DIR / "GSE174302_intron-spanning-available-samples.txt.gz",
    "all_reads": RAW_DIR / "GSE174302_all-reads-available-samples.txt.gz",
}

def load_gse174302_manifest() -> pd.DataFrame:
    m = pd.read_csv(MANIFEST_PATH)
    g17 = m[m["dataset_id"] == "GSE174302"].copy()
    g17["disease"] = (
        g17["characteristics"]
        .str.extract(r"disease:\s*([^|]+)", expand=False)
        .fillna("Unknown")
        .str.strip()
    )
    g17["is_crc"] = (g17["disease"] == "Colorectal Cancer patient").astype(int)
    g17["is_healthy"] = (g17["disease"] == "Healthy donor").astype(int)
    # Extract center/cohort prefix from sample title (e.g., CRC-2280766 or ESCA_KZ-10)
    g17["sample_prefix"] = g17["title"].str.extract(r"^([A-Za-z]+)", expand=False)
    return g17.set_index("title", drop=False)

def parse_feature_metadata(feature_ids: pd.Index) -> pd.DataFrame:
    parts = feature_ids.to_series().str.split("|", expand=True)
    return pd.DataFrame(
        {
            "feature_id": feature_ids,
            "gene_id": parts[0],
            "biotype": parts[1].fillna("unknown"),
            "gene_symbol": parts[2].fillna(parts[0]),
        }
    ).set_index("feature_id")

def counts_to_log1p_cpm(df_samples_by_features: pd.DataFrame) -> pd.DataFrame:
    counts = df_samples_by_features.to_numpy(dtype=np.float32)
    lib_sizes = np.maximum(counts.sum(axis=1, keepdims=True), 1.0)
    cpm = (counts / lib_sizes) * 1e6
    return pd.DataFrame(
        np.log1p(cpm),
        index=df_samples_by_features.index,
        columns=df_samples_by_features.columns,
    )

def prepare_cfrna_dataset(matrix_key: str = "intron_spanning") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_gse174302_manifest()

    raw = pd.read_csv(MATRIX_FILES[matrix_key], sep="\t", index_col=0)
    # Align sample columns to manifest
    common_samples = [s for s in manifest.index if s in raw.columns]
    manifest = manifest.loc[common_samples]
    counts = raw[common_samples].T  # samples x features

    # Filter ultra-sparse features (&lt; 10% non-zero across all samples)
    min_nonzero = int(0.10 * len(counts))
    keep_cols = (counts > 0).sum(axis=0) >= min_nonzero
    counts = counts.loc[:, keep_cols]

    feature_meta = parse_feature_metadata(counts.columns)
    log_cpm = counts_to_log1p_cpm(counts)

    manifest.to_parquet(INTERIM_DIR / "gse174302_manifest.parquet")
    log_cpm.to_parquet(INTERIM_DIR / f"gse174302_{matrix_key}_log1p_cpm.parquet")
    feature_meta.to_parquet(INTERIM_DIR / f"gse174302_{matrix_key}_features.parquet")

    print(
        f"[{matrix_key}] Saved {log_cpm.shape[0]} samples x {log_cpm.shape[1]} filtered features "
        f"(dropped {(~keep_cols).sum()} sparse features)."
    )
    return log_cpm, manifest, feature_meta

if __name__ == "__main__":
    for key in ("intron_spanning", "all_reads"):
        prepare_cfrna_dataset(key)
