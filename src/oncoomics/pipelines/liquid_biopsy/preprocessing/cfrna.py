from __future__ import annotations

import gc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RAW_DIR = Path("data/raw/liquid_biopsy/gse174302")
MANIFEST_PATH = Path("data/manifests/dataset_manifest.csv")
INTERIM_DIR = Path("data/interim/liquid_biopsy")
REPORTS_DIR = Path("reports/liquid_biopsy/preprocessing")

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


def save_preprocessing_qc_plots(
    matrix_key: str,
    manifest: pd.DataFrame,
    feature_meta: pd.DataFrame,
    lib_sizes: np.ndarray,
    nonzero_counts: np.ndarray,
    min_nonzero: int,
    n_dropped: int,
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")

    # 1. Disease Breakdown & Library Size Distribution
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    disease_counts = manifest["disease"].value_counts()
    sns.barplot(
        x=disease_counts.values,
        y=disease_counts.index,
        ax=ax1,
        hue=disease_counts.index,
        legend=False,
    )
    ax1.set_title(f"GSE174302 Cohort Breakdown (n={len(manifest)})", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Number of Samples")
    ax1.set_ylabel("")
    for container in ax1.containers:
        ax1.bar_label(container, fmt="%d", padding=3, fontsize=9)  # type: ignore

    qc_df = pd.DataFrame(
        {"disease": manifest["disease"].values, "log10_lib_size": np.log10(np.maximum(lib_sizes, 1.0))}
    )
    sns.boxplot(
        data=qc_df,
        x="log10_lib_size",
        y="disease",
        order=disease_counts.index,
        ax=ax2,
        hue="disease",
        legend=False,
    )
    ax2.set_title(f"Library Size Distribution ({matrix_key})", fontsize=12, fontweight="bold")
    ax2.set_xlabel("log10(Total Filtered Reads)")
    ax2.set_ylabel("")

    fig.suptitle(
        f"GSE174302 cfRNA Preprocessing QC — {matrix_key}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    qc_path = reports_dir / f"gse174302_{matrix_key}_qc_summary.png"
    fig.savefig(qc_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 2. Top 10 Retained RNA Biotypes
    top_biotypes = feature_meta["biotype"].value_counts().head(10)
    plt.figure(figsize=(9, 5))
    ax_bio = sns.barplot(
        x=top_biotypes.values,
        y=top_biotypes.index,
        hue=top_biotypes.index,
        legend=False,
    )
    ax_bio.set_title(
        f"Top 10 Retained Biotypes — {matrix_key} (total={len(feature_meta):,})",
        fontsize=12,
        fontweight="bold",
    )
    ax_bio.set_xlabel("Number of Features")
    ax_bio.set_ylabel("RNA Biotype")
    for container in ax_bio.containers:
        ax_bio.bar_label(container, fmt="%d", padding=3, fontsize=9)  # type: ignore
    plt.tight_layout()
    bio_path = reports_dir / f"gse174302_{matrix_key}_biotypes.png"
    plt.savefig(bio_path, dpi=300, bbox_inches="tight")
    plt.close()

    # 3. Feature Sparsity / Detection Rate Filter
    plt.figure(figsize=(9, 4.5))
    ax_sp = sns.histplot(nonzero_counts, bins=40, color="#0062ce", alpha=0.75)
    ax_sp.axvline(
        min_nonzero,
        color="#D55E00",
        linestyle="--",
        linewidth=2,
        label=f"10% Cutoff (>= {min_nonzero} samples)\nKept: {len(feature_meta):,} | Dropped: {n_dropped:,}",
    )
    ax_sp.set_title(
        f"Feature Detection Rate Distribution — {matrix_key}",
        fontsize=12,
        fontweight="bold",
    )
    ax_sp.set_xlabel("Samples with Non-Zero Expression")
    ax_sp.set_ylabel("Number of Features")
    ax_sp.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    sp_path = reports_dir / f"gse174302_{matrix_key}_sparsity_filter.png"
    plt.savefig(sp_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(
        f"[{matrix_key}] Saved QC plots to:\n"
        f"  - {qc_path}\n"
        f"  - {bio_path}\n"
        f"  - {sp_path}"
    )


def prepare_cfrna_dataset(
    matrix_key: str = "intron_spanning",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_gse174302_manifest()

    raw = pd.read_csv(MATRIX_FILES[matrix_key], sep="\t", index_col=0)
    # Align sample columns to manifest
    common_samples = [s for s in manifest.index if s in raw.columns]
    manifest = manifest.loc[common_samples]
    counts = raw[common_samples].T  # samples x features
    del raw
    gc.collect()

    # Filter ultra-sparse features (< 10% non-zero across all samples)
    nonzero_counts = (counts > 0).sum(axis=0).to_numpy()
    min_nonzero = int(0.10 * len(counts))
    keep_cols = nonzero_counts >= min_nonzero
    n_dropped = int((~keep_cols).sum())
    counts = counts.loc[:, keep_cols]

    lib_sizes = counts.sum(axis=1).to_numpy(dtype=np.float32)
    feature_meta = parse_feature_metadata(counts.columns)
    log_cpm = counts_to_log1p_cpm(counts)
    del counts
    gc.collect()

    manifest.to_parquet(INTERIM_DIR / "gse174302_manifest.parquet")
    log_cpm.to_parquet(INTERIM_DIR / f"gse174302_{matrix_key}_log1p_cpm.parquet")
    feature_meta.to_parquet(INTERIM_DIR / f"gse174302_{matrix_key}_features.parquet")

    save_preprocessing_qc_plots(
        matrix_key=matrix_key,
        manifest=manifest,
        feature_meta=feature_meta,
        lib_sizes=lib_sizes,
        nonzero_counts=nonzero_counts,
        min_nonzero=min_nonzero,
        n_dropped=n_dropped,
        reports_dir=REPORTS_DIR,
    )

    print(
        f"[{matrix_key}] Saved {log_cpm.shape[0]} samples x {log_cpm.shape[1]} filtered features "
        f"(dropped {n_dropped} sparse features)."
    )
    return log_cpm, manifest, feature_meta


if __name__ == "__main__":
    for key in ("intron_spanning", "all_reads"):
        prepare_cfrna_dataset(key)