from __future__ import annotations

import gc
import gzip
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

RAW_DIR = Path("data/raw/liquid_biopsy/gse124600")
OUT_DIR = Path("data/interim/liquid_biopsy")
PLOT_DIR = Path("reports/liquid_biopsy/cfdna_methylation")
MATRIX_FILE = RAW_DIR / "GSE124600_sumP_20181112CRC_uploadGEO_dup1.5_6_12_C_umepm.txt.gz"
SOFT_FILE = RAW_DIR / "GSE124600_family.soft.gz"


def parse_soft_manifest(sample_set: set[str]) -> pd.DataFrame:
    records: dict[str, dict[str, object]] = {}
    cur_gsm, cur_title = None, None
    with gzip.open(SOFT_FILE, "rt", errors="replace") as f:
        for line in f:
            if line.startswith("^SAMPLE = "):
                cur_gsm = line.split(" = ", 1)[1].strip()
                cur_title = None
            elif line.startswith("!Sample_title = "):
                cur_title = line.split(" = ", 1)[1].strip()
                if cur_title in sample_set:
                    records[cur_title] = {"gsm": cur_gsm, "title": cur_title}
            elif line.startswith("!Sample_characteristics_ch1 = ") and cur_title in records:
                kv = line.split(" = ", 1)[1].strip()
                if ":" in kv:
                    k, v = [x.strip() for x in kv.split(":", 1)]
                    records[cur_title][k] = v

    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "sample_id"
    df["label"] = df.index.str.startswith("Pcrc").astype(int)
    df["has_m_tag"] = df.index.str.contains("_m_dup1.5")
    df["stage"] = df.get("crc grade", pd.Series(index=df.index, dtype="object")).fillna("Normal")
    return df


def save_visualizations(
    manifest: pd.DataFrame,
    X_log1p: np.ndarray,
    plot_dir: Path,
) -> None:
    plot_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # Compute lightweight per-sample QC metrics from float32 matrix
    qc_df = manifest.copy()
    qc_df["zero_fraction"] = (X_log1p == 0).mean(axis=1)
    qc_df["mean_log1p_umepm"] = X_log1p.mean(axis=1)
    qc_df["group"] = qc_df["label"].map({0: "Normal", 1: "CRC"})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    # Panel 1: Stage breakdown split by has_m_tag
    stage_order = [
        s for s in ["Normal", "Stage_I", "Stage_II", "Stage_III", "Stage_IV"]
        if s in set(qc_df["stage"])
    ]
    extra_stages = [s for s in sorted(qc_df["stage"].unique()) if s not in stage_order]
    stage_order.extend(extra_stages)

    sns.countplot(
        data=qc_df,
        x="stage",
        order=stage_order,
        hue="has_m_tag",
        palette={False: "#0072B2", True: "#D55E00"},
        ax=ax1,
    )
    for container in ax1.containers:
        ax1.bar_label(container, fontsize=8, padding=2)
    ax1.set_title("Sample Counts by Stage & _m_dup1.5 Tag", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Stage")
    ax1.set_ylabel("Number of Samples")
    ax1.tick_params(axis="x", rotation=20)
    ax1.legend(title="has_m_tag", fontsize=8.5, title_fontsize=9)

    # Panel 2: Per-sample sparsity vs mean signal
    sns.scatterplot(
        data=qc_df,
        x="zero_fraction",
        y="mean_log1p_umepm",
        hue="group",
        style="has_m_tag",
        palette={"Normal": "#009E73", "CRC": "#CC79A7"},
        s=55,
        alpha=0.85,
        ax=ax2,
    )
    ax2.set_title("Sample QC: Sparsity vs. Mean log1p(UMEPM)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Fraction of Zero Loci")
    ax2.set_ylabel("Mean log1p(UMEPM)")
    ax2.legend(fontsize=8.5, frameon=True)

    fig.suptitle(
        f"GSE124600 5mC MCTA-Seq Preprocessing QC  (n={len(qc_df)} samples, {X_log1p.shape[1]:,} unique loci)",
        fontsize=12.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    out_path = plot_dir / "gse124600_preprocessing_qc.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved QC visualization to: {out_path}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with gzip.open(MATRIX_FILE, "rt") as f:
        header = re.split(r"\s+", f.readline().strip())

    meta_cols = header[:7]
    sample_cols = header[7:]
    df = pd.read_csv(
        MATRIX_FILE,
        sep="\t",
        skiprows=1,
        header=None,
        names=meta_cols + sample_cols,
        low_memory=False,
    )

    loci = df[meta_cols].copy()
    loci["locus_id"] = (
        loci["#chr"].astype(str)
        + ":"
        + loci["str"].astype(str)
        + "-"
        + loci["end"].astype(str)
        + ":"
        + loci["strand"].astype(str)
    )
    loci = loci.set_index("locus_id")

    dup_count = int(loci.index.duplicated().sum())
    keep_mask = ~loci.index.duplicated(keep="first")
    loci = loci.loc[keep_mask]
    print(f"Dropped {dup_count} duplicate locus_id rows; {len(loci)} unique loci remaining")

    X = df.loc[keep_mask, sample_cols].to_numpy(dtype=np.float32)
    del df
    gc.collect()

    X_log1p = np.log1p(np.clip(X, 0.0, None)).T  # (n_samples, n_loci)
    del X
    gc.collect()

    expr_df = pd.DataFrame(X_log1p, index=sample_cols, columns=loci.index)
    expr_df.index.name = "sample_id"

    manifest = parse_soft_manifest(set(sample_cols)).loc[sample_cols]

    loci.to_parquet(OUT_DIR / "gse124600_loci.parquet")
    manifest.to_parquet(OUT_DIR / "gse124600_manifest.parquet")
    expr_df.to_parquet(OUT_DIR / "gse124600_log1p_umepm.parquet")

    print(f"Saved GSE124600 interim files: {expr_df.shape[0]} samples x {expr_df.shape[1]} loci")

    save_visualizations(manifest, X_log1p, PLOT_DIR)


if __name__ == "__main__":
    main()