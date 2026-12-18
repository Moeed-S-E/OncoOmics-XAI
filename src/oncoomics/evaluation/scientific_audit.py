"""Scientific audit of the TCGA-COAD cross-validation design.

Confirms zero patient overlap between training and validation folds, counts
paired tumor/normal donors, and summarises the SHAP and pathway reports.
Moved from ``src/scientific_audit.py``.
"""

import logging
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from oncoomics.core import paths
from oncoomics.pipelines.tissue.settings import (
    CV_SHUFFLE,
    N_SPLITS,
    RANDOM_STATE,
)
from oncoomics.pipelines.tissue.splits import (
    build_patient_groups,
    validate_patient_split,
)
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
SHAP_PATH = paths.find_report("shap_biomarker_rankings.csv")
BIOMARKERS_PATH = paths.find_report("selected_biomarkers_by_fold.json")
PATHWAYS_PATH = paths.find_report("gseapy_pathways.csv")
REPORTS_DIR = paths.report_dir("tissue", "audit")


def save_figure(fig: plt.Figure, filename: str) -> None: # type: ignore
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_fold_audit(audit_df: pd.DataFrame) -> None:
    x = audit_df["fold"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(
        x,
        audit_df["val_normal"],
        color="#0072B2",
        label="Normal",
    )
    axes[0].bar(
        x,
        audit_df["val_tumor"],
        bottom=audit_df["val_normal"],
        color="#D55E00",
        label="Tumor",
    )
    axes[0].set_xticks(x)
    axes[0].set_xlabel("Fold")
    axes[0].set_ylabel("Validation samples")
    axes[0].set_title("Validation class distribution", loc="left", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)

    width = 0.36
    axes[1].bar(
        x - width / 2,
        audit_df["train_unique_patients"],
        width,
        color="#0072B2",
        label="Training",
    )
    axes[1].bar(
        x + width / 2,
        audit_df["val_unique_patients"],
        width,
        color="#D55E00",
        label="Validation",
    )
    axes[1].set_xticks(x)
    axes[1].set_xlabel("Fold")
    axes[1].set_ylabel("Unique patients")
    axes[1].set_title("Patient split by fold", loc="left", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.2)
    axes[1].legend(frameon=False)

    save_figure(fig, "scientific_audit_fold_coverage.png")


def plot_audit_summary(summary: dict) -> None:
    pathway_counts = summary["significant_pathways_adj_p_lt_0_05"]
    fig = plt.figure(figsize=(12, 5))
    grid = fig.add_gridspec(1, 2, width_ratios=[1.55, 1])
    kpi_ax = fig.add_subplot(grid[0, 0])
    pathway_ax = fig.add_subplot(grid[0, 1])

    kpi_ax.axis("off")
    cards = [
        ("Total samples", summary["total_samples"]),
        ("Unique patients", summary["total_unique_patients"]),
        ("Paired tumor/normal", summary["paired_tumor_normal_patients"]),
        ("Stable CpGs with nonzero SHAP", summary["stable_cpgs_with_nonzero_shap"]),
        ("Minimum specificity step", summary["min_specificity_step_1_of_19"]),
    ]

    kpi_ax.set_xlim(0, 1)
    kpi_ax.set_ylim(0, 1)
    kpi_ax.set_title("Scientific audit summary", loc="left", fontweight="bold")
    positions = [(0.02, 0.72), (0.52, 0.72), (0.02, 0.42), (0.52, 0.42), (0.02, 0.12)]
    for (label, value), (x_pos, y_pos) in zip(cards, positions):
        display = "N/A" if value is None else f"{value:,}" if isinstance(value, int) else f"{value:.4f}"
        kpi_ax.text(x_pos, y_pos + 0.11, display, fontsize=20, fontweight="bold", color="#0062CE")
        kpi_ax.text(x_pos, y_pos, label, fontsize=10, color="#555555")

    if pathway_counts:
        sources = list(pathway_counts)
        counts = [int(pathway_counts[source]) for source in sources]
        colors = sns.color_palette("tab10", n_colors=len(sources))
        bars = pathway_ax.barh(sources, counts, color=colors)
        pathway_ax.bar_label(bars, fmt="%d", padding=3)
        pathway_ax.set_xlabel("Significant pathways")
        pathway_ax.set_title("Adjusted P < 0.05", loc="left", fontweight="bold")
        pathway_ax.grid(axis="x", alpha=0.2)
    else:
        pathway_ax.text(0.5, 0.5, "No pathway report available", ha="center", va="center")
        pathway_ax.set_axis_off()

    save_figure(fig, "scientific_audit_summary.png")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(MANIFEST_PATH)

    patient_ids = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=np.int32)

    # Check paired tumor + normal patients
    patient_label_counts = (
        pd.DataFrame({"patient": patient_ids, "label": y})
        .groupby("patient")["label"]
        .nunique()
    )
    n_paired_patients = int((patient_label_counts == 2).sum())

    sgkf = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE
    )

    fold_audit = []
    val_patient_sets = []

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(manifest, y, patient_ids), start=1):
        tr_patients = set(patient_ids[tr_idx])
        va_patients = set(patient_ids[va_idx])
        validate_patient_split(patient_ids, tr_idx, va_idx)
        overlap = tr_patients & va_patients
        val_patient_sets.append(va_patients)

        y_va = y[va_idx]
        fold_audit.append(
            {
                "fold": fold,
                "val_samples": int(len(va_idx)),
                "val_unique_patients": int(len(va_patients)),
                "val_tumor": int((y_va == 1).sum()),
                "val_normal": int((y_va == 0).sum()),
                "train_samples": int(len(tr_idx)),
                "train_unique_patients": int(len(tr_patients)),
                "patient_overlap": int(len(overlap)),
            }
        )

    # Confirm every patient appears in exactly 1 validation fold
    all_val_patients = [p for s in val_patient_sets for p in s]
    if len(all_val_patients) != len(set(all_val_patients)):
        raise ValueError("Patient appears in more than one validation fold")

    audit_df = pd.DataFrame(fold_audit)
    audit_df.to_csv(REPORTS_DIR / "fold_audit.csv", index=False)
    plot_fold_audit(audit_df)

    # Audit SHAP CpG probes &amp; GSEApy significance
    cpg_nonzero_shap = None
    if SHAP_PATH.exists() and BIOMARKERS_PATH.exists():
        shap_df = pd.read_csv(SHAP_PATH)
        with open(BIOMARKERS_PATH) as f:
            stable_cpgs = set(json.load(f)["stable_meth_cpgs_all_5_folds"])
        cpg_shap = shap_df[shap_df["feature"].isin(stable_cpgs)]
        cpg_nonzero_shap = int((cpg_shap["mean_abs_shap"] > 0).sum())

    pathway_sig_counts = {}
    if PATHWAYS_PATH.exists():
        pw_df = pd.read_csv(PATHWAYS_PATH)
        sig = pw_df[pw_df["Adjusted P-value"] < 0.05]
        pathway_sig_counts = (
            pw_df.groupby("biomarker_source")["Adjusted P-value"]
            .apply(lambda s: int((s < 0.05).sum()))
            .to_dict()
        )

    summary = {
        "total_samples": int(len(manifest)),
        "total_unique_patients": int(len(set(patient_ids))),
        "paired_tumor_normal_patients": n_paired_patients,
        "min_specificity_step_1_of_19": round(1.0 / max(int((y == 0).sum()), 1), 4),
        "stable_cpgs_with_nonzero_shap": cpg_nonzero_shap,
        "significant_pathways_adj_p_lt_0_05": pathway_sig_counts,
    }
    plot_audit_summary(summary)
    with open(REPORTS_DIR / "scientific_audit_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("--- Fold Split Audit ---")
    logger.info(audit_df.to_string(index=False))
    logger.info("\n--- Scientific Audit Summary ---")
    logger.info(json.dumps(summary, indent=2))

if __name__ == "__main__":
    configure_logging()
    main()