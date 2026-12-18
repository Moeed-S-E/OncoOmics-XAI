"""Zero-shot external validation: TCGA-COAD RNA-seq -> GSE44076 (GPL13667).

Per-sample z-scores across shared genes align RNA-seq and microarray scales.
Moved from ``src/external_validation_rna.py``.
"""

import logging
import gc
import gzip
from pathlib import Path

import GEOparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from xgboost import XGBClassifier

from oncoomics.core import paths
from oncoomics.core.config import tissue_config
from oncoomics.pipelines.tissue.settings import (
    DECISION_THRESHOLD,
    K_RNA,
    RANDOM_STATE,
    VARIANCE_THRESHOLD,
)
from oncoomics.pipelines.tissue.models.params import lightgbm_params, random_forest_params, xgboost_params
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
RNA_PATH = paths.TISSUE_RNA_MATRIX
EXT_MATRIX_PATH = paths.geo_cohort_file("GSE44076")
GPL_DIR = paths.PLATFORM_ANNOTATIONS_DIR
REPORTS_DIR = paths.report_dir("tissue", "external_validation")
ZSCORE_MIN_STD = float(tissue_config()["external_validation"]["rna_row_zscore_min_std"])


def load_gpl_gene_map(gpl_id: str) -> pd.Series:
    """Download/load GEO platform annotation and return probe_id -> Gene Symbol."""
    GPL_DIR.mkdir(parents=True, exist_ok=True)
    logger.info(f"Loading platform annotation {gpl_id}...")
    gpl = GEOparse.get_GEO(geo=gpl_id, destdir=str(GPL_DIR), silent=True)
    tbl = gpl.table.copy() # type: ignore

    # Locate gene symbol column across GEO GPL formats
    candidates = [
        c for c in tbl.columns
        if "symbol" in c.lower() or c.lower() in {"gene", "gene_symbol"}
    ]
    if not candidates:
        raise ValueError(f"No gene symbol column found in {gpl_id}: {list(tbl.columns)}")
    sym_col = candidates[0]

    mapping = tbl[["ID", sym_col]].dropna().copy()
    mapping["ID"] = mapping["ID"].astype(str).str.strip()
    mapping["gene"] = (
        mapping[sym_col]
        .astype(str)
        .str.split("///")
        .str[0]
        .str.strip()
    )
    mapping = mapping[
        (mapping["gene"] != "")
        & (mapping["gene"] != "---")
        & (mapping["gene"].str.lower() != "nan")
    ]
    del gpl, tbl
    gc.collect()
    return mapping.set_index("ID")["gene"]


def load_gse44076(
    matrix_path: Path, probe_to_gene: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Parse GSE44076 Series Matrix, map probes to genes (median collapse), and infer 3-class labels."""
    if not matrix_path.exists():
        raise FileNotFoundError(f"Missing {matrix_path}")

    sample_ids: list[str] = []
    titles: list[str] = []
    sources: list[str] = []

    with gzip.open(matrix_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_title"):
                titles = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!Sample_source_name_ch1"):
                sources = [x.strip('"') for x in line.rstrip("\r\n").split("\t")[1:]]
            elif line.startswith("!series_matrix_table_begin"):
                break

    groups = []
    for i, gsm_id in enumerate(sample_ids):
        desc = (
            f"{titles[i] if i < len(titles) else ''} | "
            f"{sources[i] if i < len(sources) else ''}"
        ).lower()
        if "healthy" in desc:
            groups.append("healthy_normal")
        elif "normal" in desc:
            groups.append("adjacent_normal")
        elif "tumor" in desc or "carcinoma" in desc:
            groups.append("tumor")
        else:
            raise ValueError(f"Unrecognized phenotype for {gsm_id}: {desc}")

    y_group = pd.Series(groups, index=sample_ids, name="group")

    df = pd.read_csv(matrix_path, sep="\t", comment="!", index_col=0, low_memory=False)
    df.index = df.index.astype(str).str.strip()
    df = df.loc[df.index.intersection(probe_to_gene.index), sample_ids].astype(np.float32)

    # Collapse multiple probes per gene by median expression -> (samples x genes)
    df["gene"] = probe_to_gene.loc[df.index].values
    gene_df = df.groupby("gene", sort=True).median().T
    del df
    gc.collect()
    return gene_df.astype(np.float32), y_group


def row_zscore(X: np.ndarray) -> np.ndarray:
    """Per-sample z-score normalization across shared genes to align RNA-seq and microarray scales."""
    mean = X.mean(axis=1, keepdims=True)
    std = X.std(axis=1, keepdims=True)
    std = np.where(std < ZSCORE_MIN_STD, 1.0, std)
    return (X - mean) / std


def evaluate_split(name: str, task: str, probs: np.ndarray, y_true: np.ndarray) -> dict:
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "cohort": "GSE44076",
        "modality": "RNA_only",
        "task": task,
        "model": name,
        "n_pos": int((y_true == 1).sum()),
        "n_neg": int((y_true == 0).sum()),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "f1": float(f1_score(y_true, preds)),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def save_visualizations(
    res_df: pd.DataFrame,
    curve_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    reports_dir: Path,
) -> None:
    sns.set_theme(style="whitegrid", context="notebook", palette="muted")
    tasks = ["Tumor_vs_Healthy", "Tumor_vs_AdjacentNormal", "Tumor_vs_AllNormal"]

    # 1. Grouped Bar Chart of Metrics across all 3 splits
    metrics = ["roc_auc", "pr_auc", "f1", "sensitivity", "specificity"]
    melted = res_df.melt(
        id_vars=["task", "model"],
        value_vars=metrics,
        var_name="Metric",
        value_name="Score",
    )
    melted["Metric"] = melted["Metric"].str.upper().str.replace("_", "-")

    g = sns.catplot(
        data=melted,
        x="Metric",
        y="Score",
        hue="model",
        col="task",
        col_order=tasks,
        kind="bar",
        height=4.8,
        aspect=1.05,
    )
    g.set_titles("{col_name}", fontweight="bold", fontsize=11)
    g.set_axis_labels("", "Score")
    g.set(ylim=(0, 1.08))
    for ax in g.axes.flat:
        ax.tick_params(axis="x", rotation=20)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=7, padding=2)  # type: ignore
    g.fig.suptitle(
        "GSE44076 Zero-Shot External Validation Metrics (TCGA-COAD → GSE44076)",
        fontsize=14,
        fontweight="bold",
        y=1.03,
    )
    metrics_path = reports_dir / "external_validation_gse44076_metrics.png"
    g.savefig(metrics_path, dpi=300, bbox_inches="tight")
    plt.close(g.fig)

    # 2. ROC & PR Curves (2 rows x 3 cols)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    colors = sns.color_palette("muted", n_colors=len(res_df["model"].unique()))

    for col, task in enumerate(tasks):
        ax_roc = axes[0, col]
        ax_pr = axes[1, col]
        baseline_prev = None

        for (model_name, (y_true, probs)), color in zip(curve_data[task].items(), colors):
            fpr, tpr, _ = roc_curve(y_true, probs)
            roc_auc = roc_auc_score(y_true, probs)
            sns.lineplot(
                x=fpr, y=tpr, ax=ax_roc, lw=2, color=color,
                label=f"{model_name} (AUC={roc_auc:.3f})",
            )

            precision, recall, _ = precision_recall_curve(y_true, probs)
            pr_auc = average_precision_score(y_true, probs)
            sns.lineplot(
                x=recall, y=precision, ax=ax_pr, lw=2, color=color,
                label=f"{model_name} (AP={pr_auc:.3f})",
            )

            if baseline_prev is None:
                baseline_prev = float(np.mean(y_true))

        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random (0.500)")
        ax_roc.set_title(f"ROC — {task.replace('_', ' ')}", fontsize=11, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_xlim(0, 1)
        ax_roc.set_ylim(0, 1.02)
        ax_roc.legend(loc="lower right", fontsize=8)

        if baseline_prev is not None:
            ax_pr.axhline(
                baseline_prev, linestyle="--", color="gray", lw=1,
                label=f"Baseline ({baseline_prev:.3f})",
            )
        ax_pr.set_title(f"PR — {task.replace('_', ' ')}", fontsize=11, fontweight="bold")
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision (PPV)")
        ax_pr.set_xlim(0, 1)
        ax_pr.set_ylim(0, 1.02)
        ax_pr.legend(loc="lower left", fontsize=8)

    fig.suptitle(
        "Zero-Shot External Validation Curves (TCGA-COAD → GSE44076)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # type: ignore
    curves_path = reports_dir / "external_validation_gse44076_roc_pr.png"
    fig.savefig(curves_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # 3. Confusion Matrix Heatmaps (models x tasks)
    model_names = list(res_df["model"].unique())
    fig, axes = plt.subplots(len(model_names), len(tasks), figsize=(14, 4 * len(model_names)))
    for r, m_name in enumerate(model_names):
        for c, task in enumerate(tasks):
            ax_cm = axes[r, c]
            row = res_df[(res_df["model"] == m_name) & (res_df["task"] == task)].iloc[0]
            cm = np.array([[row["tn"], row["fp"]], [row["fn"], row["tp"]]])
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Normal (0)", "Tumor (1)"],
                yticklabels=["Normal (0)", "Tumor (1)"],
                annot_kws={"size": 11, "weight": "bold"},
                ax=ax_cm,
            )
            ax_cm.set_title(
                f"{m_name} | {task}\nAUC={row['roc_auc']:.3f}, F1={row['f1']:.3f}",
                fontsize=10, fontweight="bold",
            )
            ax_cm.set_xlabel("Predicted")
            ax_cm.set_ylabel("True")

    fig.suptitle(
        "Confusion Matrices — GSE44076 (Threshold = 0.5)",
        fontsize=14, fontweight="bold", y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])  # type: ignore
    cm_path = reports_dir / "external_validation_gse44076_confusion_matrices.png"
    fig.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    logger.info(
        f"Saved visualizations to:\n"
        f"  - {metrics_path}\n"
        f"  - {curves_path}\n"
        f"  - {cm_path}"
    )


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    probe_to_gene = load_gpl_gene_map("GPL13667")

    logger.info("Loading GSE44076 expression matrix...")
    ext_rna_df, y_group = load_gse44076(EXT_MATRIX_PATH, probe_to_gene)
    logger.info("GSE44076 group counts:")
    logger.info(y_group.value_counts().to_string())

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    tcga_ids = manifest["sampleID"].tolist()
    y_tcga = manifest["label"].to_numpy(dtype=np.int32)
    del manifest

    logger.info("Loading TCGA-COAD RNA-seq matrix...")
    tcga_rna = pd.read_parquet(RNA_PATH).loc[tcga_ids].astype(np.float32)

    shared_genes = tcga_rna.columns.intersection(ext_rna_df.columns)
    logger.info(f"Shared genes (TCGA-COAD ∩ GSE44076): {len(shared_genes)}")

    X_tr = row_zscore(tcga_rna[shared_genes].to_numpy(dtype=np.float32))
    X_ext = row_zscore(ext_rna_df[shared_genes].to_numpy(dtype=np.float32))
    del tcga_rna, ext_rna_df
    gc.collect()

    # Fit feature selection strictly on TCGA-COAD
    vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_tr = vt.fit_transform(X_tr).astype(np.float32, copy=False)
    X_ext = vt.transform(X_ext).astype(np.float32, copy=False)

    skb = SelectKBest(score_func=f_classif, k=min(K_RNA, X_tr.shape[1]))
    X_tr = skb.fit_transform(X_tr, y_tcga).astype(np.float32, copy=False)
    X_ext = skb.transform(X_ext).astype(np.float32, copy=False) # type: ignore

    n_pos = int((y_tcga == 1).sum())
    n_neg = int((y_tcga == 0).sum())

    models = {
        "RandomForest": RandomForestClassifier(**random_forest_params()),
        "LightGBM": LGBMClassifier(**lightgbm_params()),
        "XGBoost": XGBClassifier(**xgboost_params(), scale_pos_weight=n_neg / n_pos),
    }

    splits = {
        "Tumor_vs_Healthy": y_group.isin(["tumor", "healthy_normal"]).to_numpy(),
        "Tumor_vs_AdjacentNormal": y_group.isin(["tumor", "adjacent_normal"]).to_numpy(),
        "Tumor_vs_AllNormal": np.ones(len(y_group), dtype=bool),
    }

    results = []
    curve_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        t: {} for t in splits
    }

    for name, model in models.items():
        model.fit(X_tr, y_tcga)
        probs = model.predict_proba(X_ext)[:, 1]
        for task, mask in splits.items():
            y_sub = (y_group[mask] == "tumor").astype(np.int32).to_numpy()
            results.append(evaluate_split(name, task, probs[mask], y_sub))
            curve_data[task][name] = (y_sub, probs[mask])
        del model
        gc.collect()

    res_df = pd.DataFrame(results).sort_values(["task", "roc_auc"], ascending=[True, False])
    res_df.to_csv(REPORTS_DIR / "external_validation_gse44076.csv", index=False)

    save_visualizations(res_df, curve_data, REPORTS_DIR)

    logger.info("\n--- Zero-Shot External Validation (TCGA-COAD -> GSE44076) ---")
    logger.info(res_df.to_string(index=False))


if __name__ == "__main__":
    configure_logging()
    main()