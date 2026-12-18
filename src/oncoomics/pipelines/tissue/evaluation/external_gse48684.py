"""Zero-shot external validation: TCGA-COAD 450K methylation -> GSE48684.

Evaluates CRC vs. normal and precancerous adenoma vs. normal. Streams the
SOFT file to keep memory low. Moved from ``src/external_validation_gse48684.py``.
"""

import logging
import gc
import gzip
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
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
from oncoomics.pipelines.tissue.settings import (
    DECISION_THRESHOLD,
    K_METH,
    METH_MAX_MISSING,
    METH_THRIFT_LIMIT,
    RANDOM_STATE,
    VARIANCE_THRESHOLD,
)
from oncoomics.pipelines.tissue.models.params import lightgbm_params, random_forest_params, xgboost_params
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
METH_PATH = paths.TISSUE_METHYLATION_MATRIX
EXT_DIR = paths.geo_cohort_file("GSE48684").parent
REPORTS_DIR = paths.report_dir("tissue", "external_validation")


def orient_methylation_features(
    meth_df: pd.DataFrame, sample_ids: list[str]
) -> pd.DataFrame:
    if set(meth_df.columns) == set(sample_ids):
        return meth_df.loc[:, sample_ids]
    if set(meth_df.index) == set(sample_ids):
        return meth_df.loc[sample_ids].T
    raise ValueError("Could not align TCGA methylation sample axis.")


def load_gse48684_low_ram(
    ext_dir: Path, target_probes: pd.Index
) -> tuple[pd.DataFrame, pd.Series]:
    soft_path = ext_dir / "GSE48684_family.soft.gz"
    if not soft_path.exists():
        raise FileNotFoundError(f"Missing {soft_path}. Download it first with curl.")

    probe_to_idx = {p: i for i, p in enumerate(target_probes)}
    n_probes = len(target_probes)

    logger.info(f"Streaming GSE48684 (keeping only {n_probes} TCGA probes)...")

    sample_groups: dict[str, str] = {}
    sample_arrays: dict[str, np.ndarray] = {}

    current_gsm: str | None = None
    current_arr: np.ndarray | None = None
    in_platform = False
    in_sample_table = False
    meta_lines: list[str] = []
    val_col: int | None = None
    id_col: int | None = None

    def finalize_group(gsm: str, lines: list[str]) -> str:
        row_text = " | ".join(lines).lower()
        # Check "normal" FIRST because adjacent normals mention "from crc patient"
        if "normal" in row_text:
            return "Normal"
        if "adenoma" in row_text:
            return "Adenoma"
        if "crc" in row_text or "cancer" in row_text or "carcinoma" in row_text:
            return "CRC"
        raise ValueError(f"Unrecognized phenotype for {gsm}: {row_text}")

    with gzip.open(soft_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("^PLATFORM"):
                in_platform = True
                in_sample_table = False
                current_gsm = None
                continue

            if line.startswith("^SAMPLE"):
                in_platform = False
                in_sample_table = False
                current_gsm = line.split("=", 1)[1].strip()
                meta_lines = []
                val_col = None
                id_col = None
                continue

            # Skip the entire multi-GB GPL platform table
            if in_platform or current_gsm is None:
                continue

            if not in_sample_table:
                if (
                    line.startswith("!Sample_title")
                    or line.startswith("!Sample_source_name")
                    or line.startswith("!Sample_characteristics")
                ):
                    meta_lines.append(line.split("=", 1)[1].strip())
                elif line.startswith("!sample_table_begin"):
                    sample_groups[current_gsm] = finalize_group(current_gsm, meta_lines)
                    current_arr = np.full(n_probes, np.nan, dtype=np.float32)
                    in_sample_table = True
                continue

            if line.startswith("!sample_table_end"):
                if current_arr is not None:
                    sample_arrays[current_gsm] = current_arr
                    current_arr = None
                in_sample_table = False
                continue

            parts = line.rstrip("\n").split("\t")
            if id_col is None or val_col is None:
                id_col = parts.index("ID_REF")
                val_col = parts.index("VALUE")
                continue

            if current_arr is not None and len(parts) > max(id_col, val_col):
                idx = probe_to_idx.get(parts[id_col].strip())
                if idx is not None:
                    v = parts[val_col]
                    if v and v != "NA" and v != "null":
                        try:
                            current_arr[idx] = float(v)
                        except ValueError:
                            pass

    ext_meth_df = pd.DataFrame(sample_arrays, index=target_probes, dtype=np.float32)
    del sample_arrays, probe_to_idx
    gc.collect()

    y_group = pd.Series(
        [sample_groups[gsm] for gsm in ext_meth_df.columns],
        index=ext_meth_df.columns,
        name="group",
    )
    return ext_meth_df, y_group


def evaluate_subset(
    name: str,
    task: str,
    probs: np.ndarray,
    y_true: np.ndarray,
) -> dict:
    preds = (probs >= DECISION_THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "cohort": "GSE48684",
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


def plot_roc_and_pr_curves(
    curve_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]],
    output_path: Path,
) -> None:
    tasks = ["CRC_vs_Normal", "Adenoma_vs_Normal"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    for col, task in enumerate(tasks):
        ax_roc = axes[0, col]
        ax_pr = axes[1, col]

        baseline_prev = None
        for model_name, (y_true, probs) in curve_data[task].items():
            # ROC Curve
            fpr, tpr, _ = roc_curve(y_true, probs)
            roc_auc = roc_auc_score(y_true, probs)
            ax_roc.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {roc_auc:.3f})")

            # PR Curve
            precision, recall, _ = precision_recall_curve(y_true, probs)
            pr_auc = average_precision_score(y_true, probs)
            ax_pr.plot(recall, precision, lw=2, label=f"{model_name} (AP = {pr_auc:.3f})")

            if baseline_prev is None:
                baseline_prev = float(np.mean(y_true))

        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="gray", lw=1, label="Random (0.500)")
        ax_roc.set_title(f"ROC Curve — {task.replace('_', ' ')}", fontsize=12, fontweight="bold")
        ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
        ax_roc.set_ylabel("True Positive Rate (Sensitivity)")
        ax_roc.set_xlim([0.0, 1.0])
        ax_roc.set_ylim([0.0, 1.02])
        ax_roc.grid(alpha=0.3)
        ax_roc.legend(loc="lower right", fontsize=9)

        if baseline_prev is not None:
            ax_pr.axhline(
                baseline_prev,
                linestyle="--",
                color="gray",
                lw=1,
                label=f"Baseline ({baseline_prev:.3f})",
            )
        ax_pr.set_title(f"PR Curve — {task.replace('_', ' ')}", fontsize=12, fontweight="bold")
        ax_pr.set_xlabel("Recall (Sensitivity)")
        ax_pr.set_ylabel("Precision (PPV)")
        ax_pr.set_xlim([0.0, 1.0])
        ax_pr.set_ylim([0.0, 1.02])
        ax_pr.grid(alpha=0.3)
        ax_pr.legend(loc="lower left", fontsize=9)

    fig.suptitle(
        "Zero-Shot External Validation (TCGA-COAD → GSE48684)",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])  # type: ignore
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info(f"Saved ROC and PR curves to {output_path}")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load TCGA-COAD first and filter probes before streaming GSE48684
    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "label"])
    tcga_ids = manifest["sampleID"].tolist()
    y_tcga = manifest["label"].to_numpy(dtype=np.int32)
    del manifest

    logger.info("Loading TCGA-COAD methylation matrix...")
    tcga_meth = pd.read_parquet(METH_PATH, thrift_string_size_limit=METH_THRIFT_LIMIT)
    tcga_meth = orient_methylation_features(tcga_meth, tcga_ids)
    tcga_meth.index = tcga_meth.index.astype(str).str.strip()
    tcga_meth = tcga_meth.astype(np.float32, copy=False) # type: ignore

    # Filter high-missingness probes strictly on TCGA-COAD
    missing_rate = tcga_meth.isna().mean(axis=1)
    keep_probes = missing_rate[missing_rate <= METH_MAX_MISSING].index
    tcga_meth = tcga_meth.loc[keep_probes]
    del missing_rate
    gc.collect()

    logger.info(f"TCGA-COAD probes after missingness filter: {len(keep_probes)}")

    # 2. Stream GSE48684 keeping only those TCGA probes
    ext_meth_df, y_group = load_gse48684_low_ram(EXT_DIR, keep_probes)
    logger.info("GSE48684 group counts:")
    logger.info(y_group.value_counts().to_string())

    # Keep only probes that have at least one non-NaN value in GSE48684
    valid_ext_mask = ~ext_meth_df.isna().all(axis=1)
    shared_probes = keep_probes[valid_ext_mask.to_numpy()]
    logger.info(f"Shared CpG probes (TCGA-COAD ∩ GSE48684): {len(shared_probes)}")
    if len(shared_probes) == 0:
        raise ValueError("No overlapping CpG probes found between TCGA-COAD and GSE48684.")

    X_tr = tcga_meth.loc[shared_probes].to_numpy(dtype=np.float32, copy=True).T
    del tcga_meth
    gc.collect()

    X_ext = ext_meth_df.loc[shared_probes].to_numpy(dtype=np.float32, copy=True).T
    del ext_meth_df, valid_ext_mask, keep_probes, shared_probes
    gc.collect()

    # 3. Fit preprocessing strictly on TCGA-COAD in float32
    imputer = SimpleImputer(strategy="median", copy=False)
    X_tr = imputer.fit_transform(X_tr).astype(np.float32, copy=False)
    X_ext = imputer.transform(X_ext).astype(np.float32, copy=False) # type: ignore
    del imputer

    vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_tr = vt.fit_transform(X_tr).astype(np.float32, copy=False)
    X_ext = vt.transform(X_ext).astype(np.float32, copy=False)
    del vt

    skb = SelectKBest(score_func=f_classif, k=min(K_METH, X_tr.shape[1]))
    X_tr = skb.fit_transform(X_tr, y_tcga).astype(np.float32, copy=False)
    X_ext = skb.transform(X_ext).astype(np.float32, copy=False) # type: ignore
    del skb
    gc.collect()

    n_pos = int((y_tcga == 1).sum())
    n_neg = int((y_tcga == 0).sum())

    models = {
        "LightGBM": LGBMClassifier(**lightgbm_params()),
        "XGBoost": XGBClassifier(**xgboost_params(), scale_pos_weight=n_neg / n_pos),
        "RandomForest": RandomForestClassifier(**random_forest_params()),
    }

    crc_mask = y_group.isin(["CRC", "Normal"]).to_numpy()
    y_crc = (y_group[crc_mask] == "CRC").astype(np.int32).to_numpy()

    ade_mask = y_group.isin(["Adenoma", "Normal"]).to_numpy()
    y_ade = (y_group[ade_mask] == "Adenoma").astype(np.int32).to_numpy()

    results = []
    curve_data: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {
        "CRC_vs_Normal": {},
        "Adenoma_vs_Normal": {},
    }

    for name, model in models.items():
        model.fit(X_tr, y_tcga)
        probs = model.predict_proba(X_ext)[:, 1]

        results.append(evaluate_subset(name, "CRC_vs_Normal", probs[crc_mask], y_crc))
        results.append(evaluate_subset(name, "Adenoma_vs_Normal", probs[ade_mask], y_ade))

        curve_data["CRC_vs_Normal"][name] = (y_crc, probs[crc_mask])
        curve_data["Adenoma_vs_Normal"][name] = (y_ade, probs[ade_mask])

        del model
        gc.collect()

    res_df = pd.DataFrame(results).sort_values(["task", "roc_auc"], ascending=[True, False])
    res_df.to_csv(REPORTS_DIR / "external_validation_gse48684.csv", index=False)

    plot_roc_and_pr_curves(
        curve_data,
        REPORTS_DIR / "external_validation_gse48684_curves.png",
    )

    logger.info("\n--- Zero-Shot External Validation (TCGA-COAD -> GSE48684) ---")
    logger.info(res_df.to_string(index=False))


if __name__ == "__main__":
    configure_logging()
    main()