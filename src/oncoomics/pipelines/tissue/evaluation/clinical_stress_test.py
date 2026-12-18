"""Clinical stage stress test on TCGA-COAD.

Task 1: early-stage (I-II) tumor vs. solid tissue normal.
Task 2: late-stage (III-IV) vs. early-stage (I-II) tumor.
Both use patient-grouped 5-fold CV with fold-fitted feature selection.
Moved from ``src/clinical_stress_test.py``.
"""

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from oncoomics.core import paths
from oncoomics.core.config import tissue_config
from oncoomics.pipelines.tissue.settings import (
    CV_SHUFFLE,
    DECISION_THRESHOLD,
    K_METH,
    K_RNA,
    METH_MAX_MISSING,
    METH_THRIFT_LIMIT,
    N_SPLITS,
    RANDOM_STATE,
    TARGET_SPECIFICITY,
    VARIANCE_THRESHOLD,
)
from oncoomics.pipelines.tissue.splits import (
    build_patient_groups,
    validate_patient_split,
)
from oncoomics.pipelines.tissue.models.params import random_forest_params, xgboost_params
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
CLINICAL_CANDIDATES = [
    paths.TCGA_CLINICAL,
    paths.TCGA_CLINICAL.with_name(paths.TCGA_CLINICAL.name + ".gz"),
]
RNA_PATH = paths.TISSUE_RNA_MATRIX
METH_PATH = paths.TISSUE_METHYLATION_MATRIX
REPORTS_DIR = paths.report_dir("tissue", "clinical_stress_tests")
STAGE_COLUMNS = list(tissue_config()["clinical_stress_test"]["stage_columns"])

def find_clinical_file() -> Path:
    for p in CLINICAL_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError(f"Clinical matrix not found in {CLINICAL_CANDIDATES}")

def parse_stage_group(stage_val: object) -> str:
    s = str(stage_val).upper().strip()
    if any(tok in s for tok in ["STAGE I", "STAGE IA", "STAGE IB", "STAGE II", "STAGE IIA", "STAGE IIB", "STAGE IIC"]):
        # Ensure Stage III / IV aren't matched by "STAGE I"
        if "STAGE III" not in s and "STAGE IV" not in s:
            return "Early_Stage_I_II"
    if "STAGE III" in s or "STAGE IV" in s:
        return "Late_Stage_III_IV"
    return "Unknown"

def orient_methylation(meth_df: pd.DataFrame, sample_ids: list[str]) -> pd.DataFrame:
    if set(meth_df.columns) == set(sample_ids):
        return meth_df.loc[:, sample_ids]
    return meth_df.loc[sample_ids].T

def run_task(
    task_name: str,
    sub_df: pd.DataFrame,
    rna_df: pd.DataFrame,
    meth_df: pd.DataFrame,
    prediction_output: dict[str, dict] | None = None,
) -> list[dict]:
    sids = sub_df["sampleID"].to_numpy()
    groups = sub_df["patient_id"].to_numpy()
    y = sub_df["target"].to_numpy(dtype=np.int32)

    X_rna_all = rna_df.loc[sids].to_numpy(dtype=np.float32)
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE)

    oof_probs = {"XGBoost": np.full(len(y), np.nan), "RandomForest": np.full(len(y), np.nan)}

    for tr_idx, va_idx in sgkf.split(X_rna_all, y, groups):
        validate_patient_split(groups, tr_idx, va_idx)
        y_tr = y[tr_idx]
        tr_ids, va_ids = sids[tr_idx].tolist(), sids[va_idx].tolist()

        # RNA selection
        vt_r = VarianceThreshold(VARIANCE_THRESHOLD)
        X_r_tr = vt_r.fit_transform(X_rna_all[tr_idx])
        X_r_va = vt_r.transform(X_rna_all[va_idx])
        skb_r = SelectKBest(f_classif, k=min(K_RNA, X_r_tr.shape[1]))
        X_r_tr = skb_r.fit_transform(X_r_tr, y_tr)
        X_r_va = skb_r.transform(X_r_va)

        # Meth selection
        m_tr = meth_df[tr_ids]
        keep = m_tr.isna().mean(axis=1)
        keep = keep[keep <= METH_MAX_MISSING].index
        imp = SimpleImputer(strategy="median")
        X_m_tr = imp.fit_transform(m_tr.loc[keep].T)
        X_m_va = imp.transform(meth_df.loc[keep, va_ids].T) # type: ignore
        vt_m = VarianceThreshold(VARIANCE_THRESHOLD)
        X_m_tr = vt_m.fit_transform(X_m_tr)
        X_m_va = vt_m.transform(X_m_va)
        skb_m = SelectKBest(f_classif, k=min(K_METH, X_m_tr.shape[1]))
        X_m_tr = skb_m.fit_transform(X_m_tr, y_tr)
        X_m_va = skb_m.transform(X_m_va)

        X_tr = np.hstack([X_r_tr, X_m_tr])
        X_va = np.hstack([X_r_va, X_m_va]) # type: ignore

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())

        models = {
            "XGBoost": XGBClassifier(**xgboost_params(), scale_pos_weight=n_neg / max(n_pos, 1)),
            "RandomForest": RandomForestClassifier(**random_forest_params()),
        }
        for mname, model in models.items():
            model.fit(X_tr, y_tr)
            oof_probs[mname][va_idx] = model.predict_proba(X_va)[:, 1]

    rows = []
    for mname, probs in oof_probs.items():
        preds = (probs >= DECISION_THRESHOLD).astype(int)
        rows.append(
            {
                "task": task_name,
                "model": mname,
                "n_pos": int((y == 1).sum()),
                "n_neg": int((y == 0).sum()),
                "oof_roc_auc": float(roc_auc_score(y, probs)),
                "oof_pr_auc": float(average_precision_score(y, probs)),
                "oof_f1": float(f1_score(y, preds)),
            }
        )
    if prediction_output is not None:
        prediction_output[task_name] = {
            "y": y,
            "probabilities": oof_probs,
        }
    return rows


def task_label(task_name: str) -> str:
    return task_name.replace("_", " ")


def save_figure(fig: plt.Figure, filename: str) -> None: # type: ignore
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_metric_summary(res_df: pd.DataFrame) -> None:
    metrics = [
        ("oof_roc_auc", "ROC-AUC"),
        ("oof_pr_auc", "PR-AUC"),
        ("oof_f1", "F1"),
    ]
    tasks = res_df["task"].drop_duplicates().tolist()
    models = res_df["model"].drop_duplicates().tolist()
    colors = {"XGBoost": "#0072B2", "RandomForest": "#D55E00"}

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (column, title) in zip(axes, metrics):
        x = np.arange(len(tasks))
        width = 0.36
        for i, model in enumerate(models):
            values = [
                float(res_df[(res_df["task"] == task) & (res_df["model"] == model)][column].iloc[0])
                for task in tasks
            ]
            bars = ax.bar(x + (i - (len(models) - 1) / 2) * width, values, width, label=model, color=colors[model])
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_xticks(x, [task_label(task) for task in tasks], rotation=20, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel(title)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.2)
    axes[0].legend(frameon=False)
    save_figure(fig, "clinical_stress_test_metrics.png")


def plot_roc_and_pr_curves(prediction_output: dict[str, dict]) -> None:
    tasks = list(prediction_output)
    colors = {"XGBoost": "#0072B2", "RandomForest": "#D55E00"}
    fig, axes = plt.subplots(len(tasks), 2, figsize=(12, 5 * len(tasks)), squeeze=False)

    for row, task_name in enumerate(tasks):
        y = prediction_output[task_name]["y"]
        probabilities = prediction_output[task_name]["probabilities"]
        for model_name, probs in probabilities.items():
            roc_fpr, roc_tpr, _ = roc_curve(y, probs)
            pr_precision, pr_recall, _ = precision_recall_curve(y, probs)
            roc_auc = roc_auc_score(y, probs)
            pr_auc = average_precision_score(y, probs)

            axes[row, 0].plot(
                roc_fpr, roc_tpr, color=colors[model_name],
                label=f"{model_name} (AUC={roc_auc:.3f})",
            )
            axes[row, 1].plot(
                pr_recall, pr_precision, color=colors[model_name],
                label=f"{model_name} (AP={pr_auc:.3f})",
            )

        axes[row, 0].plot([0, 1], [0, 1], "k--", alpha=0.35)
        axes[row, 0].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate", ylabel="True positive rate")
        axes[row, 0].set_title(f"{task_label(task_name)} | ROC", loc="left", fontweight="bold")
        axes[row, 0].grid(alpha=0.2)
        axes[row, 0].legend(frameon=False)

        no_skill = float(np.mean(y))
        axes[row, 1].plot([0, 1], [no_skill, no_skill], "k--", alpha=0.35)
        axes[row, 1].set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision")
        axes[row, 1].set_title(f"{task_label(task_name)} | PR", loc="left", fontweight="bold")
        axes[row, 1].grid(alpha=0.2)
        axes[row, 1].legend(frameon=False)

    save_figure(fig, "clinical_stress_test_roc_pr.png")


def plot_confusion_matrices(prediction_output: dict[str, dict]) -> None:
    tasks = list(prediction_output)
    models = list(next(iter(prediction_output.values()))["probabilities"])
    fig, axes = plt.subplots(len(tasks), len(models), figsize=(5 * len(models), 4 * len(tasks)), squeeze=False)

    for row, task_name in enumerate(tasks):
        y = prediction_output[task_name]["y"]
        probabilities = prediction_output[task_name]["probabilities"]
        for col, model_name in enumerate(models):
            preds = (probabilities[model_name] >= DECISION_THRESHOLD).astype(int)
            cm = confusion_matrix(y, preds, labels=[0, 1])
            sns.heatmap(
                cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Normal / Early", "Positive"], yticklabels=["Normal / Early", "Positive"],
                ax=axes[row, col],
            )
            axes[row, col].set_xlabel("Predicted")
            axes[row, col].set_ylabel("Actual")
            axes[row, col].set_title(f"{task_label(task_name)} | {model_name}", loc="left", fontweight="bold")

    save_figure(fig, "clinical_stress_test_confusion_matrices.png")


def save_oof_predictions(prediction_output: dict[str, dict]) -> None:
    prediction_rows = []
    for task_name, task_output in prediction_output.items():
        y = task_output["y"]
        for model_name, probs in task_output["probabilities"].items():
            preds = (probs >= DECISION_THRESHOLD).astype(int)
            for sample_index, (actual, prob, pred) in enumerate(zip(y, probs, preds)):
                prediction_rows.append(
                    {
                        "task": task_name,
                        "model": model_name,
                        "sample_index": sample_index,
                        "actual": int(actual),
                        "probability": float(prob),
                        "predicted": int(pred),
                    }
                )
    pd.DataFrame(prediction_rows).to_csv(REPORTS_DIR / "clinical_stress_test_oof_predictions.csv", index=False)

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(MANIFEST_PATH)
    clin = pd.read_csv(find_clinical_file(), sep="\t", low_memory=False)

    stage_col = next((c for c in STAGE_COLUMNS if c in clin.columns), None)
    if stage_col is None:
        raise ValueError(f"Could not find pathologic_stage column. Sample cols: {list(clin.columns[:20])}")

    clin_sub = clin[["sampleID", stage_col]].drop_duplicates("sampleID")
    merged = manifest.merge(clin_sub, on="sampleID", how="left")
    merged["patient_id"] = build_patient_groups(merged)
    merged["stage_group"] = merged[stage_col].apply(parse_stage_group)

    logger.info("Cohort stage breakdown:")
    logger.info(merged.groupby(["label", "stage_group"]).size().to_string())

    rna_df = pd.read_parquet(RNA_PATH)
    meth_df = pd.read_parquet(METH_PATH, thrift_string_size_limit=METH_THRIFT_LIMIT)
    meth_df = orient_methylation(meth_df, manifest["sampleID"].tolist())

    # Task 1: Early-Stage (I-II) Tumor (1) vs. Solid Tissue Normal (0)
    t1_df = merged[
        ((merged["label"] == 1) & (merged["stage_group"] == "Early_Stage_I_II"))
        | (merged["label"] == 0)
    ].copy()
    t1_df["target"] = t1_df["label"]

    # Task 2: Late-Stage (III-IV = 1) vs. Early-Stage (I-II = 0) among Tumors
    t2_df = merged[
        (merged["label"] == 1) & (merged["stage_group"].isin(["Early_Stage_I_II", "Late_Stage_III_IV"]))
    ].copy()
    t2_df["target"] = (t2_df["stage_group"] == "Late_Stage_III_IV").astype(int)

    prediction_output: dict[str, dict] = {}
    results = run_task("Early_Stage_vs_Normal", t1_df, rna_df, meth_df, prediction_output)
    results.extend(run_task("Late_vs_Early_Stage_Tumor", t2_df, rna_df, meth_df, prediction_output))

    res_df = pd.DataFrame(results)
    res_df.to_csv(REPORTS_DIR / "clinical_stress_test.csv", index=False)
    save_oof_predictions(prediction_output)
    plot_metric_summary(res_df)
    plot_roc_and_pr_curves(prediction_output)
    plot_confusion_matrices(prediction_output)
    logger.info("\n--- Clinical Stress Test Results ---")
    logger.info(res_df.to_string(index=False))

if __name__ == "__main__":
    configure_logging()
    main()
