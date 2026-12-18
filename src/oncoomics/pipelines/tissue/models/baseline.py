"""Leakage-free XGBoost baseline on early-fusion RNA + methylation features.

5-fold StratifiedGroupKFold grouped by patient. Feature selection is fitted
inside each training fold. Moved from ``src/baseline_xgboost.py``.
"""

import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from oncoomics.core import paths
from oncoomics.evaluation.metrics import sensitivity_at_specificity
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
from oncoomics.pipelines.tissue.models.params import xgboost_params
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
RNA_PATH = paths.TISSUE_RNA_MATRIX
METH_PATH = paths.TISSUE_METHYLATION_MATRIX
REPORTS_DIR = paths.report_dir("tissue", "benchmarks")

def select_rna_features(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_tr = vt.fit_transform(X_train)
    X_va = vt.transform(X_val)

    k_eff = min(k, X_tr.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k_eff)
    X_tr = skb.fit_transform(X_tr, y_train)
    X_va = skb.transform(X_va)

    selected_idx = vt.get_support(indices=True)[skb.get_support(indices=True)]
    return X_tr, X_va, selected_idx # type: ignore

def select_meth_features(
    meth_df: pd.DataFrame,
    train_ids: list[str],
    val_ids: list[str],
    y_train: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Filter probes on training slice ONLY (probes x train_samples) before transposing
    meth_tr_raw = meth_df[train_ids]
    missing_rate = meth_tr_raw.isna().mean(axis=1)
    keep_probes = missing_rate[missing_rate <= METH_MAX_MISSING].index

    # Transpose only surviving probes -> (samples x probes)
    X_tr_df = meth_tr_raw.loc[keep_probes].T
    X_va_df = meth_df.loc[keep_probes, val_ids].T

    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_tr_df)
    X_va = imputer.transform(X_va_df)

    vt = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_tr = vt.fit_transform(X_tr)
    X_va = vt.transform(X_va)

    k_eff = min(k, X_tr.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k_eff)
    X_tr = skb.fit_transform(X_tr, y_train)
    X_va = skb.transform(X_va)

    selected_probes = keep_probes[vt.get_support(indices=True)][skb.get_support(indices=True)].to_numpy()
    return X_tr, X_va, selected_probes # type: ignore


def orient_methylation_features(
    meth_df: pd.DataFrame, sample_ids: list[str]
) -> pd.DataFrame:
    index_is_samples = (
        meth_df.index.is_unique
        and len(meth_df.index) == len(sample_ids)
        and set(meth_df.index) == set(sample_ids)
    )
    columns_are_samples = (
        meth_df.columns.is_unique
        and len(meth_df.columns) == len(sample_ids)
        and set(meth_df.columns) == set(sample_ids)
    )

    if index_is_samples == columns_are_samples:
        raise ValueError(
            "Could not uniquely identify the methylation sample axis "
            "from the manifest sample IDs"
        )
    if index_is_samples:
        return meth_df.loc[sample_ids].T
    return meth_df.loc[:, sample_ids]


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "bcr_patient_barcode", "label"])
    sample_ids = manifest["sampleID"].to_numpy()
    # Some rows lack a patient barcode; the TCGA sample ID's first 12 chars are the patient ID.
    groups = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=np.int32)

    logger.info("Loading RNA and Methylation matrices...")
    rna_df = pd.read_parquet(RNA_PATH)
    meth_df = pd.read_parquet(METH_PATH, thrift_string_size_limit=METH_THRIFT_LIMIT)

    assert rna_df.index.tolist() == sample_ids.tolist()
    meth_df = orient_methylation_features(meth_df, sample_ids.tolist())

    X_rna_all = rna_df.to_numpy(dtype=np.float32)

    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE)
    fold_results = []
    oof_probs = np.full(len(y), np.nan, dtype=np.float32)

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_rna_all, y, groups), start=1):
        validate_patient_split(groups, tr_idx, va_idx)
        y_tr, y_va = y[tr_idx], y[va_idx]
        tr_ids = sample_ids[tr_idx].tolist()
        va_ids = sample_ids[va_idx].tolist()

        # 1. Fold-safe feature selection per modality
        X_rna_tr, X_rna_va, _ = select_rna_features(X_rna_all[tr_idx], y_tr, X_rna_all[va_idx], K_RNA)
        X_meth_tr, X_meth_va, _ = select_meth_features(meth_df, tr_ids, va_ids, y_tr, K_METH)

        # 2. Early Fusion (concatenate selected RNA + Methylation features)
        X_tr = np.hstack([X_rna_tr, X_meth_tr])
        X_va = np.hstack([X_rna_va, X_meth_va])

        # 3. Handle 278 Tumor (1) vs 19 Normal (0) imbalance
        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        scale_pos_weight = n_neg / n_pos

        model = XGBClassifier(**xgboost_params(), scale_pos_weight=scale_pos_weight)
        model.fit(X_tr, y_tr)

        probs = model.predict_proba(X_va)[:, 1]
        preds = (probs >= DECISION_THRESHOLD).astype(int)
        oof_probs[va_idx] = probs

        metrics = {
            "fold": fold,
            "roc_auc": float(roc_auc_score(y_va, probs)),
            "pr_auc": float(average_precision_score(y_va, probs)),
            "f1": float(f1_score(y_va, preds)),
            "sens_at_95_spec": sensitivity_at_specificity(y_va, probs, TARGET_SPECIFICITY),
            "n_features": int(X_tr.shape[1]),
        }
        fold_results.append(metrics)
        logger.info(
            f"Fold {fold} | ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f} | F1: {metrics['f1']:.4f} | "
            f"Sens@95%Spec: {metrics['sens_at_95_spec']:.4f}"
        )

    assert not np.isnan(oof_probs).any(), "some samples never received an OOF prediction"
    oof_preds = (oof_probs >= DECISION_THRESHOLD).astype(int)
    cm = confusion_matrix(y, oof_preds, labels=[0, 1])
    cm_df = pd.DataFrame(
        cm,
        index=["true_normal", "true_tumor"],
        columns=["pred_normal", "pred_tumor"],
    )
    cm_df.to_csv(REPORTS_DIR / "baseline_xgboost_oof_confusion_matrix.csv")
    logger.info("\nOOF confusion matrix (threshold 0.5):")
    logger.info(cm_df)

    results_df = pd.DataFrame(fold_results)
    summary = {
        "mean_roc_auc": float(results_df["roc_auc"].mean()),
        "std_roc_auc": float(results_df["roc_auc"].std()),
        "mean_pr_auc": float(results_df["pr_auc"].mean()),
        "mean_f1": float(results_df["f1"].mean()),
        "mean_sens_at_95_spec": float(results_df["sens_at_95_spec"].mean()),
        "oof_roc_auc": float(roc_auc_score(y, oof_probs)),
        "oof_pr_auc": float(average_precision_score(y, oof_probs)),
        "oof_confusion_matrix": cm.tolist(),
    }

    results_df.to_csv(REPORTS_DIR / "baseline_xgboost_folds.csv", index=False)
    with open(REPORTS_DIR / "baseline_xgboost_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("\n--- 5-Fold CV Summary ---")
    for k, v in summary.items():
        if isinstance(v, float):
            logger.info(f"{k}: {v:.4f}")

if __name__ == "__main__":
    configure_logging()
    main()
