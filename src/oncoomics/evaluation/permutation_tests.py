from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from oncoomics.evaluation.calibration import compute_calibration_summary
from oncoomics.evaluation.confidence_intervals import (
    bootstrap_metric_cis,
    compute_binary_metrics,
)
from oncoomics.pipelines.tissue.splits import build_patient_groups, validate_patient_split

MANIFEST_PATH = Path("data/interim/tissue/sample_manifest.parquet")
RNA_PATH = Path("data/interim/tissue/rna_expression.parquet")
REPORTS_DIR = Path("reports/tissue")

N_SPLITS = 5
K_FEATURES = 200
N_PERMUTATIONS = 20
RANDOM_STATE = 42

def permute_labels_patient_aware(
    y: np.ndarray, groups: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Permute labels while preserving paired-donor structure and class counts."""
    y_perm = y.copy()
    group_series = pd.Series(groups)
    counts = group_series.value_counts()

    paired_patients = counts[counts > 1].index.tolist()
    unpaired_idx = np.where(~group_series.isin(paired_patients).to_numpy())[0]

    # Permute among unpaired patients
    y_perm[unpaired_idx] = rng.permutation(y_perm[unpaired_idx])

    # Randomly flip labels within each paired tumor/normal donor
    for pid in paired_patients:
        idx = np.where(groups == pid)[0]
        if rng.random() < 0.5:
            y_perm[idx] = y_perm[idx][::-1]

    return y_perm

def run_cv_oof(
    X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE
) -> np.ndarray:
    cv = StratifiedGroupKFold(n_splits=N_SPLITS)
    oof_probs = np.zeros(len(y), dtype=float)

    for tr_idx, va_idx in cv.split(X, y, groups):
        validate_patient_split(groups, tr_idx, va_idx)
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_va = X[va_idx]

        vt = VarianceThreshold(threshold=1e-4)
        X_tr_vt = vt.fit_transform(X_tr)
        X_va_vt = vt.transform(X_va)

        skb = SelectKBest(score_func=f_classif, k=min(K_FEATURES, X_tr_vt.shape[1]))
        X_tr_sel = skb.fit_transform(X_tr_vt, y_tr)
        X_va_sel = skb.transform(X_va_vt)

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        model = XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=n_neg / max(n_pos, 1),
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        )
        model.fit(X_tr_sel, y_tr)
        oof_probs[va_idx] = model.predict_proba(X_va_sel)[:, 1]

    return oof_probs

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(MANIFEST_PATH, columns=["sampleID", "bcr_patient_barcode", "label"])
    groups = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=np.int32)
    X_rna = pd.read_parquet(RNA_PATH).loc[manifest["sampleID"]].to_numpy(dtype=np.float32)

    print("Running observed 5-fold StratifiedGroupKFold (RNA_only)...")
    obs_probs = run_cv_oof(X_rna, y, groups)
    obs_metrics = compute_binary_metrics(y, obs_probs)
    ci_df = bootstrap_metric_cis(y, obs_probs)
    cal_summary, cal_curve = compute_calibration_summary(y, obs_probs)

    ci_df.to_csv(REPORTS_DIR / "tissue_bootstrap_cis.csv", index=False)
    cal_curve.to_csv(REPORTS_DIR / "tissue_calibration_curve.csv", index=False)

    print("\n--- T06: Observed Bootstrap 95% CIs ---")
    print(ci_df.to_string(index=False))
    print("\n--- T06: Calibration Summary ---")
    print(json.dumps(cal_summary, indent=2))

    print(f"\n--- T05: Running {N_PERMUTATIONS} Patient-Aware Label Permutations ---")
    rng = np.random.default_rng(RANDOM_STATE)
    null_rows = []
    for i in range(1, N_PERMUTATIONS + 1):
        y_perm = permute_labels_patient_aware(y, groups, rng)
        perm_probs = run_cv_oof(X_rna, y_perm, groups, seed=RANDOM_STATE + i)
        m = compute_binary_metrics(y_perm, perm_probs)
        m["permutation"] = i
        null_rows.append(m)
        print(f"Perm {i:02d}/{N_PERMUTATIONS} | Null ROC-AUC: {m['roc_auc']:.4f} | Null PR-AUC: {m['pr_auc']:.4f}")

    null_df = pd.DataFrame(null_rows)
    null_df.to_csv(REPORTS_DIR / "permutation_test_results.csv", index=False)

    p_val = float((np.sum(null_df["roc_auc"].to_numpy() >= obs_metrics["roc_auc"]) + 1) / (N_PERMUTATIONS + 1))
    summary = {
        "observed_roc_auc": obs_metrics["roc_auc"],
        "null_roc_auc_mean": float(null_df["roc_auc"].mean()),
        "null_roc_auc_std": float(null_df["roc_auc"].std()),
        "empirical_p_value": p_val,
        "n_permutations": N_PERMUTATIONS,
        "calibration": cal_summary,
    }
    with open(REPORTS_DIR / "phase1b_controls_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n--- T05 Summary ---")
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()


def permute_labels_global(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Class-count-preserving permutation of all labels (chance-level null).

    Phase 01 addition. ``permute_labels_patient_aware`` only swaps labels inside
    donor-structure strata, so about half of the 16 paired normals keep their
    true label and the null AUC stays near 0.72 instead of 0.5. This helper
    breaks the feature-label link completely. The caller must keep donor-grouped
    cross-validation, so both samples of one donor stay in the same fold.
    """
    return rng.permutation(np.asarray(y))
