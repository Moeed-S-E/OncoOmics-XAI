import json
from collections import Counter
from pathlib import Path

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
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

MANIFEST_PATH = Path("data/interim/sample_manifest.parquet")
RNA_PATH = Path("data/interim/rna_expression.parquet")
METH_PATH = Path("data/interim/methylation_expression.parquet")
REPORTS_DIR = Path("reports")

N_SPLITS = 5
RANDOM_STATE = 42
METH_MAX_MISSING = 0.20
K_RNA = 200
K_METH = 200

def sensitivity_at_specificity(
    y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = 0.95
) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= (1.0 - target_spec)]
    return float(valid.max()) if len(valid) > 0 else 0.0

def specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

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
        raise ValueError("Could not uniquely identify methylation sample axis.")
    if index_is_samples:
        return meth_df.loc[sample_ids].T
    return meth_df.loc[:, sample_ids]

def select_rna_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    gene_names: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    vt = VarianceThreshold(threshold=1e-4)
    X_tr = vt.fit_transform(X_train)
    X_va = vt.transform(X_val)

    k_eff = min(k, X_tr.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k_eff)
    X_tr = skb.fit_transform(X_tr, y_train)
    X_va = skb.transform(X_va)

    selected_genes = gene_names[vt.get_support(indices=True)][
        skb.get_support(indices=True)
    ].tolist()
    return X_tr, X_va, selected_genes # type: ignore

def select_meth_features(
    meth_df: pd.DataFrame,
    train_ids: list[str],
    val_ids: list[str],
    y_train: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    meth_tr_raw = meth_df[train_ids]
    missing_rate = meth_tr_raw.isna().mean(axis=1)
    keep_probes = missing_rate[missing_rate <= METH_MAX_MISSING].index

    X_tr_df = meth_tr_raw.loc[keep_probes].T
    X_va_df = meth_df.loc[keep_probes, val_ids].T

    imputer = SimpleImputer(strategy="median")
    X_tr = imputer.fit_transform(X_tr_df)
    X_va = imputer.transform(X_va_df)

    vt = VarianceThreshold(threshold=1e-4)
    X_tr = vt.fit_transform(X_tr)
    X_va = vt.transform(X_va)

    k_eff = min(k, X_tr.shape[1])
    skb = SelectKBest(score_func=f_classif, k=k_eff)
    X_tr = skb.fit_transform(X_tr, y_train)
    X_va = skb.transform(X_va)

    selected_probes = keep_probes[vt.get_support(indices=True)][
        skb.get_support(indices=True)
    ].tolist()
    return X_tr, X_va, selected_probes # type: ignore

def build_models(scale_pos_weight: float) -> dict[str, object]:
    return {
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            max_depth=8,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }

def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_parquet(
        MANIFEST_PATH, columns=["sampleID", "bcr_patient_barcode", "label"]
    )
    sample_ids = manifest["sampleID"].to_numpy()
    groups = (
        manifest["bcr_patient_barcode"]
        .fillna(manifest["sampleID"].str[:12])
        .to_numpy()
    )
    y = manifest["label"].to_numpy(dtype=np.int32)

    print("Loading RNA and Methylation matrices...")
    rna_df = pd.read_parquet(RNA_PATH)
    meth_df = pd.read_parquet(METH_PATH, thrift_string_size_limit=1_000_000_000)

    assert rna_df.index.tolist() == sample_ids.tolist()
    meth_df = orient_methylation_features(meth_df, sample_ids.tolist())

    gene_names = rna_df.columns.to_numpy()
    X_rna_all = rna_df.to_numpy(dtype=np.float32)

    sgkf = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )

    fold_rows = []
    oof_store: dict[tuple[str, str], np.ndarray] = {}
    selected_biomarkers: dict[str, dict[str, list[str]]] = {}
    rna_freq: Counter[str] = Counter()
    meth_freq: Counter[str] = Counter()

    for fold, (tr_idx, va_idx) in enumerate(sgkf.split(X_rna_all, y, groups), start=1):
        assert not set(groups[tr_idx]) & set(groups[va_idx]), "Patient leakage detected!"
        y_tr, y_va = y[tr_idx], y[va_idx]
        tr_ids = sample_ids[tr_idx].tolist()
        va_ids = sample_ids[va_idx].tolist()

        # 1. Fold-safe feature selection once per fold
        X_rna_tr, X_rna_va, genes = select_rna_features(
            X_rna_all[tr_idx], y_tr, X_rna_all[va_idx], gene_names, K_RNA
        )
        X_meth_tr, X_meth_va, probes = select_meth_features(
            meth_df, tr_ids, va_ids, y_tr, K_METH
        )

        selected_biomarkers[f"fold_{fold}"] = {"rna_genes": genes, "meth_cpgs": probes}
        rna_freq.update(genes)
        meth_freq.update(probes)

        modalities = {
            "RNA_only": (X_rna_tr, X_rna_va),
            "Meth_only": (X_meth_tr, X_meth_va),
            "Multiomic_Fusion": (
                np.hstack([X_rna_tr, X_meth_tr]),
                np.hstack([X_rna_va, X_meth_va]),
            ),
        }

        n_pos = int((y_tr == 1).sum())
        n_neg = int((y_tr == 0).sum())
        scale_pos_weight = n_neg / n_pos

        # 2. Evaluate all 3 models x 3 modalities
        for mod_name, (X_tr, X_va) in modalities.items():
            for model_name, model in build_models(scale_pos_weight).items():
                key = (mod_name, model_name)
                if key not in oof_store:
                    oof_store[key] = np.full(len(y), np.nan, dtype=np.float32)

                model.fit(X_tr, y_tr) # type: ignore
                probs = model.predict_proba(X_va)[:, 1] # type: ignore
                preds = (probs >= 0.5).astype(int)
                oof_store[key][va_idx] = probs

                fold_rows.append(
                    {
                        "modality": mod_name,
                        "model": model_name,
                        "fold": fold,
                        "roc_auc": float(roc_auc_score(y_va, probs)),
                        "pr_auc": float(average_precision_score(y_va, probs)),
                        "f1": float(f1_score(y_va, preds)),
                        "specificity": specificity_score(y_va, preds),
                        "sens_at_95_spec": sensitivity_at_specificity(y_va, probs, 0.95),
                        "n_features": int(X_tr.shape[1]),
                    }
                )

        print(f"Completed Fold {fold}/{N_SPLITS}")

    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(REPORTS_DIR / "tabular_benchmark_folds.csv", index=False)

    # 3. Aggregate summary (mean fold metrics + OOF metrics)
    summary_rows = []
    for (mod_name, model_name), group_df in folds_df.groupby(["modality", "model"]):
        oof_probs = oof_store[(mod_name, model_name)] # type: ignore
        assert not np.isnan(oof_probs).any()
        oof_preds = (oof_probs >= 0.5).astype(int)

        summary_rows.append(
            {
                "modality": mod_name,
                "model": model_name,
                "mean_roc_auc": group_df["roc_auc"].mean(),
                "std_roc_auc": group_df["roc_auc"].std(),
                "mean_pr_auc": group_df["pr_auc"].mean(),
                "mean_f1": group_df["f1"].mean(),
                "mean_specificity": group_df["specificity"].mean(),
                "mean_sens_at_95_spec": group_df["sens_at_95_spec"].mean(),
                "oof_roc_auc": float(roc_auc_score(y, oof_probs)),
                "oof_pr_auc": float(average_precision_score(y, oof_probs)),
                "oof_specificity": specificity_score(y, oof_preds),
            }
        )

    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["oof_roc_auc", "oof_pr_auc"], ascending=False
    )
    summary_df.to_csv(REPORTS_DIR / "tabular_benchmark_summary.csv", index=False)

    # 4. Save selected biomarkers &amp; cross-fold stability counts
    biomarker_report = {
        "per_fold": selected_biomarkers,
        "stable_rna_genes_all_5_folds": [
            g for g, c in rna_freq.items() if c == N_SPLITS
        ],
        "stable_meth_cpgs_all_5_folds": [
            p for p, c in meth_freq.items() if c == N_SPLITS
        ],
    }
    with open(REPORTS_DIR / "selected_biomarkers_by_fold.json", "w") as f:
        json.dump(biomarker_report, f, indent=2)

    print("\n--- Tabular Benchmark Summary ---")
    print(summary_df.to_string(index=False))
    print(
        f"\nBiomarkers selected in all 5 folds -> "
        f"RNA genes: {len(biomarker_report['stable_rna_genes_all_5_folds'])}, "
        f"CpG probes: {len(biomarker_report['stable_meth_cpgs_all_5_folds'])}"
    )

if __name__ == "__main__":
    main()
