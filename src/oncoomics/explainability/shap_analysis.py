"""Out-of-fold TreeExplainer SHAP analysis for the early-fusion XGBoost model.

SHAP values are computed only on each fold's validation samples. Moved
from ``src/xai_shap.py``.
"""

import logging
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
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
from oncoomics.pipelines.tissue.models.params import xgboost_params
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
RNA_PATH = paths.TISSUE_RNA_MATRIX
METH_PATH = paths.TISSUE_METHYLATION_MATRIX
REPORTS_DIR = paths.report_dir("tissue", "explainability")

_xai = tissue_config()["explainability"]
N_EXAMPLE_FEATURES = int(_xai["n_example_features"])
N_PLOT_FEATURES = int(_xai["n_plot_features"])
PALETTE = {"RNA": "#0072B2", "Methylation": "#D55E00"}


# Data loading

def orient_methylation(meth_df: pd.DataFrame, sample_ids: list[str]) -> pd.DataFrame:
    """Return the methylation matrix as probes (rows) x samples (columns)."""

    def is_sample_axis(axis: pd.Index) -> bool:
        return (
            axis.is_unique
            and len(axis) == len(sample_ids)
            and set(axis) == set(sample_ids)
        )

    samples_in_index = is_sample_axis(meth_df.index)
    if samples_in_index == is_sample_axis(meth_df.columns):
        raise ValueError("Could not uniquely identify methylation sample axis.")

    if samples_in_index:
        return meth_df.loc[sample_ids].T
    return meth_df.loc[:, sample_ids]


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return RNA frame, methylation frame, labels, patient groups and sample IDs."""
    manifest = pd.read_parquet(
        MANIFEST_PATH, columns=["sampleID", "bcr_patient_barcode", "label"]
    )
    sample_ids = manifest["sampleID"].to_numpy()
    groups = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=np.int32)

    rna_df = pd.read_parquet(RNA_PATH)
    if rna_df.index.tolist() != sample_ids.tolist():
        raise ValueError("RNA sample order does not match the manifest.")

    meth_df = pd.read_parquet(METH_PATH, thrift_string_size_limit=METH_THRIFT_LIMIT)
    meth_df = orient_methylation(meth_df, sample_ids.tolist())

    return rna_df, meth_df, y, groups, sample_ids


# Feature selection (always fitted on the training fold only)

def select_features(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    names: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Variance filter then univariate selection, keeping track of feature names."""
    variance_filter = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_train = variance_filter.fit_transform(X_train)
    X_val = variance_filter.transform(X_val) # type: ignore

    selector = SelectKBest(score_func=f_classif, k=min(k, X_train.shape[1]))
    X_train = selector.fit_transform(X_train, y_train)
    X_val = selector.transform(X_val) # type: ignore

    selected = names[variance_filter.get_support()][selector.get_support()].tolist()
    return X_train, X_val, selected


def select_meth_features(
    meth_df: pd.DataFrame,
    train_ids: list[str],
    val_ids: list[str],
    y_train: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Drop sparse probes and median-impute before the shared selection steps."""
    missing_rate = meth_df[train_ids].isna().mean(axis=1)
    probes = missing_rate[missing_rate <= METH_MAX_MISSING].index

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(meth_df.loc[probes, train_ids].T)
    X_val = imputer.transform(meth_df.loc[probes, val_ids].T)

    return select_features(X_train, y_train, X_val, probes.to_numpy(), k) # type: ignore


# Model and SHAP

def fit_model(X_train: np.ndarray, y_train: np.ndarray) -> XGBClassifier:
    model = XGBClassifier(**xgboost_params(), scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum())
    return model.fit(X_train, y_train)


def patient_example(
    label: int,
    prob: float,
    base_value: float,
    x: np.ndarray,
    shap_row: np.ndarray,
    names: list[str],
    modalities: list[str],
) -> dict:
    """Describe one validation patient and their most influential features."""
    top = np.argsort(np.abs(shap_row))[::-1][:N_EXAMPLE_FEATURES]
    return {
        "sampleID": "Redacted tumor example" if label == 1 else "Redacted normal example",
        "true_label": label,
        "pred_tumor_prob": prob,
        "base_value": base_value,
        "top_features": [
            {
                "feature": names[j],
                "modality": modalities[j],
                "value": float(x[j]),
                "shap_value": float(shap_row[j]),
            }
            for j in top
        ],
    }


def run_folds(
    rna_df: pd.DataFrame,
    meth_df: pd.DataFrame,
    y: np.ndarray,
    groups: np.ndarray,
    sample_ids: np.ndarray,
) -> tuple[pd.DataFrame, dict]:
    """Return per-fold SHAP totals (one row per feature) and patient examples."""
    X_rna = rna_df.to_numpy(dtype=np.float32)
    gene_names = rna_df.columns.to_numpy()
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE
    )
    fold_tables = []
    examples = {}

    for fold, (train_idx, val_idx) in enumerate(splitter.split(X_rna, y, groups), start=1):
        validate_patient_split(groups, train_idx, val_idx)

        y_train, y_val = y[train_idx], y[val_idx]
        val_ids = sample_ids[val_idx].tolist()

        rna_train, rna_val, genes = select_features(
            X_rna[train_idx], y_train, X_rna[val_idx], gene_names, K_RNA
        )
        meth_train, meth_val, probes = select_meth_features(
            meth_df, sample_ids[train_idx].tolist(), val_ids, y_train, K_METH
        )
        X_train = np.hstack([rna_train, meth_train])
        X_val = np.hstack([rna_val, meth_val])
        names = genes + probes
        modalities = ["RNA"] * len(genes) + ["Methylation"] * len(probes)

        model = fit_model(X_train, y_train)
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_val)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]

        fold_tables.append(
            pd.DataFrame(
                {
                    "feature": names,
                    "modality": modalities,
                    "fold": fold,
                    "abs_shap_sum": np.abs(shap_values).sum(axis=0).astype(float),
                    "signed_shap_sum": shap_values.sum(axis=0).astype(float),
                    "n_samples": len(val_idx),
                }
            )
        )

        # One tumour and one normal example from fold 1, for the Streamlit preview
        if fold == 1:
            probs = model.predict_proba(X_val)[:, 1]
            base_value = float(np.atleast_1d(explainer.expected_value)[-1])
            for label, tag in [(1, "sample_tumor"), (0, "sample_normal")]:
                matches = np.flatnonzero(y_val == label)
                if matches.size:
                    i = int(matches[0])
                    examples[tag] = patient_example(
                        label, float(probs[i]), base_value,
                        X_val[i], shap_values[i], names, modalities,
                    )

        logger.info(f"Computed OOF SHAP for Fold {fold}/{N_SPLITS}")

    return pd.concat(fold_tables, ignore_index=True), examples


def rank_features(fold_shap: pd.DataFrame) -> pd.DataFrame:
    """Average SHAP over the validation samples of folds that selected each feature."""
    totals = fold_shap.groupby("feature", sort=False).agg(
        modality=("modality", "last"),
        abs_sum=("abs_shap_sum", "sum"),
        signed_sum=("signed_shap_sum", "sum"),
        n=("n_samples", "sum"),
        folds_selected=("fold", "size"),
    )
    totals["mean_abs_shap"] = totals["abs_sum"] / totals["n"]
    totals["mean_signed_shap"] = totals["signed_sum"] / totals["n"]
    columns = ["modality", "mean_abs_shap", "mean_signed_shap", "folds_selected"]
    return totals[columns].reset_index().sort_values("mean_abs_shap", ascending=False)


# Figures

def save_figure(fig: plt.Figure, filename: str) -> None: # type: ignore
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


def set_title(ax: plt.Axes, title: str) -> None: # type: ignore
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left")


def plot_top_biomarkers(ranking: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.barplot(
        data=ranking.head(N_PLOT_FEATURES),
        x="mean_abs_shap",
        y="feature",
        hue="modality",
        hue_order=list(PALETTE),
        palette=PALETTE,
        dodge=False,
        saturation=1,
        ax=ax,
    )
    ax.set_xlabel("Mean |SHAP Value| (Out-of-Fold Impact on Tumor Log-Odds)")
    ax.set_ylabel("")
    set_title(ax, "Top 20 Multiomic Biomarkers Driving TCGA-COAD Predictions")
    ax.legend(title="Modality", loc="lower right")
    sns.despine(ax=ax)
    save_figure(fig, "shap_top20_biomarkers.png")


def plot_fold_heatmap(fold_shap: pd.DataFrame, ranking: pd.DataFrame) -> None:
    """Per-fold importance of the top features. Blank cells mean not selected."""
    top = ranking["feature"].head(N_PLOT_FEATURES).tolist()
    data = fold_shap[fold_shap["feature"].isin(top)]
    matrix = (
        data.assign(mean_abs=data["abs_shap_sum"] / data["n_samples"])
        .pivot_table(index="feature", columns="fold", values="mean_abs")
        .reindex(index=top, columns=range(1, N_SPLITS + 1))
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    sns.heatmap(
        matrix,
        cmap="viridis",
        linewidths=0.5,
        cbar_kws={"label": "Mean |SHAP|"},
        ax=ax,
    )
    ax.set_xlabel("Fold")
    ax.set_ylabel("")
    set_title(ax, "Top 20 Biomarkers: Importance by Fold")
    save_figure(fig, "shap_fold_heatmap.png")


def plot_selection_stability(ranking: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.countplot(
        data=ranking,
        x="folds_selected",
        order=list(range(1, N_SPLITS + 1)),
        hue="modality",
        hue_order=list(PALETTE),
        palette=PALETTE,
        saturation=1,
        ax=ax,
    )
    ax.set_xlabel("Number of folds that selected the feature")
    ax.set_ylabel("Number of features")
    set_title(ax, "Feature Selection Stability")
    ax.legend(title="Modality")
    sns.despine(ax=ax)
    save_figure(fig, "shap_selection_stability.png")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading RNA and Methylation matrices...")
    fold_shap, examples = run_folds(*load_data())
    ranking = rank_features(fold_shap)

    ranking.to_csv(REPORTS_DIR / "shap_biomarker_rankings.csv", index=False)
    with open(REPORTS_DIR / "shap_patient_examples.json", "w") as f:
        json.dump(examples, f, indent=2)

    sns.set_theme(style="ticks")
    plot_top_biomarkers(ranking)
    plot_fold_heatmap(fold_shap, ranking)
    plot_selection_stability(ranking)

    logger.info("\n--- Top 15 Global Biomarkers (OOF SHAP) ---")
    logger.info(ranking.head(15).to_string(index=False))
    logger.info("\nModality breakdown in Top 50:")
    logger.info(ranking.head(50)["modality"].value_counts().to_string())


if __name__ == "__main__":
    configure_logging()
    main()