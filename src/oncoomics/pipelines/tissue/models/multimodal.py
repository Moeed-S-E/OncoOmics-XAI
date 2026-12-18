"""Dual-encoder PyTorch late-fusion model for RNA + methylation.

Same patient-grouped folds and fold-fitted feature selection as the tabular
models, followed by standardisation. Moved from ``src/multimodal_pytorch.py``.
"""

import logging
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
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
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from oncoomics.core import paths
from oncoomics.core.config import tissue_config
from oncoomics.core.random_state import seed_numpy_and_torch
from oncoomics.evaluation.metrics import sensitivity_at_specificity, specificity_score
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
from oncoomics.core.logging import configure_logging

logger = logging.getLogger(__name__)

MANIFEST_PATH = paths.TISSUE_SAMPLE_MANIFEST
RNA_PATH = paths.TISSUE_RNA_MATRIX
METH_PATH = paths.TISSUE_METHYLATION_MATRIX
REPORTS_DIR = paths.report_dir("tissue", "benchmarks")

_nn = tissue_config()["multimodal_pytorch"]
EPOCHS = int(_nn["epochs"])
BATCH_SIZE = int(_nn["batch_size"])
LR = float(_nn["learning_rate"])
WEIGHT_DECAY = float(_nn["weight_decay"])
HIDDEN_DIM = int(_nn["hidden_dim"])
EMBEDDING_DIM = int(_nn["embedding_dim"])
DROPOUT = float(_nn["dropout"])
HEAD_HIDDEN_DIM = int(_nn["head_hidden_dim"])


def set_seed(seed: int) -> None:
    """Seed NumPy and PyTorch before each fold's model is built."""
    seed_numpy_and_torch(seed)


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


def load_data() -> tuple[np.ndarray, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return RNA matrix, methylation frame, labels, patient groups and sample IDs."""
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

    return rna_df.to_numpy(dtype=np.float32), meth_df, y, groups, sample_ids


# Preprocessing (always fitted on the training fold only)

def select_and_scale(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Variance filter, univariate feature selection, then standardisation."""
    variance_filter = VarianceThreshold(threshold=VARIANCE_THRESHOLD)
    X_train = variance_filter.fit_transform(X_train)
    X_val = variance_filter.transform(X_val) # type: ignore

    selector = SelectKBest(score_func=f_classif, k=min(k, X_train.shape[1]))
    X_train = selector.fit_transform(X_train, y_train)
    X_val = selector.transform(X_val) # type: ignore

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)

    return X_train.astype(np.float32), X_val.astype(np.float32)


def preprocess_methylation(
    meth_df: pd.DataFrame,
    train_ids: list[str],
    val_ids: list[str],
    y_train: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Drop sparse probes and median-impute before the shared selection steps."""
    missing_fraction = meth_df[train_ids].isna().mean(axis=1)
    probes = missing_fraction[missing_fraction <= METH_MAX_MISSING].index

    imputer = SimpleImputer(strategy="median")
    X_train = imputer.fit_transform(meth_df.loc[probes, train_ids].T)
    X_val = imputer.transform(meth_df.loc[probes, val_ids].T)

    return select_and_scale(X_train, y_train, X_val, k) # type: ignore


# Model

def make_encoder(input_dim: int, emb_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, HIDDEN_DIM),
        nn.BatchNorm1d(HIDDEN_DIM),
        nn.ReLU(),
        nn.Dropout(DROPOUT),
        nn.Linear(HIDDEN_DIM, emb_dim),
        nn.BatchNorm1d(emb_dim),
        nn.ReLU(),
    )


class MultiModalFusionNet(nn.Module):
    def __init__(self, rna_dim: int, meth_dim: int, emb_dim: int = EMBEDDING_DIM) -> None:
        super().__init__()
        self.rna_encoder = make_encoder(rna_dim, emb_dim)
        self.meth_encoder = make_encoder(meth_dim, emb_dim)
        self.head = nn.Sequential(
            nn.Dropout(DROPOUT),
            nn.Linear(emb_dim * 2, HEAD_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(HEAD_HIDDEN_DIM, 1),
        )

    def forward(self, x_rna: torch.Tensor, x_meth: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([self.rna_encoder(x_rna), self.meth_encoder(x_meth)], dim=1)
        return self.head(fused).squeeze(1)


def train_and_predict(
    X_rna_train: np.ndarray,
    X_meth_train: np.ndarray,
    y_train: np.ndarray,
    X_rna_val: np.ndarray,
    X_meth_val: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Train a fresh model and return validation probabilities."""
    set_seed(RANDOM_STATE)

    dataset = TensorDataset(
        torch.from_numpy(X_rna_train),
        torch.from_numpy(X_meth_train),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = MultiModalFusionNet(X_rna_train.shape[1], X_meth_train.shape[1]).to(device)
    pos_weight = torch.tensor(
        [(y_train == 0).sum() / (y_train == 1).sum()],
        dtype=torch.float32,
        device=device,
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    model.train()
    for _ in range(EPOCHS):
        for batch in loader:
            x_rna, x_meth, target = (tensor.to(device) for tensor in batch)
            if len(target) < 2:  # BatchNorm1d fails on a single-sample batch
                continue
            optimizer.zero_grad()
            loss = criterion(model(x_rna, x_meth), target)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        logits = model(
            torch.from_numpy(X_rna_val).to(device),
            torch.from_numpy(X_meth_val).to(device),
        )
    return torch.sigmoid(logits).cpu().numpy()


# Evaluation

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_pred = (y_prob >= DECISION_THRESHOLD).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred)),
        "specificity": specificity_score(y_true, y_pred),
        "sens_at_95_spec": sensitivity_at_specificity(
            y_true, y_prob, TARGET_SPECIFICITY
        ),
    }


def summarize(folds: pd.DataFrame, y: np.ndarray, oof_probs: np.ndarray) -> dict:
    oof_preds = (oof_probs >= DECISION_THRESHOLD).astype(int)
    return {
        "model": "MultiModal_PyTorch_LateFusion",
        "mean_roc_auc": float(folds["roc_auc"].mean()),
        "std_roc_auc": float(folds["roc_auc"].std()),
        "mean_pr_auc": float(folds["pr_auc"].mean()),
        "mean_f1": float(folds["f1"].mean()),
        "mean_specificity": float(folds["specificity"].mean()),
        "mean_sens_at_95_spec": float(folds["sens_at_95_spec"].mean()),
        "oof_roc_auc": float(roc_auc_score(y, oof_probs)),
        "oof_pr_auc": float(average_precision_score(y, oof_probs)),
        "oof_specificity": specificity_score(y, oof_preds),
        "oof_confusion_matrix": confusion_matrix(y, oof_preds, labels=[0, 1]).tolist(),
    }


def save_and_print(folds: pd.DataFrame, summary: dict) -> None:
    folds.to_csv(REPORTS_DIR / "multimodal_pytorch_folds.csv", index=False)
    with open(REPORTS_DIR / "multimodal_pytorch_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info("\n--- Multi-Modal PyTorch 5-Fold Summary ---")
    for name, value in summary.items():
        if isinstance(value, float):
            logger.info(f"{name}: {value:.4f}")
    logger.info("OOF Confusion Matrix [[TN, FP], [FN, TP]]: %s", summary["oof_confusion_matrix"])


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    logger.info("Loading RNA and Methylation matrices...")
    X_rna, meth_df, y, groups, sample_ids = load_data()

    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=RANDOM_STATE
    )
    oof_probs = np.full(len(y), np.nan, dtype=np.float32)
    fold_rows = []

    for fold, (train_idx, val_idx) in enumerate(splitter.split(X_rna, y, groups), start=1):
        validate_patient_split(groups, train_idx, val_idx)

        y_train = y[train_idx]
        X_rna_train, X_rna_val = select_and_scale(
            X_rna[train_idx], y_train, X_rna[val_idx], K_RNA
        )
        X_meth_train, X_meth_val = preprocess_methylation(
            meth_df,
            sample_ids[train_idx].tolist(),
            sample_ids[val_idx].tolist(),
            y_train,
            K_METH,
        )

        probs = train_and_predict(
            X_rna_train, X_meth_train, y_train, X_rna_val, X_meth_val, device
        )
        oof_probs[val_idx] = probs

        metrics = compute_metrics(y[val_idx], probs)
        fold_rows.append({"fold": fold, **metrics})
        logger.info(
            f"Fold {fold} | ROC-AUC: {metrics['roc_auc']:.4f} | "
            f"PR-AUC: {metrics['pr_auc']:.4f} | F1: {metrics['f1']:.4f} | "
            f"Spec: {metrics['specificity']:.4f} | "
            f"Sens@95%Spec: {metrics['sens_at_95_spec']:.4f}"
        )

    if np.isnan(oof_probs).any():
        raise RuntimeError("Some samples have no out-of-fold prediction.")

    folds = pd.DataFrame(fold_rows)
    save_and_print(folds, summarize(folds, y, oof_probs))


if __name__ == "__main__":
    configure_logging()
    main()