from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

def compute_binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc": float(average_precision_score(y_true, y_prob)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
    }

def bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_boot: int = 2000,
    threshold: float = 0.5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Stratified bootstrap 95% CIs preserving class counts (critical when n_normal=19)."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]

    rng = np.random.default_rng(random_state)
    point = compute_binary_metrics(y_true, y_prob, threshold=threshold)
    samples: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_boot):
        boot_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        boot_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([boot_pos, boot_neg])
        m = compute_binary_metrics(y_true[idx], y_prob[idx], threshold=threshold)
        for k, v in m.items():
            samples[k].append(v)

    rows = []
    for metric, val in point.items():
        arr = np.asarray(samples[metric])
        rows.append(
            {
                "metric": metric,
                "point_estimate": val,
                "ci_lower_95": float(np.percentile(arr, 2.5)),
                "ci_upper_95": float(np.percentile(arr, 97.5)),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Phase 01 additions. The functions above are kept unchanged so the historical
# Phase 1B results stay reproducible. They resample individual *samples*, which
# treats the two samples of a paired tumour/normal donor as independent.
# ---------------------------------------------------------------------------

def compute_full_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    """Threshold and ranking metrics with the confusion-matrix counts behind them."""
    from sklearn.metrics import brier_score_loss

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel())
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    both = len(np.unique(y_true)) == 2
    return {
        "n_pos": int(tp + fn),
        "n_neg": int(tn + fp),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "precision": float(prec),
        "recall": float(sens),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "balanced_accuracy": float(np.nanmean([sens, spec])),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if both else float("nan"),
        "pr_auc": float(average_precision_score(y_true, y_prob)) if both else float("nan"),
        "brier": float(brier_score_loss(y_true, y_prob)),
    }


def resample_clusters(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draw donors with replacement; each drawn donor contributes ALL of its samples."""
    groups = np.asarray(groups)
    members: dict = {}
    for i, g in enumerate(groups):
        members.setdefault(g, []).append(i)
    donors = list(members)
    drawn = rng.integers(0, len(donors), size=len(donors))
    return np.concatenate([members[donors[k]] for k in drawn]).astype(int)


def cluster_bootstrap_metric_cis(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    groups: np.ndarray,
    n_boot: int = 2000,
    threshold: float = 0.5,
    random_state: int = 42,
    metrics: tuple[str, ...] = (
        "roc_auc", "pr_auc", "sensitivity", "specificity", "precision",
        "f1", "balanced_accuracy", "brier",
    ),
) -> pd.DataFrame:
    """Donor-level (cluster) bootstrap percentile 95% CIs.

    Donors, not samples, are the resampling unit, so a paired tumour/normal
    donor is always drawn with both of its samples. Replicates that contain a
    single class are discarded and counted in ``n_valid_boot``.
    """
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(random_state)
    point = compute_full_metrics(y_true, y_prob, threshold)
    draws: dict[str, list[float]] = {m: [] for m in metrics}
    for _ in range(n_boot):
        idx = resample_clusters(groups, rng)
        if len(np.unique(y_true[idx])) < 2:
            continue
        m = compute_full_metrics(y_true[idx], y_prob[idx], threshold)
        for k in metrics:
            draws[k].append(m[k])
    rows = []
    for k in metrics:
        arr = np.asarray(draws[k], dtype=float)
        arr = arr[~np.isnan(arr)]
        rows.append(
            {
                "metric": k,
                "point_estimate": point[k],
                "ci_lower_95": float(np.percentile(arr, 2.5)) if arr.size else float("nan"),
                "ci_upper_95": float(np.percentile(arr, 97.5)) if arr.size else float("nan"),
                "n_valid_boot": int(arr.size),
                "resampling_unit": "donor",
            }
        )
    return pd.DataFrame(rows)
