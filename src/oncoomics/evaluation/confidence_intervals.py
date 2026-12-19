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
