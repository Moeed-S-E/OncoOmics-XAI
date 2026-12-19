from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

def compute_calibration_summary(
    y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
) -> tuple[dict[str, float], pd.DataFrame]:
    """Return Brier score, ECE, and reliability bin table."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)

    brier = float(brier_score_loss(y_true, y_prob))
    prob_true, prob_pred = calibration_curve(
        y_true, y_prob, n_bins=n_bins, strategy="quantile"
    )

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.any():
            ece += (mask.sum() / n) * abs(y_true[mask].mean() - y_prob[mask].mean())

    summary = {"brier_score": brier, "ece": float(ece), "n_samples": int(n)}
    curve_df = pd.DataFrame(
        {"mean_predicted_prob": prob_pred, "fraction_positives": prob_true}
    )
    return summary, curve_df
