"""Classification metrics shared by the tissue workflows.

The pre-migration scripts each carried identical copies of these functions
(``baseline_xgboost.py``, ``tabular_benchmark.py``, ``multimodal_pytorch.py``).
The logic is unchanged.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve


def sensitivity_at_specificity(
    y_true: np.ndarray, y_prob: np.ndarray, target_spec: float = 0.95
) -> float:
    """Return the highest true-positive rate whose false-positive rate is at most ``1 - target_spec``.

    Returns 0.0 if no ROC point meets the specificity target.
    """
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    valid = tpr[fpr <= (1.0 - target_spec)]
    return float(valid.max()) if len(valid) > 0 else 0.0


def specificity_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Return TN / (TN + FP) for binary labels {0, 1}, or 0.0 if there are no negatives."""
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
