from __future__ import annotations

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return (
        round(float(p), 4),
        round(float(max(0.0, center - half)), 4),
        round(float(min(1.0, center + half)), 4),
    )


def gse174302_cohort_caveats(tn: int, n_healthy: int) -> dict[str, object]:
    spec, lo, hi = wilson_ci(tn, n_healthy)
    return {
        "evidence_status": "internal_cv_only_confounded",
        "external_validation": "none (GSE83353 rejected in Phase 3)",
        "confounding_warning": (
            "All 54 CRC samples carry CRC-* prefixes while all 46 healthy controls carry "
            "centre tags (ChQ, PKU, HaiB, ShH). Healthy-only NC_ChQ vs NC_PKU AUC = 1.0000; "
            "within-centre HCC_ChQ vs NC_ChQ AUC = 0.5238."
        ),
        "specificity_tn_over_n": f"{tn}/{n_healthy}",
        "specificity": spec,
        "specificity_wilson_95_ci": [lo, hi],
    }