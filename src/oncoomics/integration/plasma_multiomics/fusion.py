"""Matched-donor fusion eligibility and patient-grouped splitting. Fusion is allowed only when every criterion passes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from oncoomics.integration.plasma_multiomics.donors import assert_no_donor_overlap

MIN_PER_CLASS = 30  # descriptive floor for a cross-validated model on a few hundred features; documented, not a power calculation


def fusion_eligibility(donor_rows: pd.DataFrame, datasets: list[str], study_design_documents_matching: bool, labels_documented: bool, timing_documented: bool,
                       quality_assessed: bool, min_per_class: int = MIN_PER_CLASS) -> dict:
    """Evaluate each fusion requirement and say why it passes or fails.

    ``donor_rows`` has one row per (dataset, key) with ``key, dataset, group`` ('CRC' or 'NC') and ``is_pool``.
    Pooled samples are not individual donors and are excluded from the count.
    """
    present = {d: set(donor_rows.loc[donor_rows["dataset"] == d, "key"]) for d in datasets}
    shared = set.intersection(*present.values()) if present else set()
    ind = donor_rows[(donor_rows["key"].isin(shared)) & (~donor_rows["is_pool"].astype(bool))].drop_duplicates("key")
    n_by_class = ind["group"].value_counts().to_dict()
    label_consistent = bool(donor_rows[donor_rows["key"].isin(shared)].groupby("key")["group"].nunique().le(1).all()) if shared else False
    crit = {
        "1_donors_present_in_all_modalities": {"pass": len(shared) > 0, "shared_keys": len(shared), "individual_non_pooled": int(len(ind))},
        "2_sample_to_donor_mapping_reliable": {"pass": bool(study_design_documents_matching), "basis": "study documents that one plasma sample was divided between assays" if study_design_documents_matching else "not documented"},
        "3_labels_compatible": {"pass": bool(label_consistent and labels_documented), "labels_identical_across_modalities": label_consistent, "labels_documented": labels_documented},
        "4_timing_and_specimen_understood": {"pass": bool(timing_documented)},
        "5_quality_and_coverage_assessed": {"pass": bool(quality_assessed)},
        "6_enough_individual_donors_per_class": {"pass": bool(len(n_by_class) >= 2 and min(n_by_class.values()) >= min_per_class), "individual_donors_per_class": {k: int(v) for k, v in n_by_class.items()}, "required_per_class": min_per_class},
    }
    ok = all(c["pass"] for c in crit.values())
    return {"datasets": list(datasets), "eligible": ok, "criteria": crit, "failed": [k for k, c in crit.items() if not c["pass"]],
            "decision": "exploratory matched-donor fusion may be considered" if ok else "patient-level fusion is not permitted; use cohort-level evidence integration"}


def grouped_splits(groups: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 42):
    """Patient-grouped, class-stratified splits shared by every modality, with the no-overlap check enforced."""
    groups, y = np.asarray(groups), np.asarray(y)
    out = []
    for tr, va in StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed).split(np.zeros(len(y)), y, groups):
        assert_no_donor_overlap(groups[tr], groups[va])
        out.append((tr, va))
    return out
