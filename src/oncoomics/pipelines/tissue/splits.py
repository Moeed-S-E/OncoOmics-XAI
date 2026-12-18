"""Patient-level grouping and leakage validation for tissue cross-validation."""

from __future__ import annotations

import numpy as np
import pandas as pd

from oncoomics.pipelines.tissue.settings import GROUP_COLUMN, PATIENT_ID_LENGTH

SAMPLE_ID_COLUMN = "sampleID"


def _is_blank(values: pd.Series) -> pd.Series:
    """True where a value is missing, empty, or whitespace-only."""
    return values.isna() | values.astype(str).str.strip().eq("")


def build_patient_groups(manifest: pd.DataFrame) -> np.ndarray:
    """Return one patient-group ID per manifest row, in manifest order.

    Valid ``GROUP_COLUMN`` values are kept with surrounding whitespace
    stripped. Missing, empty, and
    whitespace-only values fall back to the first ``PATIENT_ID_LENGTH``
    characters of ``sampleID``. Raises ``ValueError`` if a required column is
    absent or any row has no resolvable patient ID.
    """
    missing_cols = [c for c in (GROUP_COLUMN, SAMPLE_ID_COLUMN) if c not in manifest.columns]
    if missing_cols:
        raise ValueError(f"Manifest is missing required column(s): {missing_cols}")

    barcodes = manifest[GROUP_COLUMN]
    sample_ids = manifest[SAMPLE_ID_COLUMN]
    needs_fallback = _is_blank(barcodes)

    bad_sample = needs_fallback & _is_blank(sample_ids)
    if bad_sample.any():
        rows = manifest.index[bad_sample].tolist()
        raise ValueError(
            f"Cannot derive patient ID: '{GROUP_COLUMN}' and '{SAMPLE_ID_COLUMN}' "
            f"are both missing or empty at manifest index {rows}"
        )

    prefixes = sample_ids.astype(str).str.strip().str[:PATIENT_ID_LENGTH]
    short = needs_fallback & (prefixes.str.len() < PATIENT_ID_LENGTH)
    if short.any():
        rows = manifest.index[short].tolist()
        raise ValueError(
            f"Cannot derive patient ID: '{SAMPLE_ID_COLUMN}' is shorter than "
            f"{PATIENT_ID_LENGTH} characters at manifest index {rows}"
        )

    cleaned = barcodes.astype(str).str.strip()
    return cleaned.where(~needs_fallback, prefixes).to_numpy()


def validate_patient_split(
    groups: np.ndarray,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
) -> None:
    """Raise ``ValueError`` if any patient appears in both partitions.

    Also rejects negative, out-of-range and duplicate indices, and missing or empty group IDs in either
    partition.
    """
    groups = np.asarray(groups, dtype=object)
    partitions = {
        "train": np.asarray(train_indices, dtype=int),
        "validation": np.asarray(validation_indices, dtype=int),
    }

    patients: dict[str, set] = {}
    for name, idx in partitions.items():
        if idx.size and idx.min() < 0:
            raise ValueError(
                f"{name} indices must be non-negative; got {idx[idx < 0].tolist()}"
            )
        if idx.size and idx.max() >= len(groups):
            raise ValueError(
                f"{name} indices are out of range for {len(groups)} groups; "
                f"got {idx[idx >= len(groups)].tolist()}"
            )
        if np.unique(idx).size != idx.size:
            dupes = np.unique(idx[pd.Series(idx).duplicated().to_numpy()])
            raise ValueError(f"{name} indices contain duplicates: {dupes.tolist()}")
        ids = pd.Series(groups[idx])
        if _is_blank(ids).any():
            raise ValueError(f"{name} partition contains missing or empty patient group IDs")
        patients[name] = set(ids)

    overlap = patients["train"] & patients["validation"]
    if overlap:
        shown = sorted(map(str, overlap))
        raise ValueError(
            f"Patient leakage: {len(overlap)} patient(s) appear in both train and "
            f"validation partitions: {shown[:5]}{' ...' if len(shown) > 5 else ''}"
        )
