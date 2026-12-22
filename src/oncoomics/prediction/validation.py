"""Input validation for prediction. Features are aligned by NAME and never filled in.

Missing values (NaN) inside a present feature are only counted: the model pipeline is
responsible for imputing them. A feature column that is absent is a whole-frame error.
"""
from __future__ import annotations

import csv
import io
import os
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd

from oncoomics.prediction.schemas import ValidationReport

DEFAULT_MAX_BYTES = 50 * 1024 * 1024
_MAX_LISTED = 10


def _short(items: list[str], n: int = _MAX_LISTED) -> str:
    shown = ", ".join(map(str, items[:n]))
    return shown + (f", ... (+{len(items) - n} more)" if len(items) > n else "")


def read_csv_safe(
    file_or_bytes: str | os.PathLike | bytes | bytearray | BinaryIO,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> pd.DataFrame:
    """Read a CSV into a DataFrame with a size cap. Only parses text; nothing is executed.

    Duplicate header names are preserved (pandas would otherwise rename them) so that
    :func:`validate_frame` can reject them. Raises ``ValueError`` with a clear message
    for oversized, empty or malformed input.
    """
    if isinstance(file_or_bytes, (bytes, bytearray)):
        raw = bytes(file_or_bytes)
        if len(raw) > max_bytes:
            raise ValueError(f"CSV is too large ({len(raw)} bytes); limit is {max_bytes} bytes")
    elif isinstance(file_or_bytes, (str, os.PathLike)):
        path = Path(file_or_bytes)
        try:
            size = path.stat().st_size
        except OSError as err:
            raise ValueError(f"Cannot read CSV file: {err}") from err
        if size > max_bytes:
            raise ValueError(f"CSV is too large ({size} bytes); limit is {max_bytes} bytes")
        raw = path.read_bytes()
    elif hasattr(file_or_bytes, "read"):
        raw = file_or_bytes.read(max_bytes + 1)
        if isinstance(raw, str):
            raw = raw.encode("utf-8")
        if len(raw) > max_bytes:
            raise ValueError(f"CSV is too large; limit is {max_bytes} bytes")
    else:
        raise ValueError(f"Unsupported input type for CSV: {type(file_or_bytes).__name__}")

    if not raw.strip():
        raise ValueError("CSV is empty")
    if b"\x00" in raw:
        raise ValueError("File is not a text CSV (contains NUL bytes)")
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        raise ValueError(f"CSV must be UTF-8 text: {err}") from err

    try:
        header = next(csv.reader(io.StringIO(text)))
        df = pd.read_csv(io.StringIO(text), engine="c", skipinitialspace=False)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, csv.Error, StopIteration) as err:
        raise ValueError(f"Invalid CSV: {err}") from err
    if len(header) == df.shape[1]:
        df.columns = header  # keep duplicate names visible to validation
    return df


def validate_frame(
    df: pd.DataFrame,
    features: list[str],
    sample_id_col: str | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Align ``df`` to ``features`` by column name and check values.

    Returns ``(clean_frame, report)``. ``clean_frame`` is indexed by sample id, has exactly
    ``features`` as columns (in that order), float64 values, and only accepted rows. Rows with
    non-numeric/infinite values or an empty id go to ``report.rejected_rows``. ``report.n_rows``
    is the number of submitted rows. Whole-frame problems (missing features, duplicate
    columns, duplicate sample ids, no rows) set ``ok=False`` and return an empty frame.
    """
    report = ValidationReport(ok=False, n_rows=int(len(df)))
    empty = pd.DataFrame(columns=list(features), dtype="float64")

    cols = [str(c) for c in df.columns]
    seen: set[str] = set()
    dups: list[str] = []
    for c in cols:
        if c in seen and c not in dups:
            dups.append(c)
        seen.add(c)
    if dups:
        report.duplicate_columns = dups
        report.errors.append(f"Duplicate column names are not allowed: {_short(dups)}")

    if sample_id_col is not None and sample_id_col not in seen:
        report.errors.append(f"sample_id_col {sample_id_col!r} is not a column in the input")

    if len(df) == 0:
        report.errors.append("Input has no rows")

    feature_set = set(features)
    missing = [f for f in features if f not in seen]
    unexpected = [c for c in dict.fromkeys(cols) if c not in feature_set and c != sample_id_col]
    report.missing_features = missing
    report.unexpected_features = unexpected
    if missing:
        report.errors.append(
            f"{len(missing)} required feature(s) missing (missing features are never filled in): "
            f"{_short(missing)}"
        )
    if unexpected:
        report.warnings.append(
            f"{len(unexpected)} unexpected column(s) ignored: {_short(unexpected)}"
        )
    if report.errors:
        return empty, report

    df = df.copy()
    df.columns = cols

    # Sample ids
    if sample_id_col is not None:
        raw_ids = df[sample_id_col]
    elif not isinstance(df.index, pd.RangeIndex):
        raw_ids = pd.Series(df.index, index=df.index)
    else:
        raw_ids = None
    n = len(df)
    ids: list[str] = []
    empty_id_rows: set[int] = set()
    for i in range(n):
        v = None if raw_ids is None else raw_ids.iloc[i]
        if raw_ids is None:
            ids.append(f"row_{i}")
        elif v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "":
            ids.append(f"row_{i}")
            empty_id_rows.add(i)
        else:
            ids.append(str(v).strip())
    real_ids = [s for i, s in enumerate(ids) if i not in empty_id_rows]
    dup_ids = sorted({s for s in real_ids if real_ids.count(s) > 1}) if len(set(real_ids)) != len(real_ids) else []
    if dup_ids:
        report.errors.append(f"Duplicate sample ids: {_short(dup_ids)}")
        return empty, report
    # generated ids must not collide with real ids
    id_set = set(real_ids)
    for i in sorted(empty_id_rows):
        if ids[i] in id_set:
            report.errors.append(f"Empty sample id at row {i} collides with an existing id {ids[i]!r}")
            return empty, report

    # Values
    feat = df[list(features)]
    bad_cols: dict[str, int] = {}
    row_reasons: dict[int, list[str]] = {i: [] for i in range(n)}
    # Numeric columns are converted in one block; only non-numeric columns go through
    # the per-column coercion path. This keeps ~20k-gene inputs fast.
    numeric_mask = np.array([pd.api.types.is_numeric_dtype(feat.dtypes.iloc[j]) and not pd.api.types.is_bool_dtype(feat.dtypes.iloc[j])
                             for j in range(len(features))], dtype=bool)
    values = np.empty((n, len(features)), dtype="float64")
    was_value = np.ones((n, len(features)), dtype=bool)
    if numeric_mask.any():
        block = feat.iloc[:, np.flatnonzero(numeric_mask)]
        values[:, numeric_mask] = block.to_numpy(dtype="float64", na_value=np.nan)
        was_value[:, numeric_mask] = block.notna().to_numpy()
    for j in np.flatnonzero(~numeric_mask):
        col = feat.iloc[:, j]
        if col.dtype == object or str(col.dtype).startswith(("string", "category")):
            col = col.map(lambda x: np.nan if isinstance(x, str) and x.strip() == "" else x)
        values[:, j] = pd.to_numeric(col, errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
        was_value[:, j] = col.notna().to_numpy()
    bad = (was_value & np.isnan(values)) | np.isinf(values)
    for j in np.flatnonzero(bad.any(axis=0)):
        name = features[j]
        bad_cols[name] = int(bad[:, j].sum())
        for i in np.flatnonzero(bad[:, j]):
            row_reasons[int(i)].append(name)
    numeric = pd.DataFrame(values, index=feat.index, columns=list(features))
    report.non_numeric_columns = list(bad_cols)
    if bad_cols:
        report.errors.append(
            f"Non-numeric or infinite values in {len(bad_cols)} column(s): {_short(list(bad_cols))}"
        )

    keep = np.ones(n, dtype=bool)
    for i in range(n):
        reasons = []
        if i in empty_id_rows:
            reasons.append("empty sample id")
        if row_reasons[i]:
            reasons.append(f"non-numeric or infinite value in: {_short(row_reasons[i], 5)}")
        if reasons:
            keep[i] = False
            report.rejected_rows[ids[i]] = "; ".join(reasons)

    numeric.index = pd.Index(ids, name="sample_id")
    clean = numeric.loc[keep, list(features)]
    if len(clean) == 0:
        report.errors.append("No valid rows remain after validation")
        report.n_missing_values = 0
        return clean, report
    report.n_missing_values = int(clean.isna().sum().sum())
    if report.n_missing_values:
        report.warnings.append(
            f"{report.n_missing_values} missing value(s) in accepted rows; the model pipeline imputes them"
        )
    if report.rejected_rows:
        report.warnings.append(f"{len(report.rejected_rows)} row(s) rejected")
    # Row-level bad values are reported per row; the frame-level error from above only
    # blocks prediction when nothing usable remains.
    report.errors = [e for e in report.errors if not e.startswith("Non-numeric")]
    if bad_cols:
        report.warnings.append(
            f"Non-numeric or infinite values found in column(s): {_short(list(bad_cols))}"
        )
    report.ok = True
    return clean, report
