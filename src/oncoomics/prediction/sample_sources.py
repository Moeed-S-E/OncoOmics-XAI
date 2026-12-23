"""Existing-sample source for the Prediction Lab (reads real interim parquet files).

Each ``entry.sample_sources`` item is a dict. Recognised keys (first match wins):
  dataset                       display name
  matrix_file | path | file     parquet of samples x features (sample id is the index / ``id_column``)
  manifest_file | manifest      optional parquet of sample metadata (label, etc.)
  id_column                     sample id column in matrix/manifest (default: pandas index, else 'sampleID'/'sample_id')
  label_column                  label column in the manifest (default 'label')
  label_map                     optional {"0": "...", "1": "..."}; falls back to entry.class_labels
Relative paths resolve against the repository root. Only the requested feature columns are read, one row
group at a time, and rows are filtered right after reading, so peak memory stays bounded.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from oncoomics.prediction.inference import REPO_ROOT, _get, load_training_sample_ids

_ID_FALLBACKS = ("sampleID", "sample_id", "gsm")


def _src_value(src: dict, *keys: str, default: Any = None) -> Any:
    for k in keys:
        if src.get(k) is not None:
            return src[k]
    return default


def _path(p: str, base_dir: Path | None) -> Path:
    from oncoomics.data.remote import ensure_local

    path = Path(p)
    return ensure_local(path if path.is_absolute() else (base_dir or REPO_ROOT) / path)


def _id_col(schema_names: list[str], pandas_index: list, wanted: str | None) -> str | None:
    if wanted and wanted in schema_names:
        return wanted
    for c in pandas_index:
        if isinstance(c, str) and c in schema_names:
            return c
    for c in _ID_FALLBACKS:
        if c in schema_names:
            return c
    return None


def _read_ids(file: Path, wanted: str | None) -> list[str]:
    pf = pq.ParquetFile(file)
    names = pf.schema_arrow.names
    pmeta = pf.schema_arrow.pandas_metadata or {}
    col = _id_col(names, pmeta.get("index_columns", []), wanted)
    if col is None:
        raise ValueError(f"No sample id column found in {file.name}")
    return [str(x) for x in pf.read(columns=[col]).column(col).to_pylist()]


def _read_rows(file: Path, ids: list[str], columns: list[str] | None, wanted: str | None) -> pd.DataFrame:
    pf = pq.ParquetFile(file)
    names = pf.schema_arrow.names
    pmeta = pf.schema_arrow.pandas_metadata or {}
    col = _id_col(names, pmeta.get("index_columns", []), wanted)
    if col is None:
        raise ValueError(f"No sample id column found in {file.name}")
    if columns is None:
        feature_cols = [c for c in names if c != col and not c.startswith("__index_level")]
    else:
        feature_cols = [c for c in columns if c in names and c != col]
    wanted_ids = set(ids)
    parts = []
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=[col] + feature_cols).to_pandas()
        if col not in t.columns:
            t = t.reset_index()
        t[col] = t[col].astype(str)
        parts.append(t[t[col].isin(wanted_ids)])
    out = pd.concat(parts) if parts else pd.DataFrame(columns=[col] + feature_cols)
    return out.drop_duplicates(col).set_index(col).rename_axis("sample_id")


def _find_source(entry: Any, dataset: str | None) -> dict:
    sources = _get(entry, "sample_sources") or []
    if not sources:
        raise ValueError(f"Model '{_get(entry, 'model_id')}' has no sample sources for existing-sample mode")
    if dataset is None:
        return sources[0]
    for s in sources:
        if s.get("dataset") == dataset:
            return s
    raise ValueError(f"Unknown dataset '{dataset}' for model '{_get(entry, 'model_id')}'")


def _labels(entry: Any, src: dict, base_dir: Path | None) -> pd.Series:
    """Display-only labels indexed by sample id (empty series if the source has none)."""
    empty = pd.Series(dtype=object, name="label")
    mf = _src_value(src, "manifest_file", "manifest")
    if not mf:
        return empty
    pf = pq.ParquetFile(_path(mf, base_dir))
    names = pf.schema_arrow.names
    pmeta = pf.schema_arrow.pandas_metadata or {}
    idc = _id_col(names, pmeta.get("index_columns", []), src.get("id_column"))
    lab = _src_value(src, "label_column", default="label")
    if idc is None or lab not in names:
        return empty
    m = pf.read(columns=[idc, lab] if idc != lab else [idc]).to_pandas()
    if idc not in m.columns:
        m = m.reset_index()
    m[idc] = m[idc].astype(str)
    m = m.drop_duplicates(idc).set_index(idc)
    lmap = {str(k): v for k, v in (src.get("label_map") or _get(entry, "class_labels") or {}).items()}

    def conv(v: Any) -> Any:
        if pd.isna(v):
            return None
        try:
            key = str(int(v))
        except (TypeError, ValueError):
            key = str(v)
        return lmap.get(key, v)

    return m[lab].map(conv).rename("label")


def _training(entry: Any, models_dir: Path | None) -> set[str] | None:
    if models_dir is None:
        return load_training_sample_ids(entry)
    from oncoomics.prediction.registry import model_dir

    return load_training_sample_ids(entry, model_dir(entry, models_dir))


def list_samples(entry: Any, dataset: str | None = None, base_dir: Path | None = None,
                 models_dir: Path | None = None) -> pd.DataFrame:
    """Samples for existing-sample mode: sample_id, label (display only), dataset, in_training_data."""
    training = _training(entry, models_dir)
    sources = [_find_source(entry, dataset)] if dataset else (_get(entry, "sample_sources") or [])
    frames = []
    for src in sources:
        ids = _read_ids(_path(_src_value(src, "matrix_file", "path", "file"), base_dir), src.get("id_column"))
        lab = _labels(entry, src, base_dir)
        frames.append(pd.DataFrame({
            "sample_id": ids,
            "label": [lab.get(s) for s in ids],
            "dataset": src.get("dataset") or _get(entry, "training_dataset"),
            "in_training_data": [(s in training) if training is not None else None for s in ids],
        }))
    if not frames:
        return pd.DataFrame(columns=["sample_id", "label", "dataset", "in_training_data"])
    return pd.concat(frames, ignore_index=True)


def _entry_features(entry: Any, base_dir: Path | None) -> list[str] | None:
    ff = (_get(entry, "feature_schema") or {}).get("features_file")
    if not ff:
        return None
    bases = ([base_dir] if base_dir else []) + [REPO_ROOT, REPO_ROOT / "models"]
    for b in bases:
        p = Path(ff) if Path(ff).is_absolute() else Path(b) / ff
        if p.is_file():
            data = json.loads(p.read_text())
            return list(data["features"] if isinstance(data, dict) else data)
    return None


def load_sample_frame(
    entry: Any,
    sample_ids: list[str],
    dataset: str | None = None,
    base_dir: Path | None = None,
    features: list[str] | None = None,
    models_dir: Path | None = None,
) -> pd.DataFrame:
    """Feature rows for ``sample_ids`` (index = sample id, order preserved, only required features read).

    Display metadata (label, dataset, in_training_data) is in ``frame.attrs['sample_info']`` and is never a
    feature column, so labels cannot reach the model.
    """
    src = _find_source(entry, dataset)
    if features is None:
        features = _entry_features(entry, base_dir)
    ids = [str(s) for s in sample_ids]
    df = _read_rows(_path(_src_value(src, "matrix_file", "path", "file"), base_dir), ids, features, src.get("id_column"))
    missing = [s for s in ids if s not in df.index]
    if missing:
        raise KeyError(f"Samples not found in {src.get('dataset')}: {missing[:5]}")
    df = df.loc[ids]
    if features is not None:
        df = df.reindex(columns=features)
    training = _training(entry, models_dir)
    lab = _labels(entry, src, base_dir)
    info = pd.DataFrame(
        {
            "label": [lab.get(s) for s in df.index],
            "dataset": src.get("dataset") or _get(entry, "training_dataset"),
            "in_training_data": [(s in training) if training is not None else None for s in df.index],
        },
        index=df.index,
    )
    df.attrs["sample_info"] = info
    return df
