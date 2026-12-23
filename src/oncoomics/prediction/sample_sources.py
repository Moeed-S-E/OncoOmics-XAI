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
from dataclasses import dataclass, field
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
    """Resolve a source file. Honours ONCOOMICS_DATA_DIR and a previously downloaded copy; never downloads."""
    from oncoomics.data.remote import locate

    path = Path(p)
    path = path if path.is_absolute() else (base_dir or REPO_ROOT) / path
    return locate(path, base_dir or REPO_ROOT) or path


def _manifest_path(rel: str, base_dir: Path | None) -> Path:
    """Manifest to read: the original research manifest when present, else its privacy-minimised deployment copy."""
    from oncoomics.data.remote import deployment_manifest_for, locate

    original = _path(rel, base_dir)
    if original.exists():
        return original
    alt = deployment_manifest_for(Path(rel).as_posix())
    if alt:
        found = locate(_full(alt, base_dir), base_dir or REPO_ROOT)
        if found:
            return found
    return original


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


class SampleDataUnavailable(FileNotFoundError):
    """A sample data file is not present. Raised before any Parquet reader is opened, so the message is ours."""


def _require_file(path: Path) -> Path:
    if not Path(path).is_file():
        raise SampleDataUnavailable(f"sample data file is not present in this deployment: {Path(path).name}")
    return path


def _read_ids(file: Path, wanted: str | None) -> list[str]:
    pf = pq.ParquetFile(_require_file(file))
    names = pf.schema_arrow.names
    pmeta = pf.schema_arrow.pandas_metadata or {}
    col = _id_col(names, pmeta.get("index_columns", []), wanted)
    if col is None:
        raise ValueError(f"No sample id column found in {file.name}")
    return [str(x) for x in pf.read(columns=[col]).column(col).to_pylist()]


def _read_rows(file: Path, ids: list[str], columns: list[str] | None, wanted: str | None) -> pd.DataFrame:
    pf = pq.ParquetFile(_require_file(file))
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
    pf = pq.ParquetFile(_require_file(_manifest_path(mf, base_dir)))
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
    sources = [_find_source(entry, dataset)] if dataset else [
        src for src in (_get(entry, "sample_sources") or [])
        if not _gaps(src, base_dir)   # skip cohorts whose files are absent
    ]
    if not sources and _get(entry, "sample_sources"):
        raise FileNotFoundError("None of this model's sample data files are present: "
                                + ", ".join(Path(f).name for src in _get(entry, "sample_sources") for f in _gaps(src, base_dir)))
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


# Availability ---------------------------------------------------------------------------------------

AVAILABLE, DOWNLOADABLE, UNAVAILABLE = "available", "downloadable", "unavailable"


@dataclass
class SampleAvailability:
    """Existing-sample status for one model. Judged per source (cohort) so one missing file does not hide the rest."""
    status: str                       # AVAILABLE (some source usable now) | DOWNLOADABLE | UNAVAILABLE
    reason: str                       # plain-language explanation for the UI
    missing: list[str] = field(default_factory=list)          # repo-relative files not present locally
    download_bytes: int | None = None
    available_datasets: list[str] = field(default_factory=list)
    missing_datasets: list[str] = field(default_factory=list)
    download_verified: bool = False                              # True only when the release assets were probed and exist
    probe_failures: list[str] = field(default_factory=list)      # "file: reason" for each asset that failed the probe


def _matrix_of(src: dict) -> str | None:
    return _src_value(src, "matrix_file", "path", "file")


def _full(rel: str, base_dir: Path | None) -> Path:
    raw = Path(rel)
    return raw if raw.is_absolute() else (base_dir or REPO_ROOT) / raw


def _gaps(src: dict, base_dir: Path | None) -> list[str]:
    """Repo-relative files this source still needs. A manifest is satisfied by the original or its deployment copy;
    when neither exists the deployment copy is the one to fetch (the original is never published)."""
    from oncoomics.data.remote import deployment_manifest_for, locate

    gaps = []
    matrix = _matrix_of(src)
    root = base_dir or REPO_ROOT
    if matrix and not locate(_full(matrix, base_dir), root):
        gaps.append(matrix)
    manifest = _src_value(src, "manifest_file", "manifest")
    if manifest:
        alt = deployment_manifest_for(Path(manifest).as_posix())
        have = locate(_full(manifest, base_dir), root) or (alt and locate(_full(alt, base_dir), root))
        if not have:
            gaps.append(alt or manifest)
    return gaps


def check_availability(entry: Any, base_dir: Path | None = None, verify_remote: bool = False) -> SampleAvailability:
    """Can existing-sample mode run for this model right now?

    Reads no data. With ``verify_remote=False`` it touches no network and a missing file with a manifest entry is
    reported as DOWNLOADABLE *by configuration only*. With ``verify_remote=True`` each such asset is probed (one byte,
    size compared to the manifest); a source counts as downloadable only if every asset it needs exists.
    """
    from oncoomics.data.remote import locate, probe_cached, remote_item

    sources = _get(entry, "sample_sources") or []
    if not sources:
        return SampleAvailability(UNAVAILABLE, "No repository samples are configured for this model.")
    present, absent, missing, size, downloadable, failures = [], [], [], 0, False, []
    for src in sources:
        name = str(src.get("dataset") or "dataset")
        gaps = _gaps(src, base_dir)
        if not gaps:
            present.append(name)
            continue
        absent.append(name)
        missing.extend(f for f in gaps if f not in missing)
        items = [remote_item(_full(f, base_dir), base_dir or REPO_ROOT) for f in gaps]
        if not all(items):
            continue
        if verify_remote:
            probes = [(f, probe_cached(i)) for f, i in zip(gaps, items)]
            bad = [f"{Path(f).name}: {r.detail}" for f, r in probes if not r.ok]
            if bad:
                failures.extend(b for b in bad if b not in failures)
                continue
        downloadable = True
        size += sum(int(i.get("bytes") or 0) for i in items)
    if present:
        note = "" if not absent else f" Not available here: {', '.join(absent)}."
        return SampleAvailability(AVAILABLE, "Sample data found." + note, missing, None, present, absent)
    if downloadable:
        how = "verified as published" if verify_remote else "configured but not yet verified"
        return SampleAvailability(
            DOWNLOADABLE,
            f"The sample data is not stored in this deployment. It can be downloaded once from the project's GitHub "
            f"release ({how}; checksum verified after download).", missing, size or None, [], absent,
            download_verified=verify_remote, probe_failures=failures)
    if failures:
        return SampleAvailability(
            UNAVAILABLE,
            "The research data behind this option is not part of this deployment. A download is configured, but the "
            f"release is not available ({'; '.join(failures)}), so nothing can be downloaded. Set ONCOOMICS_DATA_DIR "
            "to a folder that holds the data, or use CSV upload.", missing, None, [], absent, probe_failures=failures)
    return SampleAvailability(
        UNAVAILABLE,
        "The research data behind this option is not part of this deployment and no download source is configured "
        f"for it ({', '.join(Path(m).name for m in missing)}). Set ONCOOMICS_DATA_DIR to a folder that holds the "
        "data, or use CSV upload.", missing, None, [], absent)


def fetch_missing(entry: Any, base_dir: Path | None = None, verify_remote: bool = True) -> None:
    """Download the missing sample files of every source whose release assets exist. Raises FileNotFoundError on failure.

    Sources whose assets fail the probe are skipped (they would only fail), so a half-published release never
    downloads part of a source. Nothing is downloaded unless this function is called, which the page does only on
    the user's click.
    """
    from oncoomics.data.remote import download, probe_cached, remote_item

    root = base_dir or REPO_ROOT
    for src in _get(entry, "sample_sources") or []:
        gaps = _gaps(src, base_dir)
        items = [remote_item(_full(f, base_dir), root) for f in gaps]
        if not gaps or not all(items):
            continue
        if verify_remote and not all(probe_cached(i).ok for i in items):
            continue
        for rel in gaps:
            download(_full(rel, base_dir), root)
