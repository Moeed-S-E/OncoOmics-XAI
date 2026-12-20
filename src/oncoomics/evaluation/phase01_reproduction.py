"""Phase 01 re-run of the tissue tabular benchmark with saved OOF predictions.

Purpose: the published tabular benchmark stored only summary metrics, so
donor-level confidence intervals, fusion-vs-single-modality comparisons and
seed stability could not be computed from artifacts. This script repeats the
same fold-isolated protocol (same helper logic, same config) for several CV
seeds and saves every out-of-fold probability.

Memory: the methylation matrix is loaded once as a float32 NumPy array in
column chunks (about 0.6 GB for 297 x 485,577). No transposed pandas copies.

Outputs (``reports/tissue/audit/``):
  oof_predictions_phase01.csv, selected_features_phase01.json
Seed 42 uses the original split seed, so it can be compared with
``reports/tabular_benchmark_summary.csv``. Other seeds are new splits.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from oncoomics.core import paths
from oncoomics.pipelines.tissue.models.params import random_forest_params, xgboost_params
from oncoomics.pipelines.tissue.settings import (
    K_METH,
    K_RNA,
    METH_MAX_MISSING,
    METH_THRIFT_LIMIT,
    N_SPLITS,
    VARIANCE_THRESHOLD,
)
from oncoomics.pipelines.tissue.splits import build_patient_groups, validate_patient_split

SEEDS = [42, 43, 44]
OUT_DIR = Path("reports/tissue/audit")


def load_meth_float32(path: Path, chunk: int = 20000) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Return (samples x probes float32, probe names, sample IDs)."""
    pf = pq.ParquetFile(path, thrift_string_size_limit=METH_THRIFT_LIMIT)
    names = pf.schema_arrow.names
    probes = [c for c in names if c != "sampleID"]
    sample_ids = pf.read(columns=["sampleID"]).column(0).to_pylist()
    arr = np.empty((pf.metadata.num_rows, len(probes)), dtype=np.float32)
    for start in range(0, len(probes), chunk):
        cols = probes[start : start + chunk]
        arr[:, start : start + len(cols)] = pf.read(columns=cols).to_pandas().to_numpy(dtype=np.float32)
    return arr, probes, np.asarray(sample_ids)


def select_rna(Xtr, ytr, Xva, genes):
    vt = VarianceThreshold(VARIANCE_THRESHOLD)
    a, b = vt.fit_transform(Xtr), vt.transform(Xva)
    skb = SelectKBest(f_classif, k=min(K_RNA, a.shape[1]))
    a, b = skb.fit_transform(a, ytr), skb.transform(b)
    return a, b, genes[vt.get_support(indices=True)][skb.get_support(indices=True)].tolist()


def select_meth(M, tr, va, ytr, probes):
    train = M[tr]
    keep = np.isnan(train).mean(axis=0) <= METH_MAX_MISSING
    Xtr = train[:, keep]
    Xva = M[va][:, keep]
    del train
    imp = SimpleImputer(strategy="median")
    Xtr = imp.fit_transform(Xtr)
    Xva = imp.transform(Xva)
    vt = VarianceThreshold(VARIANCE_THRESHOLD)
    Xtr, Xva = vt.fit_transform(Xtr), vt.transform(Xva)
    skb = SelectKBest(f_classif, k=min(K_METH, Xtr.shape[1]))
    Xtr, Xva = skb.fit_transform(Xtr, ytr), skb.transform(Xva)
    names = probes[keep][vt.get_support(indices=True)][skb.get_support(indices=True)].tolist()
    return Xtr, Xva, names


def fit_predict(model_name, Xtr, ytr, Xva):
    n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
    if model_name == "RandomForest":
        m = RandomForestClassifier(**random_forest_params())
    elif model_name == "XGBoost":
        m = XGBClassifier(**xgboost_params(), scale_pos_weight=n_neg / n_pos)
    else:
        sc = StandardScaler().fit(Xtr)  # per feature, so each modality is scaled independently
        Xtr, Xva = sc.transform(Xtr), sc.transform(Xva)
        m = LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=42)  # type: ignore
    m.fit(Xtr, ytr)
    return m.predict_proba(Xva)[:, 1]


def main() -> None:  # pragma: no cover - needs raw data
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(paths.TISSUE_SAMPLE_MANIFEST, columns=["sampleID", "bcr_patient_barcode", "label"])
    sample_ids = manifest["sampleID"].to_numpy()
    groups = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=int)

    rna_df = pd.read_parquet(paths.TISSUE_RNA_MATRIX)
    assert rna_df.index.tolist() == sample_ids.tolist(), "RNA order != manifest order"
    genes = rna_df.columns.to_numpy()
    X_rna = rna_df.to_numpy(dtype=np.float32)
    del rna_df

    M, probes, meth_ids = load_meth_float32(Path(paths.TISSUE_METHYLATION_MATRIX))
    assert list(meth_ids) == sample_ids.tolist(), "Methylation order != manifest order"
    probes = np.asarray(probes)
    print(f"loaded RNA {X_rna.shape}, methylation {M.shape}, {M.nbytes / 1e9:.2f} GB", flush=True)

    rows, feats = [], {}
    for seed in SEEDS:
        cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(cv.split(X_rna, y, groups), start=1):
            t0 = time.time()
            validate_patient_split(groups, tr, va)
            ytr = y[tr]
            Rtr, Rva, g = select_rna(X_rna[tr], ytr, X_rna[va], genes)
            Mtr, Mva, p = select_meth(M, tr, va, ytr, probes)
            feats.setdefault(str(seed), {})[str(fold)] = {"rna": g, "meth": p}
            mods = {
                "RNA_only": (Rtr, Rva),
                "Meth_only": (Mtr, Mva),
                "Multiomic_Fusion": (np.hstack([Rtr, Mtr]), np.hstack([Rva, Mva])),
            }
            for mod, (A, B) in mods.items():
                for model in ("RandomForest", "XGBoost", "LogisticRegression"):
                    pr = fit_predict(model, A, ytr, B)
                    for i, p_ in zip(va, pr):
                        rows.append(
                            {
                                "seed": seed, "fold": fold, "modality": mod, "model": model,
                                "sampleID": sample_ids[i], "donor": groups[i], "label": int(y[i]),
                                "prob": float(p_),
                            }
                        )
            print(f"seed {seed} fold {fold} done in {time.time() - t0:.0f}s", flush=True)
            del Rtr, Rva, Mtr, Mva, mods
            gc.collect()
        pd.DataFrame(rows).to_csv(OUT_DIR / "oof_predictions_phase01.csv", index=False)
        (OUT_DIR / "selected_features_phase01.json").write_text(json.dumps(feats))
        print(f"seed {seed} saved", flush=True)


if __name__ == "__main__":
    main()
