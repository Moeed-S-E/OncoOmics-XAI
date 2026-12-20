"""Phase 01 permutation test for the RNA-only tissue classifier.

Two nulls, both repeating variance filter, SelectKBest and model fitting inside
every permutation, with the same donor-grouped, seeded CV as the observed run:

* ``donor_structured``: the existing ``permute_labels_patient_aware`` scheme.
  Valid under restricted exchangeability, but about half of the 16 paired
  normals keep their true label, so the null AUC is not centred on 0.5.
* ``global``: ``permute_labels_global``. Breaks the feature-label link
  completely (chance-level null). CV stays donor-grouped.

Writes ``reports/tissue/audit/permutation_phase01.json`` and a CSV of null AUCs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from xgboost import XGBClassifier

from oncoomics.core import paths
from oncoomics.evaluation.permutation_tests import permute_labels_global, permute_labels_patient_aware
from oncoomics.pipelines.tissue.models.params import xgboost_params
from oncoomics.pipelines.tissue.settings import K_RNA, N_SPLITS, RANDOM_STATE, VARIANCE_THRESHOLD
from oncoomics.pipelines.tissue.splits import build_patient_groups, validate_patient_split

N_PERM = 200
OUT_DIR = Path("reports/tissue/audit")


def oof_auc(X: np.ndarray, y: np.ndarray, groups: np.ndarray, seed: int = RANDOM_STATE) -> float:
    """Fold-isolated OOF ROC-AUC (variance filter, SelectKBest, XGBoost per fold)."""
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    oof = np.zeros(len(y))
    for tr, va in cv.split(X, y, groups):
        validate_patient_split(groups, tr, va)
        vt = VarianceThreshold(VARIANCE_THRESHOLD)
        A, B = vt.fit_transform(X[tr]), vt.transform(X[va])
        skb = SelectKBest(f_classif, k=min(K_RNA, A.shape[1]))
        A, B = skb.fit_transform(A, y[tr]), skb.transform(B)
        n_pos, n_neg = int((y[tr] == 1).sum()), int((y[tr] == 0).sum())
        m = XGBClassifier(**xgboost_params(), scale_pos_weight=n_neg / max(n_pos, 1))
        m.fit(A, y[tr])
        oof[va] = m.predict_proba(B)[:, 1]
    return float(roc_auc_score(y, oof))


def main() -> None:  # pragma: no cover - needs raw data
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_parquet(paths.TISSUE_SAMPLE_MANIFEST, columns=["sampleID", "bcr_patient_barcode", "label"])
    groups = build_patient_groups(manifest)
    y = manifest["label"].to_numpy(dtype=int)
    X = pd.read_parquet(paths.TISSUE_RNA_MATRIX).loc[manifest["sampleID"]].to_numpy(dtype=np.float32)

    obs = oof_auc(X, y, groups)
    print("observed", obs, flush=True)
    out: dict = {"observed_oof_roc_auc": obs, "model": "XGBoost RNA_only", "n_permutations": N_PERM,
                 "cv": {"n_splits": N_SPLITS, "shuffle": True, "random_state": RANDOM_STATE}}
    null_rows = []
    for name, fn in (("donor_structured", lambda r: permute_labels_patient_aware(y, groups, r)),
                     ("global", lambda r: permute_labels_global(y, r))):
        rng = np.random.default_rng(RANDOM_STATE)
        aucs = []
        for i in range(N_PERM):
            yp = fn(rng)
            aucs.append(oof_auc(X, yp, groups))
            null_rows.append({"scheme": name, "perm": i, "null_roc_auc": aucs[-1]})
        a = np.asarray(aucs)
        out[name] = {
            "null_mean": float(a.mean()), "null_sd": float(a.std(ddof=1)), "null_max": float(a.max()),
            "n_null_ge_observed": int((a >= obs).sum()),
            "empirical_p": float((1 + (a >= obs).sum()) / (1 + len(a))),
            "min_possible_p": float(1 / (1 + len(a))),
        }
        print(name, out[name], flush=True)
    pd.DataFrame(null_rows).to_csv(OUT_DIR / "permutation_null_phase01.csv", index=False)
    (OUT_DIR / "permutation_phase01.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
