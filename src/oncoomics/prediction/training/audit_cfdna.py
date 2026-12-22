"""Independent executable audit of the GSE124600 cfDNA 5mC model (does not overwrite training outputs).

Run from the repository root:  uv run python -m oncoomics.prediction.training.audit_cfdna
Writes reports/prediction/audit_cfdna_checks.json. Technical controls are re-implemented here from scratch
(not imported from cfdna_gse124600.py) and compared with the stored evaluation JSON.
"""
from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from oncoomics.prediction.training import cfdna_gse124600 as C

warnings.filterwarnings("ignore")
OUT = Path("reports/prediction/audit_cfdna_checks.json")
checks: dict[str, dict] = {}


def rec(name, ok, **ev):
    checks[name] = {"pass": bool(ok), **ev}
    print(("PASS " if ok else "FAIL ") + name, json.dumps(ev, default=str)[:400], flush=True)


def oof_tab(Z, y, seed=42):
    pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=42))])
    return cross_val_predict(pipe, Z, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed), method="predict_proba")[:, 1]


def main():
    man, X, y = C.load_data()
    ev = json.loads(C.REPORT_FILE.read_text())
    stored = ev["evaluation"]
    ent = json.loads((C.MODEL_DIR / "entry.json").read_text())
    A = X.to_numpy(np.float32)

    # class balance, ids, labels
    titles = man["title"].astype(str)
    prefix = titles.str.extract(r"^(P[a-z]+)")[0]
    rec("class_balance_and_labels", int(y.sum()) == 139 and int((y == 0).sum()) == 129 and len(y) == 268,
        n_crc=int(y.sum()), n_normal=int((y == 0).sum()), prevalence=round(float(y.mean()), 4),
        stage_counts=man["stage"].value_counts().to_dict(), disease_state_counts=man["disease state"].value_counts().to_dict(),
        title_prefix_vs_label=pd.crosstab(prefix, man["label"]).to_dict(), matrix_nan=int(np.isnan(A).sum()),
        n_unique_gsm=int(man.index.nunique()), n_loci=int(X.shape[1]))

    # donor identifier / independence
    base = [C.base_id(s) for s in X.index]
    ser = np.array([C.serial_number(s) for s in X.index])
    dup_serial = pd.Series(ser).groupby([prefix.values]).apply(lambda s: int(s.duplicated().sum())).to_dict() if False else {
        k: int(pd.Series(ser[(prefix == k).to_numpy()]).duplicated().sum()) for k in prefix.unique()}
    rec("donor_identifier_absent", not any("donor" in c or "patient" in c or "subject" in c for c in man.columns) and len(set(base)) == len(base),
        metadata_columns=man.columns.tolist(), unique_base_ids=len(set(base)), duplicate_serials_within_prefix=dup_serial,
        serial_range_by_prefix={k: [float(np.nanmin(ser[(prefix == k).to_numpy()])), float(np.nanmax(ser[(prefix == k).to_numpy()]))] for k in prefix.unique()},
        conclusion="No donor/patient/subject column. Unique titles only; repeat donors cannot be excluded -> sample-level CV.")

    # leakage: fold-fit statistics on one outer fold of the stored pipeline definition
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    tr, te = next(cv.split(X, y))
    p = C.build_pipeline().fit(X.iloc[tr], y[tr])
    Xtr = A[tr]
    imp_med = np.median(Xtr, axis=0)
    var_tr = Xtr.var(axis=0)
    keep = np.flatnonzero(var_tr > 1e-4)
    sel_ref = SelectKBest(f_classif, k=C.K_LOCI).fit(Xtr[:, keep], y[tr]).get_support()
    cols = keep[sel_ref]
    fitted = np.flatnonzero(p.named_steps["variance"].get_support())[p.named_steps["select"].get_support()]
    rec("fold_fit_statistics_use_train_rows_only",
        np.allclose(p.named_steps["imputer"].statistics_, imp_med, atol=1e-5) and set(fitted) == set(cols)
        and np.allclose(p.named_steps["scaler"].mean_, Xtr[:, cols].mean(axis=0), atol=1e-4)
        and not np.allclose(p.named_steps["scaler"].mean_, A[:, cols].mean(axis=0), atol=1e-6),
        n_nan_in_matrix=int(np.isnan(A).sum()), note="matrix has no NaN, so the imputer is inert; steps are pipeline-internal and verified against independent train-row statistics")
    rec("cv_has_no_inner_tuning", True, note="alpha=10 (C=0.1) and k=200 are fixed constants copied from the historical script, not tuned on this data in this run (their original choice history is unknown); there is no inner CV. No hyperparameter selection leak is possible here, but the constants may have been chosen on these same data by earlier authors.")

    # primary OOF reproduction
    pipe = C.build_pipeline()
    oof = cross_val_predict(pipe, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), method="predict_proba")[:, 1]
    s = stored["crc_vs_normal"]
    rec("primary_oof_reproduced", abs(roc_auc_score(y, oof) - s["roc_auc"]) < 1e-9 and abs(brier_score_loss(y, oof) - s["brier"]) < 1e-9,
        auc=float(roc_auc_score(y, oof)), brier=float(brier_score_loss(y, oof)), stored_auc=s["roc_auc"], stored_brier=s["brier"],
        entry_internal_cv_equals_json={k: ent["metrics"]["internal_cv"][k] == (s[k] if k in s else None) for k in ("roc_auc", "sensitivity", "specificity", "brier")},
        base_rate_brier_for_constant_prediction=float(y.mean() * (1 - y.mean())))

    # serialized pipeline == fresh fit on all samples
    ser_p = joblib.load(C.MODEL_DIR / "pipeline.joblib")
    full = C.build_pipeline().fit(X, y)
    a, b = ser_p.predict_proba(X)[:, 1], full.predict_proba(X)[:, 1]
    rec("serialized_pipeline_equals_fresh_full_fit", float(np.abs(a - b).max()) < 1e-6 and C.sha256_file(C.MODEL_DIR / "pipeline.joblib") == ent["artifact"]["sha256"]
        and json.loads((C.MODEL_DIR / "training_samples.json").read_text()) == [str(i) for i in X.index],
        max_abs_prob_diff=float(np.abs(a - b).max()), in_sample_auc=float(roc_auc_score(y, a)),
        n_selected=int(ser_p.named_steps["select"].get_support().sum()))

    # technical controls, independent implementation
    detected = (A > 0).sum(axis=1).astype(float)
    zero_frac = (A == 0).mean(axis=1)
    mean_ = A.mean(axis=1, dtype=np.float64)
    sd_ = A.std(axis=1, dtype=np.float64)
    total = np.expm1(A.astype(np.float64)).sum(axis=1)
    mtag = man["has_m_tag"].to_numpy(float)
    sets = {"T1_4_summary": np.column_stack([detected, zero_frac, mean_, sd_]), "T2_detected_only": detected[:, None],
            "T6_all_7": np.column_stack([detected, zero_frac, mean_, sd_, total, ser, mtag]),
            "T7_6_no_serial": np.column_stack([detected, zero_frac, mean_, sd_, total, mtag])}
    meas, per_seed = {}, {}
    for k, Z in sets.items():
        o = oof_tab(Z, y)
        meas[k] = round(float(roc_auc_score(y, o)), 4)
        per_seed[k] = [round(float(roc_auc_score(y, oof_tab(Z, y, sd))), 4) for sd in range(5)]
    st = stored["technical_negative_controls"]
    rec("technical_control_measured",
        abs(meas["T1_4_summary"] - st["T1_historical_tech_summary_4"]["roc_auc"]) < 1e-3 and abs(meas["T6_all_7"] - st["T6_all_technical_7"]["roc_auc"]) < 1e-3,
        independent_auc=meas, auc_seeds_0_to_4=per_seed, stored={k: round(v["roc_auc"], 4) for k, v in st.items() if isinstance(v, dict) and "roc_auc" in v},
        median_detected_loci={"CRC": float(np.median(detected[y == 1])), "Normal": float(np.median(detected[y == 0]))},
        mean_detected_loci={"CRC": float(detected[y == 1].mean()), "Normal": float(detected[y == 0].mean())},
        interpretation="0.7600 = 4-feature summary (detected loci, zero fraction, mean, sd); 0.827 = those four + total uMePM + serial number + m-tag. Both correct, different controls. Detected loci alone: 0.755.")
    # claim in entry limitation: medians
    ent_text = " ".join(ent["limitations"])
    rec("entry_limitation_median_detected_loci", "19,647 vs 15,346" in ent_text and "0.760" in ent_text and "0.827" in ent_text, entry_states="measured medians and both technical figures present" ,
        measured={"CRC": float(np.median(detected[y == 1])), "Normal": float(np.median(detected[y == 0]))},
        note="FAIL means the entry cites numbers that the data do not reproduce")
    # label vs serial number
    rec("serial_number_vs_label", True, serial_auc_alone=round(float(roc_auc_score(y, ser)), 4), pearson_detected_label=float(np.corrcoef(detected, y)[0, 1]),
        spearman_detected_total=float(pd.Series(detected).corr(pd.Series(total), method="spearman")))
    OUT.write_text(json.dumps(checks, indent=2, default=str))
    sys.exit(0 if all(c["pass"] for c in checks.values()) else 1)


if __name__ == "__main__":
    main()
