"""Independent executable audit of the TCGA-COAD RNA tissue models (no training outputs are overwritten).

Run from the repository root:  uv run python -m oncoomics.prediction.training.audit_tissue [--rerun]

Checks: target definition and counts, outer and inner patient-grouped splits, leakage (spy transformer + fold-fit
statistics), final refit, serialized-pipeline fidelity, entry.json vs evaluation JSON, external recomputation.
``--rerun`` additionally repeats the full nested CV for the shared and full schemas and compares to stored OOF scores.
Writes reports/prediction/audit_tissue_checks.json. Reads only the RNA matrix (never the methylation parquet).
"""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

from oncoomics.pipelines.tissue.splits import build_patient_groups
from oncoomics.prediction.training import tissue_rna as T

warnings.filterwarnings("ignore")
OUT = Path("reports/prediction/audit_tissue_checks.json")
checks: dict[str, dict] = {}


def rec(name: str, ok: bool, **evidence) -> None:
    checks[name] = {"pass": bool(ok), **evidence}
    print(("PASS " if ok else "FAIL ") + name, json.dumps(evidence, default=str)[:300], flush=True)


class Spy(TransformerMixin, BaseEstimator):
    """Pass-through step that logs the sample ids seen by fit and transform (global log, so run with n_jobs=1)."""
    LOG: list = []

    def fit(self, X, y=None):
        Spy.LOG.append(("fit", frozenset(X.index)))
        return self

    def transform(self, X):
        Spy.LOG.append(("transform", frozenset(X.index)))
        return X.to_numpy()

    def set_output(self, *, transform=None):
        return self


def main(rerun: bool) -> None:
    X, y, groups, man = T.load_tcga()
    ids = np.array(X.index)
    # ---- 1. target definition / counts
    st = man["sample_type"].value_counts().to_dict()
    rec("target_definition", set(st) == {"Primary Tumor", "Solid Tissue Normal"}
        and (man.loc[man.sample_type == "Primary Tumor", "label"] == 1).all()
        and (man.loc[man.sample_type == "Solid Tissue Normal", "label"] == 0).all(),
        sample_type_counts=st, n=len(man), n_pos=int(y.sum()), n_neg=int((y == 0).sum()), n_patients=int(len(set(groups))),
        paired_donors=len(set(groups[y == 0]) & set(groups[y == 1])),
        patients_with_two_tumours=int((pd.Series(groups[y == 1]).value_counts() > 1).sum()),
        sample_id_suffixes=sorted(set(man.sampleID.str[13:])))
    rec("counts_297_278_19_281", len(man) == 297 and y.sum() == 278 and (y == 0).sum() == 19 and len(set(groups)) == 281)

    # ---- 2. outer and inner splits
    outer = list(T.outer_splits(X, y, groups))
    seen = set()
    ok_outer = True
    inner_report = []
    for fold, tr, te in outer:
        ok_outer &= set(groups[tr]).isdisjoint(groups[te]) and not (set(tr) & set(te))
        seen |= set(groups[te])
        inner = StratifiedGroupKFold(n_splits=T.INNER_SPLITS, shuffle=True, random_state=T.SEED)
        for itr, iva in inner.split(X.iloc[tr], y[tr], groups[tr]):
            ok = set(groups[tr][itr]).isdisjoint(groups[tr][iva]) and set(groups[tr][iva]).isdisjoint(groups[te])
            inner_report.append({"outer": fold, "inner_train": len(itr), "inner_val": len(iva), "val_normals": int((y[tr][iva] == 0).sum()), "disjoint": bool(ok)})
    rec("outer_split_zero_patient_overlap", ok_outer and seen == set(groups), n_folds=len(outer),
        test_sizes=[len(te) for _, _, te in outer], normals_per_test_fold=[int((y[te] == 0).sum()) for _, _, te in outer])
    rec("inner_split_zero_patient_overlap", all(r["disjoint"] for r in inner_report) and all(r["val_normals"] > 0 for r in inner_report),
        n_inner_splits=len(inner_report), min_val_normals=min(r["val_normals"] for r in inner_report))

    # ---- 3. leakage: spy transformer through GridSearchCV inside one outer fold
    shared = json.loads(Path("models/tissue/tissue_rna_logreg_shared_v1/features.json").read_text())
    Xs = X[shared]
    fold, tr, te = outer[0]
    pipe, grid = T.candidates()["logreg_l2"]
    spy_pipe = Pipeline([("spy", Spy())] + list(pipe.steps))
    g = {k: v[:2] for k, v in grid.items()}
    gs = GridSearchCV(spy_pipe, g, scoring="neg_log_loss",
                      cv=StratifiedGroupKFold(n_splits=T.INNER_SPLITS, shuffle=True, random_state=T.SEED), n_jobs=1, refit=True)
    Spy.LOG.clear()
    gs.fit(Xs.iloc[tr], y[tr], groups=groups[tr])
    n_events_search = len(Spy.LOG)
    train_ids, test_ids = frozenset(ids[tr]), frozenset(ids[te])
    touched = set().union(*[s for _, s in Spy.LOG])
    test_patients = set(groups[te])
    leak_by_patient = {s for s in touched if s[:12] in test_patients}
    rec("spy_hyperparameter_search_never_sees_test_fold", not (touched & test_ids) and not leak_by_patient,
        n_spy_events=n_events_search, n_fit_events=sum(k == "fit" for k, _ in Spy.LOG),
        max_fit_rows=max(len(s) for k, s in Spy.LOG if k == "fit"), n_train=len(tr),
        refit_rows=len(Spy.LOG[-1][1]) if Spy.LOG[-1][0] == "fit" else None)
    Spy.LOG.clear()
    gs.predict_proba(Xs.iloc[te])
    ev = list(Spy.LOG)
    rec("spy_test_fold_only_transformed_never_fitted", all(k == "transform" for k, _ in ev) and set().union(*[s for _, s in ev]) == set(test_ids),
        events=[(k, len(s)) for k, s in ev])

    # ---- 4. fold-fit statistics: each fitted step must equal an independent computation on training rows only
    best = T.make_search(pipe, grid).fit(Xs.iloc[tr], y[tr], groups=groups[tr]).best_estimator_
    ztr = best.named_steps["zscore"].transform(Xs.iloc[tr])
    ztr_all = best.named_steps["zscore"].transform(Xs)
    var_tr, var_all = ztr.var(axis=0), ztr_all.var(axis=0)
    k = best.named_steps["select"].k
    keep = np.flatnonzero(var_tr > T.VARIANCE_THRESHOLD)
    sel_tr = SelectKBest(f_classif, k=k).fit(ztr[:, keep], y[tr]).get_support()
    sel_all = SelectKBest(f_classif, k=k).fit(ztr_all[:, np.flatnonzero(var_all > T.VARIANCE_THRESHOLD)], y).get_support()
    fitted_cols = keep[best.named_steps["select"].get_support()]
    indep_cols = keep[sel_tr]
    all_cols_idx = np.flatnonzero(var_all > T.VARIANCE_THRESHOLD)[sel_all]
    mean_fit = best.named_steps["scaler"].mean_
    mean_train = ztr[:, fitted_cols].mean(axis=0)
    mean_all = ztr_all[:, fitted_cols].mean(axis=0)
    rec("fold_fit_statistics_use_train_rows_only",
        np.allclose(best.named_steps["variance"].variances_, var_tr, atol=1e-5) and set(fitted_cols) == set(indep_cols)
        and np.allclose(mean_fit, mean_train, atol=1e-5) and not np.allclose(mean_fit, mean_all, atol=1e-7),
        selected_gene_overlap_with_all_data_selection=int(len(set(fitted_cols) & set(all_cols_idx))), k=int(k),
        max_abs_scaler_mean_diff_vs_train=float(np.abs(mean_fit - mean_train).max()),
        max_abs_scaler_mean_diff_vs_all_rows=float(np.abs(mean_fit - mean_all).max()),
        variance_step_n_kept=int(len(keep)))
    rec("rowzscore_is_stateless_per_row",
        np.allclose(best.named_steps["zscore"].transform(Xs.iloc[te[:3]]), best.named_steps["zscore"].transform(Xs).__getitem__(te[:3]), atol=1e-6),
        note="row z-score of a sample is identical whether computed alone or in a batch (no dataset statistics used)")

    # ---- 5. final refit and serialized pipeline fidelity
    rep = json.loads(Path(T.REPORT_FILE).read_text())
    fin = rep["final_models"]
    res = {}
    for mid, cols_src in ((T.ID_SHARED, shared), (T.ID_FULL, json.loads(Path(f"models/tissue/{T.ID_FULL}/features.json").read_text()))):
        d = Path("models/tissue") / mid
        p = joblib.load(d / "pipeline.joblib")
        cols = json.loads((d / "features.json").read_text())
        sids = json.loads((d / "training_samples.json").read_text())
        ent = json.loads((d / "entry.json").read_text())
        Xm = X[cols]
        sel = p.named_steps["select"]
        scaler = p.named_steps["scaler"]
        z = p.named_steps["zscore"].transform(Xm)
        var = z.var(axis=0)
        okv = np.allclose(p.named_steps["variance"].variances_, var, atol=1e-5)
        sel_idx = np.flatnonzero(var > T.VARIANCE_THRESHOLD)
        sel_ref = SelectKBest(f_classif, k=sel.k).fit(z[:, sel_idx], y).get_support()
        okm = np.allclose(scaler.mean_, z[:, sel_idx[sel_ref]].mean(axis=0), atol=1e-5)
        probs = p.predict_proba(Xm)[:, 1]
        res[mid] = {
            "sha256_matches_entry": T.sha256_file(d / "pipeline.joblib") == ent["artifact"]["sha256"],
            "features_sha_matches_entry": T.sha256_file(d / "features.json") == ent["feature_schema"]["features_sha256"],
            "n_features_in": int(p.n_features_in_), "n_features_json": len(cols),
            "training_samples_equal_manifest_order": sids == man.sampleID.tolist(),
            "fitted_on_all_297_rows (scaler mean == mean over all 297, variance == all-row variance)": bool(okv and okm),
            "params": {"k": int(sel.k), "C": float(p.named_steps["clf"].C)},
            "params_match_report": fin[mid]["selected_hyperparameters_all_297"] == {"clf__C": float(p.named_steps["clf"].C), "select__k": int(sel.k)},
            "in_sample_auc": float(T.roc_auc_score(y, probs)),
            "class_weight": p.named_steps["clf"].class_weight, "steps": [n for n, _ in p.steps],
            "stored_features_are_subset_of_manifest_genes": set(cols) <= set(X.columns),
        }
        entry_cv = ent["metrics"]["internal_cv"]
        src = rep["candidate_comparison_shared_schema"]["logreg_l2"] if mid == T.ID_SHARED else rep["full_schema_logreg_nested_cv"]
        mism = [k for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier", "ece_10bin", "tn", "fp", "fn", "tp", "ci95_donor_bootstrap") if entry_cv[k] != src[k]]
        res[mid]["entry_internal_cv_vs_evaluation_json_mismatches"] = mism
    ok_final = all(v["sha256_matches_entry"] and v["features_sha_matches_entry"] and v["training_samples_equal_manifest_order"]
                   and v["fitted_on_all_297_rows (scaler mean == mean over all 297, variance == all-row variance)"] and v["params_match_report"]
                   and not v["entry_internal_cv_vs_evaluation_json_mismatches"] for v in res.values())
    rec("final_refit_and_serialized_pipeline_fidelity", ok_final, models=res)

    # ---- 6. entry external vs evaluation JSON, and independent recomputation from the frozen pipeline
    ext = T.ensure_external()
    p = joblib.load("models/tissue/tissue_rna_logreg_shared_v1/pipeline.joblib")
    ent = json.loads(Path("models/tissue/tissue_rna_logreg_shared_v1/entry.json").read_text())
    ev_ext = {(e["cohort"], e["task"]): e for e in rep["external_zero_shot_shared_schema_model"]}
    ent_ext = {(e["cohort"], e["task"]): e for e in ent["metrics"]["external"]}
    mism, recomputed = [], []
    for (acc, task), e in ev_ext.items():
        for kk in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier", "tn", "fp", "fn", "tp", "n_pos", "n_neg", "ci95_sample_bootstrap"):
            if ent_ext[(acc, task)][kk] != e[kk]:
                mism.append((acc, task, kk))
        ex, meta = ext[acc]
        pr = p.predict_proba(ex[shared])[:, 1]
        lab = meta["label"].to_numpy()
        if acc == "GSE44076":
            m = {"Tumor_vs_Healthy": meta["group"].isin(["tumor", "healthy_normal"]), "Tumor_vs_AdjacentNormal": meta["group"].isin(["tumor", "adjacent_normal"]),
                 "Tumor_vs_AllNormal": pd.Series(True, index=meta.index)}[task].to_numpy()
        else:
            m = (np.ones(len(meta), bool) if task.startswith("All") else (meta["tnm_stage"].astype(str).isin(["1", "2"]).to_numpy() | (lab == 0)))
        pm = T.point_metrics(lab[m], pr[m])
        recomputed.append({"cohort": acc, "task": task, "n_pos": pm["n_pos"], "n_neg": pm["n_neg"], "auc": round(pm["roc_auc"], 4),
                           "sens": round(pm["sensitivity"], 4), "spec": round(pm["specificity"], 4), "tp": pm["tp"], "fn": pm["fn"],
                           "match_json": bool(round(pm["roc_auc"], 4) == e["roc_auc"] and round(pm["sensitivity"], 4) == e["sensitivity"]
                                              and round(pm["specificity"], 4) == e["specificity"] and round(pm["brier"], 4) == e["brier"])})
    sc = {a: float(np.median(p.predict_proba(ext[a][0][shared])[:, 1][ext[a][1]["label"].to_numpy() == 1])) for a in ext}
    rec("external_entry_equals_json_and_recomputed", not mism and all(r["match_json"] for r in recomputed), entry_vs_json_mismatches=mism,
        recomputed=recomputed, tumour_median_score=sc)
    # which threshold would separate GSE44076? (diagnostic only; nothing is tuned or stored)
    ex, meta = ext["GSE44076"]
    pr = p.predict_proba(ex[shared])[:, 1]
    lab = meta["label"].to_numpy()
    rec("gse44076_threshold_failure_diagnosis", True, min_tumour_score=float(pr[lab == 1].min()), max_normal_score=float(pr[lab == 0].max()),
        n_tumours_ge_0_5=int((pr[lab == 1] >= 0.5).sum()), n_tumours_gt_max_normal=int((pr[lab == 1] > pr[lab == 0].max()).sum()),
        note="perfectly rank-separable but every tumour but one scores below 0.5: an intercept/platform offset, not a ranking failure")

    # ---- 7. optional full nested rerun
    if rerun:
        from sklearn.metrics import roc_auc_score
        stored_oof = json.loads(Path(T.SAMPLE_SCORES_FILE).read_text())["oof_scores"]["logreg_l2"]
        for key, cols_, stored in (("shared", shared, stored_oof), ("full", list(X.columns), None)):
            res_ = T.nested_oof("logreg_l2", X[cols_], y, groups)
            info = {"auc": float(roc_auc_score(y, res_["oof"]))}
            if stored is not None:
                s = np.array([stored[i] for i in ids])
                info["max_abs_diff_vs_stored_oof"] = float(np.abs(res_["oof"] - s).max())  # stored are rounded to 6 dp
                info["rerun_metrics"] = {k_: v for k_, v in T.point_metrics(y, res_["oof"]).items() if k_ in ("roc_auc", "pr_auc", "sensitivity", "specificity", "brier", "tn", "fp", "fn", "tp")}
                info["ece_10bin"] = round(T.ece_score(y, res_["oof"])[0], 4)
                info["ci95"] = T.cluster_bootstrap(y, res_["oof"], groups)
                info["ci_matches_json"] = info["ci95"] == rep["candidate_comparison_shared_schema"]["logreg_l2"]["ci95_donor_bootstrap"]
                info["rerun_params_equal_stored"] = [c["params"] for c in res_["chosen"]] == [c["params"] for c in rep["candidate_comparison_shared_schema"]["logreg_l2"]["outer_folds"]]
                rec_ok = info["max_abs_diff_vs_stored_oof"] < 2e-6
            else:
                m = T.point_metrics(y, res_["oof"])
                info["rerun_metrics"] = {k_: v for k_, v in m.items() if k_ in ("roc_auc", "pr_auc", "sensitivity", "specificity", "brier", "tn", "fp", "fn", "tp")}
                info["ece_10bin"] = round(T.ece_score(y, res_["oof"])[0], 4)
                info["brier_matches"] = round(m["brier"], 4) == rep["full_schema_logreg_nested_cv"]["brier"]
                info["params_equal_stored"] = [c["params"] for c in res_["chosen"]] == [c["params"] for c in rep["full_schema_logreg_nested_cv"]["outer_folds"]]
                rec_ok = info["brier_matches"] and info["params_equal_stored"]
            rec(f"rerun_nested_oof_{key}", rec_ok, **info)

    OUT.write_text(json.dumps(checks, indent=2, default=str))
    print("wrote", OUT)
    sys.exit(0 if all(c["pass"] for c in checks.values()) else 1)


if __name__ == "__main__":
    main("--rerun" in sys.argv)
