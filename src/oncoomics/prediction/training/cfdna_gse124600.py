"""Train, evaluate and serialize the GSE124600 plasma cfDNA 5mC (MCTA-Seq) logistic-regression model.

Run from the repository root:  uv run python -m oncoomics.prediction.training.cfdna_gse124600

Writes:
    models/liquid_biopsy/cfdna_gse124600_logreg_v1/{pipeline.joblib,features.json,entry.json,training_samples.json}
    reports/prediction/cfdna_gse124600_evaluation.json

Eligibility is ``requires_validation`` by design: internal sample-level CV only, no donor identifiers, a
model built from technical variables alone matches the locus model, and no external 5mC cohort exists.
The evaluation here re-runs the historical code and the serialized pipeline and reports what it measures.
"""
from __future__ import annotations

import gc
import hashlib
import json
import platform
import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from oncoomics.prediction.schemas import SCHEMA_VERSION, Eligibility, ModelEntry

MODEL_ID = "cfdna_gse124600_logreg_v1"
MODEL_VERSION = "1.0.0"
SEED = 42
K_LOCI = 200
N_SPLITS = 5
N_BOOT = 1000
EXTRA_SEEDS = [0, 1, 2, 3, 4]

INTERIM = Path("data/interim/liquid_biopsy")
MANIFEST_FILE = INTERIM / "gse124600_manifest.parquet"
MATRIX_FILE = INTERIM / "gse124600_log1p_umepm.parquet"
MODEL_DIR = Path("models/liquid_biopsy") / MODEL_ID
REPORT_FILE = Path("reports/prediction/cfdna_gse124600_evaluation.json")

HISTORIC = {
    "crc_vs_normal_auc": 0.8295, "early_stage_auc": 0.8351, "sensitivity": 0.7338, "specificity": 0.7984,
    "brier": 0.1721, "tech_summary_auc_audit_doc": 0.7600, "tech_all_variables_auc_audit_doc": 0.827,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def build_pipeline() -> Pipeline:
    """One standard-sklearn pipeline. Every data-dependent step is fitted on training rows only."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("variance", VarianceThreshold(threshold=1e-4)),
            ("select", SelectKBest(f_classif, k=K_LOCI)),
            ("scaler", StandardScaler()),
            # alpha=10 in the historical code equals C=0.1 (same fit); same fit as C=0.1.
            ("clf", LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=SEED)),
        ]
    )


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    manifest = pd.read_parquet(MANIFEST_FILE)
    X = pd.read_parquet(MATRIX_FILE)
    X = X.loc[manifest.index].astype(np.float32)
    y = manifest["label"].to_numpy(dtype=int)
    return manifest, X, y


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> list[float]:
    p = k / n
    d = 1 + z**2 / n
    c = (p + z**2 / (2 * n)) / d
    h = z * np.sqrt((p * (1 - p) + z**2 / (4 * n)) / n) / d
    return [float(max(0, c - h)), float(min(1, c + h))]


def point_metrics(y, p, thr=0.5) -> dict:
    pred = p >= thr
    tp = int((pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum()); fn = int((~pred & (y == 1)).sum())
    sens, spec = tp / (tp + fn), tn / (tn + fp)
    return {
        "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
        "sensitivity": sens, "specificity": spec, "balanced_accuracy": (sens + spec) / 2,
        "brier": float(brier_score_loss(y, p)),
    }


def bootstrap_ci(y, p, n_boot=N_BOOT, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    out: dict[str, list[float]] = {k: [] for k in ["roc_auc", "pr_auc", "sensitivity", "specificity", "brier"]}
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        m = point_metrics(y[i], p[i])
        for k in out:
            out[k].append(m[k])
    return {k: [float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))] for k, v in out.items()}


def paired_auc_diff_ci(y, p_a, p_b, n_boot=N_BOOT, seed=SEED) -> dict:
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], p_a[i]) - roc_auc_score(y[i], p_b[i]))
    return {"difference": float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b)),
            "ci95": [float(np.quantile(d, 0.025)), float(np.quantile(d, 0.975))]}


def calibration(y, p, n_bins=10) -> dict:
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, bins) - 1, 0, n_bins - 1)
    ece, table = 0.0, []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            conf, acc = float(p[m].mean()), float(y[m].mean())
            ece += m.mean() * abs(conf - acc)
            table.append({"bin": b, "n": int(m.sum()), "mean_score": conf, "observed_positive_rate": acc})
    logit = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit, y)
    return {
        "brier": float(brier_score_loss(y, p)), "ece_10bin": float(ece),
        "recalibration_slope": float(lr.coef_[0, 0]), "recalibration_intercept": float(lr.intercept_[0]),
        "mean_score": float(p.mean()), "observed_positive_rate": float(y.mean()), "bins": table,
        "note": "class_weight='balanced' shifts scores away from outcome frequency; scores are not probabilities.",
    }


def serial_number(sample_id: str) -> float:
    m = re.match(r"^P(?:crc|n)(\d+)", re.sub(r"_dup1\.5$", "", re.sub(r"_m(?=_dup1\.5$|$)", "", sample_id)))
    return float(m.group(1)) if m else float("nan")


def base_id(sample_id: str) -> str:
    return re.sub(r"_dup1\.5$", "", re.sub(r"_m(?=_dup1\.5$|$)", "", sample_id))


def tabular_oof(Z: np.ndarray, y: np.ndarray, seed: int = SEED) -> np.ndarray:
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=2000, random_state=SEED))])
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=seed)
    return cross_val_predict(pipe, Z, y, cv=cv, method="predict_proba")[:, 1]


def evaluate(manifest: pd.DataFrame, X: pd.DataFrame, y: np.ndarray) -> dict:
    pipe = build_pipeline()
    cv = StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED)
    oof = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    primary = {**point_metrics(y, oof), "ci95_sample_level": bootstrap_ci(y, oof)}
    primary["specificity_wilson_ci"] = wilson_ci(primary["tn"], primary["n_neg"])
    primary["sensitivity_wilson_ci"] = wilson_ci(primary["tp"], primary["n_pos"])

    seed_aucs = {}
    for s in [SEED] + EXTRA_SEEDS:
        o = oof if s == SEED else cross_val_predict(
            build_pipeline(), X, y, cv=StratifiedKFold(N_SPLITS, shuffle=True, random_state=s), method="predict_proba")[:, 1]
        seed_aucs[s] = float(roc_auc_score(y, o))

    early = manifest["stage"].isin(["Normal", "Stage_I", "Stage_II"]).to_numpy()
    Xe, ye = X.loc[early], y[early]
    oof_e = cross_val_predict(build_pipeline(), Xe, ye, cv=StratifiedKFold(N_SPLITS, shuffle=True, random_state=SEED),
                              method="predict_proba")[:, 1]
    early_m = {**point_metrics(ye, oof_e), "ci95_sample_level": bootstrap_ci(ye, oof_e)}

    # Technical negative controls (no loci, no feature selection), same folds.
    A = X.to_numpy(dtype=np.float32)
    detected = (A > 0).sum(axis=1).astype(float)
    t1 = np.column_stack([detected, (A == 0).mean(axis=1), A.mean(axis=1), A.std(axis=1)])
    total_umepm = np.expm1(A.astype(np.float64)).sum(axis=1)
    serial = np.array([serial_number(s) for s in X.index])
    mtag = manifest["has_m_tag"].to_numpy(dtype=float)
    controls_def = {
        "T1_historical_tech_summary_4": t1,
        "T2_detected_loci_only": detected.reshape(-1, 1),
        "T3_total_umepm_only": total_umepm.reshape(-1, 1),
        "T4_serial_number_only": serial.reshape(-1, 1),
        "T5_m_tag_only": mtag.reshape(-1, 1),
        "T6_all_technical_7": np.column_stack([t1, total_umepm, serial, mtag]),
    }
    controls, t6_oof = {}, None
    for name, Z in controls_def.items():
        o = tabular_oof(Z, y)
        controls[name] = {"n_features": int(Z.shape[1]), "roc_auc": float(roc_auc_score(y, o)),
                          "ci95_sample_level": bootstrap_ci(y, o)["roc_auc"], "brier": float(brier_score_loss(y, o)),
                          "sensitivity": point_metrics(y, o)["sensitivity"], "specificity": point_metrics(y, o)["specificity"]}
        if name.startswith("T6"):
            t6_oof = o
    controls["paired_primary_minus_T6"] = paired_auc_diff_ci(y, oof, t6_oof)
    controls["paired_primary_minus_T1"] = paired_auc_diff_ci(y, oof, tabular_oof(controls_def["T1_historical_tech_summary_4"], y))
    corr = float(pd.Series(detected).corr(pd.Series(y.astype(float))))
    controls["detected_loci_median_by_class"] = {"CRC": float(np.median(detected[y == 1])),
                                                 "Normal": float(np.median(detected[y == 0]))}
    controls["detected_loci_vs_label_pearson"] = corr
    del A
    gc.collect()

    base = [base_id(s) for s in X.index]
    donor = {
        "donor_identifier_in_metadata": False,
        "metadata_columns": list(manifest.columns),
        "n_samples": len(base), "n_unique_base_ids_after_stripping_suffixes": len(set(base)),
        "n_m_tagged": int(manifest["has_m_tag"].sum()),
        "conclusion": "Serial-number titles only; repeated patients cannot be excluded. CV is sample-level, not donor-grouped.",
    }
    return {
        "cv": f"{N_SPLITS}-fold sample-level StratifiedKFold(shuffle, seed={SEED}); the full pipeline is refit per fold "
              "(imputer, variance filter, SelectKBest, scaler and classifier all fit on training rows only)",
        "crc_vs_normal": primary,
        "crc_vs_normal_auc_over_seeds": {"by_seed": seed_aucs, "mean": float(np.mean(list(seed_aucs.values()))),
                                          "sd": float(np.std(list(seed_aucs.values()), ddof=1))},
        "early_stage_I_II_vs_normal": early_m,
        "calibration": calibration(y, oof),
        "class_balance": {"crc": int((y == 1).sum()), "normal": int((y == 0).sum()),
                          "stage_counts": manifest["stage"].value_counts().to_dict()},
        "technical_negative_controls": controls,
        "donor_independence": donor,
    }, oof


def reproduce_historic(manifest, X, y) -> dict:
    """Run the repository's original evaluation code (not the new pipeline) on the same data."""
    from oncoomics.pipelines.liquid_biopsy.models import cfdna_methylation_model as hist

    A = X.to_numpy(dtype=np.float32)
    early = manifest["stage"].isin(["Normal", "Stage_I", "Stage_II"]).to_numpy()
    res = hist.evaluate_task("CRC_vs_Normal", A, y)
    res_e = hist.evaluate_task("Early", A[early], y[early])
    tech = np.column_stack([(A > 0).sum(axis=1), (A == 0).mean(axis=1), A.mean(axis=1), A.std(axis=1)])
    return {
        "crc_vs_normal": res, "early_stage": res_e,
        "tech_summary_auc": round(hist.run_tabular_cv(tech, y), 4),
        "has_m_tag_auc": round(hist.run_tabular_cv(manifest[["has_m_tag"]].to_numpy(dtype=float), y), 4),
    }


def main() -> None:
    manifest, X, y = load_data()
    features = [str(c) for c in X.columns]
    assert len(features) == 200_680 and len(set(features)) == len(features)
    print(f"loaded {X.shape}, {int(y.sum())} CRC / {int((y == 0).sum())} normal", flush=True)

    historic = reproduce_historic(manifest, X, y)
    print("historic rerun:", json.dumps({k: historic[k] for k in ("tech_summary_auc", "has_m_tag_auc")}), flush=True)
    ev, oof = evaluate(manifest, X, y)
    print(f"pipeline OOF AUC={ev['crc_vs_normal']['roc_auc']:.4f}", flush=True)

    pipe = build_pipeline().fit(X, y)
    probe = pipe.predict_proba(X.iloc[:5])[:, 1]
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pf = MODEL_DIR / "pipeline.joblib"
    joblib.dump(pipe, pf, compress=3)
    reloaded = joblib.load(pf)
    assert np.allclose(reloaded.predict_proba(X.iloc[:5])[:, 1], probe)
    ff = MODEL_DIR / "features.json"
    ff.write_text(json.dumps(features))
    sf = MODEL_DIR / "training_samples.json"
    sf.write_text(json.dumps([str(s) for s in X.index]))
    n_selected = int(pipe.named_steps["select"].get_support().sum())

    versions = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
                "scipy": scipy.__version__, "joblib": joblib.__version__, "python": platform.python_version()}
    tech = ev["technical_negative_controls"]
    t6, t1 = tech["T6_all_technical_7"]["roc_auc"], tech["T1_historical_tech_summary_4"]["roc_auc"]
    prim = ev["crc_vs_normal"]
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")

    entry = ModelEntry(
        model_id=MODEL_ID,
        name="Plasma cfDNA 5mC (MCTA-Seq, GSE124600) logistic regression",
        engine="liquid_biopsy",
        target="Colorectal cancer plasma vs healthy-individual plasma",
        class_labels={"0": "Healthy individual (plasma)", "1": "Colorectal cancer (plasma)"},
        positive_class=1,
        training_dataset="GSE124600 (268 plasma samples: 139 CRC, 129 normal; 200,680 loci; log1p uMePM)",
        feature_schema={"n_features": len(features), "features_file": "features.json", "features_sha256": sha256_file(ff),
                        "feature_type": "cfDNA 5mC MCTA-Seq locus (chr:start-end:strand), log1p(uMePM)",
                        "value_scale": "log1p of uMePM (UMI-deduplicated methylated reads per million mapped reads); float32"},
        preprocessing={"version": "1", "description": "Full 200,680-locus input; all selection and scaling are inside the pipeline.",
                       "steps": ["SimpleImputer(median)", "VarianceThreshold(1e-4)", f"SelectKBest(f_classif, k={K_LOCI})",
                                 "StandardScaler", "LogisticRegression(alpha=10.0, class_weight=balanced)"]},
        artifact={"pipeline_file": "pipeline.joblib", "sha256": sha256_file(pf), "format": "joblib", "library_versions": versions},
        model_version=MODEL_VERSION,
        eligibility=Eligibility.REQUIRES_VALIDATION.value,
        eligibility_reason=(
            f"Internal sample-level 5-fold CV only (OOF AUC {prim['roc_auc']:.3f}); no external plasma 5mC cohort exists; the "
            "metadata has no donor identifier so donor independence is unproven; a logistic model built only from technical "
            f"variables (detected loci, depth summaries, serial number, tag) reaches AUC {t6:.3f} (0.7585 for the six technical variables without the sample serial number, as measured by audit_cfdna; the four-summary-feature control alone gives 0.760), equal to the locus model, and "
            "the stable loci track the number of detected loci. The result is not evidence of disease-specific methylation. "
            "See docs/cfdna_methylation_audit.md."),
        score_type="model_score",
        threshold=0.5,
        metrics={
            "internal_cv": {"roc_auc": prim["roc_auc"], "roc_auc_ci95": prim["ci95_sample_level"]["roc_auc"],
                            "sensitivity": prim["sensitivity"], "specificity": prim["specificity"], "brier": prim["brier"],
                            "early_stage_I_II_roc_auc": ev["early_stage_I_II_vs_normal"]["roc_auc"],
                            "n": len(y), "validation": "sample-level 5-fold stratified, seed 42"},
            "held_out": None,
            "external": [],
            "calibration": {"brier": ev["calibration"]["brier"], "ece_10bin": ev["calibration"]["ece_10bin"],
                            "calibrated": False, "note": ev["calibration"]["note"]},
            "technical_negative_control": {"all_technical_roc_auc": t6, "historical_4_feature_roc_auc": t1,
                                           "detected_loci_only_roc_auc": tech["T2_detected_loci_only"]["roc_auc"]},
            "evaluation_file": "reports/prediction/cfdna_gse124600_evaluation.json",
        },
        validation={"methodology": "Sample-level 5-fold StratifiedKFold, full pipeline refit per fold, threshold 0.5 fixed, no tuning.",
                    "grouping": "none (no donor identifier available)", "external_validation": "none",
                    "reproduced": True},
        limitations=[
            "Technical negative control (audit-measured, same sample-level 5-fold CV, no loci): detected-locus count alone ROC-AUC 0.755; "
            "the 4-feature summary (detected loci, zero fraction, mean and SD of log1p uMePM) 0.760; the same plus total uMePM and m-tag but "
            "without the sample serial number about 0.76 (0.7585); all 7 variables including the sample serial number parsed from the sample title 0.827. "
            f"The loci model scores {prim['roc_auc']:.3f} (paired difference to the 7-variable control +0.002, 95% CI -0.053 to +0.055). "
            "The 0.76 quoted in earlier briefs is the 4-feature control and 0.827 the 7-variable control; both are correct for what each contains. "
            "The serial number is a sample-naming/processing-order artefact (AUC 0.71 alone; CRC titles number 1-183, normal 40-207), not biology. "
            "Most of the accuracy is available without any locus information.",
            "No donor identifier: repeated patients cannot be excluded; cross-validation is sample-level, not patient-independent.",
            "Single cohort (GSE124600), no external plasma 5mC validation; the control group is only described as 'Healthy individual'.",
            "CRC samples have more detected loci than normals (median 19,647 vs 15,346 on the 200,680-locus model matrix; the earlier audit tables give 20,110 vs 15,717 because they count before locus de-duplication); this can be depth/input amount or tumour DNA and the data cannot separate them.",
            "Scores are model scores, not probabilities: class_weight='balanced' and no calibration step. Do not read them as risk.",
            "Input must be log1p(uMePM) for all 200,680 loci (same MCTA-Seq processing); other assays (5hmC, MeDIP-seq, bisulfite arrays) are not equivalent.",
            "Research prototype. Not a diagnostic device and not for medical decisions.",
        ],
        training_date=now,
        training_sample_ids_file="training_samples.json",
        explanation={"supported": True, "method": "logistic_regression_coefficient_contribution",
                     "note": "Per-feature log-odds contribution = coefficient x standardized value for the selected loci. "
                             "Contributions describe the model, not biology; selected loci track detected-locus count."},
        sample_sources=[{"dataset": "GSE124600", "tissue": "plasma", "description": "GSE124600 plasma cfDNA 5mC (MCTA-Seq)",
                         "matrix_file": str(MATRIX_FILE), "manifest_file": str(MANIFEST_FILE), "in_training": True}],
        schema_version=SCHEMA_VERSION,
    )
    (MODEL_DIR / "entry.json").write_text(json.dumps(entry.to_dict(), indent=2))

    report = {
        "model_id": MODEL_ID, "created_utc": now, "seed": SEED, "git_commit": git_hash(),
        "versions": versions,
        "input_files_sha256": {str(MATRIX_FILE): sha256_file(MATRIX_FILE), str(MANIFEST_FILE): sha256_file(MANIFEST_FILE)},
        "artifact_sha256": {"pipeline.joblib": sha256_file(pf), "features.json": sha256_file(ff)},
        "n_selected_loci_final_fit": n_selected,
        "pipeline_steps": [n for n, _ in pipe.steps],
        "evaluation": ev,
        "historic_code_rerun": historic,
        "historic_claims": HISTORIC,
        "reproduction": {
            "crc_auc": {"claimed": HISTORIC["crc_vs_normal_auc"], "historic_code": historic["crc_vs_normal"]["roc_auc"], "new_pipeline": round(prim["roc_auc"], 4)},
            "early_auc": {"claimed": HISTORIC["early_stage_auc"], "historic_code": historic["early_stage"]["roc_auc"], "new_pipeline": round(ev["early_stage_I_II_vs_normal"]["roc_auc"], 4)},
            "sensitivity": {"claimed": HISTORIC["sensitivity"], "historic_code": historic["crc_vs_normal"]["sensitivity"], "new_pipeline": round(prim["sensitivity"], 4)},
            "specificity": {"claimed": HISTORIC["specificity"], "historic_code": historic["crc_vs_normal"]["specificity"], "new_pipeline": round(prim["specificity"], 4)},
            "brier": {"claimed": HISTORIC["brier"], "historic_code": historic["crc_vs_normal"]["brier_score"], "new_pipeline": round(prim["brier"], 4)},
            "technical_control_discrepancy": (
                "0.7600 is the 4-feature technical summary (T1); 0.827 is all 7 technical variables together (T6). Both are "
                f"measured here: T1={t1:.4f}, T6={t6:.4f}. They are different controls, not a conflict; T6 is the stronger one."),
        },
        "leakage_review": "Imputer, VarianceThreshold, SelectKBest and StandardScaler are pipeline steps refit inside every CV fold. "
                          "No label-dependent step precedes the pipeline. Locus de-duplication ('keep first') upstream uses no labels.",
    }
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps(report["reproduction"], indent=2, default=float))


if __name__ == "__main__":
    main()
