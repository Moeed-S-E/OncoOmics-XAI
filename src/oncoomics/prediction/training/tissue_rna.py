"""Train, evaluate and serialize the TCGA-COAD RNA-only tumour-vs-normal models.

Run from the repository root:  uv run python -m oncoomics.prediction.training.tissue_rna

Models written to ``models/tissue/<model_id>/`` (pipeline.joblib, features.json, entry.json, training_samples.json):

* ``tissue_rna_logreg_shared_v1``  gene schema = genes present in TCGA-COAD HiSeqV2 AND in both external
  microarray cohorts (GSE44076 / GPL13667, GSE39582 / GPL570). Frozen after a final refit on all 297 TCGA samples
  and then scored zero-shot on both cohorts.
* ``tissue_rna_logreg_v1``  full 20,530-gene TCGA schema. The external microarrays lack 1,679 to 4,268 of these
  genes, so this model cannot be scored on them. It is serialized with eligibility ``requires_validation``.

Evaluation report: ``reports/prediction/tissue_rna_logreg_evaluation.json``.
Only the RNA matrix is read (never the 788 MB methylation parquet).
"""
from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from oncoomics.pipelines.tissue.settings import (
    DECISION_THRESHOLD,
    N_SPLITS,
    RANDOM_STATE,
    VARIANCE_THRESHOLD,
)
from oncoomics.pipelines.tissue.splits import build_patient_groups, validate_patient_split
from oncoomics.prediction.schemas import SCHEMA_VERSION, Eligibility, ModelEntry
from oncoomics.prediction.transformers import RowZScore

logger = logging.getLogger(__name__)
warnings.filterwarnings("ignore", message="X does not have valid feature names")

SEED = RANDOM_STATE
INNER_SPLITS = 3
N_BOOT = 2000
MODEL_VERSION = "1.0.0"
ID_SHARED = "tissue_rna_logreg_shared_v1"
ID_FULL = "tissue_rna_logreg_v1"

MANIFEST_FILE = Path("data/interim/tissue/sample_manifest.parquet")
RNA_FILE = Path("data/interim/tissue/rna_expression.parquet")
EXT_DIR = Path("data/interim/external_rna")
EXT_SRC = {
    "GSE44076": Path("data/external/GSE44076/GSE44076_series_matrix.txt.gz"),
    "GSE39582": Path("data/external/GSE39582/GSE39582_series_matrix.txt.gz"),
}
MODELS_DIR = Path("models/tissue")
REPORT_FILE = Path("reports/prediction/tissue_rna_logreg_evaluation.json")
# Per-sample scores are keyed by TCGA barcodes and GEO accessions. They live beside the
# model artifacts (which already hold training_samples.json), not in reports/, so the
# report tree stays free of sample identifiers (see oncoomics.portal.privacy).
SAMPLE_SCORES_FILE = MODELS_DIR / "tissue_rna_logreg_sample_scores.json"


# --------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_hash() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def versions() -> dict[str, str]:
    return {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "joblib": joblib.__version__, "python": platform.python_version()}


def r(x: float | None, nd: int = 4) -> float | None:
    return None if x is None else round(float(x), nd)


# --------------------------------------------------------------------------- data
def load_tcga() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    manifest = pd.read_parquet(MANIFEST_FILE)
    assert manifest["sample_type"].isin(["Primary Tumor", "Solid Tissue Normal"]).all(), \
        "Recurrent/Metastatic or other sample types present in manifest"
    counts = manifest["label"].value_counts().to_dict()
    assert counts == {1: 278, 0: 19}, counts
    expected = manifest["sample_type"].map({"Primary Tumor": 1, "Solid Tissue Normal": 0})
    assert (expected.to_numpy() == manifest["label"].to_numpy()).all()
    groups = build_patient_groups(manifest)
    assert len(set(groups)) == 281, len(set(groups))
    assert all(len(g) == 12 for g in groups)
    rna = pd.read_parquet(RNA_FILE)
    assert rna.index.tolist() == manifest["sampleID"].tolist(), "RNA rows not in manifest order"
    assert rna.shape == (297, 20530) and not rna.isna().any().any()
    return rna.astype(np.float32), manifest["label"].to_numpy(), groups, manifest


def ensure_external() -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Gene-level external matrices (samples x gene symbols) and sample metadata, parsed with the existing loaders.

    Cached as parquet in ``data/interim/external_rna/`` (also the source for the portal's existing-sample mode).
    """
    EXT_DIR.mkdir(parents=True, exist_ok=True)
    out = {}
    for acc in EXT_SRC:
        mx, mf = EXT_DIR / f"{acc.lower()}_gene_expression.parquet", EXT_DIR / f"{acc.lower()}_manifest.parquet"
        if not (mx.exists() and mf.exists()):
            logger.info("Parsing %s series matrix", acc)
            if acc == "GSE44076":
                from oncoomics.pipelines.tissue.evaluation import external_gse44076 as m
                expr, grp = m.load_gse44076(EXT_SRC[acc], m.load_gpl_gene_map("GPL13667"))
                meta = pd.DataFrame({"group": grp.to_numpy(), "label": (grp == "tumor").astype(int).to_numpy()}, index=grp.index)
            else:
                from oncoomics.pipelines.tissue.evaluation import external_gse39582 as m
                expr, meta = m.load_gse39582(EXT_SRC[acc], m.load_gpl_gene_map("GPL570"))
                meta = meta.copy()
                meta["group"] = np.where(meta["label"] == 1, "tumor", "normal")
            expr.index.name = "sampleID"
            meta.index.name = "sampleID"
            expr.astype(np.float32).to_parquet(mx)
            meta.to_parquet(mf)
        e, mt = pd.read_parquet(mx), pd.read_parquet(mf)
        assert e.index.tolist() == mt.index.tolist() and not e.isna().any().any()
        out[acc] = (e, mt)
    return out


# --------------------------------------------------------------------------- models
def build_pipeline(clf, k: int = 200) -> Pipeline:
    return Pipeline([
        ("zscore", RowZScore()),
        ("variance", VarianceThreshold(threshold=VARIANCE_THRESHOLD)),
        ("select", SelectKBest(score_func=f_classif, k=k)),
        ("scaler", StandardScaler()),
        ("clf", clf),
    ])


def candidates() -> dict[str, tuple[Pipeline, dict]]:
    ks = [50, 200, 1000]
    return {
        "logreg_l2": (
            build_pipeline(LogisticRegression(class_weight="balanced", solver="lbfgs", max_iter=5000, random_state=SEED)),
            {"select__k": ks, "clf__C": [0.001, 0.01, 0.1, 1.0]}),
        "random_forest": (
            build_pipeline(RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=1)),
            {"select__k": [200, 1000], "clf__max_depth": [4, 8]}),
        "linear_svm_platt": (
            build_pipeline(CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=20000, random_state=SEED),
                                                  method="sigmoid", cv=3)),
            {"select__k": [200, 1000], "clf__estimator__C": [0.001, 0.01, 0.1]}),
    }


def make_search(pipe: Pipeline, grid: dict) -> GridSearchCV:
    inner = StratifiedGroupKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED)
    return GridSearchCV(clone(pipe), grid, scoring="neg_log_loss", cv=inner, refit=True, n_jobs=6, error_score="raise")


def outer_splits(X, y, groups):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(cv.split(X, y, groups)):
        validate_patient_split(groups, tr, te)   # raises on any patient overlap
        assert set(groups[tr]).isdisjoint(groups[te])
        yield fold, tr, te


def nested_oof(name: str, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> dict:
    pipe, grid = candidates()[name]
    oof = np.full(len(y), np.nan)
    fold_id = np.full(len(y), -1)
    chosen = []
    test_patients: list[set] = []
    for fold, tr, te in outer_splits(X, y, groups):
        gs = make_search(pipe, grid).fit(X.iloc[tr], y[tr], groups=groups[tr])
        oof[te] = gs.predict_proba(X.iloc[te])[:, 1]
        fold_id[te] = fold
        chosen.append({"fold": fold, "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in gs.best_params_.items()},
                       "inner_neg_log_loss": r(gs.best_score_), "n_train": int(len(tr)), "n_test": int(len(te)),
                       "n_test_normal": int((y[te] == 0).sum())})
        test_patients.append(set(groups[te]))
        logger.info("%s fold %d params=%s", name, fold, gs.best_params_)
    assert not np.isnan(oof).any()
    # every patient is in exactly one outer test fold
    assert sum(len(s) for s in test_patients) == len(set(groups)) and set().union(*test_patients) == set(groups)
    return {"oof": oof, "fold": fold_id, "chosen": chosen}


# --------------------------------------------------------------------------- metrics
def ece_score(y, p, bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece, table = 0.0, []
    for b in range(bins):
        m = idx == b
        if not m.any():
            continue
        conf, acc = float(p[m].mean()), float(y[m].mean())
        ece += m.mean() * abs(conf - acc)
        table.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "n": int(m.sum()), "mean_pred": r(conf), "frac_pos": r(acc)})
    return float(ece), table


def point_metrics(y, p, thr: float = DECISION_THRESHOLD) -> dict:
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
           "roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "sensitivity": float(tp / (tp + fn)) if tp + fn else float("nan"),
           "specificity": float(tn / (tn + fp)) if tn + fp else float("nan"),
           "f1": float(f1_score(y, pred, zero_division=0)), "brier": float(brier_score_loss(y, p)),
           "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp), "threshold": thr}
    return out


METRIC_KEYS = ["roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier"]


def cluster_bootstrap(y, p, groups, n_boot: int = N_BOOT, seed: int = SEED, return_draws: bool = False):
    """Resample donors (groups) with replacement; both classes must be present in a draw."""
    rng = np.random.default_rng(seed)
    ug = pd.unique(groups)
    members = {g: np.flatnonzero(groups == g) for g in ug}
    draws = []
    for _ in range(n_boot):
        pick = rng.choice(len(ug), size=len(ug), replace=True)
        idx = np.concatenate([members[ug[i]] for i in pick])
        if y[idx].min() == y[idx].max():
            continue
        m = point_metrics(y[idx], p[idx])
        draws.append([m[k] for k in METRIC_KEYS])
    arr = np.asarray(draws)
    ci = {k: [r(np.nanpercentile(arr[:, i], 2.5)), r(np.nanpercentile(arr[:, i], 97.5))] for i, k in enumerate(METRIC_KEYS)}
    return (ci, arr) if return_draws else ci


def summarize(y, p, groups) -> dict:
    m = point_metrics(y, p)
    ece, table = ece_score(y, p)
    m = {k: (r(v) if isinstance(v, float) else v) for k, v in m.items()}
    m["ece_10bin"] = r(ece)
    m["reliability_bins"] = table
    m["ci95_donor_bootstrap"] = cluster_bootstrap(y, p, groups)
    m["n_bootstrap"] = N_BOOT
    return m


def external_metrics(y, p, seed: int = SEED) -> dict:
    """Point metrics plus sample-level bootstrap CIs (no donor identifiers in the external series matrices)."""
    m = point_metrics(y, p)
    m = {k: (r(v) if isinstance(v, float) else v) for k, v in m.items()}
    m["ci95_sample_bootstrap"] = cluster_bootstrap(y, p, np.arange(len(y)), n_boot=1000, seed=seed)
    return m


# --------------------------------------------------------------------------- main
def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rna, y, groups, manifest = load_tcga()
    sample_ids = rna.index.astype(str).tolist()
    full_genes = rna.columns.tolist()
    logger.info("TCGA: %s, patients=%d, tumour=%d normal=%d, paired donors=%d", rna.shape, len(set(groups)),
                int((y == 1).sum()), int((y == 0).sum()),
                len(set(groups[y == 0]) & set(groups[y == 1])))

    ext = ensure_external()
    ov = {}
    for acc, (e, _) in ext.items():
        shared = rna.columns.intersection(e.columns)
        ov[acc] = {"external_genes": int(e.shape[1]), "tcga_genes": len(full_genes), "shared": int(len(shared)),
                   "tcga_genes_missing_in_external": len(full_genes) - int(len(shared)),
                   "full_schema_scoreable": len(shared) == len(full_genes)}
    shared_genes = [g for g in full_genes if all(g in ext[a][0].columns for a in ext)]
    ov["both_external_cohorts"] = {"shared": len(shared_genes)}
    logger.info("gene overlap: %s", ov)

    X_full, X_shared = rna, rna[shared_genes]

    # ---- nested grouped CV: candidate comparison on the shared schema (the schema that can be externally scored)
    results, oofs = {}, {}
    for name in candidates():
        res = nested_oof(name, X_shared, y, groups)
        oofs[name] = res["oof"]
        results[name] = {"outer_folds": res["chosen"], **summarize(y, res["oof"], groups)}
        logger.info("%s: AUC=%.4f brier=%.4f spec=%.4f", name, results[name]["roc_auc"], results[name]["brier"], results[name]["specificity"])

    # ---- reproducibility: identical rerun of the primary candidate
    rerun = nested_oof("logreg_l2", X_shared, y, groups)["oof"]
    repro_diff = float(np.abs(rerun - oofs["logreg_l2"]).max())
    reproduced = repro_diff < 1e-9
    logger.info("rerun max |diff| = %g", repro_diff)

    # ---- paired donor-bootstrap differences vs logreg
    _, base_draws = cluster_bootstrap(y, oofs["logreg_l2"], groups, return_draws=True)
    paired = {}
    for name in ("random_forest", "linear_svm_platt"):
        _, d = cluster_bootstrap(y, oofs[name], groups, return_draws=True)
        n = min(len(d), len(base_draws))
        diff = {}
        for i, k in enumerate(METRIC_KEYS):
            dd = d[:n, i] - base_draws[:n, i]
            diff[k] = {"mean_diff_vs_logreg": r(np.nanmean(dd)), "ci95": [r(np.nanpercentile(dd, 2.5)), r(np.nanpercentile(dd, 97.5))]}
        paired[name] = diff

    # ---- full-schema logreg, same nested protocol
    res_full = nested_oof("logreg_l2", X_full, y, groups)
    full_summary = {"outer_folds": res_full["chosen"], **summarize(y, res_full["oof"], groups)}
    logger.info("full-schema logreg: AUC=%.4f", full_summary["roc_auc"])

    # ---- model selection rule (declared before looking at the numbers is not possible here; recorded verbatim)
    sel_rule = ("Rank by OOF ROC-AUC; candidates whose donor-bootstrap AUC CI overlaps the leader are treated as tied; "
                "ties are broken by lower OOF Brier, then by simplicity/interpretability (LogReg < linear SVM < RF). "
                "Accuracy is not used.")
    leader = max(results, key=lambda n: results[n]["roc_auc"])
    lo_leader = results[leader]["ci95_donor_bootstrap"]["roc_auc"][0]
    tied = [n for n in results if results[n]["ci95_donor_bootstrap"]["roc_auc"][1] >= lo_leader]
    simp = {"logreg_l2": 0, "linear_svm_platt": 1, "random_forest": 2}
    selected = sorted(tied, key=lambda n: (results[n]["brier"], simp[n]))[0]
    logger.info("leader=%s tied=%s selected=%s", leader, tied, selected)

    # ---- final refit on all 297 samples (hyperparameters tuned in grouped inner CV on all samples)
    pipe0, grid = candidates()["logreg_l2"]
    finals = {}
    for mid, X in ((ID_SHARED, X_shared), (ID_FULL, X_full)):
        gs = make_search(pipe0, grid).fit(X, y, groups=groups)
        finals[mid] = {"pipe": gs.best_estimator_, "params": {k: (v.item() if hasattr(v, "item") else v) for k, v in gs.best_params_.items()},
                       "cols": X.columns.tolist(), "n_selected": int(gs.best_estimator_.named_steps["select"].get_support().sum())}
        logger.info("final %s params=%s", mid, finals[mid]["params"])

    # ---- zero-shot external evaluation of the frozen shared-schema pipeline
    frozen = finals[ID_SHARED]["pipe"]
    external = []
    ext_scores = {}
    for acc, (e, meta) in ext.items():
        Xe = e[shared_genes]
        p = frozen.predict_proba(Xe)[:, 1]
        ext_scores[acc] = pd.Series(p, index=e.index)
        lab = meta["label"].to_numpy()
        if acc == "GSE44076":
            tasks = {"Tumor_vs_Healthy": meta["group"].isin(["tumor", "healthy_normal"]).to_numpy(),
                     "Tumor_vs_AdjacentNormal": meta["group"].isin(["tumor", "adjacent_normal"]).to_numpy(),
                     "Tumor_vs_AllNormal": np.ones(len(meta), bool)}
        else:
            early = meta["tnm_stage"].astype(str).isin(["1", "2"]).to_numpy()
            tasks = {"All_Tumors_vs_Normal": np.ones(len(meta), bool),
                     "Early_Stage_I_II_vs_Normal": early | (lab == 0)}
        for task, mask in tasks.items():
            em = external_metrics(lab[mask], p[mask])
            em.update({"cohort": acc, "task": task, "n_genes_used": len(shared_genes),
                       "score_summary": {"tumour_median": r(np.median(p[mask][lab[mask] == 1])), "normal_median": r(np.median(p[mask][lab[mask] == 0])),
                                         "normal_max": r(np.max(p[mask][lab[mask] == 0]))}})
            external.append(em)
            logger.info("%s %s AUC=%.4f sens=%.3f spec=%.3f", acc, task, em["roc_auc"], em["sensitivity"], em["specificity"])
    # in-sample (training) metrics of the final model, for reference only
    p_in = frozen.predict_proba(X_shared)[:, 1]
    in_sample = {k: (r(v) if isinstance(v, float) else v) for k, v in point_metrics(y, p_in).items()}

    # ---- serialize
    paths_out = {}
    for mid in (ID_SHARED, ID_FULL):
        d = MODELS_DIR / mid
        d.mkdir(parents=True, exist_ok=True)
        pipe, cols = finals[mid]["pipe"], finals[mid]["cols"]
        X = X_shared if mid == ID_SHARED else X_full
        probe = pipe.predict_proba(X.iloc[:5])[:, 1]
        pf, ff, sf = d / "pipeline.joblib", d / "features.json", d / "training_samples.json"
        joblib.dump(pipe, pf, compress=3)
        assert np.allclose(joblib.load(pf).predict_proba(X.iloc[:5])[:, 1], probe)
        ff.write_text(json.dumps(cols))
        sf.write_text(json.dumps(sample_ids))
        paths_out[mid] = (d, pf, ff, sf)

    versions_ = versions()
    cal = lambda s: {"brier": s["brier"], "ece_10bin": s["ece_10bin"], "calibrated": False,  # noqa: E731
                     "reliability_bins": s["reliability_bins"],
                     "note": "class_weight='balanced' re-weights the 19 normals to equal the 278 tumours, so scores are not "
                             "prevalence-calibrated probabilities. No recalibration step was fitted (only 19 normals)."}
    sel = results["logreg_l2"]
    limitations = [
        "Only 19 Solid Tissue Normal samples (16 from donors who also contribute a tumour sample): one misclassified normal moves specificity by 5.3 points and every normal-class estimate has wide uncertainty.",
        "Internal ROC-AUC is saturated (about 1.0) with only 19 normals, so the benchmark cannot rank models and says little about performance on harder or more heterogeneous samples.",
        "Per-sample z-scoring is applied across the model's genes. It makes RNA-seq (log2 RSEM) and microarray inputs comparable only approximately; external microarray cohorts were scored zero-shot after the same z-scoring and remain a different measurement technology, with probe-to-gene median collapse.",
        "GSE39582: all 19 normals were extracted with a method that no tumour in that cohort used, so tumour-vs-normal separation there is confounded with RNA extraction. GSE44076 contains only stage II MSS tumours and healthy/adjacent mucosa; its samples are paired, so sample-level CIs understate uncertainty.",
        "Bulk solid tissue (fresh-frozen/FFPE biopsies) only. The model is not valid for blood, plasma, stool, organoids or single cells.",
        "TCGA-COAD only (Primary Tumor vs Solid Tissue Normal); recurrent and metastatic samples were excluded and polyps/adenomas, other cancers and inflammatory colon disease were never seen.",
        "Scores are class-weighted model scores, not calibrated probabilities. Do not read them as risk.",
        "The fixed 0.5 threshold does not transfer across platforms: on microarray GSE44076 the frozen model ranks perfectly (AUC about 1.0) but calls only 1 of 98 tumours positive; on GSE39582 sensitivity is about 0.90 at specificity 1.0. Use scores as rankings, not calls, on non-RNA-seq data.",
        "The selected C=1.0 is the upper edge of the tuned grid and k=50 the smallest k tried; the classes are near-separable, so the model is over-confident.",
        "Early-vs-late stage and prognosis are not modelled.",
        "No clinical validity: retrospective research prototype, not a diagnostic device, not for medical decisions.",
    ]
    common_validation = {
        "methodology": (f"Nested cross-validation. Outer: {N_SPLITS}-fold StratifiedGroupKFold (shuffle, seed {SEED}), groups = 12-character "
                        f"TCGA patient barcode, zero patient overlap asserted per fold. Inner: {INNER_SPLITS}-fold StratifiedGroupKFold "
                        "GridSearchCV on training folds only (neg log-loss). Z-score, variance filter, SelectKBest and scaler are inside the pipeline "
                        "and refit per fold. Threshold fixed at 0.5. Bootstrap CIs resample donors (2000 draws)."),
        "grouping": "bcr_patient_barcode (281 patients; 16 donors with both tumour and normal; no patient in more than one fold)",
    }
    ext_for_entry = [{"cohort": e["cohort"], "task": e["task"], **{k: e[k] for k in
                      ("n_pos", "n_neg", "roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier", "tn", "fp", "fn", "tp")},
                      "ci95_sample_bootstrap": e["ci95_sample_bootstrap"]} for e in external]
    internal_for_entry = lambda s, n_genes: {  # noqa: E731
        **{k: s[k] for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier", "ece_10bin", "tn", "fp", "fn", "tp", "n_pos", "n_neg")},
        "ci95_donor_bootstrap": s["ci95_donor_bootstrap"], "n": int(len(y)), "n_patients": int(len(set(groups))),
        "validation": f"nested patient-grouped {N_SPLITS}-fold StratifiedGroupKFold OOF, seed {SEED}, threshold 0.5", "n_input_genes": n_genes}

    def source_list() -> list[dict]:
        base = [{"dataset": "TCGA-COAD", "tissue": "colon (bulk)", "description": "TCGA-COAD HiSeqV2 RNA-seq, 278 Primary Tumor + 19 Solid Tissue Normal (all used for the final fit; predictions here are in-sample)",
                 "matrix_file": str(RNA_FILE), "manifest_file": str(MANIFEST_FILE), "id_column": "sampleID", "label_column": "label", "in_training": True}]
        return base

    entries = {}
    # shared-schema model (externally evaluated)
    ext_sources = [{"dataset": acc, "tissue": "colon (bulk)", "description": f"{acc} gene-level microarray expression (probe median per gene), not used in training",
                    "matrix_file": str(EXT_DIR / f"{acc.lower()}_gene_expression.parquet"), "manifest_file": str(EXT_DIR / f"{acc.lower()}_manifest.parquet"),
                    "id_column": "sampleID", "label_column": "label", "in_training": False} for acc in ext]
    ext_ok = len(external) > 0
    min_ext_sens = min((e["sensitivity"] for e in external), default=0.0)
    thr_transfers = min_ext_sens >= 0.8   # fixed 0.5 threshold must retain >= 80% sensitivity on every external task
    elig_shared = Eligibility.READY if (reproduced and ext_ok and thr_transfers) else Eligibility.REQUIRES_VALIDATION
    sh = finals[ID_SHARED]
    entries[ID_SHARED] = ModelEntry(
        model_id=ID_SHARED,
        name="TCGA-COAD RNA-only tumour vs normal tissue, logistic regression (shared-gene schema)",
        engine="tissue", target="Primary Tumor vs Solid Tissue Normal",
        class_labels={"0": "Solid Tissue Normal", "1": "Primary Tumor"}, positive_class=1,
        training_dataset="TCGA-COAD HiSeqV2 RNA-seq (297 samples, 281 patients: 278 Primary Tumor, 19 Solid Tissue Normal); "
                         f"{len(shared_genes)} genes shared with GSE44076 and GSE39582",
        feature_schema={"n_features": len(shared_genes), "features_file": "features.json", "features_sha256": sha256_file(paths_out[ID_SHARED][2]),
                        "feature_type": "gene symbol (HGNC) expression, gene-level",
                        "value_scale": "log2-normalized expression (TCGA HiSeqV2 RSEM log2(x+1) or microarray log2 intensity); the pipeline z-scores each sample across its genes"},
        preprocessing={"version": "1", "description": "All steps inside the pipeline; fitted on training rows only.",
                       "steps": ["RowZScore (per-sample z-score across genes, ddof=0, min_std 1e-6; matches external_validation code)",
                                 f"VarianceThreshold({VARIANCE_THRESHOLD})", f"SelectKBest(f_classif, k={sh['params']['select__k']})", "StandardScaler",
                                 f"LogisticRegression(penalty=l2, C={sh['params']['clf__C']}, class_weight=balanced)"]},
        artifact={"pipeline_file": "pipeline.joblib", "sha256": sha256_file(paths_out[ID_SHARED][1]), "format": "joblib", "library_versions": versions_},
        model_version=MODEL_VERSION, eligibility=elig_shared.value,
        eligibility_reason=(
            f"Reproducible nested patient-grouped CV (OOF ROC-AUC {sel['roc_auc']}, rerun max OOF difference {repro_diff:.1e}) and zero-shot external "
            "evaluation were both performed, and the fixed 0.5 threshold kept at least 80% sensitivity on every external task."
            if elig_shared is Eligibility.READY else
            f"Internal nested patient-grouped CV is reproducible (OOF ROC-AUC {sel['roc_auc']}, rerun max OOF difference {repro_diff:.1e}) and a zero-shot "
            "external evaluation was performed, but the fixed 0.5 threshold does not transfer: ranking is excellent, class calls are not. "
            + "; ".join(f"{e['cohort']} {e['task']} AUC {e['roc_auc']}, sensitivity {e['sensitivity']}, specificity {e['specificity']}" for e in external)
            + ". Scores are ranking scores only; a cohort-specific threshold or recalibration needs labelled data from that platform and has not been validated."),
        score_type="model_score", threshold=DECISION_THRESHOLD,
        metrics={"internal_cv": internal_for_entry(sel, len(shared_genes)), "held_out": None, "external": ext_for_entry, "calibration": cal(sel),
                 "candidate_comparison": {n: {k: results[n][k] for k in ("roc_auc", "pr_auc", "sensitivity", "specificity", "f1", "brier", "ece_10bin")} for n in results},
                 "evaluation_file": str(REPORT_FILE)},
        validation={**common_validation, "external_validation": "performed" if ext_ok else "none", "reproduced": bool(reproduced)},
        limitations=limitations, training_date=now, training_sample_ids_file="training_samples.json",
        explanation={"supported": True, "method": "linear_contributions",
                     "note": "Per-gene log-odds contribution = coefficient x standardized (z-scored, then column-standardized) value for the selected genes "
                             "(equivalent to SHAP LinearExplainer with the training mean as background). It describes the model, not biology."},
        sample_sources=source_list() + ext_sources, schema_version=SCHEMA_VERSION)
    fu = finals[ID_FULL]
    entries[ID_FULL] = ModelEntry(
        model_id=ID_FULL,
        name="TCGA-COAD RNA-only tumour vs normal tissue, logistic regression (full 20,530-gene schema)",
        engine="tissue", target="Primary Tumor vs Solid Tissue Normal",
        class_labels={"0": "Solid Tissue Normal", "1": "Primary Tumor"}, positive_class=1,
        training_dataset="TCGA-COAD HiSeqV2 RNA-seq (297 samples, 281 patients: 278 Primary Tumor, 19 Solid Tissue Normal; 20,530 genes)",
        feature_schema={"n_features": len(full_genes), "features_file": "features.json", "features_sha256": sha256_file(paths_out[ID_FULL][2]),
                        "feature_type": "gene symbol (HGNC) expression, gene-level",
                        "value_scale": "log2-normalized expression (TCGA HiSeqV2 RSEM log2(x+1)); the pipeline z-scores each sample across all 20,530 genes"},
        preprocessing={"version": "1", "description": "All steps inside the pipeline; fitted on training rows only.",
                       "steps": ["RowZScore (per-sample z-score across genes, ddof=0, min_std 1e-6)", f"VarianceThreshold({VARIANCE_THRESHOLD})",
                                 f"SelectKBest(f_classif, k={fu['params']['select__k']})", "StandardScaler",
                                 f"LogisticRegression(penalty=l2, C={fu['params']['clf__C']}, class_weight=balanced)"]},
        artifact={"pipeline_file": "pipeline.joblib", "sha256": sha256_file(paths_out[ID_FULL][1]), "format": "joblib", "library_versions": versions_},
        model_version=MODEL_VERSION, eligibility=Eligibility.REQUIRES_VALIDATION.value,
        eligibility_reason=(
            f"Internal nested patient-grouped CV exists (OOF ROC-AUC {full_summary['roc_auc']}) but no external evaluation could be performed: "
            f"GSE44076 lacks {ov['GSE44076']['tcga_genes_missing_in_external']} and GSE39582 lacks {ov['GSE39582']['tcga_genes_missing_in_external']} of the 20,530 required genes, "
            f"and the required full-gene input (including the per-sample z-score over all genes) cannot be formed. See {ID_SHARED} for the externally evaluated variant."),
        score_type="model_score", threshold=DECISION_THRESHOLD,
        metrics={"internal_cv": internal_for_entry(full_summary, len(full_genes)), "held_out": None, "external": [], "calibration": cal(full_summary),
                 "evaluation_file": str(REPORT_FILE)},
        validation={**common_validation, "external_validation": "none (external cohorts lack required genes)", "reproduced": False, "reproduction_note": "Identical-rerun check was run on the shared-schema candidate only; the full-schema model was evaluated once."},
        limitations=limitations, training_date=now, training_sample_ids_file="training_samples.json",
        explanation={"supported": True, "method": "linear_contributions",
                     "note": "Per-gene log-odds contribution = coefficient x standardized value for the selected genes (equivalent to SHAP LinearExplainer). It describes the model, not biology."},
        sample_sources=source_list(), schema_version=SCHEMA_VERSION)
    for mid, e in entries.items():
        (paths_out[mid][0] / "entry.json").write_text(json.dumps(e.to_dict(), indent=2))

    # ---- evaluation report
    report = {
        "model_ids": [ID_SHARED, ID_FULL], "created_utc": now, "seed": SEED, "git_commit": git_hash(), "versions": versions_,
        "input_files_sha256": {str(p): sha256_file(p) for p in (MANIFEST_FILE, RNA_FILE, *EXT_SRC.values())},
        "external_gene_matrices_sha256": {str(p): sha256_file(p) for p in sorted(EXT_DIR.glob("*.parquet"))},
        "data": {"n_samples": 297, "n_patients": 281, "n_primary_tumor": 278, "n_solid_tissue_normal": 19,
                 "paired_donors_tumor_and_normal": len(set(groups[y == 0]) & set(groups[y == 1])),
                 "excluded_sample_types": "Recurrent/Metastatic and any other type: none present in the aligned manifest (only 2 sample types)",
                 "n_genes_full": len(full_genes), "n_genes_shared_schema": len(shared_genes), "gene_overlap": ov,
                 "caveat": "TCGA has only 19 normals; every normal-class metric rests on 19 samples."},
        "protocol": common_validation,
        "inner_grids": {n: candidates()[n][1] for n in candidates()},
        "candidate_comparison_shared_schema": results,
        "paired_donor_bootstrap_differences_vs_logreg": paired,
        "model_selection": {"rule": sel_rule, "leader_by_auc": leader, "tied_with_leader": tied, "selected_by_rule": selected,
                            "shipped": "logreg_l2", "note": "Logistic regression is shipped as the interpretable linear model; see paired differences."},
        "full_schema_logreg_nested_cv": full_summary,
        "reproducibility": {"rerun_max_abs_oof_difference": repro_diff, "reproduced": bool(reproduced)},
        "final_models": {mid: {"selected_hyperparameters_all_297": finals[mid]["params"], "n_selected_genes": finals[mid]["n_selected"],
                               "n_input_genes": len(finals[mid]["cols"])} for mid in finals},
        "external_zero_shot_shared_schema_model": external,
        "grid_boundary_note": "Chosen C=1.0 is the largest value in the grid and chosen k=50 the smallest; the grid was not extended after seeing results.",
        "external_note": "Frozen final pipeline (fit on all 297 TCGA samples), threshold 0.5, no retraining or recalibration on external data. "
                         "Gene schema is the intersection of gene symbols across TCGA and both platforms (names only, no labels or expression used). "
                         "CIs are sample-level; GSE44076 and GSE39582 have no donor identifiers in the series matrices, and GSE44076 is paired.",
        "final_model_in_sample_metrics_reference_only": in_sample,
        "artifact_sha256": {mid: {"pipeline.joblib": sha256_file(paths_out[mid][1]), "features.json": sha256_file(paths_out[mid][2])} for mid in paths_out},
    }
    scores = {
        "oof_scores": {n: {sid: r(v, 6) for sid, v in zip(sample_ids, oofs[n])} for n in oofs},
        "external_scores_shared_model": {a: {sid: r(v, 6) for sid, v in s.items()} for a, s in ext_scores.items()},
    }
    SAMPLE_SCORES_FILE.parent.mkdir(parents=True, exist_ok=True)
    SAMPLE_SCORES_FILE.write_text(json.dumps(scores, indent=2))
    report["per_sample_scores"] = {"file": str(SAMPLE_SCORES_FILE), "sha256": sha256_file(SAMPLE_SCORES_FILE),
                                   "keys": list(scores), "note": "Kept outside reports/ because it is keyed by sample identifiers."}
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.write_text(json.dumps(report, indent=2))
    logger.info("wrote %s", REPORT_FILE)


if __name__ == "__main__":
    main()
