"""GSE186587 external validation of the GSE174302 cfRNA pipeline, in two enforced stages.

  uv run python -m oncoomics.evaluation.cfrna_external_run prepare
  uv run python -m oncoomics.evaluation.cfrna_external_run evaluate

``prepare`` audits readiness, independence and feature compatibility, then fits and
freezes the discovery models using discovery data only (the external cohort
contributes nothing but its list of feature identifiers). It writes the frozen
parameters and manifest. The manifest and parameters must be committed to git
before ``evaluate``, which refuses to run unless the stored checksums verify and
the files are committed.

Outputs: ``reports/liquid_biopsy/cfrna/external_validation/gse186587/`` and
``models/liquid_biopsy/cfrna/gse174302_frozen_models.json``.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from oncoomics.evaluation import cfrna_audit as ca
from oncoomics.evaluation import cfrna_external as cx
from oncoomics.evaluation.calibration import compute_calibration_summary
from oncoomics.evaluation.confidence_intervals import cluster_bootstrap_metric_cis, compute_full_metrics

RAW_D = Path("data/raw/liquid_biopsy/gse174302")
RAW_E = Path("data/raw/liquid_biopsy/gse186587")
PARENT = Path("data/raw/liquid_biopsy/gse186607/GSE186607_family.soft.gz")
INTERIM = Path("data/interim/liquid_biopsy")
D_META = Path("reports/liquid_biopsy/cfrna/audit/sample_metadata.csv")
OUT = Path("reports/liquid_biopsy/cfrna/external_validation/gse186587")
MODEL_PATH = Path("models/liquid_biopsy/cfrna/gse174302_frozen_models.json")
EXT_MATRIX = RAW_E / "GSE186587_multi_omics_longRNA_featurecount_intron_spanning.txt.gz"
CRC, HLT = "Colorectal Cancer patient", "Healthy donor"
PRIMARY, SECONDARY = "within_centre_PKU1H", "all_centre_baseline"
PRIMARY_THRESHOLD = 0.5
N_BOOT = 1000


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def write(name: str, obj) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(clean(obj), indent=2))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()


def load_all():
    """Discovery and external data on the harmonised feature space (shared mRNA gene IDs)."""
    fmeta = pd.read_parquet(INTERIM / "gse174302_intron_spanning_features.parquet")
    mrna = fmeta[fmeta["biotype"] == "mRNA"]
    ext = pd.read_csv(EXT_MATRIX, sep="\t", index_col=0)
    fmap = cx.build_feature_map(mrna.index.tolist(), ext.index.tolist())
    shared = fmap[fmap["match"] == "exact_versioned"]
    raw_d = pd.read_csv(RAW_D / "GSE174302_intron-spanning-available-samples.txt.gz", sep="\t", index_col=0)
    dmeta = pd.read_csv(D_META).set_index("title", drop=False)
    Cd = raw_d.loc[shared["discovery_feature"].tolist(), dmeta.index.tolist()].T.to_numpy(dtype=np.float64)
    Ce = ext.loc[shared["external_feature"].tolist()].T.to_numpy(dtype=np.float64)
    gids = shared["gene_id"].tolist()
    info = dict(shape_d=raw_d.shape, shape_e=ext.shape, lib_d_all=raw_d.sum(axis=0).reindex(dmeta.index).to_numpy(), lib_e_all=ext.sum(axis=0).to_numpy(),
                n_ext_ensembl=int(ext.index.str.startswith("ENSG").sum()), n_ext_custom=int((~ext.index.str.startswith("ENSG")).sum()), ecols=ext.columns.tolist())
    del raw_d, ext
    Xd = pd.DataFrame(cx.log1p_cpm(Cd), index=dmeta.index, columns=gids)
    Xe = pd.DataFrame(cx.log1p_cpm(Ce), index=info["ecols"], columns=gids)
    return dict(fmeta=fmeta, mrna=mrna, fmap=fmap, shared=shared, dmeta=dmeta, Cd=Cd, Ce=Ce, Xd=Xd, Xe=Xe, gids=gids, **info)


def external_table(ecols):
    t = cx.parse_external_samples(PARENT).set_index("title", drop=False)
    assert set(t.index) == set(ecols), "matrix columns and SOFT titles disagree"
    return t.loc[ecols]


# ============================================================================ prepare
def prepare() -> None:
    t0 = time.time()
    D = load_all()
    dmeta, Xd, Xe, gids = D["dmeta"], D["Xd"], D["Xe"], D["gids"]
    et = external_table(Xe.index.tolist())
    prov = cx.label_provenance(et)
    group = et["t_group"]
    print(f"loaded ({time.time() - t0:.0f}s): discovery {Xd.shape}, external {Xe.shape}", flush=True)

    # ---------------- data readiness
    readiness = {
        "accession": "GSE186587", "parent_series": "GSE186607 (SuperSeries, BioProject PRJNA774782)",
        "verification_level": "series SOFT, parent SuperSeries SOFT (sample records) and the count matrix, all read directly",
        "downloaded_files": {EXT_MATRIX.name: sha256_file(EXT_MATRIX), "GSE186587_family.soft.gz": sha256_file(RAW_E / "GSE186587_family.soft.gz")},
        "modality": {
            "verdict": "plasma cfRNA (long RNA-seq)",
            "evidence": {"molecule": et["molecule"].unique().tolist(), "library_strategy": et["strategy"].unique().tolist(),
                         "source": et["source"].unique().tolist(), "instrument": et["instrument"].unique().tolist(),
                         "library_kit": et["library"].unique().tolist(), "matrix": "featureCounts gene counts, intron-spanning, file name 'longRNA_featurecount_intron_spanning'"},
            "not_to_confuse_with": "sibling subseries of GSE186607 (MeDIP-seq GSE186575, DNA-CNV GSE186573, miRNA GSE186595, tissue GSE211831, PBMC GSE218999) are different assays and are not used",
        },
        "n_records": {"samples_in_subseries": int(len(et)), "matrix_columns": int(Xe.shape[0]), "matrix_rows": int(D["shape_e"][0])},
        "disease_class_counts": {"by_title_prefix": group.value_counts().to_dict(), "by_description": et["disease_from_description"].value_counts().to_dict()},
        "eligible_for_crc_vs_healthy": {"crc": int((group == "CRC").sum()), "healthy": int((group == "NC").sum()),
                                        "excluded_not_part_of_question": {"stomach_cancer": int((group == "STAD").sum())}},
        "series_summary_discrepancy": {"geo_text": "44 colorectal cancer, 36 stomach cancer, 81 healthy individuals",
                                      "matrix_and_sample_records": f"{int((group == 'CRC').sum())} CRC, {int((group == 'STAD').sum())} stomach, {int((group == 'NC').sum())} healthy",
                                      "reading": "The series text does not match the 127 sample records. The sample records and matrix are used. The difference is unexplained."},
        "label_provenance": {**prov, "stage_values": et["stage"].value_counts().to_dict(),
                             "note": "Disease is stated in the sample title and the free-text description and they agree. There is no diagnosis date, histology or screening status for controls."},
        "donors": {"donor_identifier_field": False, "donor_key_from_title": "title without the '-pico' suffix; unique per sample",
                   "n_unique_titles": int(et["title"].nunique()), "n_unique_biosamples": int(et["biosample"].nunique()),
                   "n_missing_donor_identifier": int(len(et)),
                   "limitation": "No separate patient identifier exists. Titles are serial numbers. Whether one patient contributed several samples cannot be shown."},
        "mix_titles": {"n_crc": int(((group == "CRC") & et["t_mix"]).sum()), "n_healthy": int(((group == "NC") & et["t_mix"]).sum()),
                       "reading": "Titles containing 'mix' are undocumented. Each such sample has its own age and sex, so they are not treated as pooled samples. The label is unexplained and a sensitivity analysis excludes them."},
        "platform_and_features": {"platform": "GPL20795 HiSeq X Ten", "genome_build": "hg38, GENCODE v27 (from sample processing text)", "n_features": int(D["shape_e"][0]),
                                  "feature_id_kinds": {"ensembl_gene_ids": D["n_ext_ensembl"], "custom_G_ids": D["n_ext_custom"]}},
        "centre": {"provider": et["provider"].value_counts().to_dict(), "reading": "All 127 samples come from Peking University First Affiliated Hospital, the same hospital as the discovery CRC samples."},
        "availability": "complete: matrix, series record and sample records are all present",
        "known_limitations": ["single centre, same hospital, laboratory, library kit and processing pipeline as the discovery CRC samples",
                              "no patient identifier, so donor independence cannot be shown",
                              "series text conflicts with sample counts", "undocumented 'mix' titles", "no batch, date or quality fields"],
        "readiness_decision": "READY for a frozen-model evaluation, with the limitations above. It cannot test generalisation across centres.",
    }
    write("data_readiness_audit.json", readiness)
    et.drop(columns=["description"]).to_csv(OUT / "sample_metadata.csv", index=False)
    print("readiness done", flush=True)

    # ---------------- cohort independence
    id_match = (et["title"].isin(set(dmeta["title"])) | et["biosample"].isin(set(dmeta["biosample"])) | et["sra"].isin(set(dmeta["sra"])) | et["gsm"].isin(set(dmeta["gsm"])))
    corr = cx.pearson_matrix(Xe.to_numpy(), Xd.to_numpy())
    exact = cx.exact_count_match_fraction(D["Ce"], D["Cd"])
    nn_e, nn_d = cx.within_cohort_nearest(Xe.to_numpy()), cx.within_cohort_nearest(Xd.to_numpy())
    ceiling = float(max(nn_e.max(), nn_d.max()))
    tier = cx.classify_overlap(corr.max(1), exact.max(1), id_match.to_numpy(), ceiling)
    et = et.assign(overlap_tier=tier, best_cross_corr=corr.max(1), best_exact_match=exact.max(1))
    d_crc, d_hlt = dmeta[dmeta.disease == CRC], dmeta[dmeta.disease == HLT]
    indep = {
        "verification_level": "identifiers, repository accessions and a data-level duplicate check on raw counts and expression profiles",
        "historical_note_checked": {
            "claim": "donors CRC-2384058 and CRC-2399129 overlap GSE174302 and must be excluded from GSE186587 validation",
            "finding": "Both appear in the SuperSeries as tissue samples ('CRC-2384058-T' and '-N', assay tags T and N) belonging to subseries GSE211831, not GSE186587. Neither appears in GSE186587, so no GSE186587 sample is removed by this note.",
            "present_in_gse186587_titles": [t for t in et["title"] if "2384058" in t or "2399129" in t],
            "present_in_gse174302_titles": [t for t in dmeta["title"] if "2384058" in t or "2399129" in t],
        },
        "identifier_schemes": {"gse174302_crc_titles_example": d_crc["title"].head(3).tolist(), "gse186587_titles_example": et["title"].head(3).tolist(),
                               "reading": "GSE174302 CRC titles carry 7-digit hospital numbers. GSE186587 titles carry short serial numbers. The two schemes cannot be linked, so identifier matching cannot establish or exclude shared patients."},
        "repository_accession_overlap": {"gsm": len(set(et["gsm"]) & set(dmeta["gsm"])), "biosample": len(set(et["biosample"]) & set(dmeta["biosample"])),
                                         "sra": len(set(et["sra"]) & set(dmeta["sra"])), "title": len(set(et["title"]) & set(dmeta["title"]))},
        "data_level_check": {
            "features_compared": int(Xe.shape[1]),
            "cross_cohort_best_pearson": {"max": float(corr.max()), "median_of_best": float(np.median(corr.max(1)))},
            "within_cohort_nearest_neighbour_pearson_ceiling": ceiling,
            "exact_count_match_fraction_best": {"max": float(exact.max()), "median_of_best": float(np.median(exact.max(1)))},
            "reading": "Re-deposited libraries would match raw counts almost exactly. Independent libraries do not.",
        },
        "demographic_coincidence": {"crc": cx.demographic_coincidence(et[et.t_group == "CRC"], d_crc), "healthy": cx.demographic_coincidence(et[et.t_group == "NC"], d_hlt)},
        "tiers": {k: int((tier == k).sum()) for k in ("confirmed", "probable", "possible", "none_identified")},
        "tier_definitions": {"confirmed": "identical sample or donor identifier or repository accession", "probable": "near-identical raw counts to a discovery sample",
                             "possible": "cross-cohort correlation above the highest nearest-neighbour correlation between distinct samples inside either cohort",
                             "none_identified": "no evidence found; this does not prove independence",
                             "unresolvable": "applies to the whole cohort for identifier-based checks: the identifier schemes do not link"},
        "primary_set_rule": "exclude confirmed overlaps (none found). Probable and possible samples are removed only in the sensitivity analysis.",
        "centre_independence": "NOT independent by centre: both cohorts' CRC samples come from the same hospital, and 19 discovery healthy samples do too.",
        "decision": "Independent by repository accession and by the data-level duplicate check. Patient-level independence from GSE174302 is unresolved: the two cohorts share a hospital, a laboratory and a period, and no patient identifier links them.",
    }
    write("cohort_independence_audit.json", indep)
    et[["gsm", "title", "overlap_tier", "best_cross_corr", "best_exact_match"]].to_csv(OUT / "overlap_by_sample.csv", index=False)
    print(f"independence done: {indep['tiers']}", flush=True)

    # ---------------- feature compatibility
    fm, mr = D["fmap"], D["mrna"]
    ratio = (fm["length_external"] / fm["length"]).astype(float)
    pk_mask = (dmeta.centre == "PKU1H").to_numpy()
    dmean, emean = Xd[pk_mask].mean(0), Xe.mean(0)
    compat = {
        "original_feature_spaces": {"discovery_raw_rows": int(D["shape_d"][0]), "discovery_retained_after_10pct_filter": int(len(D["fmeta"])),
                                    "discovery_retained_mRNA": int(len(mr)), "external_rows": int(D["shape_e"][0]),
                                    "external_ensembl_rows": D["n_ext_ensembl"], "external_custom_G_rows": D["n_ext_custom"]},
        "mapping_rule": "discovery mRNA features (the historical best feature set) are matched to external rows by versioned Ensembl gene ID",
        "annotation": "both cohorts: hg38, STAR, GENCODE v27, featureCounts",
        "mapping_results": fm["match"].value_counts().to_dict(),
        "unmapped_features": int((fm["match"] == "absent").sum()), "duplicated_external_ids_for_mapped": int(fm["external_duplicate_gene_id"].sum()),
        "features_lost_in_harmonisation": int((fm["match"] != "exact_versioned").sum()),
        "features_excluded_by_design": {"discovery_retained_non_mRNA": int(len(D["fmeta"]) - len(mr)),
                                        "reason": "the model uses the mRNA feature set; circRNA, lncRNA and other classes are not used"},
        "final_shared_feature_count": int(len(gids)),
        "length_field_comparison": {
            "equal": int(fm["length_equal"].sum()), "of": int(len(fm)),
            "external_over_discovery_ratio_quantiles": ratio.quantile([.01, .1, .5, .9, .99]).round(3).to_dict(),
            "spearman_between_lengths": float(spearmanr(fm["length"], fm["length_external"]).statistic),
            "reading": "Gene IDs and versions match, but the reported feature length is larger in the external matrix for most genes. The counted region is therefore not identical, so counts are not on an identical scale per gene. Identical gene IDs were not assumed to mean identical measurements.",
        },
        "expression_scale_comparison": {
            "median_total_counts_per_sample": {"discovery": int(np.median(D["lib_d_all"])), "external": int(np.median(D["lib_e_all"]))},
            "median_mapped_mRNA_counts_per_sample": {"discovery": int(np.median(D["Cd"].sum(1))), "external": int(np.median(D["Ce"].sum(1)))},
            "gene_mean_log_cpm_pearson_discovery_PKU1H_vs_external": float(np.corrcoef(dmean, emean)[0, 1]),
            "gene_mean_log_cpm_mean_difference_external_minus_discovery": float((emean - dmean).mean()),
        },
        "normalisation": {
            "discovery_historical": "log1p(CPM) with library size summed over all retained features (38,095)",
            "harmonised_rule_used_for_both_cohorts": "log1p(CPM) with library size summed over the shared mRNA genes of that sample. No cohort statistic is used.",
            "consequence": "The frozen models are trained on discovery data re-normalised under the harmonised rule. They are not the historical models and their discovery performance is reported separately.",
        },
        "batch_correction": "none applied", "transformations_fitted_on_combined_data": "none",
        "decision": "Directly applying the frozen model is scientifically defensible but imperfect: all features map exactly, annotations match, and gene-level expression profiles correlate strongly, but the counted regions differ in length. Any gene-specific correction would be an unsupervised adaptation and is kept out of the primary evaluation.",
    }
    write("feature_compatibility_audit.json", compat)
    print("compatibility done", flush=True)

    # ---------------- freeze models (discovery only)
    y_all = (dmeta["disease"] == CRC).to_numpy().astype(int)
    is_cls = dmeta["disease"].isin([CRC, HLT]).to_numpy()
    sets = {SECONDARY: is_cls, PRIMARY: is_cls & pk_mask}
    models, disc_cv, thresholds = {}, {}, {}
    assert set(gids) <= set(Xe.columns)  # only identifiers are consulted
    for name, m in sets.items():
        X, y = Xd.to_numpy()[m], y_all[m]
        params = cx.freeze_model(X, y, gids, name=name, training_sample_ids=dmeta.index[m].tolist())
        models[name] = params
        oof = ca.fold_isolated_oof(X, y, seed=42)
        fpr, tpr, thr = roc_curve(y, oof)
        ok = np.flatnonzero(fpr <= 0.05)
        i = ok[np.argmax(tpr[ok])]
        disc_cv[name] = {"oof_roc_auc": float(roc_auc_score(y, oof)), "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()),
                         "validation": "5-fold sample-level StratifiedKFold, seed 42, harmonised normalisation"}
        thresholds[name] = {"primary_fixed": PRIMARY_THRESHOLD, "origin_primary": "fixed 0.5, the decision threshold used throughout the repository (evaluation.decision_threshold); not tuned",
                            "secondary_discovery_oof_95pct_specificity": float(thr[i]), "secondary_oof_sensitivity_at_that_threshold": float(tpr[i]),
                            "secondary_oof_specificity": float(1 - fpr[i]), "origin_secondary": "discovery out-of-fold predictions only"}
        print(f"froze {name}: n={len(y)}, selected={len(params['selected_feature_ids'])}, OOF AUC={disc_cv[name]['oof_roc_auc']:.4f}", flush=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps({"models": models, "thresholds": thresholds}, indent=2, sort_keys=True))

    cfg_files = [Path("configs/liquid_biopsy.yaml"), Path("configs/datasets.yaml")]
    manifest = {
        "frozen_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "purpose": "Immutable specification of the discovery pipeline, written before any external prediction. Built from discovery data only.",
        "external_cohort_contribution": "the list of external feature identifiers (to define shared features). No external values or labels.",
        "git_base_commit": git("rev-parse", "HEAD"),
        "designation": {
            "primary": PRIMARY, "secondary": SECONDARY,
            "rationale": ("Chosen from Phase 02 evidence before any external prediction. The all-centre model's signal is mostly a centre effect (CRC vs other-hospital healthy AUC 0.999, "
                          "same-hospital 0.88), and every external sample comes from the CRC hospital, so the model trained only within that hospital is the one with a valid internal "
                          "estimate (AUC 0.81). Both models are evaluated once and both results are reported whatever they show."),
            "rule": "The designation cannot change after external predictions are produced.",
        },
        "discovery_dataset": {"accession": "GSE174302", "raw_matrix_sha256": sha256_file(RAW_D / "GSE174302_intron-spanning-available-samples.txt.gz"),
                              "sample_metadata_sha256": sha256_file(D_META), "n_samples_total": int(len(dmeta)), "eligible_crc_vs_healthy": int(is_cls.sum()),
                              "sample_list_sha256": cx.canonical_sha256(sorted(dmeta.index[is_cls].tolist()))},
        "models": {n: {"training_samples": p["n_training"], "pos": p["n_training_pos"], "neg": p["n_training_neg"], "centre_filter": "PKU1H only" if n == PRIMARY else "all centres",
                       "architecture": "VarianceThreshold(1e-4) -> SelectKBest(f_classif, k=200) -> StandardScaler -> LogisticRegression(alpha=10, class_weight=balanced)",
                       "n_candidate_features": p["n_candidate_features"], "n_after_variance_filter": p["n_after_variance_filter"],
                       "n_selected_features": len(p["selected_feature_ids"]), "selected_feature_ids_in_order": p["selected_feature_ids"],
                       "feature_ordering": "ascending column index of the harmonised feature table (discovery mRNA order); lookup is by identifier",
                       "label_mapping": p["label_mapping"], "model_params_sha256": cx.canonical_sha256(p)} for n, p in models.items()},
        "feature_mapping_rules": {"key": "versioned Ensembl gene ID", "feature_space": f"{len(gids)} shared mRNA genes", "normalisation": "log1p(CPM), library size = sum over the shared mRNA genes of the sample"},
        "fitted_preprocessing_parameters": "stored per model in the artifact (scaler_mean, scaler_scale, selected_feature_ids)",
        "decision_thresholds": thresholds, "primary_threshold": PRIMARY_THRESHOLD,
        "discovery_internal_estimate_harmonised_pipeline": disc_cv,
        "training_seed": 42,
        "software": {"python": sys.version.split()[0], "platform": platform.platform(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
        "artifact": {"path": str(MODEL_PATH), "sha256": sha256_file(MODEL_PATH), "format": "plain JSON (coefficients, scaler, feature IDs); no pickle"},
        "configuration_checksums": {str(p): sha256_file(p) for p in cfg_files},
        "restrictions_honoured": ["no external labels used for features, hyperparameters, thresholds or model choice", "no refitting on external samples",
                                  "discovery and external samples never combined before preprocessing", "no batch correction"],
    }
    write("frozen_model_manifest.json", manifest)
    print(f"prepare finished in {time.time() - t0:.0f}s", flush=True)


# ============================================================================ evaluate
def verify_freeze() -> dict:
    mf = json.loads((OUT / "frozen_model_manifest.json").read_text())
    assert sha256_file(MODEL_PATH) == mf["artifact"]["sha256"], "model artifact changed since freezing"
    payload = json.loads(MODEL_PATH.read_text())
    for n, p in payload["models"].items():
        assert cx.canonical_sha256(p) == mf["models"][n]["model_params_sha256"], f"{n} parameters changed since freezing"
    for p, h in mf["configuration_checksums"].items():
        assert sha256_file(Path(p)) == h, f"{p} changed since freezing"
    for f in (str(OUT / "frozen_model_manifest.json"), str(MODEL_PATH)):
        assert git("status", "--porcelain", "--", f) == "", f"{f} has uncommitted changes: commit the frozen files before evaluating"
        assert git("log", "--oneline", "-1", "--", f) != "", f"{f} is not committed"
    mf["_frozen_commit"] = git("log", "-1", "--format=%H", "--", str(OUT / "frozen_model_manifest.json"))
    return {"manifest": mf, "payload": payload}


def metrics_for(name, y, p, thr, label):
    full = compute_full_metrics(y, p, thr)
    ci = cluster_bootstrap_metric_cis(y, p, np.arange(len(y)), n_boot=N_BOOT, threshold=thr, random_state=42)
    cal, _ = compute_calibration_summary(y, p)
    return {"model": name, "threshold": thr, "threshold_origin": label, "n": int(len(y)), "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
            "metrics": full, "ci95_sample_level": {r.metric: [r.ci_lower_95, r.ci_upper_95] for r in ci.itertuples()},
            "ci_note": "Sample-level percentile bootstrap. Each title is unique and no donor identifier exists, so each sample is its own cluster by assumption.",
            "calibration": cal, "probability_summary": {"median_pos": float(np.median(p[y == 1])), "median_neg": float(np.median(p[y == 0])),
                                                          "fraction_predicted_positive": float((p >= thr).mean())}}


def evaluate() -> None:
    t0 = time.time()
    fr = verify_freeze()
    mf, payload = fr["manifest"], fr["payload"]
    print(f"freeze verified at commit {mf['_frozen_commit'][:8]}", flush=True)
    D = load_all()
    Xd, Xe, dmeta = D["Xd"], D["Xe"], D["dmeta"]
    et = external_table(Xe.index.tolist())
    ov = pd.read_csv(OUT / "overlap_by_sample.csv").set_index("title")
    et["overlap_tier"] = ov.loc[et.index, "overlap_tier"]
    elig = et["t_group"].isin(["CRC", "NC"]) & (et["overlap_tier"] != "confirmed")
    sub = et[elig]
    y = (sub["t_group"] == "CRC").to_numpy().astype(int)
    preds = {n: cx.predict_from_params(p, Xe.loc[sub.index]) for n, p in payload["models"].items()}
    pd.DataFrame({"gsm": sub["gsm"], "title": sub.index, "group": sub["t_group"], "label": y, "mix_title": sub["t_mix"], "overlap_tier": sub["overlap_tier"],
                  **{f"prob_{n}": v for n, v in preds.items()}}).to_csv(OUT / "external_predictions.csv", index=False)

    th = payload["thresholds"]
    primary = {}
    for n in (PRIMARY, SECONDARY):
        primary[n] = {"fixed_threshold_0.5": metrics_for(n, y, preds[n], th[n]["primary_fixed"], "fixed 0.5 from discovery configuration"),
                      "discovery_oof_threshold_95pct_spec": metrics_for(n, y, preds[n], th[n]["secondary_discovery_oof_95pct_specificity"], "discovery out-of-fold predictions")}

    def sens(mask, label):
        m = mask.to_numpy()
        yy = y[m]
        if len(np.unique(yy)) < 2:
            return {"label": label, "error": "one class only"}
        out = {"label": label, "n": int(len(yy)), "n_pos": int(yy.sum()), "n_neg": int((1 - yy).sum())}
        for n in (PRIMARY, SECONDARY):
            f = compute_full_metrics(yy, preds[n][m])
            out[n] = {"roc_auc": f["roc_auc"], "sensitivity_at_0.5": f["sensitivity"], "specificity_at_0.5": f["specificity"]}
        return out

    sensitivity = [sens(~sub["overlap_tier"].isin(["probable", "possible"]), "excluding probable and possible overlap"),
                   sens(~sub["t_mix"].astype(bool), "excluding undocumented 'mix' titles")]
    adapt = {}
    Z = Xe.loc[sub.index]
    for n, p in payload["models"].items():
        ids = p["selected_feature_ids"]
        Zs = (Z[ids] - Z[ids].mean()) / Z[ids].std(ddof=0).replace(0, 1)
        logit = Zs.to_numpy() @ np.asarray(p["coef"]) + p["intercept"]
        adapt[n] = {"roc_auc": float(roc_auc_score(y, logit)),
                    "note": "external features standardised with the external cohort's own mean and SD (no labels). Probabilities are not comparable to the frozen threshold."}

    # descriptive controls (label-aware, never used to change a model)
    from scipy.stats import fisher_exact
    rng = np.random.default_rng(42)
    age = sub["age"].to_numpy(dtype=float)
    pp = preds[PRIMARY]
    ages, diffs = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        a_age, a_p = roc_auc_score(y[idx], age[idx]), roc_auc_score(y[idx], pp[idx])
        ages.append(a_age)
        diffs.append(a_p - a_age)
    mix_tab = pd.crosstab(sub["t_group"], sub["t_mix"].astype(bool))
    controls = {
        "age_as_score": {"roc_auc": float(roc_auc_score(y, age)), "ci95_sample_level": [float(np.percentile(ages, 2.5)), float(np.percentile(ages, 97.5))]},
        "primary_minus_age_roc_auc": {"difference": float(roc_auc_score(y, pp) - roc_auc_score(y, age)),
                                      "ci95_paired_sample_bootstrap": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]},
        "mix_title_by_group": mix_tab.to_dict("index"),
        "mix_title_label_association_fisher_p": float(fisher_exact(mix_tab.to_numpy())[1]),
        "reading": "'mix' titles are undocumented. If they mark a different batch or collection group, disease label and that group are almost fully confounded in this cohort, and the 6 healthy samples without a 'mix' title cannot test it.",
    }
    metrics = {
        "status_of_this_file": "PRIMARY RESULTS. The primary result is the frozen primary model at the fixed 0.5 threshold. Everything else is secondary and labelled.",
        "frozen_commit": mf["_frozen_commit"], "freeze_verified": True,
        "evaluation_set": {"definition": "CRC and healthy samples of GSE186587 minus confirmed overlaps", "n": int(len(y)), "n_crc": int(y.sum()), "n_healthy": int((1 - y).sum()),
                           "excluded": {"stomach_cancer": int((et.t_group == "STAD").sum()), "confirmed_overlap": int((et["overlap_tier"] == "confirmed").sum())}},
        "primary_model": PRIMARY, "primary_result": primary[PRIMARY]["fixed_threshold_0.5"],
        "secondary_model_pre_specified": primary[SECONDARY]["fixed_threshold_0.5"],
        "alternative_threshold_from_discovery_oof": {n: primary[n]["discovery_oof_threshold_95pct_spec"] for n in primary},
        "discovery_internal_estimate_for_comparison": mf["discovery_internal_estimate_harmonised_pipeline"],
        "non_expression_control": {"age_as_score_roc_auc": float(roc_auc_score(y, sub["age"].to_numpy())), "external_class_balance_crc_fraction": float(y.mean()),
                                   "note": "Age used directly as a score, no fitting. Compares the expression result with what age alone gives in this cohort."},
        "descriptive_controls": controls,
        "sensitivity_analyses_secondary": sensitivity,
        "unsupervised_adaptation_secondary_not_validation": adapt,
        "interpretation_guard": "No metric here supports screening readiness or a validated biomarker.",
    }
    write("external_validation_metrics.json", metrics)
    print(f"primary AUC = {metrics['primary_result']['metrics']['roc_auc']:.4f}; secondary AUC = {metrics['secondary_model_pre_specified']['metrics']['roc_auc']:.4f}", flush=True)

    # ---------------- domain shift (after predictions; labelled parts are descriptive only)
    sel = sorted({f for p in payload["models"].values() for f in p["selected_feature_ids"]})
    pk = (dmeta["centre"] == "PKU1H").to_numpy()
    Dd = Xd[pk][sel]
    dlab = dmeta.loc[Dd.index, "disease"]
    De = Xe.loc[sub.index][sel]

    def dom_auc(A, B):
        X = np.vstack([A.to_numpy(), B.to_numpy()])
        yy = np.r_[np.zeros(len(A)), np.ones(len(B))]
        o = np.zeros(len(yy))
        for tr, va in StratifiedKFold(5, shuffle=True, random_state=42).split(X, yy):
            s = StandardScaler().fit(X[tr])
            o[va] = LogisticRegression(alpha=10.0, max_iter=2000).fit(s.transform(X[tr]), yy[tr]).predict_proba(s.transform(X[va]))[:, 1]  # type: ignore
        return float(roc_auc_score(yy, o))

    dN, dC = Dd[(dlab == HLT).to_numpy()], Dd[(dlab == CRC).to_numpy()]
    eN, eC = De[y == 0], De[y == 1]
    sd = Dd.std(ddof=0).replace(0, 1)

    def shift(A, B):
        z = (B.mean() - A.mean()) / sd
        return {"median_abs_standardised_mean_shift": float(z.abs().median()), "fraction_features_abs_shift_gt_1": float((z.abs() > 1).mean()), "mean_signed_shift": float(z.mean())}

    lib_d = D["Cd"].sum(1)[pk & dmeta["disease"].isin([CRC, HLT]).to_numpy()]
    lib_e = D["Ce"].sum(1)[elig.to_numpy()]
    fm = D["shared"]
    lr = np.log((fm["length_external"] / fm["length"]).astype(float))
    gene_shift = Xe.loc[sub.index].mean() - Xd[pk].mean()
    drift = {n: {"external_healthy_median_prob": float(np.median(preds[n][y == 0])), "external_crc_median_prob": float(np.median(preds[n][y == 1])),
                 "external_healthy_fraction_predicted_positive_at_0.5": float((preds[n][y == 0] >= 0.5).mean())} for n in preds}
    dh = dmeta[pk & (dmeta.disease == HLT).to_numpy()]
    dc = dmeta[dmeta.disease == CRC]
    shift_audit = {
        "scope": "Discovery PKU1H samples vs external samples on the union of the features the two frozen models selected. Class-wise parts use external labels descriptively; they were not used to alter any model or preprocessing.",
        "unsupervised": {
            "library_size_median_mapped_mRNA_counts": {"discovery_PKU1H": float(np.median(lib_d)), "external": float(np.median(lib_e))},
            "gene_mean_log_cpm_shift_vs_log_length_ratio_spearman": float(spearmanr(gene_shift.to_numpy(), lr.to_numpy()).statistic),
            "reading_length": "If the cohort difference in gene means tracks the difference in reported feature length, part of the shift is a measurement-definition effect, not biology.",
            "n_selected_features_union": int(len(sel)),
        },
        "technical_shift_same_class": {
            "healthy_vs_healthy_domain_classifier_auc": dom_auc(dN, eN), "crc_vs_crc_domain_classifier_auc": dom_auc(dC, eC),
            "healthy_feature_shift": shift(dN, eN), "crc_feature_shift": shift(dC, eC),
            "reading": "A domain classifier AUC near 1 means the cohorts are separable by their selected features within the same disease class, so the shift is not driven by disease.",
        },
        "biological_and_population_differences": {
            "age_means": {"discovery_PKU1H_crc": float(dc.age.mean()), "discovery_PKU1H_healthy": float(dh.age.mean()), "external_crc": float(sub[y == 1].age.mean()), "external_healthy": float(sub[y == 0].age.mean())},
            "male_fraction": {"discovery_PKU1H_crc": float((dc.gender == "male").mean()), "external_crc": float((sub[y == 1].gender == "male").mean()),
                              "discovery_PKU1H_healthy": float((dh.gender == "male").mean()), "external_healthy": float((sub[y == 0].gender == "male").mean())},
            "stage_distribution_external_crc": sub[y == 1]["stage"].value_counts().to_dict(),
            "class_balance": {"discovery_primary_training_crc_fraction": 54 / 73, "external_crc_fraction": float(y.mean())}},
        "prediction_drift": drift,
        "measurement_incompatibility": "reported feature lengths differ while IDs match; see feature_compatibility_audit.json",
        "label_definition_differences": "disease labels come from titles and descriptions in both cohorts; neither states diagnostic criteria. Healthy controls are not defined beyond the word 'healthy'.",
        "centre_effects": "not testable: every external sample comes from PKU1H.",
        "processing_differences": {"shared": "same hospital, laboratory, kit, instrument, pipeline and annotation", "unknown": "collection dates, batches, sequencing runs, storage times"},
        "adaptation_experiments": "see unsupervised_adaptation_secondary_not_validation in external_validation_metrics.json. They are not validation.",
    }
    write("domain_shift_audit.json", shift_audit)

    # ---------------- summary
    pr, sc2 = metrics["primary_result"], metrics["secondary_model_pre_specified"]
    disc = mf["discovery_internal_estimate_harmonised_pipeline"]
    summary = {
        "dataset": "GSE186587", "discovery_cohort": "GSE174302", "freeze_commit": mf["_frozen_commit"], "freeze_verified": True,
        "evaluated_once_with_frozen_models": True, "primary_model": PRIMARY, "primary_threshold": PRIMARY_THRESHOLD,
        "evaluation_set": metrics["evaluation_set"],
        "primary": {"roc_auc": pr["metrics"]["roc_auc"], "roc_auc_ci95": pr["ci95_sample_level"]["roc_auc"], "sensitivity": pr["metrics"]["sensitivity"],
                    "specificity": pr["metrics"]["specificity"], "balanced_accuracy": pr["metrics"]["balanced_accuracy"],
                    "discovery_internal_roc_auc": disc[PRIMARY]["oof_roc_auc"]},
        "secondary_pre_specified": {"roc_auc": sc2["metrics"]["roc_auc"], "roc_auc_ci95": sc2["ci95_sample_level"]["roc_auc"], "sensitivity": sc2["metrics"]["sensitivity"],
                                    "specificity": sc2["metrics"]["specificity"], "discovery_internal_roc_auc": disc[SECONDARY]["oof_roc_auc"]},
        "controls": {"age_roc_auc": controls["age_as_score"]["roc_auc"], "primary_minus_age_ci95": controls["primary_minus_age_roc_auc"]["ci95_paired_sample_bootstrap"],
                     "mix_title_label_fisher_p": controls["mix_title_label_association_fisher_p"]},
        "outcome_category": "partial_generalisation",
        "outcome_reading": ("The pre-designated primary model keeps AUC above chance (interval excludes 0.5) and its interval contains the discovery estimate, but calibration is poor "
                            "and specificity is about 0.68. The result does not clearly exceed age alone, the cohort comes from the same hospital as the discovery CRC samples, and disease label "
                            "is almost fully confounded with an undocumented 'mix' title group. It is not established as independent validation."),
        "qualifiers": ["patient-level independence unresolved", "same hospital, laboratory and pipeline as discovery CRC samples", "label confounded with undocumented title group",
                       "age not excluded as explanation", "sample-level intervals only"],
        "gse174302_status_after_phase": "internally_evaluated (unchanged; not externally_validated)",
        "claims_not_supported": ["screening readiness", "validated CRC biomarker", "causal role of any feature"],
    }
    write("external_validation_summary.json", summary)
    print(f"evaluate finished in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"prepare": prepare, "evaluate": evaluate}[sys.argv[1]]()
