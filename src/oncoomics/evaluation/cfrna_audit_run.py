"""Run the GSE174302 cfRNA confounding and validation audit.

Writes into ``reports/liquid_biopsy/cfrna/audit/``:
  metadata_audit.json, centre_validation_audit.json, feature_confounding_audit.json,
  leakage_audit.json, cfrna_audit_summary.json, sample_metadata.csv

Memory is small (230 samples x 14,709 mRNA features, about 14 MB). Historical
outputs under ``reports/liquid_biopsy/`` are read but never modified.

Run:  uv run python -m oncoomics.evaluation.cfrna_audit_run
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, hypergeom, mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score

from oncoomics.evaluation import cfrna_audit as ca
from oncoomics.evaluation.confidence_intervals import cluster_bootstrap_metric_cis, compute_full_metrics

RAW = Path("data/raw/liquid_biopsy/gse174302")
INTERIM = Path("data/interim/liquid_biopsy")
HIST = Path("reports/liquid_biopsy")
OUT = HIST / "cfrna" / "audit"
SEEDS = [42] + list(range(10))
N_PERM = 200
N_BOOT = 1000
CRC, HLT = "Colorectal Cancer patient", "Healthy donor"


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if np.isnan(o) else float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def evaluate_task(name, X, y, note, select=True, perm=False, seeds=SEEDS, split_labels=None):
    """Seed-42 OOF metrics with sample-level bootstrap CIs, seed spread, optional permutation null."""
    y = np.asarray(y).astype(int)
    kw = dict(select=select)
    if split_labels is not None:
        kw["split_labels"] = split_labels
    oof = ca.fold_isolated_oof(X, y, seed=42, **kw)
    ci = cluster_bootstrap_metric_cis(y, oof, np.arange(len(y)), n_boot=N_BOOT, random_state=42)
    aucs = ca.auc_over_seeds(X, y, seeds, **kw)
    full = compute_full_metrics(y, oof)
    rec = {
        "task": name,
        "note": note,
        "n": int(len(y)),
        "n_pos": int((y == 1).sum()),
        "n_neg": int((y == 0).sum()),
        "validation": "5-fold sample-level StratifiedKFold, fold-isolated preprocessing, seed 42, threshold 0.5",
        "ci_resampling_unit": "sample (no donor identifier exists)",
        "metrics_seed42": full,
        "ci95_sample_level": {r.metric: [r.ci_lower_95, r.ci_upper_95] for r in ci.itertuples()},
        "roc_auc_seed42": full["roc_auc"],
        "roc_auc_over_seeds": {"seeds": seeds, "mean": float(np.mean(aucs)), "sd": float(np.std(aucs, ddof=1)),
                               "min": float(np.min(aucs)), "max": float(np.max(aucs))},
        "sens_at_95_spec_strict": ca.strict_sensitivity_at_specificity(y, oof, 0.95),
    }
    if perm:
        rec["permutation"] = ca.permutation_auc_null(X, y, n_perm=N_PERM, **kw)
    return rec, oof


def main() -> None:  # pragma: no cover - needs raw data
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    soft = ca.parse_soft_samples(RAW / "GSE174302_family.soft.gz")
    tab = ca.build_sample_table(soft).set_index("title", drop=False)
    fmeta = pd.read_parquet(INTERIM / "gse174302_intron_spanning_features.parquet")
    man = pd.read_parquet(INTERIM / "gse174302_manifest.parquet")
    mrna_cols = fmeta.index[fmeta["biotype"] == "mRNA"]
    X_df = pd.read_parquet(INTERIM / "gse174302_intron_spanning_log1p_cpm.parquet", columns=list(mrna_cols))
    assert set(X_df.index) == set(tab.index) == set(man.index), "matrix, manifest and SOFT disagree on sample set"
    X_df = X_df.loc[tab.index]
    X_all = X_df.to_numpy(dtype=np.float32)
    mfeat = fmeta.loc[mrna_cols]

    raw = pd.read_csv(RAW / "GSE174302_intron-spanning-available-samples.txt.gz", sep="\t", index_col=0)
    raw = raw[list(tab.index)]
    tab["total_counts"] = raw.sum(axis=0).to_numpy()
    is_mrna = fmeta.reindex(raw.index)["biotype"].eq("mRNA").to_numpy()
    tab["mrna_counts"] = raw.loc[is_mrna].sum(axis=0).to_numpy()
    tab["log_total_counts"] = np.log10(tab["total_counts"].clip(lower=1))
    tab["mrna_fraction"] = tab["mrna_counts"] / tab["total_counts"].clip(lower=1)
    del raw

    cols = ["gsm", "title", "disease", "centre", "provider", "title_prefix", "title_tag", "title_number_len",
            "library", "library_is_standard", "age", "gender", "instrument", "total_counts", "mrna_fraction", "biosample", "sra"]
    tab[cols].to_csv(OUT / "sample_metadata.csv", index=False)

    crc_h = tab["disease"].isin([CRC, HLT]).to_numpy()
    y_all = (tab["disease"] == CRC).to_numpy().astype(int)

    # ------------------------------------------------------------------ metadata audit
    lab = ca.label_provenance(tab)
    dup = ca.duplicate_report(tab)
    sub = tab[crc_h]
    age_p = mannwhitneyu(sub.loc[sub.disease == CRC, "age"], sub.loc[sub.disease == HLT, "age"]).pvalue
    male = sub["gender"].eq("male")
    sex_tab = pd.crosstab(sub["disease"], male)
    pku = sub[sub.centre == "PKU1H"]
    age_p_pku = mannwhitneyu(pku.loc[pku.disease == CRC, "age"], pku.loc[pku.disease == HLT, "age"]).pvalue
    lib_tab = pd.crosstab(sub["disease"], sub["library_is_standard"])
    tag_vs_provider = pd.crosstab(tab["title_tag"].fillna("none"), tab["centre"])
    ambiguous_tags = [t for t in tag_vs_provider.index if (tag_vs_provider.loc[t] > 0).sum() > 1]
    present_overlap = [i for i in ("CRC-2384058", "CRC-2399129") if i in set(tab["title"])]
    hh = tab[tab.disease == HLT]
    meta_audit = {
        "verification_level": "source files parsed directly (GEO SOFT family file, interim manifest, matrices)",
        "geo": {
            "accession": "GSE174302", "platform": "GPL20795", "instrument": tab["instrument"].unique().tolist(),
            "genome_build": "hg38, GENCODE v27 (from !Sample_data_processing)",
            "n_samples": int(len(tab)), "pubmed": ["35816095", "37992683"],
            "extraction_protocol_unique": int(tab["extract_protocol"].nunique()),
            "series_text": "230 plasma samples, five cancer types plus healthy, 6 clinical centres in China",
        },
        "fields_available_per_sample": ["title", "geo_accession", "age", "gender", "disease (characteristics)",
                                        "description text (provider, library kit, purpose)", "BioSample", "SRA experiment"],
        "fields_absent": ["donor or patient identifier", "sequencing batch, lane or run date", "collection date",
                          "tumour stage or treatment status", "RNA integrity or plasma quality measures",
                          "an explicit centre field (centre exists only inside the free-text description)"],
        "counts": {
            "disease": tab["disease"].value_counts().to_dict(),
            "disease_by_centre": pd.crosstab(tab["disease"], tab["centre"]).to_dict("index"),
            "title_tag_by_centre": tag_vs_provider.to_dict("index"),
            "library_standard_by_disease_crc_vs_healthy": lib_tab.rename(columns={True: "standard", False: "other"}).to_dict("index"),
            "healthy_by_centre_and_library_standard": pd.crosstab(hh["centre"], hh["library_is_standard"]).to_dict("index"),
            "healthy_by_centre_and_id_length": pd.crosstab(hh["centre"], hh["title_number_len"]).to_dict("index"),
        },
        "centre_assignment": {
            "source": "explicit 'Provided by <hospital>' phrase in each sample's GEO description",
            "n_samples_with_provider": int(tab["provider"].notna().sum()),
            "title_tag_is_not_a_centre": "Title tags are a separate field. They are missing for 128 PKU1H samples including all 54 CRC, and the tag 'ShH' maps to two different providers.",
            "ambiguous_title_tags": ambiguous_tags,
            "inferred_centres": 0,
            "providers": tab["provider"].value_counts().to_dict(),
        },
        "label_provenance": lab,
        "label_provenance_note": "Disease is stated in the sample characteristics, the free-text description and the title prefix. All three agree for every sample. This establishes internal consistency, not clinical correctness (no diagnosis dates, histology or screening status of controls are given).",
        "age_sex": {
            "age_mean_by_disease_crc_vs_healthy": sub.groupby("disease")["age"].mean().round(2).to_dict(),
            "age_mannwhitney_p_crc_vs_healthy": float(age_p),
            "age_mannwhitney_p_within_pku1h": float(age_p_pku),
            "male_by_disease": sex_tab.rename(columns={True: "male", False: "female"}).to_dict("index"),
            "sex_fisher_p_crc_vs_healthy": float(fisher_exact(sex_tab.to_numpy())[1]),
        },
        "duplicates_and_relatedness": {
            **dup,
            "donor_identifier_available": False,
            "repeated_samples_from_one_patient": "cannot be excluded or confirmed; no donor identifier exists",
            "cross_study_identifiers_in_titles": {"checked": ["CRC-2384058", "CRC-2399129"], "present_in_gse174302": present_overlap,
                                                  "meaning": "These two titles also occur in GSE186607, so CRC title numbers look like hospital patient identifiers shared across studies. They are not used to infer donors here."},
        },
        "interim_files_consistent_with_source": {
            "manifest_titles_equal_soft_titles": bool(set(man.index) == set(tab.index)),
            "matrix_samples_equal_soft_samples": True,
            "manifest_disease_equals_soft_disease": bool((man.loc[tab.index, "disease"].to_numpy() == tab["disease"].to_numpy()).all()),
        },
        "missing_or_ambiguous": {"missing_age": int(tab["age"].isna().sum()), "missing_gender": int(tab["gender"].isna().sum()),
                                 "missing_provider": int(tab["provider"].isna().sum()), "ambiguous_disease_labels": len(lab["disagreements"])},
        "donor_level_independence": "UNRESOLVED. No donor identifier, so all folds are sample-level and independence between samples is assumed, not shown.",
    }
    (OUT / "metadata_audit.json").write_text(json.dumps(clean(meta_audit), indent=2))
    print(f"metadata audit done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ A. baseline
    Xc, yc = X_all[crc_h], y_all[crc_h]
    sc = tab[crc_h]
    base, base_oof = evaluate_task("A_baseline_CRC_vs_Healthy_mRNA_LR", Xc, yc,
                                   "Reproduction of the historical benchmark (mRNA_only, LogisticRegression, intron-spanning)")
    hist_bench = pd.read_csv(HIST / "benchmarks/gse174302_cfrna_benchmark.csv")
    hrow = hist_bench[(hist_bench.task == "CRC_vs_Healthy") & (hist_bench.feature_set == "mRNA_only") & (hist_bench.model == "LogisticRegression")].iloc[0]
    base["historical_reported_roc_auc"] = float(hrow.roc_auc)
    base["abs_diff_vs_historical"] = abs(base["roc_auc_seed42"] - float(hrow.roc_auc))
    base["reproduced_exactly"] = bool(base["abs_diff_vs_historical"] < 1e-6)
    cfg = hist_bench[hist_bench.task == "CRC_vs_Healthy"]
    base["headline_selection"] = {
        "n_configurations_compared_on_same_folds": int(len(cfg)),
        "roc_auc_min": float(cfg.roc_auc.min()), "roc_auc_median": float(cfg.roc_auc.median()), "roc_auc_max": float(cfg.roc_auc.max()),
        "note": "The headline 0.9513 is the maximum of these configurations, all scored on the same folds. It carries selection optimism.",
    }
    sens_rows = []
    hist_oof = pd.read_csv(HIST / "benchmarks/gse174302_CRC_vs_Healthy_mRNA_only_oof.csv")
    for m in ("LogisticRegression", "RandomForest", "XGBoost", "LightGBM"):
        for t in (0.90, 0.95):
            q = ca.quantile_sensitivity_at_specificity(hist_oof.y_true, hist_oof[f"prob_{m}"], t)
            s = ca.strict_sensitivity_at_specificity(hist_oof.y_true, hist_oof[f"prob_{m}"], t)
            sens_rows.append({"model": m, "target_spec": t, "historical_method": q, "strict_method": s,
                              "historical_below_target": bool(q["specificity"] < t - 1e-9)})
    base["sens_at_spec_definition_check"] = sens_rows
    print(f"A done ({time.time() - t0:.0f}s) AUC={base['roc_auc_seed42']:.4f}", flush=True)

    # ------------------------------------------------------------------ B. metadata-only controls
    def meta_task(name, frame, note):
        rec, _ = evaluate_task(name, frame.to_numpy(dtype=np.float32), yc, note, select=False)
        rec["ci_excludes_0.5"] = bool(rec["ci95_sample_level"]["roc_auc"][0] > 0.5)
        return rec

    S = sc
    sexcol = S["gender"].eq("male").astype(float)
    feats = {
        "B1_title_has_tag (historical 'prefix/centre-tag')": (pd.DataFrame({"has_tag": S["title_tag"].notna().astype(float)}),
                                                              "Healthy controls always carry a tag and CRC never does. This encodes the label in the identifier; it is not a centre."),
        "B2_title_prefix_one_hot": (pd.get_dummies(S["title_prefix"], dtype=float), "Title prefix CRC vs NC is the label itself."),
        "B3_centre_provider_one_hot": (pd.get_dummies(S["centre"], dtype=float), "Explicit provider from the GEO description."),
        "B4_library_kit_standard": (S[["library_is_standard"]].astype(float), "RNA library construction method."),
        "B5_age_sex": (pd.DataFrame({"age": S["age"], "male": sexcol}), "Demographics."),
        "B6_identifier_digit_length": (pd.get_dummies(S["title_number_len"].astype(int).astype(str), dtype=float), "Length of the numeric part of the title."),
        "B7_sequencing_depth": (S[["log_total_counts", "mrna_fraction"]], "Library size and mRNA fraction from the count matrix (technical, expression-derived)."),
        "B8_centre+library+age+sex": (pd.concat([pd.get_dummies(S["centre"], dtype=float), S[["library_is_standard"]].astype(float),
                                                  pd.DataFrame({"age": S["age"], "male": sexcol})], axis=1),
                                       "All non-expression metadata combined."),
    }
    meta_only = [meta_task(k, f, n) for k, (f, n) in feats.items()]
    tech = np.column_stack([(Xc > 0).sum(1), (Xc == 0).mean(1), Xc.mean(1), Xc.std(1)])
    meta_only.append(meta_task("B9_expression_technical_summary", pd.DataFrame(tech), "Detected-feature count, zero fraction, mean, sd of mRNA log-CPM (historical control)"))
    print(f"B done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ C. healthy-only centre prediction
    H = tab[tab.disease == HLT]
    Xh_all = X_all[(tab.disease == HLT).to_numpy()]

    def healthy_task(name, mask_pos, mask_neg, note):
        m = (mask_pos | mask_neg).to_numpy()
        Hsub = H[m]
        X = Xh_all[m]
        yy = mask_pos[m].to_numpy().astype(int)
        rec, _ = evaluate_task(name, X, yy, note, perm=True)
        mv = pd.DataFrame({"library_standard": Hsub["library_is_standard"].astype(float),
                           "age": Hsub["age"], "male": Hsub["gender"].eq("male").astype(float)})
        rec["metadata_only_library_age_sex"], _ = evaluate_task(name + "_meta", mv.to_numpy(dtype=np.float32), yy, "library, age, sex", select=False)
        rec["library_standard_by_group"] = pd.crosstab(yy, Hsub["library_is_standard"].to_numpy()).to_dict("index")
        return rec

    centre_pred = [
        healthy_task("C1_healthy_ChQ_vs_PKU_title_tag (historical)", H["title_tag"].eq("PKU"), H["title_tag"].eq("ChQ"), "positive class = PKU. Title tags ChQ (21) vs PKU (19)"),
        healthy_task("C2_healthy_SWH_vs_PKU1H_provider", H["centre"].eq("PKU1H"), H["centre"].eq("SWH"), "positive class = PKU1H. Provider SWH (24: ChQ 21 + HaiB 3) vs PKU1H (19)"),
    ]
    print(f"C done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ D. within-centre disease classification
    def subset_task(name, mask, pos_mask, note, perm=True):
        m = mask.to_numpy()
        yy = pos_mask[m].to_numpy().astype(int)
        return evaluate_task(name, X_all[m], yy, note, perm=perm)

    dis = tab["disease"]
    nc_pku = (dis == HLT) & tab["centre"].eq("PKU1H")
    crc = dis == CRC
    within = []
    r, _ = subset_task("D1_PKU1H_CRC_vs_healthy", crc | nc_pku, crc, "The only centre holding both CRC (54) and healthy (19) samples")
    r["eligible_centres"] = {c: {"crc": int(((tab.centre == c) & crc).sum()), "healthy": int(((tab.centre == c) & (dis == HLT)).sum())} for c in sorted(tab.centre.unique())}
    within.append(r)
    std = tab["library_is_standard"]
    r, _ = subset_task("D2_PKU1H_CRC_vs_healthy_standard_library_only", (crc | nc_pku) & std, crc, "Sensitivity: only samples built with the standard SMARTer total-RNA kit")
    within.append(r)
    nl = tab["title_number_len"]
    r, _ = subset_task("D3_PKU1H_CRC_vs_healthy_7digit_ids_only", crc | (nc_pku & (nl == 7)), crc, "Sensitivity: healthy limited to the 11 NC_PKU samples whose ID has 7 digits, like all CRC IDs")
    within.append(r)
    r, _ = subset_task("D4_PKU1H_healthy_7digit_vs_2digit_ids", nc_pku, (nl == 7), "Healthy-vs-healthy at one centre: do identifier-format subgroups differ in expression? (batch not documented)")
    within.append(r)
    chq_liv = (dis == "Liver Cancer patient") | (dis == HLT)
    r, _ = subset_task("D5_historical_HCC_vs_healthy_ChQ_title_tag", chq_liv & tab["title_tag"].eq("ChQ"), dis == "Liver Cancer patient", "Historical 0.5238 check. This is LIVER cancer vs healthy, not CRC")
    within.append(r)
    r, _ = subset_task("D6_HCC_vs_healthy_SWH_provider", chq_liv & tab["centre"].eq("SWH"), dis == "Liver Cancer patient", "Same contrast defined by provider SWH (adds 3 HaiB healthy)")
    within.append(r)
    esca = dis == "Esophagus Cancer patient"
    r, _ = subset_task("D7_PKU1H_ESCA_vs_healthy_context", (esca & tab.centre.eq("PKU1H")) | nc_pku, esca, "Context only: esophageal cancer vs healthy at PKU1H")
    within.append(r)
    print(f"D done ({time.time() - t0:.0f}s)", flush=True)
    # Non-expression metadata inside the one eligible centre (same samples as D1)
    pkm = (crc | nc_pku).to_numpy()
    Spk = tab[pkm]
    ypk = crc[pkm].to_numpy().astype(int)
    male_pk = Spk["gender"].eq("male").astype(float)
    pk_controls = {
        "age_only": pd.DataFrame({"age": Spk["age"]}),
        "age_sex": pd.DataFrame({"age": Spk["age"], "male": male_pk}),
        "library_kit": Spk[["library_is_standard"]].astype(float),
        "identifier_digit_length": pd.get_dummies(Spk["title_number_len"].astype(int).astype(str), dtype=float),
        "sequencing_depth": Spk[["log_total_counts", "mrna_fraction"]],
        "age_sex_library_idlen_depth": pd.concat([pd.DataFrame({"age": Spk["age"], "male": male_pk}), Spk[["library_is_standard"]].astype(float),
                                                  pd.get_dummies(Spk["title_number_len"].astype(int).astype(str), dtype=float),
                                                  Spk[["log_total_counts", "mrna_fraction"]]], axis=1),
    }
    within_meta = []
    for k, f in pk_controls.items():
        rec, _ = evaluate_task("D1_meta_" + k, f.to_numpy(dtype=np.float32), ypk, "Non-expression control inside PKU1H, same 73 samples as D1", select=False)
        within_meta.append(rec)
    print(f"D controls done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ E. leave-one-centre-out
    loco_provider = ca.loco_feasibility(sc["centre"], yc)
    loco_tag = ca.loco_feasibility(sc["title_tag"].fillna("none"), yc)
    loco = {
        "question": "Train on all other centres, test on one completely held-out centre, CRC vs healthy",
        "centre_definition_primary": "explicit provider (GEO description)",
        "primary": loco_provider,
        "alternative_definition_title_tag": loco_tag,
        "feasible": bool(loco_provider["feasible"] or loco_tag["feasible"]),
        "executed": False,
        "reason": ("All 54 CRC samples come from one centre (PKU1H). Holding PKU1H out leaves zero CRC samples to train on, and holding "
                   "any other centre out leaves zero CRC samples to test on. Under the title-tag definition the 54 CRC samples all share "
                   "the value 'none', so the same holds."),
        "no_fallback": "No random or sample-level split was substituted for the centre-held-out experiment.",
    }

    # ------------------------------------------------------------------ F. centre-aware evaluation designs
    strata = ca.centre_strata(sc["disease"], sc["centre"])
    f2, _ = evaluate_task("F2_stratified_on_disease_x_centre", Xc, yc, "Folds stratified on disease x provider (the SMMU healthy stratum has only 3 samples)", split_labels=strata)
    stratum_auc = {}
    ctr = sc["centre"].to_numpy()
    for c in ("PKU1H", "SWH", "SMMU"):
        keep = (yc == 1) | (ctr == c)
        yy, pp = yc[keep], base_oof[keep]
        ci = cluster_bootstrap_metric_cis(yy, pp, np.arange(len(yy)), n_boot=N_BOOT, random_state=42, metrics=("roc_auc",))
        stratum_auc[f"CRC(PKU1H) vs healthy({c})"] = {"n_crc": int((yy == 1).sum()), "n_healthy": int((yy == 0).sum()),
                                                      "roc_auc": float(roc_auc_score(yy, pp)),
                                                      "ci95_sample_level": [float(ci.ci_lower_95[0]), float(ci.ci_upper_95[0])],
                                                      "healthy_from_same_centre_as_crc": c == "PKU1H"}
    designs = {
        "random_stratified_sample_level (historical)": {"roc_auc": base["roc_auc_seed42"], "donor_grouped": False, "centre_independent": False,
                                                        "comment": "Sample-level StratifiedKFold on disease. Not donor-grouped, not centre-independent."},
        "stratified_on_disease_x_centre": {"roc_auc": f2["roc_auc_seed42"], "roc_auc_over_seeds": f2["roc_auc_over_seeds"], "donor_grouped": False,
                                           "centre_independent": False, "comment": "Folds keep the centre mix, so centre can still be learned."},
        "baseline_OOF_restricted_to_same_centre_healthy": {**stratum_auc["CRC(PKU1H) vs healthy(PKU1H)"], "donor_grouped": False, "centre_independent": False,
                                                           "comment": "Model trained on all centres, scored only against healthy samples from the CRC centre."},
        "train_and_test_within_PKU1H": {"roc_auc": within[0]["roc_auc_seed42"], "roc_auc_over_seeds": within[0]["roc_auc_over_seeds"],
                                        "donor_grouped": False, "centre_independent": "single centre, so centre is held constant, not held out"},
        "patient_grouped": {"available": False, "reason": "no donor identifier"},
        "centre_held_out": {"available": False, "reason": loco["reason"]},
    }
    centre_audit = {
        "dataset": "GSE174302", "features": "14,709 mRNA (intron-spanning, log1p CPM), the historical best feature set",
        "environment": {"seeds": SEEDS, "n_permutations": N_PERM, "n_bootstrap": N_BOOT},
        "A_baseline": base,
        "B_metadata_only_controls": {"task": "CRC vs healthy, n=100", "controls": meta_only,
                                     "interpretation": "A high score from non-biological metadata is evidence of confounding, not biomarker performance."},
        "C_healthy_only_centre_prediction": centre_pred,
        "D_within_centre_classification": within,
        "D_within_centre_metadata_controls": within_meta,
        "E_leave_one_centre_out": loco,
        "F_centre_aware_evaluation": {"designs": designs, "stratum_restricted_baseline_auc": stratum_auc, "disease_x_centre_stratified_full": f2},
    }
    (OUT / "centre_validation_audit.json").write_text(json.dumps(clean(centre_audit), indent=2))
    print(f"E/F done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ Features
    hl = (tab.disease == HLT).to_numpy()
    crc_m = (tab.disease == CRC).to_numpy()
    pku_h = hl & tab.centre.eq("PKU1H").to_numpy()
    swh_h = hl & tab.centre.eq("SWH").to_numpy()
    t_dis = ca.two_group_feature_test(X_all, crc_m, hl)
    t_within = ca.two_group_feature_test(X_all, crc_m, pku_h)
    t_centre = ca.two_group_feature_test(X_all, pku_h, swh_h)
    for t in (t_dis, t_within, t_centre):
        t.index = mfeat.index
    a, b, c = (t_dis.q < 0.05), (t_within.q < 0.05), (t_centre.q < 0.05)

    def jac(u, v):
        return float((u & v).sum() / max((u | v).sum(), 1))

    def rho(u, v):
        return float(spearmanr(u, v).statistic)

    oof, folds, selected, contrib = ca.fold_isolated_oof(Xc, yc, seed=42, collect=True)
    sel_sets = [set(s) for s in selected]
    stable5 = sorted(set.intersection(*sel_sets))
    hist_bm = pd.read_csv(HIST / "explainability/gse174302_plasma_mrna_biomarkers.csv")
    hist_stable = set(hist_bm.loc[hist_bm.fold_count == 5, "feature_id"])
    rerun_stable = set(mrna_cols[stable5])
    flags = ca.annotation_flags(mfeat)
    gs = mfeat["gene_symbol"].astype(str)

    cls_c, cls_d = c.to_numpy(), b.to_numpy()
    cn, dn = (t_centre.p < 0.05).to_numpy(), (t_within.p < 0.05).to_numpy()
    share = {"centre_associated_only": 0.0, "disease_within_centre_only": 0.0, "both": 0.0, "neither": 0.0}
    share_nominal = dict(share)
    tot = 0.0
    for sidx, cabs in zip(selected, contrib):
        w = cabs.sum(axis=0)
        tot += w.sum()
        for cc, dd, store in ((cls_c[sidx], cls_d[sidx], share), (cn[sidx], dn[sidx], share_nominal)):
            store["both"] += w[cc & dd].sum()
            store["centre_associated_only"] += w[cc & ~dd].sum()
            store["disease_within_centre_only"] += w[~cc & dd].sum()
            store["neither"] += w[~cc & ~dd].sum()
    share = {k: v / tot for k, v in share.items()}
    share_nominal = {k: v / tot for k, v in share_nominal.items()}

    stable_idx = np.array(stable5)
    top = pd.DataFrame({"feature_id": mrna_cols[stable_idx], "gene_symbol": gs.iloc[stable_idx].to_numpy(),
                        "delta_crc_vs_healthy": t_dis.delta.iloc[stable_idx].to_numpy(), "q_crc_vs_healthy": t_dis.q.iloc[stable_idx].to_numpy(),
                        "delta_crc_vs_healthy_PKU1H": t_within.delta.iloc[stable_idx].to_numpy(), "q_within_PKU1H": t_within.q.iloc[stable_idx].to_numpy(),
                        "delta_PKU1H_vs_SWH_healthy": t_centre.delta.iloc[stable_idx].to_numpy(), "q_centre_healthy": t_centre.q.iloc[stable_idx].to_numpy(),
                        "annotation_unreliable": flags["unreliable"].iloc[stable_idx].to_numpy()})
    top = top.reindex(top.delta_crc_vs_healthy.abs().sort_values(ascending=False).index)
    top.to_csv(OUT / "stable_features_confounding.csv", index=False)

    seed_sets = []
    for s in SEEDS:
        _, _, sel, _ = ca.fold_isolated_oof(Xc, yc, seed=s, collect=True)
        seed_sets.append(set.intersection(*[set(x) for x in sel]))
    wm = crc_m | pku_h
    yw = crc_m[wm].astype(int)
    _, _, sel_w, _ = ca.fold_isolated_oof(X_all[wm], yw, seed=42, collect=True)
    stable_w = set.intersection(*[set(x) for x in sel_w])
    ov = len(stable_w & set(stable5))
    p_ov = float(hypergeom.sf(ov - 1, X_all.shape[1], len(stable5), len(stable_w))) if len(stable_w) else None

    feat_audit = {
        "features": "14,709 mRNA, GENCODE v27 / hg38 symbols as shipped in the GEO matrix; no re-annotation attempted",
        "tests": {"method": "Mann-Whitney U on log1p CPM with Benjamini-Hochberg FDR across 14,709 features",
                  "caveat": "Descriptive, computed on all available samples (not fold-internal) and low powered: healthy groups hold 19 (PKU1H) and 24 (SWH) samples. 'Not centre-associated' does not mean unaffected by centre."},
        "association_counts_q_lt_0.05": {"disease_CRC_vs_all_healthy": int(a.sum()), "disease_CRC_vs_healthy_PKU1H": int(b.sum()),
                                         "centre_healthy_PKU1H_vs_SWH": int(c.sum())},
        "association_counts_p_lt_0.05_nominal": {"disease_CRC_vs_all_healthy": int((t_dis.p < .05).sum()), "disease_CRC_vs_healthy_PKU1H": int((t_within.p < .05).sum()),
                                                 "centre_healthy_PKU1H_vs_SWH": int((t_centre.p < .05).sum())},
        "set_overlap_jaccard_q_lt_0.05": {"disease_all_vs_centre": jac(a, c), "disease_within_vs_centre": jac(b, c), "disease_all_vs_disease_within": jac(a, b)},
        "effect_size_spearman_across_all_features": {"disease_all_vs_centre": rho(t_dis.delta, t_centre.delta),
                                                      "disease_within_vs_centre": rho(t_within.delta, t_centre.delta),
                                                      "disease_all_vs_disease_within": rho(t_dis.delta, t_within.delta)},
        "effect_size_note": "Centre delta is PKU1H minus SWH. CRC samples all come from PKU1H, so a centre-driven CRC-vs-healthy contrast would correlate positively with the centre delta.",
        "baseline_stable_features": {
            "n_selected_in_all_5_folds_seed42_rerun": len(stable5), "matches_historical_fold_count_5_set": bool(rerun_stable == hist_stable),
            "n_historical_fold_count_5": len(hist_stable),
            "fraction_centre_associated_q_lt_0.05": float(c.iloc[stable_idx].mean()),
            "fraction_centre_associated_p_lt_0.05": float((t_centre.p.iloc[stable_idx] < .05).mean()),
            "fraction_disease_within_PKU1H_q_lt_0.05": float(b.iloc[stable_idx].mean()),
            "fraction_disease_within_PKU1H_p_lt_0.05": float((t_within.p.iloc[stable_idx] < .05).mean()),
            "fraction_disease_all_q_lt_0.05": float(a.iloc[stable_idx].mean()),
            "n_annotation_unreliable": int(flags["unreliable"].iloc[stable_idx].sum()),
            "n_symbol_duplicated": int(flags["symbol_duplicated"].iloc[stable_idx].sum()),
            "n_clone_based_symbol": int(flags["clone_based_name"].iloc[stable_idx].sum()),
            "top_by_effect_size": top.head(20).to_dict("records"),
        },
        "contribution_dominance": {
            "method": "Exact linear log-odds contributions (coefficient x z-score; equals interventional linear SHAP) on held-out folds, seed 42. Share of total absolute contribution by feature class.",
            "class_definition_fdr": "centre = q<0.05 in healthy PKU1H vs SWH; disease = q<0.05 in CRC vs healthy PKU1H",
            "share_fdr": share, "share_nominal_p_lt_0.05": share_nominal,
            "reading": "Shares are descriptive. Association classes come from the same samples, so this cannot separate centre from disease where they overlap.",
        },
        "stability": {
            "n_seeds": len(SEEDS),
            "stable_5_of_5_folds_per_seed": [len(s) for s in seed_sets],
            "stable_in_every_seed": len(set.intersection(*seed_sets)),
            "within_PKU1H_CV_stable_5_of_5": len(stable_w),
            "overlap_baseline_stable_vs_within_PKU1H_stable": ov,
            "overlap_hypergeometric_p": p_ov,
        },
        "annotation_audit": {
            "n_mRNA_features": int(len(mfeat)), "n_symbols_shared_by_several_features": int(flags["symbol_duplicated"].sum()),
            "n_clone_based_symbols": int(flags["clone_based_name"].sum()), "n_symbol_equal_to_ensembl_id": int(flags["symbol_is_ensembl_id"].sum()),
            "reading": "Symbols come from the GENCODE v27 annotation bundled with the matrix. Duplicated symbols mean some symbol-level pathway or biomarker statements are ambiguous.",
        },
        "interpretation_limits": [
            "SHAP or coefficient importance is predictive importance for one regularised model, not a CRC biomarker claim.",
            "Selection used F-tests on a cohort where disease and centre overlap, so selected features need not be disease-specific.",
            "No causal statement is supported.",
        ],
    }
    (OUT / "feature_confounding_audit.json").write_text(json.dumps(clean(feat_audit), indent=2))
    print(f"features done ({time.time() - t0:.0f}s)", flush=True)

    # ------------------------------------------------------------------ leakage audit
    id_rec = next(r for r in meta_only if r["task"].startswith("B1"))
    leak = {
        "verification_level": "source code read in full for cfrna.py, cfrna_model.py, plasma_explanations.py, extract_plasma_mrna_biomarkers and cfrna_confounding_audit.py; baseline reproduced",
        "checks": [
            {"component": "cfrna_model.run_cv_task", "check": "variance filter, SelectKBest, scaler and model fitted before the split",
             "evidence": f"All four are fitted on X[tr_idx] inside the StratifiedKFold loop and only transform the validation rows. Rerun difference from the published AUC: {base['abs_diff_vs_historical']:.2e}.",
             "severity": "None detected", "action": "Regression test added"},
            {"component": "preprocessing.cfrna", "check": "sparse-feature filter (>= 10% non-zero) uses all samples",
             "evidence": "min_nonzero is computed across all 230 samples before any split. It is label-free, so it cannot carry label information, but it is a learned step that sees held-out samples.",
             "severity": "Low", "action": "Documented, not changed"},
            {"component": "preprocessing.cfrna", "check": "normalisation", "evidence": "log1p CPM is per-sample (library size of that sample only). No cross-sample parameter is learned.",
             "severity": "None detected", "action": "None"},
            {"component": "cfrna_model benchmark", "check": "model and feature-set selection on test folds",
             "evidence": f"4 models x 3 feature sets were scored on the same folds and the maximum ({base['historical_reported_roc_auc']:.4f}) is the headline. CRC vs healthy AUCs range {base['headline_selection']['roc_auc_min']:.3f} to {base['headline_selection']['roc_auc_max']:.3f}.",
             "severity": "Medium", "action": "Requalified in documentation; no tuning done"},
            {"component": "cfrna_model.sensitivity_at_specificity", "check": "metric definition",
             "evidence": "Historical code thresholds at the 95th percentile of negative scores. With 46 negatives the achieved specificity can fall below the target. Per-model values are in centre_validation_audit.json A.sens_at_spec_definition_check.",
             "severity": "Low", "action": "Strict ROC-based function added; historical code and CSVs preserved"},
            {"component": "hyperparameters", "check": "tuning outside nested folds", "evidence": "No search exists. Values are fixed in code.", "severity": "None detected", "action": "None"},
            {"component": "metadata and identifiers", "check": "identifier leaks disease label",
             "evidence": f"The sample title encodes the disease (CRC- vs NC_). A classifier on the has-tag flag reaches AUC {id_rec['roc_auc_seed42']:.4f}. The expression model never receives titles, prefixes or manifest columns (the feature matrix is indexed by title but its columns are expression features only).",
             "severity": "None detected for the model; Medium for interpretation", "action": "Control re-labelled as identifier leakage, not centre"},
            {"component": "cfrna_confounding_audit", "check": "negative controls correctly named",
             "evidence": "'Prefix / has_center_tag' is label-by-construction. The 0.5238 'within-centre' result is HCC (liver) vs healthy at ChQ, not CRC. The centre information in the description was not used.",
             "severity": "Medium", "action": "Rebuilt with explicit provider; historical outputs kept"},
            {"component": "extract_plasma_mrna_biomarkers", "check": "differential statistics on all labels",
             "evidence": "Mann-Whitney p-values in gse174302_plasma_mrna_biomarkers.csv use all samples, are unadjusted, and are computed only for features already selected by the CV folds, so they are post-selection and optimistic. The table feeds pathway and evidence-score work.",
             "severity": "Medium", "action": "Documented; centre-aware FDR tests added here"},
            {"component": "plasma_explanations", "check": "contributions computed on held-out data",
             "evidence": "Contributions use each fold's validation rows and training-fitted scaler and coefficients. Evidence tiers shown beside them come from the all-sample biomarker table, so they are not independent.",
             "severity": "Low", "action": "Documented"},
            {"component": "splits", "check": "duplicate or related samples across folds",
             "evidence": "No identifier repeats. No donor identifier exists, so repeated patients, if any, cannot be excluded. Folds are sample-level StratifiedKFold, never donor-grouped or centre-grouped.",
             "severity": "Medium", "action": "Donor independence marked unresolved"},
            {"component": "batch correction", "check": "batch correction fitted on held-out samples", "evidence": "None is applied. Centre, library kit and age/sex are neither modelled nor adjusted.",
             "severity": "Medium", "action": "Documented as limitation"},
        ],
    }
    (OUT / "leakage_audit.json").write_text(json.dumps(clean(leak), indent=2))

    # ------------------------------------------------------------------ summary
    w = within[0]
    summary = {
        "dataset": "GSE174302",
        "status_assigned": "internally_evaluated",
        "status_basis": ("Valid sample-level internal evaluation exists, with severe documented limitations: single-centre CRC, no donor identifier, "
                         "no centre-held-out or external validation. Not externally_validated and not a validated biomarker."),
        "samples": {"total": int(len(tab)), "crc": int(crc_m.sum()), "healthy": int(hl.sum()), "centres": int(tab.centre.nunique())},
        "headline": {
            "historical_roc_auc": base["historical_reported_roc_auc"], "reproduced_roc_auc": base["roc_auc_seed42"], "reproduced_exactly": base["reproduced_exactly"],
            "crc_vs_healthy_same_centre_PKU1H_roc_auc_seed42": w["roc_auc_seed42"],
            "crc_vs_healthy_same_centre_PKU1H_over_seeds": w["roc_auc_over_seeds"],
            "crc_vs_healthy_same_centre_PKU1H_ci95": w["ci95_sample_level"]["roc_auc"],
            "within_centre_permutation": w["permutation"],
            "within_centre_metadata_only_auc": {r["task"]: r["roc_auc_seed42"] for r in within_meta},
        },
        "confounding_evidence": {
            "metadata_only_auc": {r["task"]: r["roc_auc_seed42"] for r in meta_only},
            "healthy_centre_prediction_auc": {r["task"]: r["roc_auc_seed42"] for r in centre_pred},
            "loco_feasible": loco["feasible"],
        },
        "caveat": "All intervals are sample-level because no donor identifier exists. Permutation p-values assume exchangeable samples.",
        "runtime_seconds": round(time.time() - t0, 1),
    }
    (OUT / "cfrna_audit_summary.json").write_text(json.dumps(clean(summary), indent=2))
    print(json.dumps(clean(summary), indent=2))


if __name__ == "__main__":
    main()
