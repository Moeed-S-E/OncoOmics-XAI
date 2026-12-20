"""Run the cfDNA methylation audit: GSE124600 (5mC) and GSE263030 (5hmC), kept separate.

  uv run python -m oncoomics.evaluation.cfdna_audit_run 5mc      # all GSE124600 reports
  uv run python -m oncoomics.evaluation.cfdna_audit_run 5hmc     # GSE263030 reports (no model is trained)

Outputs go to ``reports/liquid_biopsy/cfdna/audit/``. Historical outputs under
``reports/liquid_biopsy/cfdna_methylation/`` are read, never modified.
"""

from __future__ import annotations

import gzip
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata, spearmanr
from sklearn.metrics import roc_auc_score

from oncoomics.evaluation import cfdna_audit as da
from oncoomics.evaluation import cfrna_audit as ca  # generic fold-isolated evaluation, reused for cfDNA
from oncoomics.evaluation.confidence_intervals import cluster_bootstrap_metric_cis, compute_full_metrics

RAW5 = Path("data/raw/liquid_biopsy/gse124600")
RAW_H = Path("data/raw/liquid_biopsy/gse263030")
INTERIM = Path("data/interim/liquid_biopsy")
HIST = Path("reports/liquid_biopsy/cfdna_methylation")
GENES = Path("data/raw/methylation/hugo_gencode_good_hg19_V24lift37_probemap")
OUT = Path("reports/liquid_biopsy/cfdna/audit")
DUP = RAW5 / "GSE124600_sumP_20181112CRC_uploadGEO_dup1.5_6_12_C_umepm.txt.gz"
NODUP = RAW5 / "GSE124600_sumP_20181112CRC_uploadGEO_nodup1.5_6_12_C_umepm.txt.gz"
SEEDS = [42] + list(range(10))
N_BOOT = 1000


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


def task_block(name, X, y, note, select=True, seeds=SEEDS):
    """Seed-42 OOF metrics with sample-level CIs and seed spread."""
    y = np.asarray(y).astype(int)
    oof = ca.fold_isolated_oof(X, y, seed=42, select=select)
    ci = cluster_bootstrap_metric_cis(y, oof, np.arange(len(y)), n_boot=N_BOOT, random_state=42)
    aucs = ca.auc_over_seeds(X, y, seeds, select=select)
    full = compute_full_metrics(y, oof)
    return {"task": name, "note": note, "n": int(len(y)), "n_pos": int(y.sum()), "n_neg": int((1 - y).sum()), "n_features": int(X.shape[1]),
            "validation": "5-fold sample-level StratifiedKFold (no donor identifier), fold-isolated preprocessing, threshold 0.5",
            "metrics_seed42": full, "ci95_sample_level": {r.metric: [r.ci_lower_95, r.ci_upper_95] for r in ci.itertuples()},
            "roc_auc_over_seeds": {"seeds": seeds, "mean": float(np.mean(aucs)), "sd": float(np.std(aucs, ddof=1)), "min": float(np.min(aucs)), "max": float(np.max(aucs))}}, oof


def paired_delta(y, a, b, n=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(np.unique(y[i])) < 2:
            continue
        d.append(roc_auc_score(y[i], a[i]) - roc_auc_score(y[i], b[i]))
    return {"difference": float(roc_auc_score(y, a) - roc_auc_score(y, b)), "ci95_paired_sample_bootstrap": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


# ============================================================================ 5mC
def run_5mc() -> None:
    t0 = time.time()
    from oncoomics.pipelines.liquid_biopsy.models import cfdna_methylation_model as hm

    soft = da.parse_gse124600_soft(RAW5 / "GSE124600_family.soft.gz")
    plasma = soft[soft["source"] == "Plasma"].copy()
    tissue = soft[soft["source"] != "Plasma"]
    manifest = pd.read_parquet(INTERIM / "gse124600_manifest.parquet")
    X_df = pd.read_parquet(INTERIM / "gse124600_log1p_umepm.parquet")
    meta, Xraw, cols = da.read_mcta_matrix(DUP)
    with gzip.open(NODUP, "rt") as f:
        nodup_cols = re.split(r"\s+", f.readline().strip())[7:]
    print(f"loaded ({time.time() - t0:.0f}s): raw {Xraw.shape}, parquet {X_df.shape}", flush=True)

    # ---------------- sample table and alignment
    st = pd.DataFrame({"sample_id": cols})
    st["base_id"] = st["sample_id"].map(da.base_sample_id)
    st["serial"] = st["sample_id"].map(da.serial_number)
    st["m_tag"] = st["sample_id"].str.contains("_m")
    st = st.merge(soft.rename(columns={"title": "sample_id"}), on="sample_id", how="left")
    st["label"] = (st["disease state"] == "Colorectal cancer patient").astype(int)
    st["stage"] = st["crc grade"].fillna("Normal")
    assert st["gsm"].notna().all(), "a matrix column has no SOFT record"
    title_label = st["sample_id"].str.startswith("Pcrc").astype(int)
    aligned_manifest = bool(manifest.index.to_list() == cols) and bool((manifest["label"].to_numpy() == st["label"].to_numpy()).all())
    hist_key = da.locus_key(meta, False)
    keep = ~hist_key.duplicated(keep="first")
    Xrebuilt = np.log1p(np.clip(Xraw[keep.to_numpy()], 0, None)).T.astype(np.float32)
    parquet_matches = bool(list(X_df.columns) == hist_key[keep].tolist() and X_df.index.to_list() == cols and np.allclose(X_df.to_numpy(), Xrebuilt, atol=1e-6))
    del Xrebuilt
    tech_raw = da.sample_technical_features(Xraw.T)
    st = pd.concat([st, tech_raw], axis=1)
    st.drop(columns=["file"], errors="ignore").to_csv(OUT / "gse124600_sample_table.csv", index=False)

    dup_rep = da.duplicate_locus_report(meta, Xraw)
    coords = da.validate_coordinates(meta)
    stage_tab = pd.crosstab(st["stage"], st["label"]).to_dict("index")

    data_audit = {
        "accession": "GSE124600", "assay": "MCTA-Seq (methylated CpG tandems amplification and sequencing), bisulfite-based, hg19", "publication_pmid": "31010820",
        "verification_level": "SOFT file, both supplementary matrices, interim files and saved results read directly",
        "biological_material": {"plasma_cfDNA_records": int(len(plasma)), "tissue_records": int(len(tissue)), "tissue_kinds": tissue["source"].value_counts().to_dict(),
                                "extraction": "QIAamp DNA Blood Midi Kit for plasma cfDNA; DNeasy Blood & Tissue Kit for tissue", "plasma_confirmed": bool((st["source"] == "Plasma").all())},
        "measured_values": {"unit": "uMePM = UMI-deduplicated fully methylated reads extending from a CGCGCGG anchor to a CpG, per million uniquely mapped reads",
                            "data_state": "processed (normalised per million mapped reads); no raw reads here; stored as log1p in the interim file",
                            "row_definition": "a CpG position reached from one CGCGCGG anchor. The same position reached from two anchors is two rows"},
        "disease_and_control_definitions": {"cases": "'Colorectal cancer patient' (GEO characteristic)", "controls": "'Healthy individual' (GEO characteristic); no screening or colonoscopy status is given",
                                            "label_sources_agree": bool((title_label == st["label"]).all()), "n_crc": int(st["label"].sum()), "n_normal": int((1 - st["label"]).sum())},
        "stage": {"available_for_crc": True, "counts_in_matrix": {k: int(v.get(1, 0)) for k, v in stage_tab.items() if k != "Normal"}, "field": "crc grade (Stage_I to Stage_IV)"},
        "cohort_definition": {
            "geo_plasma_records": int(len(plasma)), "geo_crc": int((plasma["disease state"] == "Colorectal cancer patient").sum()), "geo_normal": int((plasma["disease state"] == "Healthy individual").sum()),
            "in_dup1.5_matrix": int(len(cols)), "in_nodup1.5_matrix": int(len(nodup_cols)), "matrices_overlap": int(len(set(cols) & set(nodup_cols))),
            "plasma_records_not_in_used_matrix": plasma.loc[~plasma["title"].isin(cols), "title"].tolist(),
            "reading": "The two supplementary matrices are complementary, not alternatives: 268 + 6 = 274 plasma records, equal to the series text (147 - 5 and 134 - 2 after the authors' QC). The pipeline uses the 268-sample matrix and drops the 6 samples held in the other file. That selection follows file membership, not a clinical criterion, and the 6 were processed differently ('nodup1.5').",
            "authors_qc": "5 CRC and 2 control samples failed the authors' QC and are not in GEO"},
        "donors": {"donor_identifier_available": False, "n_unique_base_ids": int(st["base_id"].nunique()), "n_samples": int(len(st)), "repeated_base_ids": int(st["base_id"].duplicated().sum()),
                   "m_tag_samples": int(st["m_tag"].sum()), "m_tag_meaning": "undocumented",
                   "tissue_plasma_numbering": "plasma 'Pcrc' serials and tissue 'Tcrc' serials share numbers, but the link is not stated and was not assumed",
                   "serial_ranges": {"crc": [float(st.loc[st.label == 1, "serial"].min()), float(st.loc[st.label == 1, "serial"].max())], "normal": [float(st.loc[st.label == 0, "serial"].min()), float(st.loc[st.label == 0, "serial"].max())]},
                   "reading": "No identifier repeats and base IDs are unique, but no patient identifier exists, so repeated patients cannot be excluded. Donor-level independence is unresolved."},
        "repository_identifiers": {"unique_gsm": int(soft["gsm"].nunique()), "unique_biosample": int(soft["biosample"].nunique()), "unique_sra": int(soft["sra"].nunique()), "records": int(len(soft))},
        "missingness_and_quality": {"nan_values": int(np.isnan(Xraw).sum()), "negative_values": int((Xraw < 0).sum()), "zero_fraction": float((Xraw == 0).mean()),
                                    "detected_loci_per_sample_quantiles_0_10_50_90_100": np.quantile(tech_raw["n_detected_loci"], [0, .1, .5, .9, 1]).astype(int).tolist(),
                                    "total_umepm_per_sample_quantiles_0_50_100": np.quantile(tech_raw["total_umepm"], [0, .5, 1]).round(0).tolist(),
                                    "per_sample_qc_metrics_in_geo": "none beyond the authors' pass/fail"},
        "alignment_checks": {"matrix_columns_all_in_soft": True, "label_from_title_equals_geo_disease_state": bool((title_label == st["label"]).all()),
                             "interim_manifest_order_and_labels_match": aligned_manifest, "interim_parquet_equals_rebuild_from_raw": parquet_matches},
        "coordinates": coords, "duplicate_loci": dup_rep,
        "limitations": ["no donor identifier", "6 plasma records excluded by file membership", "controls defined only as 'healthy individual'", "single study, no independent cohort"],
    }
    write("gse124600_data_audit.json", data_audit)
    print(f"data audit done ({time.time() - t0:.0f}s) aligned={aligned_manifest} parquet_ok={parquet_matches}", flush=True)

    # ---------------- reproduction with the historical functions
    X_hist = X_df.loc[manifest.index].to_numpy(dtype=np.float32)
    y = manifest["label"].to_numpy(dtype=int)
    early = manifest["stage"].isin(["Normal", "Stage_I", "Stage_II"]).to_numpy()
    r_all = hm.evaluate_task("CRC_vs_Normal", X_hist, y)
    r_early = hm.evaluate_task("Early_Stage_I_II_vs_Normal", X_hist[early], y[early])
    tech4 = np.column_stack([(X_hist > 0).sum(1), (X_hist == 0).mean(1), X_hist.mean(1), X_hist.std(1)])
    nc_tech = round(hm.run_tabular_cv(tech4, y), 4)
    nc_m = round(hm.run_tabular_cv(manifest[["has_m_tag"]].to_numpy(dtype=float), y), 4)
    saved = json.loads((HIST / "gse124600_5mc_summary.json").read_text())
    repro = {
        "CRC_vs_Normal_auc": {"stated": 0.8295, "saved_artifact": saved["benchmarks"][0]["roc_auc"], "rerun": r_all["roc_auc"], "match": r_all["roc_auc"] == 0.8295},
        "Early_Stage_I_II_vs_Normal_auc": {"stated": 0.8351, "saved_artifact": saved["benchmarks"][1]["roc_auc"], "rerun": r_early["roc_auc"], "match": r_early["roc_auc"] == 0.8351},
        "sensitivity": {"stated": 0.7338, "rerun": r_all["sensitivity"], "match": r_all["sensitivity"] == 0.7338},
        "specificity": {"stated": 0.7984, "rerun": r_all["specificity"], "match": r_all["specificity"] == 0.7984},
        "auc_ci95": {"stated": [0.7766, 0.8827], "rerun": r_all["roc_auc_95_ci"], "match": r_all["roc_auc_95_ci"] == [0.7766, 0.8827]},
        "brier": {"stated": 0.1721, "rerun": r_all["brier_score"], "match": r_all["brier_score"] == 0.1721},
        "technical_negative_control_auc": {"stated": 0.76, "saved_artifact": saved["negative_controls"]["negative_control_tech_summary_auc"], "rerun": nc_tech, "match": nc_tech == 0.76},
        "has_m_tag_negative_control_auc": {"saved_artifact": saved["negative_controls"]["negative_control_has_m_tag_auc"], "rerun": nc_m, "match": nc_m == saved["negative_controls"]["negative_control_has_m_tag_auc"]},
    }
    print(f"reproduction done ({time.time() - t0:.0f}s); mismatches: {[k for k, v in repro.items() if not v['match']]}", flush=True)

    # ---------------- historical feature definition vs corrected anchored key
    main_h, oof_h = task_block("historical_key_CRC_vs_Normal", X_hist, y, "chr:start-end:strand key, first duplicate kept (historical)")
    early_h, _ = task_block("historical_key_Early_vs_Normal", X_hist[early], y[early], "same, stage I-II vs normal")
    Xa = np.log1p(np.clip(Xraw, 0, None)).T.astype(np.float32)
    anchored_ids = da.locus_key(meta, True).tolist()
    main_a, oof_a = task_block("anchored_key_CRC_vs_Normal", Xa, y, "key adds the CGCGCGG anchor, keeping all 205,250 rows (corrected)")
    early_a, _ = task_block("anchored_key_Early_vs_Normal", Xa[early], y[early], "same, stage I-II vs normal")
    print(f"primary tasks done ({time.time() - t0:.0f}s): historical {main_h['metrics_seed42']['roc_auc']:.4f}, anchored {main_a['metrics_seed42']['roc_auc']:.4f}", flush=True)

    # ---------------- technical confounding
    nz_hist = (X_hist > 0).sum(1).astype(float)
    tech = {
        "T1_historical_tech_summary_4": (tech4, "detected loci, zero fraction, mean and sd of log1p values (the historical 0.76 control)"),
        "T2_detected_loci_only": (nz_hist[:, None], "number of loci with a non-zero value"),
        "T3_total_umepm_only": (st[["total_umepm"]].to_numpy(float), "sum of uMePM over all loci"),
        "T4_serial_number_only": (st[["serial"]].to_numpy(float), "numeric part of the sample title (possible processing-order proxy)"),
        "T5_m_tag_only": (st[["m_tag"]].to_numpy(float), "undocumented '_m' tag"),
        "T6_all_technical": (np.column_stack([tech4, st["total_umepm"], st["serial"], st["m_tag"]]), "T1 plus total uMePM, serial number and tag"),
    }
    tech_blocks, tech_oof = [], {}
    for k, (F, note) in tech.items():
        b, o = task_block(k, F, y, note, select=False)
        b["paired_difference_primary_minus_this"] = paired_delta(y, oof_h, o)
        tech_blocks.append(b)
        tech_oof[k] = o
    C6 = tech["T6_all_technical"][0]
    oof_comb = da.oof_with_covariates(X_hist, C6, y, seed=42)
    comb_auc_seeds = [float(roc_auc_score(y, da.oof_with_covariates(X_hist, C6, y, seed=s))) for s in SEEDS]
    incremental = {
        "question": "Do the loci add information beyond the technical covariates (detected loci, zero fraction, mean, sd, total uMePM, serial number, tag)?",
        "technical_only_auc": float(roc_auc_score(y, tech_oof["T6_all_technical"])), "loci_only_auc": float(roc_auc_score(y, oof_h)), "loci_plus_technical_auc": float(roc_auc_score(y, oof_comb)),
        "loci_plus_technical_over_seeds": {"mean": float(np.mean(comb_auc_seeds)), "min": float(np.min(comb_auc_seeds)), "max": float(np.max(comb_auc_seeds))},
        "loci_plus_technical_minus_technical_only": paired_delta(y, oof_comb, tech_oof["T6_all_technical"]),
        "loci_plus_technical_minus_loci_only": paired_delta(y, oof_comb, oof_h),
        "reading": "If adding loci to the technical covariates does not raise AUC beyond what resampling noise allows, the loci carry no demonstrable information beyond the technical covariates in this cohort.",
    }
    serial = st["serial"].to_numpy(float)
    batch = {c: {"spearman_serial_vs_detected_loci": float(spearmanr(serial[y == c], nz_hist[y == c]).statistic), "n": int((y == c).sum())} for c in (1, 0)}
    batch["all_samples"] = float(spearmanr(serial, nz_hist).statistic)
    ser_t = pd.qcut(serial, 3, labels=["low", "mid", "high"])
    ser_strata = []
    for lab in ["low", "mid", "high"]:
        mk = np.asarray(ser_t == lab)
        yy = y[mk]
        ok = len(np.unique(yy)) == 2 and min(yy.sum(), (1 - yy).sum()) >= 10
        ser_strata.append({"serial_tertile": lab, "range": [float(serial[mk].min()), float(serial[mk].max())], "n": int(mk.sum()), "n_crc": int(yy.sum()), "n_normal": int((1 - yy).sum()),
                           "primary_oof_auc": float(roc_auc_score(yy, oof_h[mk])) if ok else None, "detected_loci_only_auc": float(roc_auc_score(yy, nz_hist[mk])) if ok else None})
    tert = pd.qcut(nz_hist, 3, labels=["low", "mid", "high"])
    strata = []
    for lab in ["low", "mid", "high"]:
        mk = np.asarray(tert == lab)
        yy = y[mk]
        ok = len(np.unique(yy)) == 2 and min(yy.sum(), (1 - yy).sum()) >= 10
        strata.append({"detected_loci_tertile": lab, "range": [int(nz_hist[mk].min()), int(nz_hist[mk].max())], "n": int(mk.sum()), "n_crc": int(yy.sum()), "n_normal": int((1 - yy).sum()),
                       "primary_oof_auc": float(roc_auc_score(yy, oof_h[mk])) if ok else None,
                       "tech_summary_oof_auc": float(roc_auc_score(yy, tech_oof["T1_historical_tech_summary_4"][mk])) if ok else None})
    assoc = {}
    for c in ("n_detected_loci", "total_umepm", "zero_fraction", "serial"):
        v = st[c].to_numpy(float)
        rng = np.random.default_rng(42)
        bs = []
        for _ in range(N_BOOT):
            i = rng.integers(0, len(y), len(y))
            if len(np.unique(y[i])) == 2:
                bs.append(roc_auc_score(y[i], v[i]))
        assoc[c] = {"auc_as_score_for_crc": float(roc_auc_score(y, v)), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    "median_crc": float(np.median(v[y == 1])), "median_normal": float(np.median(v[y == 0])), "mannwhitney_p": float(mannwhitneyu(v[y == 1], v[y == 0]).pvalue)}
    order = {"Stage_I": 1, "Stage_II": 2, "Stage_III": 3, "Stage_IV": 4}
    stage_n = st.loc[y == 1, "stage"].map(order).to_numpy(float)
    rho_stage = {c: float(spearmanr(st.loc[y == 1, c], stage_n).statistic) for c in ("n_detected_loci", "total_umepm")}
    confound = {
        "question": "Does the classifier learn disease-associated methylation or technical detection patterns?",
        "primary_historical": main_h["metrics_seed42"]["roc_auc"], "primary_historical_over_seeds": main_h["roc_auc_over_seeds"],
        "technical_only_models": tech_blocks, "incremental_value_of_loci_over_technical_covariates": incremental,
        "processing_order_proxy": {"serial_number_vs_detected_loci_within_class": batch, "serial_tertile_analysis": ser_strata,
                                   "reading": "Serial numbers differ between classes (CRC median 94, normal 134). If detected-loci counts drift with serial number inside a class, processing order is acting as a batch variable."},
        "technical_features_vs_disease": assoc, "technical_vs_stage_spearman_among_crc": rho_stage,
        "m_tag_by_label": pd.crosstab(st["m_tag"], st["label"]).to_dict("index"),
        "detected_loci_tertile_analysis": {"strata": strata, "reading": "AUC of the primary classifier's out-of-fold predictions within strata of similar detection depth. If it stays well above the technical model's AUC within strata, locus information beyond depth is present."},
        "interpretation_rules": "Technical variables were not removed to raise AUC. They are modelled separately to measure how much of the result they can reproduce.",
    }
    write("gse124600_confounding_audit.json", confound)
    print(f"confounding done ({time.time() - t0:.0f}s)", flush=True)

    # ---------------- biomarker audit (anchored key; no locus is called a biomarker)
    _, _, selected, contrib = ca.fold_isolated_oof(Xa, y, seed=42, collect=True)
    seed_stable, per_seed_jac = [], []
    for s in SEEDS:
        _, _, sel, _ = ca.fold_isolated_oof(Xa, y, seed=s, collect=True)
        sets = [set(x.tolist()) for x in sel]
        seed_stable.append(set.intersection(*sets))
        per_seed_jac.append(float(np.mean([len(a & b) / len(a | b) for i, a in enumerate(sets) for b in sets[i + 1:]])))
    stable = sorted(set.intersection(*[set(x.tolist()) for x in selected]))
    nd = st["n_detected_loci"].to_numpy(float)
    rnd = rankdata(nd) - rankdata(nd).mean()

    def spearman_cols(M):
        R = np.apply_along_axis(rankdata, 0, M)
        Rc = R - R.mean(0)
        return (Rc * rnd[:, None]).sum(0) / (np.sqrt((Rc ** 2).sum(0)) * np.sqrt((rnd ** 2).sum()) + 1e-12)

    rho_all = np.concatenate([spearman_cols(Xa[:, i:i + 20000]) for i in range(0, Xa.shape[1], 20000)])
    pv = np.ones(Xa.shape[1])
    pos, neg = Xa[y == 1], Xa[y == 0]
    for i in range(0, Xa.shape[1], 20000):
        r = mannwhitneyu(pos[:, i:i + 20000], neg[:, i:i + 20000], axis=0, method="asymptotic")
        pv[i:i + 20000] = np.nan_to_num(r.pvalue, nan=1.0)
    qv = ca.bh_fdr(pv)
    mean_diff = pos.mean(0) - neg.mean(0)
    genes = pd.read_csv(GENES, sep="\t", usecols=["gene", "chrom", "chromStart", "chromEnd", "strand"])
    ann_all = da.gene_overlap(meta.drop_duplicates(["#chr", "str"]), genes)
    ann_stable = da.gene_overlap(meta.iloc[stable], genes)
    share = {"depth_correlated": 0.0, "not_depth_correlated": 0.0}
    tot = 0.0
    for sidx, cabs in zip(selected, contrib):
        w = cabs.sum(0)
        dep = np.abs(rho_all[sidx]) > 0.3
        share["depth_correlated"] += w[dep].sum()
        share["not_depth_correlated"] += w[~dep].sum()
        tot += w.sum()
    share = {k: v / tot for k, v in share.items()}
    pd.DataFrame({"locus": [anchored_ids[i] for i in stable], "mean_log_diff_crc_minus_normal": mean_diff[stable], "mwu_p": pv[stable], "bh_q": qv[stable],
                  "spearman_with_detected_loci": rho_all[stable], "gene_body": ann_stable["gene_body"].to_numpy(), "promoter": ann_stable["promoter"].to_numpy()}).sort_values("bh_q").to_csv(OUT / "gse124600_stable_loci.csv", index=False)
    mapped_all = (ann_all["n_gene_body"] > 0) | (ann_all["n_promoter"] > 0)
    mapped_st = (ann_stable["n_gene_body"] > 0) | (ann_stable["n_promoter"] > 0)
    biomarker = {
        "feature_definition": "anchored key chr:start-end:strand:a<CGCGCGG index>; 205,250 rows",
        "genome_assembly": "hg19 (stated in the sample processing text; every position lies inside the hg19 chromosome lengths)",
        "coordinate_validation": coords, "duplicate_loci": dup_rep,
        "annotation": {"resource": "Xena hugo_gencode_good_hg19_V24lift37_probemap (GENCODE V24 lifted to hg19), gene intervals; promoter = TSS -2000 to +500 bp", "positions_annotated": int(len(ann_all)),
                       "gene_body_mapped_fraction": float((ann_all["n_gene_body"] > 0).mean()), "promoter_mapped_fraction": float((ann_all["n_promoter"] > 0).mean()),
                       "either_mapped_fraction": float(mapped_all.mean()), "unmapped_positions": int((~mapped_all).sum()), "stable_loci": int(len(stable)), "stable_loci_unmapped": int((~mapped_st).sum()),
                       "caveats": ["positional overlap only, not a regulatory link",
                                   "CGI_num and cg_num are indices (island ID and CpG ordinal after the anchor), not counts: the earlier 'overlap with CpG islands 100%' and 'median CpG count 5' statements are artifacts of that misreading",
                                   "the BED-style position convention was not verified against a reference genome"]},
        "differential_methylation": {"test": "Mann-Whitney U, CRC vs normal, all 268 samples, BH-FDR over 205,250 loci", "scope": "descriptive; not fold-internal", "n_tested": int(Xa.shape[1]),
                                     "n_q_lt_0.05": int((qv < 0.05).sum()), "n_q_lt_0.01": int((qv < 0.01).sum()), "n_p_lt_0.05_uncorrected": int((pv < 0.05).sum()),
                                     "bonferroni_threshold": 0.05 / Xa.shape[1], "n_bonferroni": int((pv < 0.05 / Xa.shape[1]).sum()),
                                     "correction_needed": "yes: 205,250 simultaneous tests, so uncorrected p-values are not interpretable"},
        "selection_stability": {"n_seeds": len(SEEDS), "stable_5_of_5_folds_per_seed": [len(s) for s in seed_stable], "stable_in_every_seed": len(set.intersection(*seed_stable)),
                                "mean_pairwise_fold_jaccard_per_seed": per_seed_jac, "seed42_stable_loci": len(stable)},
        "technical_association": {"fraction_all_loci_abs_spearman_with_detected_loci_gt_0.3": float((np.abs(rho_all) > 0.3).mean()),
                                  "fraction_stable_loci_abs_spearman_gt_0.3": float((np.abs(rho_all[stable]) > 0.3).mean()), "median_abs_spearman_stable": float(np.median(np.abs(rho_all[stable]))),
                                  "median_abs_spearman_all": float(np.median(np.abs(rho_all))), "share_of_absolute_contribution_from_depth_correlated_loci": share},
        "stable_loci_fraction_fdr_significant": float((qv[stable] < 0.05).mean()),
        "interpretation_limits": ["model importance, differential association and gene overlap do not make a locus a CRC biomarker", "no causal statement is supported",
                                  "signal is entangled with the number of detected loci, which tracks sequencing depth and cfDNA input", "no independent cohort"],
    }
    write("gse124600_biomarker_audit.json", biomarker)
    print(f"biomarker done ({time.time() - t0:.0f}s)", flush=True)

    validation = {
        "dataset": "GSE124600", "cohort": f"{len(y)} plasma samples ({int(y.sum())} CRC, {int((1 - y).sum())} normal) of 274 in GEO", "validation_method": "5-fold sample-level StratifiedKFold; not donor-grouped (no donor identifier)",
        "historical_reproduction": repro, "all_reproduced_exactly": all(v["match"] for v in repro.values()),
        "historical_feature_definition": {"CRC_vs_Normal": main_h, "Early_Stage_I_II_vs_Normal": early_h},
        "corrected_anchored_feature_definition": {"CRC_vs_Normal": main_a, "Early_Stage_I_II_vs_Normal": early_a},
        "sample_alignment": data_audit["alignment_checks"], "claims": {"patient_independent_validation": False, "external_validation": False},
    }
    write("gse124600_validation_metrics.json", validation)
    print(f"5mC done in {time.time() - t0:.0f}s", flush=True)


# ============================================================================ 5hmC
def run_5hmc() -> None:
    """Label and data audit only. No model is trained and no label is inferred."""
    t0 = time.time()
    rows, cur, series = [], None, {}
    with gzip.open(RAW_H / "GSE263030_family.soft.gz", "rt", errors="replace") as fh:
        for line in fh:
            if line.startswith("^SAMPLE"):
                cur = {"gsm": line.split("=", 1)[1].strip(), "chars": []}
                rows.append(cur)
                continue
            if line.startswith(("^SERIES", "^PLATFORM")):
                cur = None
                continue
            k, _, v = line.rstrip("\n").partition(" = ")
            if cur is None:
                if k.startswith("!Series_"):
                    series.setdefault(k, []).append(v)
                continue
            if k == "!Sample_title":
                cur["title"] = v
            elif k == "!Sample_characteristics_ch1":
                cur["chars"].append(v)
            elif k == "!Sample_description":
                cur.setdefault("desc", []).append(v)
            elif k == "!Sample_source_name_ch1":
                cur["source"] = v
    d = pd.DataFrame(rows)
    d["nci_id"] = d["title"].str.extract(r"PLCO_ID\s+([A-Za-z]+\s*\d+)", expand=False)
    d["desc_number"] = d["desc"].map(lambda x: x[1] if len(x) > 1 else "").str.extract(r"PLCO-(\d+)", expand=False).astype(float)
    m = pd.read_csv(RAW_H / "GSE263030_ReadsCount.txt.gz", sep="\t", index_col=0)
    col_number = pd.Series(m.columns).str.extract(r"PLCO(\d+)", expand=False).astype(float)
    X = m.to_numpy(dtype=np.float64)
    libs = X.sum(0)
    char_keys = sorted({c.split(":")[0] for r in rows for c in r["chars"]})
    design = " ".join(series.get("!Series_overall_design", []))
    data_audit = {
        "accession": "GSE263030", "assay": "5hmC-Seal (selective chemical labelling and enrichment of 5-hydroxymethylcytosine), hg19, gene-body read counts", "publication_pmid": (series.get("!Series_pubmed_id") or [None])[0],
        "verification_level": "SOFT file and the supplementary matrix read directly",
        "biological_material": {"records": int(len(d)), "source": d["source"].unique().tolist(), "dna_source": sorted({c for r in rows for c in r["chars"] if c.startswith("dna source")}),
                                "extraction": "QIAamp Circulating cfDNA kit, 3-8 ng cfDNA per assay", "plasma_cfDNA_confirmed": bool(d["source"].eq("peripheral plasma").all()),
                                "archived_samples": "decades-old PLCO plasma (300 uL per subject) supplied by the NCI"},
        "measured_values": {"quantity": "5hmC enrichment (reads over gene bodies), not a methylation fraction and not per-CpG", "unit": "gene-level read counts. The SOFT text calls the file 'normalized reads counts (DESeq2)', but the values are all integers and sample totals span about nine-fold, which looks like raw counts. This conflict is unresolved, so no normalisation is assumed",
                            "data_state": "processed (aligned and counted); no raw reads in GEO; normalisation status unclear", "n_genes": int(m.shape[0]), "n_samples": int(m.shape[1]),
                            "values_integer": bool(np.allclose(X, np.round(X))), "library_total_max_over_min": float(libs.max() / libs.min()), "min": float(X.min()), "max": float(X.max()), "zero_fraction": float((X == 0).mean())},
        "label_fields_in_geo": {"characteristic_keys": char_keys, "case_control_field": "none", "stage_field": "none", "age_sex_race_field": "none", "time_to_diagnosis_field": "none"},
        "design_text": {"cases": "diagnosed with CRC within 36 months of blood collection (n = 201 per the text)", "controls": "cancer-free on follow-up (n = 402 per the text)",
                        "matching": "1:2 case:control matched on age, sex and race", "access_statement": "case/control status and clinicodemographics must be requested from NCI CDAS", "text_excerpt": design[:600]},
        "counts": {"text_cases": 201, "text_controls": 402, "text_total": 603, "sample_records": int(len(d)), "matrix_columns": int(m.shape[1]), "difference_records_vs_text": 603 - int(len(d))},
        "identifiers": {"titles_with_masked_nci_plco_id": int(d["nci_id"].notna().sum()), "unique_masked_nci_plco_ids": int(d["nci_id"].nunique()), "unique_titles": int(d["title"].nunique()),
                        "description_numbers_unique": int(d["desc_number"].nunique()), "matrix_column_numbers_unique": int(col_number.nunique()),
                        "description_numbers_found_in_matrix_columns": int(d["desc_number"].isin(set(col_number.dropna())).sum()), "matrix_columns_unique_names": bool(m.columns.is_unique),
                        "donor_level_identifier": "masked NCI PLCO ID in each title", "reading": "Three identifier schemes exist (title ID, description label, matrix column). The title ID is a masked participant ID, so repeated participants could be checked, but nothing links any of them to an outcome without CDAS."},
        "quality_control": {"library_size_quantiles_0_10_50_90_100": np.quantile(libs, [0, .1, .5, .9, 1]).round(0).tolist(), "identical_columns": int(m.T.duplicated().sum()), "all_zero_samples": int((libs == 0).sum()), "per_sample_qc_in_geo": "none"},
        "limitations": ["no outcome labels in GEO", "no age, sex, race, matching-set or follow-up variables", "processed data only", "one record fewer than the design text"],
    }
    write("gse263030_data_audit.json", data_audit)
    feas = {
        "accession": "GSE263030", "decision_scope": "feasibility and label audit only; no 5hmC classifier was trained",
        "dataset_readiness": {"matrix_present": True, "samples": int(m.shape[1]), "genes": int(m.shape[0]), "metadata_complete_for_supervised_learning": False},
        "assay_confirmation": "5hmC-Seal on plasma cfDNA (not bisulfite-based 5mC, not MCTA-Seq). Values are gene-body enrichment counts. It is a different measurement from GSE124600.",
        "label_provenance": {"verified_labels_available": 0, "verified_label_source": "none", "required_source": "NCI Cancer Data Access System (CDAS) approved request",
                             "geo_statement": "case/control status and clinicodemographics are withheld by CDAS and must be requested from it"},
        "available_clinical_variables": [], "available_non_clinical_variables": ["masked PLCO participant ID", "gene-level normalised counts", "library size"],
        "missing_information": ["case/control status", "time between blood draw and diagnosis", "age, sex, race", "case-control matching set", "diagnosis date or follow-up end", "stage", "the training/validation split used by the authors"],
        "forbidden_inferences_not_made": ["labels from sample names, titles, IDs or column order", "controls guessed from the 1:2 design", "time-to-diagnosis values", "sample order as clinical evidence"],
        "experiments_not_run": {"supervised_case_control_classification": "blocked: no verified labels", "time_to_diagnosis_analysis": "blocked: no verified timing and no defined index date",
                                "label_free_unsupervised_QC": "only library-size QC was done; it is not a disease signal"},
        "potential_research_use_after_unmasking": ["matched case-control analysis using the matching sets", "time-to-diagnosis (0-12, 12-24, 24-36 months) analysis with the index date set to blood collection",
                                                  "leakage-free evaluation using the NCI participant IDs, which prevent repeated participants across folds"],
        "blocking_issues": ["outcome labels are access-controlled", "timing and matching information are access-controlled"],
        "modality_separation": "5hmC data must not be concatenated with GSE124600 5mC, nor share features or preprocessing without assay-specific justification",
        "recommendation": "Keep `blocked`. A completed feasibility audit does not make a 5hmC model implemented. Revisit only with approved CDAS labels and timing.",
        "status": "blocked",
    }
    write("gse263030_5hmc_feasibility.json", feas)
    print(f"5hmC audit done in {time.time() - t0:.0f}s", flush=True)


# ============================================================================ summary
def run_summary() -> None:
    """Assemble the cross-dataset summary from the generated reports. Statuses are separate for 5mC and 5hmC."""
    rd = lambda n: json.loads((OUT / n).read_text())  # noqa: E731
    d5, conf, bio, val = rd("gse124600_data_audit.json"), rd("gse124600_confounding_audit.json"), rd("gse124600_biomarker_audit.json"), rd("gse124600_validation_metrics.json")
    d_h, feas = rd("gse263030_data_audit.json"), rd("gse263030_5hmc_feasibility.json")
    inc = conf["incremental_value_of_loci_over_technical_covariates"]
    t6 = next(b for b in conf["technical_only_models"] if b["task"].startswith("T6"))
    t2 = next(b for b in conf["technical_only_models"] if b["task"].startswith("T2"))
    leakage = [
        {"step": "imputation", "finding": "none performed; the matrix has no missing values", "severity": "None detected"},
        {"step": "scaling", "finding": "StandardScaler is fitted on each training fold (run_loci_cv, run_tabular_cv)", "severity": "None detected"},
        {"step": "normalisation", "finding": "uMePM is normalised per sample by the authors (per million mapped reads); log1p is a fixed transform with no learned parameter", "severity": "None detected"},
        {"step": "locus filtering", "finding": "VarianceThreshold is fitted per training fold. The key-based 'keep first' de-duplication uses no labels but is a key collision (see findings)", "severity": "None detected"},
        {"step": "feature selection", "finding": "SelectKBest(f_classif, 200) is fitted per training fold. The rerun reproduced all historical numbers exactly", "severity": "None detected"},
        {"step": "differential methylation", "finding": "not used to build the model. The audit's Mann-Whitney tests use all samples and are descriptive only", "severity": "None detected"},
        {"step": "dimensionality reduction and batch correction", "finding": "none applied", "severity": "None detected"},
        {"step": "hyperparameters and threshold", "finding": "fixed (alpha 10, k 200, threshold 0.5); no search, so nested CV is not required. Their origin is undocumented", "severity": "Low"},
        {"step": "splits", "finding": "sample-level StratifiedKFold; no donor identifier, so repeated patients cannot be excluded and the result is not patient-independent", "severity": "Medium"},
        {"step": "sample identifiers", "finding": "the model uses loci only, but the title serial number alone gives AUC 0.71, so processing order is a possible batch proxy", "severity": "Medium"},
        {"step": "cohort definition", "finding": "268 of 274 plasma records used, by supplementary-file membership", "severity": "Low"},
    ]
    findings = [
        {"id": "F01", "severity": "High", "finding": "Technical-only models (detected loci, depth, serial number, tag) reproduce the classifier's AUC (0.827 vs 0.830). The internal AUC cannot be read as disease-specific methylation."},
        {"id": "F02", "severity": "High", "finding": "All 53 loci stable across folds correlate with the number of detected loci, which carries 99.5% of the absolute model contribution."},
        {"id": "F03", "severity": "Medium", "finding": "No donor identifier: sample-level folds and sample-level intervals only; donor independence unresolved."},
        {"id": "F04", "severity": "Medium", "finding": "Sample serial number alone separates the classes (AUC 0.71): CRC and normal samples were numbered in different ranges."},
        {"id": "F05", "severity": "Medium", "finding": "Locus key chr:start-end:strand collides for 4,570 rows (2,869 groups with different values); 'keep first' discards them. The corrected anchored key leaves AUC unchanged."},
        {"id": "F06", "severity": "Medium", "finding": "Earlier provenance statements misread CGI_num and cg_num (indices) as counts: '100% CpG-island overlap' and 'median CpG count 5' are artifacts."},
        {"id": "F07", "severity": "Low", "finding": "268 of 274 plasma records are used by file membership; the 6 others sit in a differently processed file."},
        {"id": "F08", "severity": "Low", "finding": "Bootstrap CI used 300 resamples and treats samples as independent."},
        {"id": "F09", "severity": "Low", "finding": "The series 'sumP' definition of uMePM and the '_m' tag are not documented; the tag is unrelated to the label (AUC 0.49)."},
    ]
    summary = {
        "leakage_audit": leakage, "findings": findings, "severity_counts": {k: sum(f["severity"] == k for f in findings) for k in ("Critical", "High", "Medium", "Low")},
        "scope": "separate audits of GSE124600 (5mC, MCTA-Seq) and GSE263030 (5hmC-Seal); the two matrices were never combined",
        "gse124600_5mc": {
            "status": "internally_evaluated",
            "status_basis": ("The pipeline is leakage-free and every historical number reproduces exactly, sample and label alignment is verified, and the limitations are documented. "
                             "The internal result is not evidence of disease-specific methylation: technical-only models match it, and the selected loci track the number of detected loci."),
            "not_claimed": ["externally_validated", "patient-independent validation", "validated CRC biomarker loci"],
            "historical_reproduced_exactly": val["all_reproduced_exactly"],
            "roc_auc": val["historical_feature_definition"]["CRC_vs_Normal"]["metrics_seed42"]["roc_auc"], "roc_auc_over_seeds_mean": val["historical_feature_definition"]["CRC_vs_Normal"]["roc_auc_over_seeds"]["mean"],
            "technical_only_auc_all_covariates": t6["metrics_seed42"]["roc_auc"], "detected_loci_only_auc": t2["metrics_seed42"]["roc_auc"],
            "loci_plus_technical_minus_technical_only": inc["loci_plus_technical_minus_technical_only"],
            "stable_loci_depth_correlated_fraction": bio["technical_association"]["fraction_stable_loci_abs_spearman_gt_0.3"],
            "donor_level_independence": "unresolved", "duplicate_key_defect_changes_result": False,
        },
        "gse263030_5hmc": {"status": feas["status"], "verified_labels": feas["label_provenance"]["verified_labels_available"], "model_trained": False, "blocking_issues": feas["blocking_issues"],
                           "samples": d_h["counts"]["sample_records"], "assay": "5hmC-Seal gene-body counts"},
        "modality_separation": {"matrices_combined": False, "features_transferred": False, "5mC_feature_space": "205,250 CpG-anchored MCTA-Seq loci (hg19)", "5hmC_feature_space": "19,100 gene-body count features (hg19)"},
        "reports": sorted(p.name for p in OUT.glob("*.json")),
    }
    write("cfdna_audit_summary.json", summary)
    print(json.dumps(clean(summary), indent=2)[:1800])


if __name__ == "__main__":
    {"5mc": run_5mc, "5hmc": run_5hmc, "summary": run_summary}[sys.argv[1]]()
