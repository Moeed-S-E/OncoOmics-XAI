"""Phase 01 analysis of saved OOF predictions (cheap, no raw matrices).

Reads ``reports/tissue/audit/oof_predictions_phase01.csv`` (from
``phase01_reproduction``) and the historical stress-test OOF file, and writes
``model_evaluation_phase01.csv``, ``fusion_vs_single_phase01.csv``,
``stress_test_cluster_ci_phase01.csv`` and ``model_evaluation_audit.json``.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from oncoomics.evaluation.confidence_intervals import (
    cluster_bootstrap_metric_cis,
    compute_full_metrics,
    resample_clusters,
)

OUT = Path("reports/tissue/audit")
N_BOOT = 1000
SEEDS_PRIMARY = 42


def paired_auc_difference(y, p_a, p_b, groups, n_boot=N_BOOT, seed=42) -> dict:
    """AUC(a) - AUC(b) with a paired donor-level bootstrap (same donors for both)."""
    rng = np.random.default_rng(seed)
    point = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    diffs = []
    for _ in range(n_boot):
        idx = resample_clusters(groups, rng)
        if len(np.unique(y[idx])) < 2:
            continue
        diffs.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    d = np.asarray(diffs)
    return {
        "delta_auc": float(point),
        "ci_lower_95": float(np.percentile(d, 2.5)),
        "ci_upper_95": float(np.percentile(d, 97.5)),
        "n_valid_boot": int(d.size),
    }


def feature_stability(feats: dict) -> dict:
    out: dict = {}
    for seed, folds in feats.items():
        entry = {}
        for mod in ("rna", "meth"):
            sets = [set(folds[f][mod]) for f in sorted(folds)]
            counts: dict[str, int] = {}
            for s in sets:
                for g in s:
                    counts[g] = counts.get(g, 0) + 1
            jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]
            entry[mod] = {
                "n_selected_per_fold": [len(s) for s in sets],
                "n_in_all_folds": int(sum(c == len(sets) for c in counts.values())),
                "n_in_at_least_4_folds": int(sum(c >= 4 for c in counts.values())),
                "n_in_any_fold": len(counts),
                "mean_pairwise_fold_jaccard": float(np.mean(jac)),
            }
        out[seed] = entry
    for mod in ("rna", "meth"):
        per_seed = [set.intersection(*[set(folds[f][mod]) for f in folds]) for folds in feats.values()]
        out[f"{mod}_stable_all_folds_in_every_seed"] = len(set.intersection(*per_seed))
        out[f"{mod}_stable_all_folds_per_seed_sizes"] = [len(s) for s in per_seed]
    return out


def main() -> None:  # pragma: no cover - needs OOF artifact
    oof = pd.read_csv(OUT / "oof_predictions_phase01.csv")
    rows, ci_rows, fusion_rows = [], [], []

    for (seed, mod, model), g in oof.groupby(["seed", "modality", "model"]):
        g = g.sort_values("sampleID")
        m = compute_full_metrics(g["label"].to_numpy(), g["prob"].to_numpy())
        m.update({"seed": seed, "modality": mod, "model": model,
                  "evaluation": "5-fold donor-grouped OOF, TCGA-COAD, threshold 0.5"})
        rows.append(m)
        if seed == SEEDS_PRIMARY:
            ci = cluster_bootstrap_metric_cis(
                g["label"].to_numpy(), g["prob"].to_numpy(), g["donor"].to_numpy(), n_boot=N_BOOT
            )
            ci.insert(0, "model", model)
            ci.insert(0, "modality", mod)
            ci_rows.append(ci)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "model_evaluation_phase01.csv", index=False)
    pd.concat(ci_rows).to_csv(OUT / "model_evaluation_cluster_ci_phase01.csv", index=False)

    pub = pd.read_csv("reports/tabular_benchmark_summary.csv")
    cmp_rows = []
    for _, r in pub.iterrows():
        if r["model"] not in ("RandomForest", "XGBoost"):
            continue
        new = metrics[(metrics.seed == 42) & (metrics.modality == r["modality"]) & (metrics.model == r["model"])].iloc[0]
        cmp_rows.append({
            "modality": r["modality"], "model": r["model"],
            "published_oof_roc_auc": r["oof_roc_auc"], "rerun_oof_roc_auc": new["roc_auc"],
            "published_oof_specificity": r["oof_specificity"], "rerun_oof_specificity": new["specificity"],
        })
    cmp_df = pd.DataFrame(cmp_rows)
    cmp_df["abs_auc_diff"] = (cmp_df.published_oof_roc_auc - cmp_df.rerun_oof_roc_auc).abs()
    cmp_df["abs_spec_diff"] = (cmp_df.published_oof_specificity - cmp_df.rerun_oof_specificity).abs()
    cmp_df.to_csv(OUT / "reproduction_vs_published_phase01.csv", index=False)

    for model in sorted(oof["model"].unique()):
        for seed in sorted(oof["seed"].unique()):
            sub = oof[(oof.seed == seed) & (oof.model == model)]
            piv = {mod: d.sort_values("sampleID") for mod, d in sub.groupby("modality")}
            y = piv["RNA_only"]["label"].to_numpy()
            groups = piv["RNA_only"]["donor"].to_numpy()
            for single in ("RNA_only", "Meth_only"):
                rec = {"model": model, "seed": seed, "comparison": f"Fusion - {single}"}
                pa, pb = piv["Multiomic_Fusion"]["prob"].to_numpy(), piv[single]["prob"].to_numpy()
                if seed == SEEDS_PRIMARY:
                    rec.update(paired_auc_difference(y, pa, pb, groups))
                else:
                    rec["delta_auc"] = float(roc_auc_score(y, pa) - roc_auc_score(y, pb))
                rec["fusion_auc"] = float(roc_auc_score(y, pa))
                rec["single_auc"] = float(roc_auc_score(y, pb))
                rec["delta_balanced_accuracy"] = float(
                    compute_full_metrics(y, pa)["balanced_accuracy"] - compute_full_metrics(y, pb)["balanced_accuracy"]
                )
                fusion_rows.append(rec)
    fusion = pd.DataFrame(fusion_rows)
    fusion.to_csv(OUT / "fusion_vs_single_phase01.csv", index=False)

    stability = (
        metrics.groupby(["modality", "model"])
        .agg(auc_mean=("roc_auc", "mean"), auc_sd=("roc_auc", "std"), auc_min=("roc_auc", "min"),
             spec_mean=("specificity", "mean"), spec_min=("specificity", "min"),
             sens_mean=("sensitivity", "mean"), balacc_mean=("balanced_accuracy", "mean"),
             brier_mean=("brier", "mean"))
        .reset_index()
    )
    stability.to_csv(OUT / "seed_stability_phase01.csv", index=False)

    feats = json.loads((OUT / "selected_features_phase01.json").read_text())
    fs = feature_stability(feats)
    pubf = json.loads(Path("reports/selected_biomarkers_by_fold.json").read_text())
    pf = pubf.get("per_fold", pubf)
    same = {}
    for f in sorted(feats["42"]):
        k = f"fold_{f}"
        if k in pf:
            same[k] = {
                "rna_identical": set(pf[k]["rna_genes"]) == set(feats["42"][f]["rna"]),
                "meth_identical": set(pf[k]["meth_cpgs"]) == set(feats["42"][f]["meth"]),
            }
    fs["seed42_vs_published_selected_features"] = same

    from oncoomics.pipelines.tissue.evaluation.clinical_stress_test import parse_stage_group
    from oncoomics.pipelines.tissue.splits import build_patient_groups

    man = pd.read_parquet("data/interim/tissue/sample_manifest.parquet")
    clin = pd.read_csv("data/raw/clinical/COAD_clinicalMatrix", sep="\t",
                       usecols=["sampleID", "pathologic_stage"], low_memory=False)
    merged = man.merge(clin.drop_duplicates("sampleID"), on="sampleID", how="left")
    merged["donor"] = build_patient_groups(merged)
    merged["stage_group"] = merged["pathologic_stage"].apply(parse_stage_group)
    t1 = merged[((merged.label == 1) & (merged.stage_group == "Early_Stage_I_II")) | (merged.label == 0)].reset_index(drop=True)
    t2 = merged[(merged.label == 1) & merged.stage_group.isin(["Early_Stage_I_II", "Late_Stage_III_IV"])].reset_index(drop=True)
    t2 = t2.assign(target=(t2.stage_group == "Late_Stage_III_IV").astype(int))
    st = pd.read_csv("reports/clinical_stress_test_oof_predictions.csv")
    st_rows = []
    for (task, model), g in st.groupby(["task", "model"]):
        frame = t1 if task == "Early_Stage_vs_Normal" else t2
        g = g.sort_values("sample_index")
        assert len(g) == len(frame), f"{task}: {len(g)} OOF rows vs {len(frame)} reconstructed samples"
        y_ref = frame["label"] if task == "Early_Stage_vs_Normal" else frame["target"]
        assert (g["actual"].to_numpy() == y_ref.to_numpy()).all(), "label reconstruction mismatch"
        ci = cluster_bootstrap_metric_cis(g["actual"].to_numpy(), g["probability"].to_numpy(),
                                          frame["donor"].to_numpy(), n_boot=N_BOOT)
        ci.insert(0, "model", model)
        ci.insert(0, "task", task)
        full = compute_full_metrics(g["actual"].to_numpy(), g["probability"].to_numpy())
        ci["tn"], ci["fp"], ci["fn"], ci["tp"] = full["tn"], full["fp"], full["fn"], full["tp"]
        st_rows.append(ci)
    pd.concat(st_rows).to_csv(OUT / "stress_test_cluster_ci_phase01.csv", index=False)
    stage_counts = {
        "tumour_stage_groups_in_manifest": merged[merged.label == 1]["stage_group"].value_counts().to_dict(),
        "tumour_pathologic_stage_raw": merged[merged.label == 1]["pathologic_stage"].fillna("NA").value_counts().to_dict(),
    }

    summary = {
        "evaluation_cohort": "TCGA-COAD 297 samples / 281 donors",
        "validation_method": "StratifiedGroupKFold(5, shuffle, seeds 42/43/44), donor-grouped, fold-isolated preprocessing",
        "reproduction_vs_published_seed42": cmp_df.round(6).to_dict(orient="records"),
        "max_abs_auc_diff_seed42": float(cmp_df["abs_auc_diff"].max()),
        "max_abs_spec_diff_seed42": float(cmp_df["abs_spec_diff"].max()),
        "seed_stability": stability.round(6).to_dict(orient="records"),
        "fusion_vs_single": fusion.round(6).to_dict(orient="records"),
        "feature_stability": fs,
        "stress_test_stage_counts": stage_counts,
    }
    (OUT / "model_evaluation_audit.json").write_text(json.dumps(summary, indent=2, default=str))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(cmp_df.round(4).to_string())
    print(stability.round(4).to_string())
    print(fusion.round(4).to_string())
    print(json.dumps(fs, indent=1)[:3500])
    print(pd.concat(st_rows).round(4).to_string())


if __name__ == "__main__":
    main()
