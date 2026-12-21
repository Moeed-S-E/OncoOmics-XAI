from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from oncoomics.portal import theme

BENCHMARK_CSV = Path("reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv")
PLASMA_XAI_JSON = Path("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
PLASMA_UNC_CSV = Path("reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv")
PLASMA_BIOMARKERS_CSV = Path("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")

EVIDENCE_CSV = Path("reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv")
OVERLAP_JSON = Path("reports/integration/cross_pipeline_validation/tissue_plasma_overlap_summary.json")
PATHWAY_JSON = Path("reports/integration/pathway_analysis/pathway_convergence_summary.json")
PLASMA_PW_CSV = Path("reports/integration/pathway_analysis/gse174302_plasma_pathways.csv")


def render_liquid_biopsy_tab() -> None:
    theme.divider()
    st.header("Liquid Biopsy — GSE174302 Plasma cfRNA")
    theme.notice(
        "Internally evaluated only. All CRC samples come from one collection centre, so the scores below "
        "partly reflect centre rather than disease. Not externally validated.",
        lead="Read with caution.",
    )
    st.caption("5-fold stratified CV on intron-spanning cfRNA (54 CRC, 46 Healthy, 130 Other Cancers).")

    if not BENCHMARK_CSV.exists():
        st.warning("The blood-test benchmark results are not available.")
        return

    bench = pd.read_csv(BENCHMARK_CSV)
    task = st.selectbox("Classification task", bench["task"].unique().tolist(), key="lb_task")
    sub = bench[bench["task"] == task].sort_values("roc_auc", ascending=False)

    best = sub.iloc[0]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best ROC-AUC", f"{best['roc_auc']:.3f}", f"{best['feature_set']} · {best['model']}")
    c2.metric("PR-AUC", f"{best['pr_auc']:.3f}")
    c3.metric("Sens @ 95% Spec", f"{best['sens_at_95_spec']:.1%}")
    c4.metric("Brier Score", f"{best['brier_score']:.4f}")

    st.subheader("Benchmark Comparison (5-Fold CV)")
    st.dataframe(sub, width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    roc_img = Path("reports/liquid_biopsy/benchmarks/gse174302_cfrna_roc_pr_curves.png")
    cal_img = Path("reports/liquid_biopsy/explainability/gse174302_calibration_curve.png")
    if roc_img.exists():
        col_a.image(str(roc_img), caption="ROC & PR Curves", width="stretch")
    if cal_img.exists():
        col_b.image(str(cal_img), caption="Calibration Curve (CRC vs. Healthy)", width="stretch")

    if PLASMA_XAI_JSON.exists():
        st.subheader("Patient-Level Plasma cfRNA Explanations & Uncertainty")
        xai = json.loads(PLASMA_XAI_JSON.read_text())
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Entropy (Correct)", f"{xai['mean_entropy_correct']:.4f} bits")
        m2.metric(
            "Mean Entropy (Incorrect)",
            f"{xai['mean_entropy_incorrect']:.4f} bits" if xai["mean_entropy_incorrect"] else "N/A",
        )
        m3.metric("ECE", f"{xai['calibration_summary']['ece']:.4f}")

        all_patients = xai.get("all_patients", {})
        if all_patients and PLASMA_UNC_CSV.exists():
            unc_df = pd.read_csv(PLASMA_UNC_CSV).set_index("sample_id")
            label = st.selectbox(
                "Inspect plasma sample",
                sorted(all_patients),
                key="lb_sid",
            )
            row = unc_df.loc[label]
            st.write(
                f"**Disease:** {row['disease']} | **Pred CRC Prob:** `{row['pred_prob']:.1%}` "
                f"| **Outcome:** `{row['outcome_group']}` | **Entropy:** `{row['entropy_bits']:.4f} bits`"
            )
            st.dataframe(pd.DataFrame(all_patients[label]), width="stretch", hide_index=True)

    if PLASMA_BIOMARKERS_CSV.exists():
        st.subheader("Top Stable Plasma mRNA Biomarkers (≥4/5 Folds)")
        st.caption(
            "Features selected by a model trained where hospital and disease overlap. In the Phase 02 audit all "
            "110 features stable in 5/5 folds differ between healthy samples from two hospitals. "
            "These are predictive features, not validated CRC biomarkers."
        )
        bio = pd.read_csv(PLASMA_BIOMARKERS_CSV)
        fold_col = "plasma_fold_count" if "plasma_fold_count" in bio.columns else "fold_count"
        st.dataframe(bio[bio[fold_col] >= 4].head(25), width="stretch", hide_index=True)


def render_cross_compartment_tab() -> None:
    theme.divider()
    st.header("Tissue–Plasma Cross-Compartment Integration")
    st.caption("Comparison of TCGA-COAD tissue biomarkers against GSE174302 plasma cfRNA signatures.")

    c1, c2, c3, c4 = st.columns(4)
    if OVERLAP_JSON.exists():
        ov = json.loads(OVERLAP_JSON.read_text())
        c1.metric("Any-Fold Gene Overlap", f"{ov['overlap_any_fold_count']}", f"Fisher p = {ov['fisher_p_value']:.3f}")
        c2.metric("Stable (≥4/5) Overlap", f"{ov['overlap_stable_4of5_count']}")
    if PATHWAY_JSON.exists():
        pw = json.loads(PATHWAY_JSON.read_text())
        c3.metric("Plasma Sig. Pathways", f"{pw['plasma_sig_pathways_fdr05']}")
        c4.metric("Shared Tissue–Plasma Pathways", f"{pw['shared_sig_pathways_count']}")

    if EVIDENCE_CSV.exists():
        st.subheader("Cross-Compartment Biomarker Evidence Table")
        ev = pd.read_csv(EVIDENCE_CSV)
        tiers = ["All"] + ev["evidence_tier"].dropna().unique().tolist()
        sel_tier = st.selectbox("Filter by Evidence Tier", tiers, key="cc_tier")
        view = ev if sel_tier == "All" else ev[ev["evidence_tier"] == sel_tier]
        st.dataframe(view.head(50), width="stretch", hide_index=True)

    col_a, col_b = st.columns(2)
    tier_img = Path("reports/integration/biomarker_evidence/cross_compartment_tier_breakdown.png")
    top20_img = Path("reports/integration/biomarker_evidence/cross_compartment_top20_scores.png")
    if tier_img.exists():
        col_a.image(str(tier_img), caption="Biomarker Evidence Tiers", width="stretch")
    if top20_img.exists():
        col_b.image(str(top20_img), caption="Top 20 Cross-Compartment Biomarkers", width="stretch")

    if PLASMA_PW_CSV.exists():
        st.subheader("Top Enriched Plasma cfRNA Pathways (FDR < 0.05)")
        pw_df = pd.read_csv(PLASMA_PW_CSV)
        sig_pw = pw_df[pw_df["Adjusted P-value"] < 0.05].sort_values("Adjusted P-value")
        st.dataframe(
            sig_pw[["biomarker_source", "Gene_set", "Term", "Overlap", "Adjusted P-value", "Genes"]].head(25),
            width="stretch",
            hide_index=True,
        )