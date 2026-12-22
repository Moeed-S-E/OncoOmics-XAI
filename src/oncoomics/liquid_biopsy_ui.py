from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from oncoomics.portal import theme
from oncoomics.portal.pages import PLASMA_ASSAYS, _registry_frame, read_registry

BENCHMARK_CSV = Path("reports/liquid_biopsy/benchmarks/gse174302_cfrna_benchmark.csv")
PLASMA_XAI_JSON = Path("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
PLASMA_UNC_CSV = Path("reports/liquid_biopsy/explainability/gse174302_uncertainty_summary.csv")
PLASMA_BIOMARKERS_CSV = Path("reports/liquid_biopsy/explainability/gse174302_plasma_mrna_biomarkers.csv")

EVIDENCE_CSV = Path("reports/integration/biomarker_evidence/cross_compartment_biomarker_evidence.csv")
OVERLAP_JSON = Path("reports/integration/cross_pipeline_validation/tissue_plasma_overlap_summary.json")
PATHWAY_JSON = Path("reports/integration/pathway_analysis/pathway_convergence_summary.json")
PLASMA_PW_CSV = Path("reports/integration/pathway_analysis/gse174302_plasma_pathways.csv")
CFDNA_BENCHMARK_CSV = Path("reports/liquid_biopsy/cfdna_methylation/gse124600_5mc_benchmark.csv")
CFDNA_SUMMARY_JSON = Path("reports/liquid_biopsy/cfdna_methylation/gse124600_5mc_summary.json")
HMC_JSON = Path("reports/liquid_biopsy/cfdna/audit/gse263030_5hmc_feasibility.json")
GSE186607_JSON = Path("reports/liquid_biopsy/gse186607/gse186607_feasibility_summary.json")
MULTIOMICS_JSON = Path("reports/liquid_biopsy/multiomics/multiomics_integration_summary.json")

BENCHMARK_LABELS = {
    "task": "Task", "feature_set": "Features", "model": "Model", "roc_auc": "ROC-AUC",
    "pr_auc": "PR-AUC", "sens_at_95_spec": "Sensitivity at 95% specificity",
    "brier_score": "Brier score",
}

# Plain statements of each dataset's limit, taken from the project audits (README, docs/status.md).
DATASET_LIMITS = {
    "GSE174302": "All CRC samples come from one hospital. Centre-confounded. Not externally validated.",
    "GSE124600": "Internal 5-fold CV only. Technical-only models match it. Not externally validated.",
    "GSE263030": "Outcome labels are withheld, so no model was trained.",
    "GSE186607": "Feasibility metadata audit. Only subseries GSE186587 (cfRNA) was evaluated, with partial generalisation.",
    "GSE83353": "Dropped: 10 samples, empty series matrix, incompatible platform.",
    "EGA_FRAGMENTOMICS": "Dropped: controlled access, stage IV cases only.",
}
STATUS_TO_EVIDENCE = {
    "internally_evaluated": "exploratory", "metadata_audited": "not-independent",
    "blocked": "blocked", "dropped": "not-implemented", "planned": "not-implemented", "deferred": "not-implemented",
}
ASSAY_VIEWS = ["cfRNA", "cfDNA 5mC", "cfDNA 5hmC", "Multi-assay plasma", "Fragmentomics"]


def render_assay_overview() -> None:
    """Every plasma dataset with its evidence label, so assays are not read as equivalent."""
    cfg = read_registry() if Path("configs/datasets.yaml").exists() else {}
    df = _registry_frame(cfg) if cfg else pd.DataFrame()
    if df.empty:
        theme.empty_state("No plasma registry available.")
        return
    df["assay"] = df["modality"].map(PLASMA_ASSAYS).fillna(df["modality"])
    df = df.sort_values(["assay", "dataset"])
    theme.evidence_table(
        [
            (f"{row.assay}: {row.dataset}",
             theme.evidence(STATUS_TO_EVIDENCE.get(row.status, "not-implemented"))
             + f"<div class='ox-term' style='margin-top:0.2rem'>registry: {theme.escape(theme.status_label(row.status))}</div>",
             DATASET_LIMITS.get(row.dataset, ""))
            for row in df.itertuples()
        ],
        ("Assay and dataset", "Evidence", "Limit"),
    )
    st.caption(
        "Each assay measures a different molecule with a different method. Results are not comparable "
        "across assays and none is clinical evidence."
    )


def render_liquid_biopsy_page() -> None:
    theme.section("Why look at blood?")
    st.markdown(
        "Cells, including tumor cells, release small fragments of RNA and DNA into the bloodstream. "
        "A blood draw (a **liquid biopsy**) could in principle pick up these fragments without taking tissue. "
        "This project asks whether such fragments in plasma differ between people with colorectal cancer and "
        "people without it."
    )
    theme.research_flow([
        ("Sample", "Blood plasma", "Collected from cancer patients and controls."),
        ("Molecules", "Cell-free RNA and DNA", "RNA (cfRNA) and DNA (cfDNA) fragments floating in plasma; the DNA is read for chemical tags."),
        ("Analysis", "Internal testing", "Each dataset split into 5 parts, each part tested in turn."),
        ("Check", "Confounding audit", "Could hospital or lab technique explain the result?"),
    ])
    theme.notice(
        "No blood result is independently validated. The two evaluated datasets are strongly confounded by hospital "
        "(cfRNA) or by technical detection (5mC). Read each result beside its limit.",
        lead="Evidence level.", kind="caution",
    )
    theme.section("Research directions and their status",
                  "Exploratory, blocked and not-implemented work is labelled separately.")
    render_assay_overview()
    theme.section("Explore one direction")
    picked = st.segmented_control(
        "Assay", ASSAY_VIEWS, default=ASSAY_VIEWS[0], label_visibility="collapsed", key="lb_assay"
    ) or ASSAY_VIEWS[0]
    if picked == "cfRNA":
        render_liquid_biopsy_tab()
    elif picked == "cfDNA 5mC":
        render_cfdna_methylation()
    elif picked == "cfDNA 5hmC":
        render_5hmc()
    elif picked == "Multi-assay plasma":
        render_multimodal_plasma()
    else:
        render_fragmentomics()


def render_cfdna_methylation() -> None:
    theme.section("Blood DNA chemical tags: 5mC (GSE124600)")
    theme.notice(
        "A model built only from technical variables (detected loci, depth, sample serial number) reaches "
        "AUC 0.827, equal to the locus model. All 53 stable loci track how many loci were detected. This is not "
        "evidence of disease-specific methylation.",
        lead="Technical detection and sparsity.", kind="caution",
    )
    if not CFDNA_BENCHMARK_CSV.exists():
        theme.empty_state("The cfDNA 5mC benchmark is not available.")
        return
    bench = pd.read_csv(CFDNA_BENCHMARK_CSV)
    main = bench.iloc[0]
    theme.metric_explainers([
        ("Ability to distinguish CRC from normal", f"{main['roc_auc']:.4f}",
         f"95% CI {main['roc_auc_95_ci'].strip('[]').replace(', ', '–')}. Matched by technical-only models.",
         "ROC-AUC, internal 5-fold CV"),
        ("Normal samples called normal", f"{main['specificity']:.1%}",
         f"{main['specificity_tn_over_n']} normals at the 0.5 cutoff.", "Specificity"),
        ("Cancers detected", f"{main['sensitivity']:.1%}", f"{main['n_pos']} CRC samples.", "Sensitivity"),
    ])
    with st.expander("Technical details: benchmark table and negative controls"):
        theme.show_table(
            bench,
            {"task": "Task", "n_pos": "Positives", "n_neg": "Negatives", "roc_auc": "ROC-AUC",
             "roc_auc_95_ci": "ROC-AUC 95% CI", "sensitivity": "Sensitivity", "specificity": "Specificity",
             "specificity_tn_over_n": "Normals correct", "specificity_wilson_95_ci": "Specificity 95% CI",
             "brier_score": "Brier score"},
        )
        st.caption("Internal 5-fold sample-level cross-validation. The metadata has no donor identifier, so donor "
                   "independence is not shown.")
        if CFDNA_SUMMARY_JSON.exists():
            controls = json.loads(CFDNA_SUMMARY_JSON.read_text()).get("negative_controls", {})
            if controls:
                theme.stat_row([
                    ("Negative control: m-tag flag", f"{controls['negative_control_has_m_tag_auc']:.4f}", "ROC-AUC"),
                    ("Negative control: technical summary", f"{controls['negative_control_tech_summary_auc']:.2f}", "ROC-AUC"),
                ])
                st.caption("The 0.76 control uses only four summary variables of detected loci. A model using all technical variables reaches 0.827, equal to the locus model.")
    qc = Path("reports/liquid_biopsy/cfdna_methylation/gse124600_5mc_roc_auc_vs_neg_controls.png")
    if qc.exists():
        theme.chart_heading("Real model vs. negative controls",
                            "If the control bars come close to the real model, technical signal can explain the result.")
        st.image(str(qc), width="stretch")


def render_5hmc() -> None:
    theme.section("Blood DNA chemical tags: 5hmC (GSE263030)")
    theme.empty_state(
        "Blocked.",
        "GSE263030 has no outcome labels in GEO, so no classifier was trained and no label was inferred.",
    )
    if HMC_JSON.exists():
        info = json.loads(HMC_JSON.read_text())
        ready = info.get("dataset_readiness", {})
        theme.dataset_card(
            info.get("accession", "GSE263030"), theme.evidence("blocked"),
            [("Assay", "5hmC-Seal on plasma cfDNA, gene-body enrichment counts"),
             ("Matrix", f"{ready.get('genes', 'unknown'):,} genes × {ready.get('samples', 'unknown')} samples"),
             ("Verified labels", str(info.get("label_provenance", {}).get("verified_labels_available", "unknown")))],
            "5hmC is a different chemical tag from 5mC. The 5mC and 5hmC data must not be combined.",
        )


def render_multimodal_plasma() -> None:
    theme.section("Multi-assay plasma collection (GSE186607)")
    theme.notice(
        "Audited for feasibility only. No multimodal pipeline is implemented and no fused biomarker was trained. "
        "Subseries GSE186587 (cfRNA) was evaluated once with a frozen GSE174302 model (AUC 0.748), which is partial "
        "generalisation and not independent validation: same hospital, and not clearly above age alone (0.699).",
        lead="Metadata audited.", kind="caution",
    )
    if GSE186607_JSON.exists():
        info = json.loads(GSE186607_JSON.read_text())
        theme.stat_row([
            ("Samples (GSMs)", f"{info['total_gsms']:,}", ""),
            ("Unique donors", f"{info['unique_donors']:,}", ""),
            ("Feasibility: go", str(len(info.get("go_modalities", []))), ", ".join(info.get("go_modalities", []))),
            ("Feasibility: deferred", str(len(info.get("deferred_modalities", []))), ", ".join(info.get("deferred_modalities", []))),
        ])
    else:
        theme.empty_state("The GSE186607 feasibility summary is not available.")
    theme.evidence_table(
        [
            ("GSE186587 · cfRNA", theme.evidence("not-independent"), "One frozen-model evaluation, AUC 0.748."),
            ("GSE186575 · MeDIP-seq", theme.evidence("exploratory"),
             "Antibody-based DNA enrichment. CPM is not a methylation fraction and is not comparable with MCTA-Seq "
             "5mC or 5hmC-Seal. No gene reached BH q < 0.05."),
            ("GSE186573 · cfWGS coverage", theme.evidence("exploratory"),
             "Gene-body coverage proxies, not segmented or called copy-number changes. No gene reached BH q < 0.05."),
        ],
        ("Subseries", "Evidence", "What it is"),
    )
    if MULTIOMICS_JSON.exists():
        mo = json.loads(MULTIOMICS_JSON.read_text())
        if mo.get("independence_warning"):
            st.caption(mo["independence_warning"])
        with st.expander("Technical details: recorded multiomics limitations"):
            st.markdown("\n".join(f"- {item}" for item in mo.get("limitations", [])))
            st.write(f"Matched-donor fusion eligible: {mo.get('matched_donor_fusion_eligible')}")
            if mo.get("claims_not_made"):
                st.markdown("**Claims not made:** " + ", ".join(mo["claims_not_made"]))


def render_fragmentomics() -> None:
    theme.section("Fragmentomics")
    theme.empty_state(
        "Not implemented.",
        "Fragmentomics modules are empty placeholders. The only candidate dataset (EGA plasma WGS, EGAD00001008999) "
        "was dropped: controlled access, stage IV only. No raw-data fragmentomics validation exists.",
    )


def render_liquid_biopsy_tab() -> None:
    theme.section("Blood cfRNA (GSE174302)")
    theme.notice(
        "Internally evaluated only. All CRC samples come from one collection centre, so the scores below "
        "partly reflect centre rather than disease. Not externally validated.",
        lead="Read with caution.", kind="caution",
    )
    st.caption("5-fold stratified CV on intron-spanning cfRNA (54 CRC, 46 Healthy, 130 Other Cancers).")

    if not BENCHMARK_CSV.exists():
        theme.empty_state("The cfRNA benchmark results are not available.")
        return

    bench = pd.read_csv(BENCHMARK_CSV)
    task = st.selectbox(
        "Comparison", bench["task"].unique().tolist(), key="lb_task",
        format_func=lambda t: str(t).replace("_vs_", " vs. ").replace("_", " "),
    )
    sub = bench[bench["task"] == task].sort_values("roc_auc", ascending=False)

    best = sub.iloc[0]
    theme.metric_explainers([
        ("Ability to distinguish the two groups", f"{best['roc_auc']:.3f}",
         f"Best of the tested set-ups: {best['feature_set']} with {best['model']}.", "ROC-AUC, 5-fold CV"),
        ("Cancers detected while keeping 95% of controls correct", f"{best['sens_at_95_spec']:.1%}",
         "A stricter view than ROC-AUC.", "Sensitivity at 95% specificity"),
        ("Precision–recall summary", f"{best['pr_auc']:.3f}", "Depends on how many cancers are in the set.", "PR-AUC"),
        ("How close probabilities are to reality", f"{best['brier_score']:.4f}", "Lower is better; 0 is perfect.",
         "Brier score"),
    ])
    theme.what_why(
        "How well a model separates the chosen groups using blood cfRNA, best set-up first.",
        "The score is high, but a large share of it reflects which hospital collected the sample, not cancer.",
        "Within the CRC hospital alone the ability to distinguish falls to 0.809 (see How Reliable Are the Results?).",
    )
    with st.expander("Technical details: all tested set-ups"):
        theme.show_table(sub, BENCHMARK_LABELS)

    col_a, col_b = st.columns(2)
    roc_img = Path("reports/liquid_biopsy/benchmarks/gse174302_cfrna_roc_pr_curves.png")
    cal_img = Path("reports/liquid_biopsy/explainability/gse174302_calibration_curve.png")
    if roc_img.exists():
        with col_a:
            theme.chart_heading("ROC and precision–recall curves", "Each curve trades catching cancers against false alarms. Nearer the top-left corner means better separation. Saved figure, original colours.")
            st.image(str(roc_img), width="stretch")
    if cal_img.exists():
        with col_b:
            theme.chart_heading("Calibration (CRC vs. healthy)",
                                "Points on the diagonal mean a predicted 70% is right about 70% of the time.")
            st.image(str(cal_img), width="stretch")

    if PLASMA_XAI_JSON.exists():
        theme.section("Single-sample explanations and uncertainty", "Redacted samples. Explanations are not causal evidence.")
        xai = json.loads(PLASMA_XAI_JSON.read_text())
        theme.metric_explainers([
            ("Uncertainty when the model was right", f"{xai['mean_entropy_correct']:.4f} bits",
             "Lower means more confident.", "Mean predictive entropy, correct"),
            ("Uncertainty when the model was wrong",
             f"{xai['mean_entropy_incorrect']:.4f} bits" if xai["mean_entropy_incorrect"] else "N/A",
             "The model was less sure when it was wrong, which is the pattern you would want.", "Mean predictive entropy, incorrect"),
            ("Average calibration error", f"{xai['calibration_summary']['ece']:.4f}", "Lower is better.",
             "Expected calibration error (ECE)"),
        ])

        all_patients = xai.get("all_patients", {})
        if all_patients and PLASMA_UNC_CSV.exists():
            unc_df = pd.read_csv(PLASMA_UNC_CSV).set_index("sample_id")
            label = st.selectbox(
                "Inspect a redacted plasma sample",
                sorted(all_patients),
                key="lb_sid",
            )
            row = unc_df.loc[label]
            st.write(
                f"**Group:** {row['disease']} | **Predicted CRC probability:** `{row['pred_prob']:.1%}` "
                f"| **Outcome:** `{row['outcome_group']}` | **Uncertainty:** `{row['entropy_bits']:.4f} bits`"
            )
            with st.expander("Technical details: per-feature contributions for this sample"):
                theme.show_table(pd.DataFrame(all_patients[label]))

    if PLASMA_BIOMARKERS_CSV.exists():
        with st.expander("Technical details: stable plasma mRNA features (selected in 4 or more of 5 folds)"):
            st.caption(
                "Features selected by a model trained where hospital and disease overlap. In the Phase 02 audit all "
                "110 features stable in 5/5 folds differ between healthy samples from two hospitals. "
                "These are predictive features, not validated CRC biomarkers."
            )
            bio = pd.read_csv(PLASMA_BIOMARKERS_CSV)
            fold_col = "plasma_fold_count" if "plasma_fold_count" in bio.columns else "fold_count"
            theme.show_table(bio[bio[fold_col] >= 4].head(25))


def render_cross_compartment_tab() -> None:
    theme.what_why(
        "Whether the signals found in tissue also show up in the blood cfRNA model.",
        "Almost none do: only 2 genes overlap, never consistently, and no biological process is shared.",
        "A tissue finding cannot be assumed to work as a blood test.",
    )
    items = []
    if OVERLAP_JSON.exists():
        ov = json.loads(OVERLAP_JSON.read_text())
        items += [
            ("Tissue genes ever picked by the blood model", f"{ov['overlap_any_fold_count']}",
             f"Fisher p = {ov['fisher_p_value']:.3f}: a test of whether the overlap is more than chance. It is not.", "Any-fold gene overlap"),
            ("Picked consistently (4 or more of 5 splits)", f"{ov['overlap_stable_4of5_count']}",
             "No stable overlap.", "Stable 4/5 overlap"),
        ]
    if PATHWAY_JSON.exists():
        pw = json.loads(PATHWAY_JSON.read_text())
        items += [
            ("Biological processes linked to blood genes", f"{pw['plasma_sig_pathways_fdr05']}",
             "Led by ribosome and translation terms.", "Plasma pathways, FDR < 0.05"),
            ("Processes shared by tissue and blood", f"{pw['shared_sig_pathways_count']}",
             "None of the 3 tissue pathways appear in blood.", "Shared significant pathways"),
        ]
    if items:
        theme.metric_explainers(items)

    col_a, col_b = st.columns(2)
    tier_img = Path("reports/integration/biomarker_evidence/cross_compartment_tier_breakdown.png")
    top20_img = Path("reports/integration/biomarker_evidence/cross_compartment_top20_scores.png")
    if tier_img.exists():
        with col_a:
            theme.chart_heading("Candidates by evidence tier", "How many genes fall in each cross-compartment tier.")
            st.image(str(tier_img), width="stretch")
    if top20_img.exists():
        with col_b:
            theme.chart_heading("Top 20 evidence scores", "A transparent 0–100 heuristic, not a validated predictor.")
            st.image(str(top20_img), width="stretch")

    if EVIDENCE_CSV.exists():
        with st.expander("Technical details: cross-compartment evidence table"):
            ev = pd.read_csv(EVIDENCE_CSV)
            tiers = ["All"] + ev["evidence_tier"].dropna().unique().tolist()
            sel_tier = st.selectbox("Filter by evidence tier", tiers, key="cc_tier")
            view = ev if sel_tier == "All" else ev[ev["evidence_tier"] == sel_tier]
            theme.show_table(view.head(50))
            st.caption("First 50 rows of the selected tier.")

    if PLASMA_PW_CSV.exists():
        with st.expander("Technical details: enriched plasma cfRNA pathways (adjusted p below 0.05)"):
            pw_df = pd.read_csv(PLASMA_PW_CSV)
            sig_pw = pw_df[pw_df["Adjusted P-value"] < 0.05].sort_values("Adjusted P-value")
            theme.show_table(
                sig_pw[["biomarker_source", "Gene_set", "Term", "Overlap", "Adjusted P-value", "Genes"]].head(25)
            )
