"""Streamlit report-exploration pages.

Every page reads precomputed artifacts and presents them. Nothing here recomputes a
metric, ranking or audit result.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from oncoomics.portal import theme

ROOT = Path(".")

STATUS_LABELS = {
    "internally_evaluated": "Internally evaluated",
    "externally_validated": "Externally validated",
    "metadata_audited": "Metadata audited",
}


def read_json(path: str) -> dict | None:
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(path: str) -> pd.DataFrame | None:
    p = ROOT / path
    return pd.read_csv(p) if p.exists() else None


def read_registry() -> dict:
    import yaml

    return yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())


def _registry_frame(cfg: dict) -> pd.DataFrame:
    rows = []
    for ds, spec in cfg.get("liquid_biopsy", {}).items():
        rows.append({
            "dataset": ds,
            "modality": spec.get("modality"),
            "status": spec.get("status"),
            "integration_readiness": spec.get("integration_readiness", "unknown"),
            "access": spec.get("access", "unknown"),
            "sample_count": spec.get("n_samples", "unknown"),
        })
    return pd.DataFrame(rows)


TISSUE_COHORTS = {
    # Counts match the cohort notes in app.py and the README validation table (sum 1,149).
    "GSE42752": ("450K methylation", "Not recorded in registry", 63, "22 CRC, 41 normal"),
    "GSE48684": ("450K methylation", "Not recorded in registry", 147, "64 CRC, 42 adenoma, 41 normal"),
    "GSE193535": ("450K methylation", "Not recorded in registry", 108, "54 CRC, 54 paired adjacent normal"),
    "GSE44076": ("RNA microarray", "GPL13667", 246, "98 stage II CRC, 98 adjacent normal, 50 healthy"),
    "GSE39582": ("RNA microarray", "GPL570", 585, "566 tumors, 19 normal"),
}

PLASMA_ASSAYS = {
    "cfrna": "cfRNA",
    "cfdna_methylation": "cfDNA methylation (5mC)",
    "cfdna_5hmc": "cfDNA 5hmC",
    "plasma_multiomics_superseries": "Multimodal plasma",
    "cfdna_wgs": "Plasma WGS / fragmentomics",
}


def _badge_list(names: list[str], status: str) -> list[str]:
    return [f"<b>{n}</b> {theme.status_badge(status)}" for n in names]


DISCLAIMER = (
    "This platform is a research prototype. It is not a diagnostic tool and must not be used "
    "to make medical decisions."
)

# Display-only names. The underlying values in the reports are unchanged.
MODALITY_NAMES = {
    "plasma_cfrna": "Blood cfRNA",
    "tissue_methylation": "Tissue DNA methylation",
    "tissue_rna": "Tissue gene activity (RNA)",
    "plasma_cfdna_mcta_5mc": "Blood cfDNA 5mC (MCTA-Seq)",
}
CATEGORY_NAMES = {
    "preliminary_evidence": "Preliminary evidence",
    "confounded_or_unreliable": "Confounded or unreliable",
}

# Findings. Every number is quoted from the saved reports or the README / audit docs.
FINDINGS = {
    "tissue_internal": dict(
        title="Gene activity and DNA methylation tell tumor tissue apart from normal tissue",
        plain="Tested on parts of TCGA held back during training, several models separated tumor "
              "from normal tissue perfectly (pooled ROC-AUC 1.0, all 19 normals correct).",
        level="limited", dataset="TCGA-COAD: 297 samples (278 tumor, 19 normal), 281 patients",
        avoid="That one model or data type is better. With only 19 normal samples the test is saturated, "
              "and combining both data types gave no measurable gain.",
    ),
    "tissue_external": dict(
        title="The tissue pattern was also seen in five public GEO cohorts (retrospective tests)",
        plain="Models trained only on TCGA were tested on 1,149 samples from five GEO groups without "
              "retraining. Their ability to distinguish tumor from normal ranged from 0.877 to 1.000. No TCGA overlap was "
              "found in identifiers, but participant-level independence cannot be proven.",
        level="limited", dataset="GSE42752, GSE48684, GSE193535 (methylation); GSE44076, GSE39582 (RNA)",
        avoid="That the model is ready for new patients. The groups are retrospective, several are paired designs, "
              "and on GSE193535 one model called 52 of 54 normal samples tumor at the default cutoff.",
    ),
    "adenoma": dict(
        title="Precancerous growths (adenomas) also look different from normal tissue",
        plain="A methylation model trained only on cancer vs. normal flagged 39 of 42 adenomas (92.9%) "
              "while keeping 40 of 41 normal samples correct (Random Forest).",
        level="limited", dataset="GSE48684: 42 adenomas, 41 normal",
        avoid="That this works as a screening test. It is one retrospective tissue cohort, and the model "
              "shown was the best of three on this cohort, which adds optimism.",
    ),
    "stage": dict(
        title="Telling early from late cancer stage is much harder",
        plain="Early-stage tumors (I–II) were still separated from normal tissue (ROC-AUC 1.0). Late vs. early "
              "stage reached only 0.7226 (donor-level 95% CI 0.657–0.777).",
        level="limited", dataset="TCGA-COAD: 150 early-stage, 116 late-stage, 19 normal",
        avoid="That stage can be read from these signals. Stages I–IV were not each compared with normal.",
    ),
    "pathways": dict(
        title="Tissue genes are associated with a few biological processes",
        plain="The 152 genes chosen in all 5 data splits were associated with 3 pathways at adjusted p < 0.05, "
              "led by neuroactive ligand-receptor interaction.",
        level="exploratory", dataset="TCGA-COAD stable RNA genes; KEGG and GO libraries",
        avoid="That these processes cause colorectal cancer. Enrichment is an association with a gene list.",
    ),
    "cfrna": dict(
        title="The blood cfRNA result is confounded by which hospital collected the sample",
        plain="The headline ROC-AUC of 0.951 falls to 0.809 when cancer and healthy samples come from the same "
              "hospital. Healthy samples alone predict the hospital perfectly (AUC 1.0).",
        level="exploratory", dataset="GSE174302: 54 CRC, 46 healthy (plus 130 other cancers)",
        avoid="That a colorectal cancer blood test works. All CRC samples came from one hospital and no "
              "independent blood cohort confirmed the result.",
    ),
    "cfdna": dict(
        title="The blood DNA methylation result is matched by technical measures",
        plain="GSE124600 reaches ROC-AUC 0.8295, but a model using only technical variables, such as how many "
              "DNA sites were detected per sample, reaches 0.827.",
        level="exploratory", dataset="GSE124600: 139 CRC, 129 normal plasma (MCTA-Seq 5mC)",
        avoid="Disease-specific methylation in blood. Folds are sample-level (no donor ID) and no external 5mC cohort exists.",
    ),
    "transfer": dict(
        title="Tissue biomarkers do not carry over to blood in this analysis",
        plain="Of 277 tissue biomarker genes, 133 are measured in blood. Only 2 (CA1, HSP90AB1) were ever picked "
              "by the blood model and none consistently (Fisher p = 0.857). No pathway is shared.",
        level="exploratory", dataset="TCGA-COAD tissue vs. GSE174302 blood cfRNA",
        avoid="That CA1 or HSP90AB1 are cross-compartment biomarkers. Two overlaps are consistent with chance.",
    ),
}


def disclaimer() -> None:
    theme.notice(DISCLAIMER, lead="Research prototype.")


# Overview ------------------------------------------------------------------

def render_overview() -> None:
    theme.hero(
        "Can molecular patterns tell colorectal tumors apart from healthy tissue, and can blood carry the same signal?",
        "OncoOmics XAI is a research project. It trains computer models on public cancer data to learn the "
        "difference between tumor and normal samples, shows which biological signals the models relied on, "
        "and tests where those results hold up and where they do not.",
        eyebrow="OncoOmics XAI · Start here",
        meta=(
            theme.badge("Research prototype", "exploratory")
            + theme.badge("Not diagnostic", "critical")
            + "<span>All results are saved, retrospective outputs. Nothing is computed live.</span>"
        ),
    )
    disclaimer()

    theme.section("Why colorectal cancer?")
    st.markdown(
        "Colorectal cancer is among the most common cancers worldwide, and it is usually easier to treat when "
        "found early. Researchers therefore look for **measurable biological signals** "
        "(<span class='ox-term'>biomarkers</span>) that differ between tumor and healthy tissue, and ideally "
        "signals that can also be found in a blood sample.",
        unsafe_allow_html=True,
    )

    theme.section("The research story", "How a question becomes a finding, and how far each finding can be trusted.")
    theme.research_flow([
        ("1 · Question", "Do tumors differ in measurable ways?",
         "Compare tumor and normal colon samples, then check blood."),
        ("2 · Biological data", "Tissue and blood samples",
         "297 TCGA tissue samples, 5 external GEO tissue cohorts, plasma datasets."),
        ("3 · Analysis", "Models learn and are tested",
         "Trained on one part of the data, tested on parts they never saw."),
        ("4 · Findings", "Strong in tissue, weak in blood",
         "Tissue separates clearly. Blood results are strongly confounded."),
        ("5 · Interpretation", "Research evidence only",
         "Useful for research questions. Not a diagnostic test."),
    ])

    theme.section("What is being measured", "Two kinds of signal from tissue, and fragments found in blood.")
    c1, c2, c3 = st.columns(3)
    c1.markdown(
        "**Gene activity**  \nHow strongly each gene is switched on in a sample.  \n"
        "<span class='ox-term'>RNA-seq and microarray gene expression</span>", unsafe_allow_html=True)
    c2.markdown(
        "**Chemical tags on DNA**  \nSmall chemical changes on DNA that are associated with whether nearby "
        "genes are active.  \n<span class='ox-term'>DNA methylation, Illumina 450K</span>", unsafe_allow_html=True)
    c3.markdown(
        "**Molecules in blood**  \nFragments of RNA and DNA that cells release into the bloodstream.  \n"
        "<span class='ox-term'>cell-free RNA (cfRNA), cell-free DNA (cfDNA)</span>", unsafe_allow_html=True)

    theme.section("Three research engines")
    e1, e2, e3 = st.columns(3)
    e1.markdown(theme.group_card(
        "evaluated", "Limited evidence", "Tissue Omics",
        "Studies biological signals in tumor and normal tissue samples.",
        ["Development: TCGA-COAD", "Tested on 5 external GEO tissue cohorts"],
    ), unsafe_allow_html=True)
    e2.markdown(theme.group_card(
        "exploratory", "Exploratory", "Liquid Biopsy",
        "Looks for related signals in blood (plasma) samples.",
        ["cfRNA and cfDNA 5mC: internal tests only", "5hmC: blocked, labels withheld",
         "Fragmentomics: not implemented"],
    ), unsafe_allow_html=True)
    e3.markdown(theme.group_card(
        "exploratory", "Exploratory", "Biomarker Intelligence",
        "Ranks and interprets candidate signals and compares tissue with blood.",
        ["Candidate ranking with evidence categories", "Pathway and tissue–blood comparison"],
    ), unsafe_allow_html=True)
    st.caption("The repository calls the third engine “integration”.")

    audit = read_json("reports/scientific_audit_summary.json") or {}
    cfg = read_registry() if (ROOT / "configs/datasets.yaml").exists() else {}
    liquid = _registry_frame(cfg) if cfg else pd.DataFrame()
    theme.section("The data at a glance", "Counts from the saved audit reports and dataset registry.")
    geo_total = sum(v[2] for v in TISSUE_COHORTS.values())
    stats = []
    if audit:
        stats += [
            ("TCGA tissue samples", f"{audit['total_samples']}", "278 tumor, 19 normal"),
            ("People in TCGA set", f"{audit['total_unique_patients']}",
             f"{audit['paired_tumor_normal_patients']} gave both tumor and normal"),
        ]
    stats.append(("External tissue cohorts", str(len(TISSUE_COHORTS)), f"{geo_total:,} samples, GEO"))
    if not liquid.empty:
        stats.append(("Blood datasets reviewed", str(len(liquid)), "see Explore the Data"))
    theme.stat_row(stats)

    theme.section("Main findings so far", "Each finding keeps its evidence level and what not to conclude.")
    theme.insights([FINDINGS[k] for k in ("tissue_internal", "tissue_external", "cfrna", "transfer")])
    st.caption("All findings, with charts, are on “What Have We Discovered?”.")

    theme.section("What this project cannot claim")
    st.markdown(
        "- It is **not clinically validated** and cannot diagnose, screen or guide treatment.\n"
        "- **No blood result is independently validated.** The cfRNA result is confounded by hospital.\n"
        "- Tissue findings come from retrospective public data with **only 19 normal TCGA samples**.\n"
        "- Model explanations show what a model used, **not what causes cancer**.\n"
        "- The Prediction Lab runs **saved research models only**. Its output is an experimental model score, not a diagnosis, and blocked models cannot be run."
    )


# Explore the Data ----------------------------------------------------------

TISSUE_SUMMARIES = {
    "TCGA-COAD": dict(
        kind="Tissue", status="Development group",
        contains="Tumor and normal colon tissue from The Cancer Genome Atlas.",
        groups="278 tumor, 19 normal (297 samples from 281 people; 16 gave both)",
        measured="Gene activity (RNA-seq) and chemical tags on DNA (450K methylation)",
        use="Models are trained and tested here with 5 patient-grouped data splits.",
        limits="Only 19 normal samples, so one mistake moves specificity by 5.3 points.",
        tech=[("Source", "UCSC Xena TCGA legacy hub"), ("RNA matrix", "297 × 20,530, log2, no missing values"),
              ("Methylation matrix", "485,577 × 297 beta values, 18.52% missing, imputed inside training folds"),
              ("Splitting", "StratifiedGroupKFold (5), grouped by bcr_patient_barcode")],
    ),
    "GSE42752": dict(
        kind="Tissue", status="External test group",
        contains="Colorectal cancer and normal colon tissue.",
        groups="22 cancer, 41 normal (63 samples)", measured="Chemical tags on DNA (450K methylation)",
        use="Zero-shot test: models trained on TCGA, no retraining.",
        limits="Paired design; confidence intervals are sample-level.",
        tech=[("Modality", "tissue_methylation_450k"), ("Platform", "Not recorded in registry")],
    ),
    "GSE48684": dict(
        kind="Tissue", status="External test group",
        contains="Normal tissue, precancerous adenomas and colorectal cancer.",
        groups="64 cancer, 42 adenoma, 41 normal (147 samples)", measured="Chemical tags on DNA (450K methylation)",
        use="Zero-shot test of cancer vs. normal and adenoma vs. normal.",
        limits="Best-of-three model shown per task, which adds selection optimism.",
        tech=[("Modality", "tissue_methylation_450k"), ("File", "SOFT family file, downloaded manually")],
    ),
    "GSE193535": dict(
        kind="Tissue", status="External test group",
        contains="Colorectal cancer with normal tissue taken next to each tumor.",
        groups="54 cancer, 54 adjacent normal (108 samples)", measured="Chemical tags on DNA (450K methylation)",
        use="Zero-shot test against a harder comparison: normal tissue from the same patients.",
        limits="Probability calibration shifts: one model's specificity drops to 3.7% at the 0.5 cutoff.",
        tech=[("Modality", "tissue_methylation_450k"), ("Platform", "Not recorded in registry")],
    ),
    "GSE44076": dict(
        kind="Tissue", status="External test group",
        contains="Stage II colon cancer, adjacent normal tissue and healthy colon tissue.",
        groups="98 stage II cancer, 98 adjacent normal, 50 healthy (246 samples)",
        measured="Gene activity (microarray)",
        use="Zero-shot test after per-sample z-scoring across the genes shared with TCGA.",
        limits="Only stage II MSS tumors; paired design.",
        tech=[("Modality", "tissue_rna_microarray"), ("Platform", "GPL13667")],
    ),
    "GSE39582": dict(
        kind="Tissue", status="External test group",
        contains="A large colon cancer cohort with a small normal group.",
        groups="566 tumor (297 stage I–II), 19 normal (585 samples)", measured="Gene activity (microarray)",
        use="Zero-shot test after per-sample z-scoring across the genes shared with TCGA.",
        limits="All 19 normals were extracted with a method no tumor sample used.",
        tech=[("Modality", "tissue_rna_microarray"), ("Platform", "GPL570")],
    ),
}

BLOOD_SUMMARIES = {
    "GSE174302": dict(
        contains="Cell-free RNA from plasma of people with colorectal cancer, other cancers and healthy donors.",
        groups="54 colorectal cancer, 46 healthy, 130 other cancers (230 samples)",
        measured="Cell-free RNA (cfRNA)", use="Internal 5-fold benchmark; source of blood biomarker candidates.",
        limits="All CRC samples come from one hospital, so hospital and disease overlap. No donor identifier.",
    ),
    "GSE124600": dict(
        contains="Cell-free DNA from plasma, read for chemical tags (5mC) with MCTA-Seq.",
        groups="139 colorectal cancer, 129 normal (268 samples)", measured="cfDNA methylation (5mC), 200,680 loci",
        use="Internal 5-fold benchmark with technical negative controls.",
        limits="Technical detection and sparsity (how many loci are detected per sample) explain the result as "
               "well as the loci do. Sample-level folds only.",
    ),
    "GSE263030": dict(
        contains="Cell-free DNA from plasma, read for a different chemical tag (5hmC) with 5hmC-Seal.",
        groups="602 samples; outcome groups not available", measured="cfDNA 5hmC, 19,100 gene-body counts",
        use="Data and label audit only. No model was trained.",
        limits="Outcome labels are withheld (NCI CDAS), so the dataset is blocked. No label was inferred.",
    ),
    "GSE186607": dict(
        contains="A multi-assay plasma collection (superseries) with several subseries.",
        groups="404 samples from 144 donors", measured="cfRNA, MeDIP-seq, cfWGS coverage and others, by subseries",
        use="Metadata audit. Subseries GSE186587 (cfRNA) was used once to test a frozen GSE174302 model.",
        limits="Same hospital as the discovery CRC samples; subseries share donors, so they are not independent "
               "replication. MeDIP-seq and cfWGS are processed coverage data, not separate verified 5mC or 5hmC "
               "measurements.",
    ),
    "GSE83353": dict(
        contains="A small plasma cfRNA set.", groups="10 samples (3 CRC, 3 healthy, 4 adenoma)",
        measured="Exon-level microarray", use="Not used.",
        limits="Dropped: too small, empty series matrix, incompatible platform.",
    ),
    "EGA_FRAGMENTOMICS": dict(
        contains="Plasma whole-genome sequencing (EGAD00001008999).", groups="Stage IV cases only",
        measured="cfDNA WGS", use="Not used. Fragmentomics modules are empty placeholders.",
        limits="Dropped: controlled access, about 110 GB, stage IV only. No raw-data fragmentomics validation exists.",
    ),
}

STATUS_TO_EVIDENCE = {
    "internally_evaluated": "exploratory", "metadata_audited": "not-independent",
    "blocked": "blocked", "dropped": "not-implemented", "planned": "not-implemented", "deferred": "not-implemented",
}


def _summary_card(name: str, badge_markup: str, info: dict) -> None:
    theme.dataset_card(
        name, badge_markup,
        [("What it contains", info["contains"]), ("Groups", info["groups"]),
         ("What was measured", info["measured"]), ("How it is used", info["use"]),
         ("Known limits", info["limits"])],
    )


def render_dataset_explorer() -> None:
    theme.what_why(
        "Every group of samples (a cohort) the project uses, in tissue and in blood.",
        "Each dataset has a role: training, independent testing, or an audit that found it unusable.",
        "A result is only as strong as the samples behind it. The limits listed here travel with every result.",
    )
    cfg = read_registry()
    df = _registry_frame(cfg)
    f1, f2 = st.columns(2)
    sample_type = f1.segmented_control(
        "Sample type", ["All", "Tissue", "Blood"], default="All", key="ds_type"
    ) or "All"
    statuses = ["All"] + ([] if df.empty else sorted(df["status"].dropna().astype(str).unique()))
    status = f2.selectbox(
        "Blood dataset status", statuses,
        format_func=lambda v: v if v == "All" else theme.status_label(v),
        disabled=sample_type == "Tissue",
    )

    if sample_type in ("All", "Tissue"):
        theme.section("Tissue datasets", "TCGA-COAD trains the models. The five GEO groups only test them.")
        for name, info in TISSUE_SUMMARIES.items():
            _summary_card(name, theme.badge(info["status"], "limited"), info)
            with st.expander(f"Technical details: {name}"):
                theme.key_values(info["tech"])
        geo = pd.DataFrame(
            [(k, *v) for k, v in TISSUE_COHORTS.items()],
            columns=["Cohort", "Modality", "Platform", "Samples", "Composition"],
        )
        theme.chart_heading(
            "Samples per independent tissue group",
            "Number of samples in each GEO cohort used for zero-shot testing.",
        )
        st.bar_chart(geo.set_index("Cohort")["Samples"], color=theme.NAVY, horizontal=True,
                     x_label="Samples", y_label="")
        st.caption(f"{int(geo['Samples'].sum()):,} samples in total. GSE39582 alone is about half of them.")

    if sample_type in ("All", "Blood"):
        theme.section("Blood (plasma) datasets", "Each assay measures a different molecule. They are not interchangeable.")
        if df.empty:
            theme.empty_state("No plasma registry available.", "configs/datasets.yaml lists no liquid-biopsy datasets.")
            return
        df["assay"] = df["modality"].map(PLASMA_ASSAYS).fillna(df["modality"])
        view = df if status == "All" else df[df["status"] == status]
        for row in view.itertuples():
            info = BLOOD_SUMMARIES.get(row.dataset)
            if info is None:
                continue
            _summary_card(f"{row.dataset} · {row.assay}",
                          theme.evidence(STATUS_TO_EVIDENCE.get(row.status, "not-implemented")), info)
        st.caption(f"Showing {len(view)} of {len(df)} blood datasets.")
        with st.expander("Technical details: registry table"):
            table = view.assign(sample_count=view["sample_count"].astype(str))
            theme.show_table(
                table[["dataset", "assay", "status", "integration_readiness", "access", "sample_count"]],
                {"dataset": "Dataset", "assay": "Assay", "status": "Registry status",
                 "integration_readiness": "Integration readiness", "access": "Access", "sample_count": "Samples"},
            )
            st.caption("Samples read “unknown” where the registry records no count.")
        qc = ROOT / "reports/liquid_biopsy/cfdna_methylation/gse124600_preprocessing_qc.png"
        if qc.exists():
            with st.expander("Technical details: GSE124600 preprocessing quality control"):
                st.image(str(qc), width="stretch")


# What Have We Discovered? --------------------------------------------------

BIOMARKER_LABELS = {
    "biomarker_id": "Biomarker ID", "gene_symbol": "Gene", "molecular_modality": "Data type",
    "evidence_status": "Evidence status", "ranking_category": "Evidence category",
}


def render_findings_summary() -> None:
    theme.what_why(
        "Each finding the project can support, in plain words, beside the data behind it.",
        "The evidence label says how far the finding has been tested. “Do not conclude” marks the common misreading.",
        "Exploratory results are shown so gaps are visible, not as established biomarkers.",
    )
    with st.expander("What the evidence labels mean"):
        theme.evidence_legend()
    theme.section("Tissue findings")
    theme.insights([FINDINGS[k] for k in ("tissue_internal", "tissue_external", "adenoma", "stage", "pathways")])
    theme.section("Blood findings")
    theme.insights([FINDINGS[k] for k in ("cfrna", "cfdna", "transfer")])


def render_biomarker_intelligence() -> None:
    report = read_json("reports/biomarker_intelligence/biomarker_ranking_report.json")
    if not report:
        theme.empty_state("Biomarker ranking report is missing.", "No candidate findings are displayed.")
        return
    ranking = pd.DataFrame(report["ranking_count"] if "ranking_count" in report else report["rankings"])
    if ranking.empty:
        theme.empty_state("No biomarker observations are available.")
        return

    theme.what_why(
        "Every candidate signal (biomarker) the models picked, grouped by how trustworthy its evidence is.",
        "“Preliminary evidence” means a model used it. “Confounded or unreliable” means a known bias may explain it.",
        "Neither category means a gene is a proven cancer marker. There is no confidence score.",
    )
    cats = ranking["ranking_category"].value_counts()
    theme.stat_row(
        [("Candidate signals", f"{len(ranking):,}", "all data types")]
        + [(CATEGORY_NAMES.get(c, theme.status_label(c)), f"{n:,}", "candidates") for c, n in cats.items()]
    )
    by_type = (
        ranking.groupby(["molecular_modality", "ranking_category"]).size().unstack(fill_value=0)
        .rename(index=lambda m: MODALITY_NAMES.get(m, theme.status_label(m)),
                columns=lambda c: CATEGORY_NAMES.get(c, theme.status_label(c)))
    )
    theme.chart_heading("Candidates by data type and evidence category",
                        "Counts of candidate signals from each kind of measurement.")
    st.bar_chart(by_type, horizontal=True, x_label="Candidates", y_label="",
                 color=[theme.CORAL, theme.NAVY][: len(by_type.columns)])
    st.caption(
        "Every blood candidate is in “confounded or unreliable”, matching the centre (cfRNA) and technical (5mC) "
        "confounding found in the audits. Tissue candidates are “preliminary evidence”."
    )

    with st.expander("Technical details: candidate table"):
        f1, f2 = st.columns(2)
        categories = ["All"] + sorted(ranking["ranking_category"].dropna().unique())
        category = f1.selectbox("Evidence category", categories,
                                format_func=lambda c: c if c == "All" else CATEGORY_NAMES.get(c, c))
        view = ranking if category == "All" else ranking[ranking["ranking_category"] == category]
        query = f2.text_input("Filter by data type or gene", "")
        if query:
            view = view[
                view["molecular_modality"].astype(str).str.contains(query, case=False, na=False)
                | view["gene_symbol"].astype(str).str.contains(query, case=False, na=False)
            ]
        theme.show_table(
            view[["biomarker_id", "gene_symbol", "molecular_modality", "evidence_status", "ranking_category"]],
            BIOMARKER_LABELS,
        )
        st.caption(f"Showing {len(view):,} of {len(ranking):,} candidates. Method: {report['method']}")


# Understanding the AI ------------------------------------------------------

SHAP_LABELS = {
    "feature": "Signal (gene, or DNA-tag site called a CpG probe)",
    "modality": "Data type",
    "folds_selected": "Data splits that chose it (of 5)",
    "mean_abs_shap": "Average influence (mean |SHAP|)",
    "mean_signed_shap": "Average direction (mean signed SHAP)",
}


def render_explainability_notice() -> None:
    theme.notice(
        "Explanations describe what a model used to separate the training labels. They are not causal or "
        "mechanistic evidence, and a large influence is not statistical significance.",
        lead="Correlation, not cause.", kind="info",
    )


def render_model_primer() -> None:
    theme.section("What the model is learning")
    theme.research_flow([
        ("Input", "Thousands of measurements", "Gene activity and DNA tags for each sample."),
        ("Training", "Learn from labelled examples", "Each training sample is labelled tumor or normal."),
        ("Output", "A tumor probability", "A number between 0 and 1 for each new sample."),
        ("Explanation", "Which signals moved it", "SHAP splits the output into each signal's share."),
    ])
    st.markdown(
        "The model looks for combinations of measurements that differ between tumor and normal samples. "
        "It never sees the answer for the samples it is tested on. "
        "**SHAP** (<span class='ox-term'>SHapley Additive exPlanations</span>) then asks, for each sample, how much each "
        "measurement pushed the output toward “tumor” or toward “normal”.",
        unsafe_allow_html=True,
    )


def plot_shap_top(shap: pd.DataFrame, n: int = 20):
    """Redraw of the saved top-20 figure from the same CSV rows (head(20) by mean |SHAP|)."""
    import matplotlib.pyplot as plt

    data = shap.head(n).iloc[::-1]
    colors = [theme.NAVY if m == "RNA" else theme.CORAL for m in data["modality"]]
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(data) + 1.2))
    ax.barh(data["feature"], data["mean_abs_shap"], color=colors)
    for y, v in enumerate(data["mean_abs_shap"]):
        ax.text(v, y, f" {v:.3f}", va="center", fontsize=8, color=theme.CHARCOAL)
    ax.set_xlabel("Average push on the tumor score (mean |SHAP|, log-odds units; higher = bigger push)")
    ax.set_xlim(0, data["mean_abs_shap"].max() * 1.15)
    from matplotlib.patches import Patch
    present = [m for m in ("RNA", "Methylation") if m in set(data["modality"])]
    ax.legend(handles=[Patch(color=theme.NAVY if m == "RNA" else theme.CORAL,
                             label="Gene activity (RNA)" if m == "RNA" else "DNA methylation (CpG)")
                       for m in present], loc="lower right", frameon=False)
    return fig


def render_shap_stability_table() -> None:
    shap = read_csv("reports/shap_biomarker_rankings.csv")
    if shap is None:
        theme.empty_state("SHAP ranking table is not available.")
        return
    import matplotlib.pyplot as plt

    theme.chart_heading(
        "The 20 signals the tissue model relied on most",
        "The model considers many biological signals. This chart shows which ones influenced its output most.",
    )
    fig = plot_shap_top(shap)
    st.pyplot(fig)
    plt.close(fig)
    theme.what_why(
        "Longer bars mean a signal moved the model's tumor score more, on average, across held-out samples.",
        f"{shap.iloc[0]['feature']} stands out, but it was chosen in only {int(shap.iloc[0]['folds_selected'])} of 5 "
        "data splits. Signals chosen in all 5 splits are more stable.",
        "These are the signals the model leaned on most: leads for further study, not proven causes.",
    )
    with st.expander("Technical details: full SHAP ranking"):
        query = st.text_input("Find a gene or CpG", placeholder="Name or part of a name", key="shap_query")
        rows = shap[shap["feature"].astype(str).str.contains(query, case=False, regex=False)] if query else shap.head(25)
        theme.show_table(rows, SHAP_LABELS)
        st.caption(
            f"Showing {len(rows):,} of {len(shap):,} features"
            + ("." if query else " (first 25). Search to see others.")
            + " XGBoost early fusion, out-of-fold TreeExplainer SHAP."
        )


def render_plasma_explanation_status() -> None:
    patient = read_json("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
    theme.section("Blood cfRNA explanations (GSE174302)")
    if patient:
        st.write(
            "Saved: model probabilities, how uncertain each prediction was, and aggregate drivers for "
            "redacted samples. The sample-level view is on Blood-Based Research. "
            "Because the blood model is centre-confounded, its drivers may reflect the hospital, not disease."
        )
        st.metric("Out-of-distribution assessment", "Unavailable")
    else:
        theme.empty_state("No patient-explanation artifact is available.")


NOT_RUN_TEXT = {
    "test execution": "Automated software tests were not run as part of this check.",
}
WARNING_TEXT = {
    "serialized model artifacts": "No serialized, verified model with an input contract is available, so predictions are turned off.",
    "documentation and portal source identifier scan": "Public dataset IDs appear in the project notes. They are not shown in this portal.",
}
AUDIT_STATUS_TEXT = {"warning": "Needs attention", "passed": "All clear", "failed": "Problems found"}


def _status_rows(items: list[dict], label: str, badge_kind: str) -> None:
    rows = "".join(
        f"<tr><td>{theme.escape(str(i['name']).capitalize())}</td>"
        f"<td>{theme.badge(label, badge_kind)}</td>"
        f"<td style='font-weight:400;white-space:normal'>"
        f"{theme.escape(NOT_RUN_TEXT.get(i['name'], i.get('detail', '')))}</td></tr>"
        for i in items
    )
    theme.html(
        '<div class="ox-defs-wrap"><table class="ox-defs"><thead><tr><th>Step</th><th>Status</th>'
        f"<th>What it means</th></tr></thead><tbody>{rows}</tbody></table></div>"
    )



# How Reliable Are the Results? ---------------------------------------------

def render_reliability_primer() -> None:
    theme.what_why(
        "How each result was tested, what could bias it, and which checks were run or not run.",
        "Strong numbers can still be unreliable if the test was too easy or the samples were biased.",
        "This page decides how much weight any result on the other pages deserves.",
    )
    theme.section("How the models were tested", "Testing across multiple data splits (cross-validation).")
    theme.research_flow([
        ("Split", "5 parts", "Samples are divided into five parts, each with tumor and normal samples."),
        ("Train", "Learn on 4 parts", "The model never sees the fifth part."),
        ("Test", "Score the 5th part", "Like an exam on unseen questions."),
        ("Rotate", "Repeat 5 times", "Every sample is tested exactly once."),
    ])
    phase1 = read_json("reports/tissue/phase1_audit_summary.json") or {}
    overlap = phase1.get("fold_donor_overlap_count")
    grouping = "verified" if overlap == 0 else "not-implemented"
    perm_p = phase1.get("perm_p_value")
    n_perm = phase1.get("n_permutations")
    cis = read_csv("reports/tissue/tissue_bootstrap_cis.csv")
    spec = None if cis is None else cis.set_index("metric").loc["specificity"] if "specificity" in set(cis["metric"]) else None

    rows = [
        ("Same person never in train and test", theme.evidence(grouping),
         f"Samples from one person stay in one part. The fold audit found {overlap} people split across parts."
         if overlap is not None else "Fold audit not available."),
    ]
    if perm_p is not None:
        rows.append(("Result is not chance labelling", theme.evidence("limited"),
                     f"With the labels shuffled {n_perm} times, no run reached the real AUC (p = {perm_p:.3f}, "
                     "the smallest possible with this many shuffles). This does not rule out batch or donor structure."))
    if spec is not None:
        rows.append(("Normal samples are few", theme.evidence("limited"),
                     f"Specificity {spec['point_estimate']:.3f} with a wide 95% interval "
                     f"{spec['ci_lower_95']:.3f}–{spec['ci_upper_95']:.3f} (RNA-only XGBoost, sample-level bootstrap)."))
    theme.evidence_table(rows, ("Check", "Evidence", "What was found"))

    theme.section("Has anything been independently confirmed?")
    theme.evidence_table(
        [
            ("Tissue: tumor vs. normal", theme.evidence("limited"),
             "Tested on 5 retrospective GEO tissue cohorts (1,149 samples). Some are paired designs; no TCGA overlap "
             "was found, but participant-level independence cannot be proven from identifiers."),
            ("Blood cfRNA (GSE174302)", theme.evidence("not-independent"),
             "No. A same-hospital subseries (GSE186587) gave AUC 0.748, not clearly above age alone (0.699)."),
            ("Blood cfDNA 5mC (GSE124600)", theme.evidence("not-independent"),
             "No external 5mC cohort exists."),
            ("Blood 5hmC (GSE263030)", theme.evidence("blocked"), "Outcome labels are withheld."),
            ("Fragmentomics", theme.evidence("not-implemented"), "Placeholder modules only. No raw-data validation."),
            ("Clinical use", theme.evidence("not-implemented"),
             "No clinical validation. Research accuracy is not the same as a tested medical device."),
        ],
        ("Area", "Evidence", "Detail"),
    )

    theme.section("Known biases (confounding)", "Something other than disease that could explain a result.")
    theme.notice(
        "All CRC samples come from one hospital. Healthy samples alone predict the hospital with AUC 1.0, and "
        "within that hospital the AUC falls from 0.951 to 0.809. Age is not adjusted (CRC donors are about 10 years older).",
        lead="GSE174302 blood cfRNA.", kind="caution",
    )
    theme.notice(
        "A model using only technical measures (detected loci, depth, sample serial number) matches the locus model "
        "(0.827 vs. 0.8295). All 53 stable loci track the number of detected loci.",
        lead="GSE124600 blood 5mC.", kind="caution",
    )
    theme.notice(
        "Only 19 normal samples. Several models score a perfect 1.0, so the test cannot rank them.",
        lead="TCGA-COAD tissue.", kind="caution",
    )
    with st.expander("What the evidence labels mean"):
        theme.evidence_legend()


def render_reproducibility() -> None:
    theme.section("Software and file audit",
                  "Can the saved results be re-checked? Steps that were not run are never counted as passed.")
    audit = read_json("reports/final_audit/reproducibility_audit.json")
    if not audit:
        theme.empty_state("The reproducibility check is not available.")
        return
    provenance = audit.get("deterministic_provenance", {})
    execution = audit.get("execution_metadata", {})
    final_status = read_json("reports/final_audit/final_project_status.json") or {}
    raw = final_status.get("audit_status")
    c1, c2, c3 = st.columns(3)
    c1.metric("Audit status", AUDIT_STATUS_TEXT.get(raw, theme.status_label(raw)) if raw else "Unavailable")
    c2.metric("Result files checked", str(len(final_status.get("passed_checks", []))) if final_status else "Unavailable")
    c3.metric("Steps not run", str(len(final_status.get("not_run", []))) if final_status else "Unavailable")
    timestamp = execution.get("generated_at_utc")
    st.caption(
        f"Audit generated at {timestamp[:10]}."
        if timestamp
        else "Audit generation timestamp unavailable."
    )

    if final_status:
        theme.stat_row([
            ("Result files complete", str(len(final_status.get("passed_checks", []))), "contain the expected information"),
            ("Problems found", str(len(final_status.get("remaining_failures", []))), ""),
            ("Warnings", str(len(final_status.get("warnings", []))), "see below"),
            ("Steps not run", str(len(final_status.get("not_run", []))), "see below"),
        ])
        if final_status.get("remaining_failures"):
            st.markdown("**Problems found**")
            _status_rows(final_status["remaining_failures"], "Failed", "critical")
        if final_status.get("warnings"):
            st.markdown("**Warnings**")
            _status_rows(
                [{"name": w["name"], "detail": WARNING_TEXT.get(w["name"], w.get("detail", ""))}
                 for w in final_status["warnings"]],
                "Warning", "exploratory",
            )
        if final_status.get("not_run"):
            st.markdown("**Steps that were not run**")
            _status_rows(final_status["not_run"], "Not run", "not-run")
        if final_status.get("not_applicable"):
            st.markdown("**Steps that do not apply**")
            _status_rows(final_status["not_applicable"], "Not applicable", "unavailable")

        git = final_status.get("git", {})
        if git:
            with st.expander("Technical details: source provenance"):
                theme.key_values(
                    [
                        ("Source commit", str(git.get("source_commit") or "Unavailable")),
                        ("Branch at audit time", str(git.get("branch") or "Unavailable")),
                        ("Working tree", str(git.get("working_tree") or "Unavailable")),
                        ("Reproducible from clean checkout", str(git.get("reproducible_from_clean_checkout"))),
                        ("Audit artifacts committed", str(git.get("audit_artifacts_committed"))),
                    ],
                    code=True,
                )
                if git.get("audit_artifact_commit_note"):
                    st.caption(git["audit_artifact_commit_note"])

        artifacts = read_json("reports/final_audit/artifact_provenance.json") or {}
        if artifacts.get("artifacts"):
            with st.expander(f"Technical details: artifact checksums ({len(artifacts['artifacts'])} files, SHA-256)"):
                table = pd.DataFrame(artifacts["artifacts"])[["name", "path", "status", "sha256"]]
                table["status"] = table["status"].map(theme.status_label)
                theme.show_table(
                    table,
                    {"name": "Artifact", "path": "Path", "status": "Check", "sha256": "SHA-256"},
                )

        theme.section("Not available")
        theme.evidence_table(
            [
                ("Saved models", theme.evidence("not-implemented"),
                 "No serialized, verified model with an input contract is available."),
                ("Prediction tool", theme.evidence("not-implemented"),
                 "Turned off. It needs a verified saved model and input contract, which do not exist."),
                ("Individual sample lookup", theme.evidence("not-implemented"),
                 "Only anonymised examples are shown."),
            ],
            ("Item", "Status", "Detail"),
        )

    deps = provenance.get("dependencies", [])
    if deps:
        with st.expander("Technical details: software versions"):
            theme.show_table(pd.DataFrame(deps))


# About & Limitations -------------------------------------------------------

GLOSSARY = [
    ("Ability to distinguish two groups", "ROC-AUC. 1.0 is perfect separation, 0.5 is a coin flip."),
    ("Testing across multiple data splits", "Cross-validation."),
    ("Group of research samples", "Cohort."),
    ("A measurable biological signal", "Biomarker."),
    ("Gene activity", "Gene expression (RNA-seq, microarray)."),
    ("Chemical tags on DNA", "DNA methylation (5mC); 5hmC is a related but different tag."),
    ("Factors influencing the model's result", "SHAP values."),
    ("Factors the model relied on most", "Feature importance."),
    ("Biological processes associated with the findings", "Pathway enrichment."),
    ("Share of normal samples called normal", "Specificity."),
    ("Share of tumors detected", "Sensitivity."),
    ("Something other than disease that explains a result", "Confounding."),
]


def render_about() -> None:
    theme.notice(DISCLAIMER, lead="Intended use.")
    theme.section("What this project is")
    st.markdown(
        "OncoOmics XAI is an academic research and engineering prototype built on public tissue and plasma "
        "cohorts. It combines gene activity and chemical tags on DNA to separate colorectal tumor tissue from "
        "normal tissue, explains which signals the models used, and tests whether results hold in independent "
        "groups and in blood."
    )
    theme.section("What it cannot do")
    tissue, plasma = st.columns(2)
    with tissue:
        st.markdown("**Tissue**")
        st.markdown(
            "- TCGA-COAD has only 19 normal samples.\n"
            "- Telling tumor from normal tissue is not population screening.\n"
            "- Internal testing does not prove the result generalises.\n"
            "- Telling late from early stage is much weaker than tumor vs. normal."
        )
    with plasma:
        st.markdown("**Blood**")
        st.markdown(
            "- GSE174302 is confounded by hospital; GSE124600 by technical detection.\n"
            "- GSE263030 is blocked on missing labels.\n"
            "- GSE186607 subseries share donors and one hospital.\n"
            "- No fragmentomics analysis exists.\n"
            "- Tissue results are not blood results."
        )
    st.markdown("**Clinical and software scope**")
    st.markdown(
        "- No clinical diagnostic or treatment use is supported.\n"
        "- Predictions are research-only. The Prediction Lab runs saved models with a recorded input contract. Blocked or unavailable models are shown with the reason and cannot be run."
    )
    status = read_json("reports/final_audit/final_project_status.json") or {}
    if status.get("limitations"):
        theme.section("Recorded limitations", "From the final project audit.")
        st.markdown("\n".join(f"- {item}" for item in status["limitations"]))

    theme.section("Plain language and technical terms", "The portal uses the left column first and keeps the right one visible.")
    theme.definitions(GLOSSARY, ("Plain language", "Technical term"))
    theme.explainer(
        "Documentation in the repository",
        "Architecture, run instructions, report layout, dataset registry and audit write-ups are in the "
        "`docs/` folder. `docs/status.md` is the source of truth for dataset status.",
    )
