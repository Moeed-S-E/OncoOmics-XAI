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


def _badge_list(names: list[str], status: str) -> list[str]:
    return [f"<b>{n}</b> {theme.status_badge(status)}" for n in names]


# Overview ------------------------------------------------------------------

def render_overview() -> None:
    st.header("Overview")
    st.markdown(
        "A retrospective research prototype for colorectal cancer. No model or biomarker here "
        "supports patient management, diagnosis or treatment. "
        "Primary tissue cohort: TCGA-COAD. "
        "Primary plasma evidence: GSE174302, GSE124600 and GSE186607 subseries."
    )
    status = read_json("reports/final_audit/final_project_status.json")
    if status:
        c1, c2, c3 = st.columns(3)
        c1.metric("Clinical validation", "Not established")
        c2.metric("Blocked datasets", str(len(status["blocked"])))
        c3.metric("Deferred datasets", str(len(status["deferred"])))

    theme.section(
        "Evidence status",
        "Where each dataset currently stands. Placement in a column describes the kind of "
        "evidence, not clinical readiness.",
    )
    liquid = _registry_frame(read_registry()) if (ROOT / "configs/datasets.yaml").exists() else pd.DataFrame()
    by_status = (
        {s: sorted(g["dataset"]) for s, g in liquid.groupby("status")} if not liquid.empty else {}
    )
    evaluated = [
        "<b>TCGA-COAD</b> internal 5-fold patient-grouped cross-validation",
        "<b>5 GEO tissue cohorts</b> zero-shot, retrospective, with documented caveats",
    ]
    exploratory = _badge_list(by_status.get("internally_evaluated", []), "internally_evaluated")
    exploratory += _badge_list(by_status.get("metadata_audited", []), "metadata_audited")
    unavailable = []
    for state in ("blocked", "dropped", "planned"):
        unavailable += _badge_list(by_status.get(state, []), state)
    unavailable += _badge_list(sorted((status or {}).get("deferred", [])), "deferred")
    unavailable += [
        "<b>Clinical validation</b> not established",
        "<b>Prediction interface</b> disabled, no verified model contract",
    ]
    left, mid, right = st.columns(3)
    left.markdown(
        theme.group_card(
            "evaluated", "Retrospectively evaluated", "Tissue engine",
            "Tested on data the model had not seen. Not clinical validation.", evaluated,
        ),
        unsafe_allow_html=True,
    )
    mid.markdown(
        theme.group_card(
            "exploratory", "Exploratory", "Plasma engine",
            "Internal evaluation only. Confounding is documented.", exploratory,
        ),
        unsafe_allow_html=True,
    )
    right.markdown(
        theme.group_card(
            "unavailable", "Unavailable", "Not usable as evidence",
            "Visible so that gaps are not mistaken for results.", unavailable,
        ),
        unsafe_allow_html=True,
    )

    theme.section("Research engines")
    theme.definitions(
        [
            ("Tissue", "TCGA-COAD development cohort, model benchmarks, SHAP, stage stress test "
                       "and zero-shot GEO cohorts."),
            ("Liquid biopsy", "Plasma cfRNA and cfDNA 5mC evaluated internally. 5hmC is blocked "
                              "on withheld labels. Other modules are placeholders."),
            ("Integration", "Tissue-to-plasma gene and pathway overlap and a cross-compartment "
                            "evidence score."),
        ],
        ("Engine", "Scope"),
    )

    theme.section("How to read the portal")
    theme.definitions(
        [
            ("Implemented", "Code or workflow exists. This is not a validation claim."),
            ("Internally evaluated", "A retrospective result with stated limits."),
            ("Externally validated", "Reserved for appropriately independent evidence."),
            ("Blocked / deferred", "Remains visible but does not become usable evidence."),
        ],
        ("Term", "Meaning"),
    )


# Dataset Explorer ----------------------------------------------------------

def render_dataset_explorer() -> None:
    st.header("Dataset Explorer")
    cfg = read_registry()
    tissue = list(cfg.get("tissue", {}).keys()) if isinstance(cfg.get("tissue"), dict) else []
    df = _registry_frame(cfg)
    if df.empty:
        st.info("No liquid-biopsy dataset registry is available.")
        return

    st.caption("Blood-based (plasma) datasets used in this project.")
    counts = df["status"].value_counts()
    theme.stat_row(
        [("Plasma datasets", str(len(df)), "")]
        + [(STATUS_LABELS.get(s, theme.status_label(s)), str(n), "datasets") for s, n in counts.items()]
    )

    f1, f2 = st.columns(2)
    modality = f1.selectbox("Modality", ["All"] + sorted(df["modality"].dropna().astype(str).unique()))
    status = f2.selectbox("Dataset status", ["All"] + sorted(df["status"].dropna().astype(str).unique()))
    view = df.copy()
    if modality != "All":
        view = view[view["modality"] == modality]
    if status != "All":
        view = view[view["status"] == status]
    theme.show_table(
        view,
        {
            "dataset": "Dataset", "modality": "Modality", "status": "Status",
            "integration_readiness": "Integration readiness", "access": "Access",
            "sample_count": "Samples",
        },
    )
    st.caption(f"Showing {len(view)} of {len(df)} datasets. Samples read “unknown” where no count is recorded.")

    sized = df[pd.to_numeric(df["sample_count"], errors="coerce").notna()].copy()
    if not sized.empty:
        theme.section("Samples per dataset", "Registry counts only. Datasets without a count are omitted.")
        sized["sample_count"] = sized["sample_count"].astype(int)
        st.bar_chart(sized.set_index("dataset")["sample_count"], color=theme.NAVY, horizontal=True,
                     x_label="Samples", y_label="")

    theme.section("Tissue cohorts")
    st.write(", ".join(f"`{name}`" for name in tissue) if tissue else "None listed.")


# Biomarker Intelligence ----------------------------------------------------

BIOMARKER_LABELS = {
    "biomarker_id": "Biomarker ID", "gene_symbol": "Gene", "molecular_modality": "Modality",
    "evidence_status": "Evidence status", "ranking_category": "Ranking category",
}


def render_biomarker_intelligence() -> None:
    st.header("Biomarker Intelligence")
    report = read_json("reports/biomarker_intelligence/biomarker_ranking_report.json")
    if not report:
        st.warning("Biomarker ranking report is missing. No candidate findings are displayed.")
        return
    ranking = pd.DataFrame(report["ranking_count"] if "ranking_count" in report else report["rankings"])
    if ranking.empty:
        st.info("No biomarker observations are available.")
        return

    st.markdown(
        "Candidates are sorted into transparent evidence categories. "
        "There is no numerical confidence score, and no category implies clinical or biological validity."
    )
    cats = ranking["ranking_category"].value_counts()
    theme.stat_row(
        [("Candidates", f"{len(ranking):,}", "all modalities")]
        + [(theme.status_label(c), f"{n:,}", "candidates") for c, n in cats.items()]
    )
    modalities = ranking["molecular_modality"].value_counts()
    theme.stat_row([(theme.status_label(m), f"{n:,}", "candidates") for m, n in modalities.items()])

    theme.section("Candidate table")
    f1, f2 = st.columns(2)
    categories = ["All"] + sorted(ranking["ranking_category"].dropna().unique())
    category = f1.selectbox("Evidence category", categories)
    view = ranking if category == "All" else ranking[ranking["ranking_category"] == category]
    modality = f2.text_input("Filter by modality or gene", "")
    if modality:
        view = view[
            view["molecular_modality"].astype(str).str.contains(modality, case=False, na=False)
            | view["gene_symbol"].astype(str).str.contains(modality, case=False, na=False)
        ]
    theme.show_table(
        view[["biomarker_id", "gene_symbol", "molecular_modality", "evidence_status", "ranking_category"]],
        BIOMARKER_LABELS,
    )
    st.caption(f"Showing {len(view):,} of {len(ranking):,} candidates. Method: {report['method']}")


# Explainability ------------------------------------------------------------

def render_explainability() -> None:
    st.header("Explainability")
    theme.notice(
        "Explanations describe what a model used to separate the training labels. They are not "
        "causal or mechanistic evidence, and attribution size is not statistical significance.",
        lead="Reading note.",
    )
    shap = read_csv("reports/shap_biomarker_rankings.csv")
    if shap is not None:
        st.subheader("Tissue out-of-fold SHAP stability")
        st.caption(
            "Features ranked by out-of-fold mean absolute SHAP. “Folds selected” counts how many "
            "of the 5 cross-validation folds retained the feature. First 25 rows shown."
        )
        theme.show_table(shap.head(25))
        st.caption("Predictive importance only. SHAP does not establish statistical significance or causality.")
    patient = read_json("reports/liquid_biopsy/explainability/gse174302_patient_explanations.json")
    if patient:
        st.subheader("GSE174302 representative explanation availability")
        st.write(
            "Available: model probabilities, outcome-group uncertainty and aggregate representative drivers. "
            "No direct patient identifiers are shown."
        )
        st.metric("Out-of-distribution assessment", "Unavailable")
    else:
        st.info("No patient-explanation artifact is available.")


# Reproducibility -----------------------------------------------------------

NOT_RUN_TEXT = {
    "test execution": "Automated software tests were not run as part of this check.",
}
WARNING_TEXT = {
    "serialized model artifacts": "No saved models are available, so predictions are turned off.",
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


def render_reproducibility() -> None:
    st.header("Reproducibility")
    st.markdown(
        "This page shows whether the results can be re-checked, and which checks were "
        "**not** carried out."
    )
    audit = read_json("reports/final_audit/reproducibility_audit.json")
    if not audit:
        st.warning("The reproducibility check is not available.")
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
        theme.section(
            "What was checked",
            "Steps that were not run are marked as not run. They are never counted as passed.",
        )
        theme.stat_row([
            ("Result files complete", str(len(final_status.get("passed_checks", []))), "contain the expected information"),
            ("Problems found", str(len(final_status.get("remaining_failures", []))), ""),
            ("Warnings", str(len(final_status.get("warnings", []))), "see below"),
            ("Steps not run", str(len(final_status.get("not_run", []))), "see below"),
        ])
        if final_status.get("warnings"):
            st.warning("\n".join(
                f"- {WARNING_TEXT.get(w['name'], str(w['name']).capitalize() + '.')}"
                for w in final_status["warnings"]
            ))
        if final_status.get("not_run"):
            st.markdown("**Steps that were not run**")
            _status_rows(final_status["not_run"], "Not run", "not-run")
        if final_status.get("not_applicable"):
            st.markdown("**Steps that do not apply**")
            _status_rows(final_status["not_applicable"], "Not applicable", "unavailable")
        st.markdown("**What is not available**")
        theme.definitions(
            [
                ("Saved models", "Not available. No verified trained model is stored with this project."),
                ("Prediction tool", "Turned off. It needs a verified saved model, which does not exist yet."),
                ("Individual sample lookup", "Not available. Only anonymised examples are shown."),
            ],
            ("Item", "Status"),
        )

    deps = provenance.get("dependencies", [])
    if deps:
        with st.expander("Technical details: software versions"):
            theme.show_table(pd.DataFrame(deps))


# About & Limitations -------------------------------------------------------

def render_about() -> None:
    st.header("About and Limitations")
    theme.notice(
        "OncoOmics XAI is an academic research and engineering prototype built on public tissue "
        "and plasma cohorts. It is not a clinical diagnostic device and must not be used for "
        "medical decisions.",
        lead="Intended use.",
    )
    theme.section("Project overview")
    st.markdown(
        "A leakage-free multiomic pipeline for colorectal adenocarcinoma (TCGA-COAD) that integrates "
        "RNA-seq expression and 450K DNA methylation, explains predictions with out-of-fold SHAP and "
        "pathway enrichment, and evaluates transfer to independent GEO cohorts. Plasma datasets are "
        "evaluated separately and compared with tissue results."
    )
    theme.section("Scientific limitations and validation boundaries")
    st.markdown(
        "- TCGA-COAD is the primary tissue development cohort.\n"
        "- Tumor-versus-normal classification is not population screening.\n"
        "- Internal cross-validation does not establish external generalization.\n"
        "- GSE174302 and GSE124600 have documented confounding or donor limitations.\n"
        "- GSE263030 is blocked on missing labels.\n"
        "- No clinical diagnostic or treatment use is supported.\n"
        "- No prediction interface is enabled because no complete verified serializable model contract is present."
    )
    status = read_json("reports/final_audit/final_project_status.json") or {}
    if status.get("limitations"):
        theme.section("Recorded limitations", "From the final project audit.")
        st.markdown("\n".join(f"- {item}" for item in status["limitations"]))
    theme.section("Tissue results are not blood results")
    st.markdown(
        "TCGA-COAD and the five GEO validation cohorts are solid tissue. Plasma results are small, "
        "internally evaluated and affected by centre or technical confounding. Tissue biomarkers did "
        "not overlap with plasma-selected genes in the cross-compartment comparison."
    )
