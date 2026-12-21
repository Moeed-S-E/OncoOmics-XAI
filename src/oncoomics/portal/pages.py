"""Streamlit report-exploration pages."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(".")


def read_json(path: str) -> dict | None:
    p = ROOT / path
    return json.loads(p.read_text()) if p.exists() else None


def read_csv(path: str) -> pd.DataFrame | None:
    p = ROOT / path
    return pd.read_csv(p) if p.exists() else None


def render_overview() -> None:
    st.title("OncoOmics XAI Research Portal")
    st.warning(
        "Retrospective research prototype only. No model or biomarker here supports "
        "patient management, diagnosis or treatment."
    )
    status = read_json("reports/final_audit/final_project_status.json")
    if status:
        c1, c2, c3 = st.columns(3)
        c1.metric("Clinical validation", "Not established")
        c2.metric("Blocked datasets", str(len(status["blocked"])))
        c3.metric("Deferred datasets", str(len(status["deferred"])))
    st.info(
        "Supported cancer context: colorectal cancer research. "
        "Primary tissue cohort: TCGA-COAD. "
        "Primary plasma evidence: GSE174302, GSE124600 and GSE186607 subseries."
    )
    st.subheader("How to read the portal")
    st.markdown(
        "- **Implemented** means code/workflow exists; it is not a validation claim.\n"
        "- **Internally evaluated** means a retrospective result with stated limits.\n"
        "- **Externally validated** is reserved for appropriately independent evidence.\n"
        "- **Blocked** or **deferred** entries remain visible but do not become usable evidence."
    )


def render_dataset_explorer() -> None:
    st.header("Dataset Explorer")
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/datasets.yaml").read_text())
    liquid = cfg.get("liquid_biopsy", {})
    tissue = list(cfg.get("tissue", {}).keys()) if isinstance(cfg.get("tissue"), dict) else []
    rows = []
    for ds, spec in liquid.items():
        rows.append({
            "dataset": ds,
            "modality": spec.get("modality"),
            "status": spec.get("status"),
            "integration_readiness": spec.get("integration_readiness", "unknown"),
            "access": spec.get("access", "unknown"),
            "sample_count": spec.get("n_samples", "unknown"),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        st.info("No liquid-biopsy dataset registry is available.")
        return
    modalities = ["All"] + sorted(df["modality"].dropna().astype(str).unique())
    statuses = ["All"] + sorted(df["status"].dropna().astype(str).unique())
    modality = st.selectbox("Modality", modalities)
    status = st.selectbox("Dataset status", statuses)
    view = df.copy()
    if modality != "All":
        view = view[view["modality"] == modality]
    if status != "All":
        view = view[view["status"] == status]
    st.dataframe(view, use_container_width=True, hide_index=True)
    st.caption(f"Tissue cohorts in registry: {', '.join(tissue) if tissue else 'none listed'}")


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
    categories = ["All"] + sorted(ranking["ranking_category"].dropna().unique())
    category = st.selectbox("Evidence category", categories)
    view = ranking if category == "All" else ranking[ranking["ranking_category"] == category]
    modality = st.text_input("Filter by modality or gene", "")
    if modality:
        view = view[
            view["molecular_modality"].astype(str).str.contains(modality, case=False, na=False)
            | view["gene_symbol"].astype(str).str.contains(modality, case=False, na=False)
        ]
    st.dataframe(
        view[["biomarker_id", "gene_symbol", "molecular_modality", "evidence_status", "ranking_category"]],
        use_container_width=True,
        hide_index=True,
    )
    st.caption(report["method"])


def render_explainability() -> None:
    st.header("Explainability")
    shap = read_csv("reports/shap_biomarker_rankings.csv")
    if shap is not None:
        st.subheader("Tissue out-of-fold SHAP stability")
        st.dataframe(shap.head(25), use_container_width=True, hide_index=True)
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


def render_reproducibility() -> None:
    st.header("Reproducibility")
    audit = read_json("reports/final_audit/reproducibility_audit.json")
    if not audit:
        st.warning("Reproducibility manifest is missing.")
        return
    provenance = audit.get("deterministic_provenance", {})
    execution = audit.get("execution_metadata", {})
    repository = provenance.get("repository", {})
    commit = repository.get("commit")
    final_status = read_json("reports/final_audit/final_project_status.json") or {}
    c1, c2, c3 = st.columns(3)
    c1.metric("Audit status", final_status.get("audit_status", "Unavailable"))
    c2.metric("Git commit", commit[:12] if commit else "Unavailable")
    c3.metric("Python", repository.get("python_version", "Unavailable"))
    timestamp = execution.get("generated_at_utc")
    st.caption(
        f"Audit generated at {timestamp}."
        if timestamp
        else "Audit generation timestamp unavailable."
    )
    st.subheader("Dependencies")
    st.dataframe(
        pd.DataFrame(provenance.get("dependencies", [])),
        use_container_width=True,
        hide_index=True,
    )
    st.subheader("Configuration hashes")
    st.json(provenance.get("configuration_hashes", {}))


def render_about() -> None:
    st.header("About and Limitations")
    st.markdown(
        "- TCGA-COAD is the primary tissue development cohort.\n"
        "- Tumor-versus-normal classification is not population screening.\n"
        "- Internal cross-validation does not establish external generalization.\n"
        "- GSE174302 and GSE124600 have documented confounding or donor limitations.\n"
        "- GSE263030 is blocked on missing labels.\n"
        "- No clinical diagnostic or treatment use is supported.\n"
        "- No prediction interface is enabled because no complete verified serializable model contract is present."
    )
