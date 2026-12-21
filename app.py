import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from oncoomics.portal import theme
from oncoomics.liquid_biopsy_ui import (
    render_cross_compartment_tab,
    render_liquid_biopsy_tab,
)
from oncoomics.portal.pages import (
    render_about,
    render_biomarker_intelligence,
    render_dataset_explorer,
    render_explainability,
    render_overview,
    render_reproducibility,
)
REPORTS_DIR = Path("reports")
CLASS_NAMES = {1: "Primary tumor", 0: "Solid tissue normal"}
# Series colours come from the shared theme. Direction colours encode the sign of a SHAP
# contribution only. They are not risk levels.
ACCENT, MUTED = theme.NAVY, theme.BASELINE
DIRECTION_PALETTE = {"Tumor": theme.NAVY, "Normal": theme.CORAL}
METRICS = {
    "mean_roc_auc": "ROC-AUC",
    "mean_pr_auc": "PR-AUC",
    "mean_f1": "F1",
    "mean_specificity": "Specificity",
    "mean_sens_at_95_spec": "Sensitivity at 95% specificity",
}
TABLE_LABELS = {
    "modality": "Data",
    "model": "Model",
    **{key: f"{label} (mean)" for key, label in METRICS.items()},
    "std_roc_auc": "ROC-AUC (SD)",
    "oof_roc_auc": "ROC-AUC (pooled)",
    "oof_pr_auc": "PR-AUC (pooled)",
    "oof_specificity": "Specificity (pooled)",
}
SHAP_SCRIPT, PATHWAY_SCRIPT = "shap_biomarkers.py", "pathway_enrichment.py"
SHAP_FIGURES = {
    "Top 20": "shap_top20_biomarkers.png",
    "By fold": "shap_fold_heatmap.png",
    "Stability": "shap_selection_stability.png",
}
PATHWAY_FIGURES = {
    "Top pathways": "gseapy_top_pathways.png",
    "Overlap": "gseapy_dotplot.png",
    "By source": "gseapy_source_comparison.png",
    "Genes": "gseapy_gene_membership.png",
}
STRESS_FIGURES = {
    "Metrics": "clinical_stress_test_metrics.png",
    "ROC & PR": "clinical_stress_test_roc_pr.png",
    "Confusion matrices": "clinical_stress_test_confusion_matrices.png",
}
AUDIT_FIGURES = {
    "Fold coverage": "scientific_audit_fold_coverage.png",
    "Summary": "scientific_audit_summary.png",
}
EXT_COHORTS = {
    "GSE48684 (Meth · Adenoma & CRC)": {
        "csv": "external_validation_gse48684.csv",
        "script": "src/external_validation_gse48684.py",
        "note": (
            "147 samples (41 normal, 42 precancerous adenomas, 64 CRCs). "
            "Random Forest caught 92.9% of adenomas at 97.6% specificity zero-shot."
        ),
        "figures": {"ROC & PR": "external_validation_gse48684_curves.png"},
    },
    "GSE42752 (Meth · CRC)": {
        "csv": "external_validation_gse42752.csv",
        "script": "src/external_validation.py",
        "note": (
            "63 samples (22 adenocarcinomas, 41 normals). "
            "LightGBM led with 0.9922 ROC-AUC and 95.1% specificity."
        ),
        "figures": {},
    },
    "GSE193535 (Meth · Paired Adjacent)": {
        "csv": "external_validation_gse193535.csv",
        "script": "src/external_validation_gse193535.py",
        "note": (
            "108 paired samples (54 CRC, 54 adjacent normal). Exposes threshold shift at 0.5: "
            "RF held 81.5% specificity (0.9172 AUC), while XGBoost dropped to 3.7% despite 0.8774 AUC."
        ),
        "figures": {},
    },
    "GSE44076 (RNA · Stage II & Healthy)": {
        "csv": "external_validation_gse44076.csv",
        "script": "src/external_validation_rna.py",
        "note": (
            "246 samples (98 Stage II tumors, 98 adjacent normals, 50 healthy). "
            "Per-sample z-scored across 18,851 shared genes; RF achieved 0.9999 AUC "
            "with 0 false positives across all 148 normals."
        ),
        "figures": {
            "Metrics": "external_validation_gse44076_metrics.png",
            "ROC & PR": "external_validation_gse44076_roc_pr.png",
            "Confusion matrices": "external_validation_gse44076_confusion_matrices.png",
        },
    },
    "GSE39582 (RNA · Large CIT Cohort)": {
        "csv": "external_validation_gse39582.csv",
        "script": "src/external_validation_gse39582.py",
        "note": (
            "585 samples (566 tumors incl. 297 Stage I–II, 19 normals). "
            "Per-sample z-scored across 16,262 shared genes; RF hit 0.9996 AUC with 100% specificity."
        ),
        "figures": {
            "Metrics": "external_validation_gse39582_metrics.png",
            "ROC & PR": "external_validation_gse39582_roc_pr.png",
            "Confusion matrices": "external_validation_gse39582_confusion_matrices.png",
        },
    },
}

# Loading

@st.cache_data
def read_report(path: str, modified: float) -> pd.DataFrame | dict:
    """The modification time is part of the cache key, so new results show up."""
    if path.endswith(".csv"):
        return pd.read_csv(path)
    with open(path) as f:
        return json.load(f)


def load_report(name: str) -> pd.DataFrame | dict | None:
    path = REPORTS_DIR / name
    return read_report(str(path), path.stat().st_mtime) if path.exists() else None


def missing(filename: str, script: str) -> None:
    st.info("This result is not available yet.")


def choose(label: str, options: list, **kwargs):
    """Segmented control that falls back to the first option if deselected."""
    picked = st.segmented_control(
        label, options, default=options[0], label_visibility="collapsed", **kwargs
    )
    return options[0] if picked is None else picked


def show_figures(figures: dict[str, str], script: str) -> None:
    filename = figures[choose("Figure", list(figures), key=script)]
    path = REPORTS_DIR / filename
    if path.exists():
        st.image(str(path), width="stretch")
    else:
        missing(filename, script)


# Performance

def render_normals(summary: dict) -> None:
    """The scarce class decides specificity, so show every normal sample."""
    (tn, fp), (fn, tp) = summary["oof_confusion_matrix"]
    st.subheader(f"{tn} of {tn + fp} normal samples identified correctly")
    marks = '<span class="hit"></span>' * tn + "<span></span>" * fp
    st.markdown(
        f'<div class="ox-normals" role="img" aria-label="{tn} correct, {fp} missed">{marks}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"PyTorch fusion model, out-of-fold. Filled navy: correct. Coral outline: called tumor. "
        f"Tumor samples: {tp} of {tp + fn} identified."
    )


def plot_comparison(table: pd.DataFrame, metric: str) -> plt.Figure:  # type: ignore
    data = table.sort_values(metric, ascending=False)
    labels = data["model"] + ", " + data["modality"].str.replace("_", " ")
    colors = [ACCENT if m == "PyTorch_DualEncoder" else MUTED for m in data["model"]]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(data) + 1))
    sns.barplot(x=data[metric].to_numpy(), y=labels.to_numpy(), ax=ax)
    for bar, color in zip(ax.patches, colors):
        bar.set_color(color)
    ax.bar_label(ax.containers[0], labels=[f"{v:.3f}" for v in data[metric]], padding=4)  # type: ignore
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(f"{METRICS[metric]}, mean of 5 folds")
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def render_performance() -> None:
    summary = load_report("multimodal_pytorch_summary.json")
    table = load_report("tabular_benchmark_summary.csv")

    if summary is None:
        missing("multimodal_pytorch_summary.json", "train_multimodal.py")
    else:
        render_normals(summary)  # type: ignore
        row = {"modality": "Multiomic_LateFusion", "model": "PyTorch_DualEncoder"}
        row.update({c: summary[c] for c in TABLE_LABELS if c in summary and c != "model"})  # type: ignore
        table = (
            pd.DataFrame([row])
            if table is None
            else pd.concat([pd.DataFrame([row]), table], ignore_index=True)
        )

    if table is None:
        st.info("The model comparison is not available yet.")
        return

    theme.section("Model comparison", "Internal 5-fold patient-grouped cross-validation on TCGA-COAD.")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get)  # type: ignore
    fig = plot_comparison(table, metric)  # type: ignore
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Navy: PyTorch dual-encoder fusion. Grey: tabular models. Bars show the mean over 5 folds.")
    if metric == "mean_pr_auc":
        st.caption("About 94% of samples are tumors, so a random ranking already scores near 0.94.")

    with st.expander("All metrics"):
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                key: st.column_config.TextColumn(label)
                if key in ("model", "modality")
                else st.column_config.NumberColumn(label, format="%.4f")
                for key, label in TABLE_LABELS.items()
            },
        )
    folds = load_report("multimodal_pytorch_folds.csv")
    if folds is not None:
        with st.expander("PyTorch results by fold"):
            theme.show_table(folds)


# External validation

def render_external_validation() -> None:
    theme.section("External cohorts", "Models trained on TCGA-COAD only, evaluated without cohort-level retraining.")
    st.caption(
        "Zero-shot transfer from TCGA-COAD to 5 independent GEO cohorts (1,149 unseen samples)."
    )
    cohort_name = st.selectbox("Cohort", list(EXT_COHORTS))
    cfg = EXT_COHORTS[cohort_name]
    st.info(cfg["note"])

    df = load_report(cfg["csv"])
    if df is None:
        missing(cfg["csv"], cfg["script"])
    else:
        theme.show_table(df)

    if cfg["figures"]:
        show_figures(cfg["figures"], cfg["script"])


# Clinical stress test & audit

def render_stress_and_audit() -> None:
    theme.section("Clinical stage stress test")
    st.caption(
        "Early-stage (I–II) vs. Normal holds at 1.0000 ROC-AUC; "
        "Late (III–IV) vs. Early (I–II) drops to 0.7226."
    )
    stress_df = load_report("clinical_stress_test.csv")
    if stress_df is None:
        missing("clinical_stress_test.csv", "src/clinical_stress_test.py")
    else:
        theme.show_table(stress_df)
    show_figures(STRESS_FIGURES, "src/clinical_stress_test.py")

    theme.section("Patient-grouped cross-validation audit")
    st.caption(
        "297 samples across 281 unique patients (16 paired donors), "
        "0 patient overlap across all 5 folds."
    )
    show_figures(AUDIT_FIGURES, "src/scientific_audit.py")
    fold_df = load_report("fold_audit.csv")
    if fold_df is not None:
        with st.expander("Fold-by-fold audit table"):
            theme.show_table(fold_df)


# Patient explanation

def plot_patient(features: pd.DataFrame) -> plt.Figure:  # type: ignore
    data = features.assign(
        label=features["feature"] + " (" + features["modality"] + ")",
        direction=features["shap_value"].gt(0).map({True: "Tumor", False: "Normal"}),
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(
        data=data, x="shap_value", y="label", hue="direction",
        palette=DIRECTION_PALETTE, dodge=False, saturation=1, ax=ax,
    )
    ax.axvline(0, color=theme.CHARCOAL, linewidth=1)
    ax.set_xlabel("SHAP contribution to tumor log-odds")
    ax.set_ylabel("")
    ax.legend(title="Pushes toward", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def render_patient() -> None:
    theme.section(
        "Patient-level explanation",
        "Redacted examples. SHAP bars show how features moved this model's output, not why the tissue is diseased.",
    )
    examples = load_report("shap_patient_examples.json")
    if not examples:  # type: ignore
        missing("shap_patient_examples.json", SHAP_SCRIPT)
        return

    st.caption("Fold 1 validation samples, explained by XGBoost (not the PyTorch model).")
    redacted = {f"Redacted example {i + 1}": key for i, key in enumerate(examples)}
    label = choose("Sample", list(redacted))
    key = redacted[label]
    patient = examples[key]
    probability = patient["pred_tumor_prob"]
    predicted = int(probability >= 0.5)
    verdict = "matches" if predicted == patient["true_label"] else "does not match"

    st.subheader(f"Tumor probability {probability:.1%}")
    st.write(f"This {verdict} the tissue label: {CLASS_NAMES[patient['true_label']].lower()}.")

    features = pd.DataFrame(patient["top_features"])
    fig = plot_patient(features)
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("Feature values"):
        theme.show_table(features)


# Biomarkers and pathways

def render_biomarkers() -> None:
    st.caption("Ranked by XGBoost out-of-fold SHAP. Check how many folds selected each feature.")
    show_figures(SHAP_FIGURES, SHAP_SCRIPT)
    rankings = load_report("shap_biomarker_rankings.csv")
    if rankings is not None:
        with st.expander("Ranking table"):
            query = st.text_input("Find a gene or CpG", placeholder="Name or part of a name")
            if query:
                rows = rankings[rankings["feature"].str.contains(query, case=False, regex=False)]
            else:
                rows = rankings.head(25)  # type: ignore
            theme.show_table(rows)


def render_pathways() -> None:
    theme.section("Pathway enrichment")
    st.caption("Enrichment shows association between gene lists and pathways, not validation.")
    show_figures(PATHWAY_FIGURES, PATHWAY_SCRIPT)

    pathways = load_report("gseapy_pathways.csv")
    if pathways is not None:
        with st.expander("Pathway table"):
            sources = sorted(pathways["biomarker_source"].unique())
            source = st.selectbox("Gene list", ["All", *sources])
            only_significant = st.toggle("Only adjusted p below 0.05")
            if source != "All":
                pathways = pathways[pathways["biomarker_source"] == source]
            if only_significant:
                pathways = pathways[pathways["Adjusted P-value"] < 0.05]
            columns = [
                "Term", "Adjusted P-value", "Overlap", "gene_set_library",
                "biomarker_source", "Genes",
            ]
            theme.show_table(pathways[columns].head(25))

    mapping = load_report("cpg_to_gene_mapping.csv")
    if mapping is not None:
        with st.expander("CpG to gene mapping (GPL16304)"):
            theme.show_table(mapping)


METRIC_GLOSSARY = [
    ("ROC-AUC", "Probability that a random tumor sample is scored above a random normal one. 0.5 is chance."),
    ("PR-AUC", "Area under the precision-recall curve. Depends on class balance: about 94% of TCGA-COAD samples are tumors."),
    ("F1", "Harmonic mean of precision and recall for the tumor class at the fixed 0.5 cutoff."),
    ("Specificity", "Share of normal samples called normal. With 19 normals, one error moves it by 5.3 points."),
    ("Sensitivity at 95% specificity", "Share of tumors detected when the cutoff is set to keep 95% of normals correct."),
    ("Mean / pooled", "Mean averages the 5 fold scores. Pooled (out-of-fold) scores all held-out predictions together."),
]


def render_sidebar() -> None:
    with st.sidebar:
        theme.html(
            '<p class="ox-side-brand">OncoOmics XAI</p>'
            '<p class="ox-side-sub">Multiomic colorectal cancer research portal</p>'
        )
        theme.notice("Not a diagnostic tool. Do not use for medical decisions.", lead="Research prototype.")
        theme.html('<p class="ox-side-h">Evidence vocabulary</p>')
        theme.html(
            f'<p class="ox-side-row">{theme.badge("Evaluated", "evaluated")} retrospective, with stated limits</p>'
            f'<p class="ox-side-row">{theme.badge("Exploratory", "exploratory")} internal evaluation, confounding documented</p>'
            f'<p class="ox-side-row">{theme.badge("Unavailable", "unavailable")} blocked, deferred or absent</p>'
            f'<p class="ox-side-row">{theme.badge("Not run", "not-run")} check not executed</p>'
        )
        theme.html('<p class="ox-side-h">Scope</p>')
        st.caption(
            "This portal only displays saved results. It does not train models or make predictions."
        )


def main() -> None:
    st.set_page_config(
        page_title="OncoOmics XAI: TCGA-COAD", layout="wide", initial_sidebar_state="expanded"
    )
    theme.apply_plot_theme()
    theme.inject_theme()
    render_sidebar()

    theme.page_header(
        "OncoOmics XAI",
        "Colon tumor versus normal tissue from RNA expression and DNA methylation. "
        "TCGA-COAD: 278 tumor and 19 normal samples, 5-fold patient-grouped cross-validation.",
        eyebrow="Research portal",
    )
    theme.notice("Not a diagnostic tool; do not use it for medical decisions.")

    def render_model_evaluation() -> None:
        st.header("Model Evaluation")
        with st.expander("What the metrics mean"):
            theme.definitions(METRIC_GLOSSARY, ("Metric", "Meaning"))
        render_performance()
        render_external_validation()
        render_stress_and_audit()

    def render_explainability_and_liquid_biopsy() -> None:
        render_explainability()
        render_patient()
        render_pathways()
        render_liquid_biopsy_tab()
        render_cross_compartment_tab()

    pages = {
        "Overview": render_overview,
        "Dataset Explorer": render_dataset_explorer,
        "Model Evaluation": render_model_evaluation,
        "Biomarker Intelligence": render_biomarker_intelligence,
        "Explainability": render_explainability_and_liquid_biopsy,
        "Reproducibility": render_reproducibility,
        "About & Limitations": render_about,
    }

    for tab, render in zip(st.tabs(list(pages)), pages.values()):
        with tab:
            render()


if __name__ == "__main__":
    main()
