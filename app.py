import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

REPORTS_DIR = Path("reports")
CLASS_NAMES = {1: "Primary tumor", 0: "Solid tissue normal"}
ACCENT, MUTED = "#0062ce", "#aeaeb2"
DIRECTION_PALETTE = {"Tumor": "#D55E00", "Normal": "#0072B2"}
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

CSS = """
<style>
.block-container {max-width: 1100px; padding-top: 3rem;}
h1 {font-size: 2.125rem; letter-spacing: -0.02em;}
.normals {display: flex; flex-wrap: wrap; gap: 8px; margin: 0.5rem 0;}
.normals span {width: 22px; height: 22px; border-radius: 50%;
               border: 2px solid #0062ce; box-sizing: border-box;}
.normals span.hit {background: #0062ce;}
</style>
"""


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
    st.info(f"`{filename}` isn’t in `{REPORTS_DIR}/` yet. Run `python {script}` to create it.")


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
        f'<div class="normals" role="img" aria-label="{tn} correct, {fp} missed">{marks}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"PyTorch fusion model, out-of-fold. Filled: correct. Outline: called tumor. "
        f"Tumor samples: {tp} of {tp + fn} identified."
    )


def plot_comparison(table: pd.DataFrame, metric: str) -> plt.Figure: # type: ignore
    data = table.sort_values(metric, ascending=False)
    labels = data["model"] + ", " + data["modality"].str.replace("_", " ")
    colors = [ACCENT if m == "PyTorch_DualEncoder" else MUTED for m in data["model"]]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(data) + 1))
    sns.barplot(x=data[metric].to_numpy(), y=labels.to_numpy(), ax=ax)
    for bar, color in zip(ax.patches, colors):
        bar.set_color(color)
    ax.bar_label(ax.containers[0], labels=[f"{v:.3f}" for v in data[metric]], padding=4) # type: ignore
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
        render_normals(summary) # type: ignore
        row = {"modality": "Multiomic_LateFusion", "model": "PyTorch_DualEncoder"}
        row.update({c: summary[c] for c in TABLE_LABELS if c in summary and c != "model"}) # type: ignore
        table = pd.DataFrame([row]) if table is None else pd.concat(
            [pd.DataFrame([row]), table], ignore_index=True
        )

    if table is None:
        st.info("Add `tabular_benchmark_summary.csv` to compare models.")
        return

    st.subheader("Model comparison")
    metric = st.selectbox("Metric", list(METRICS), format_func=METRICS.get) # type: ignore
    fig = plot_comparison(table, metric) # type: ignore
    st.pyplot(fig)
    plt.close(fig)
    if metric == "mean_pr_auc":
        st.caption("About 94% of samples are tumors, so a random ranking already scores near 0.94.")

    with st.expander("All metrics"):
        st.dataframe(
            table,
            hide_index=True,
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
            st.dataframe(folds, hide_index=True)


# Patient explanation

def plot_patient(features: pd.DataFrame) -> plt.Figure: # type: ignore
    data = features.assign(
        label=features["feature"] + " (" + features["modality"] + ")",
        direction=features["shap_value"].gt(0).map({True: "Tumor", False: "Normal"}),
    )
    fig, ax = plt.subplots(figsize=(9, 5.5))
    sns.barplot(
        data=data, x="shap_value", y="label", hue="direction",
        palette=DIRECTION_PALETTE, dodge=False, saturation=1, ax=ax,
    )
    ax.axvline(0, color="#1c1c1e", linewidth=1)
    ax.set_xlabel("SHAP contribution to tumor log-odds")
    ax.set_ylabel("")
    ax.legend(title="Pushes toward", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def render_patient() -> None:
    examples = load_report("shap_patient_examples.json")
    if not examples: # type: ignore
        missing("shap_patient_examples.json", SHAP_SCRIPT)
        return

    st.caption("Fold 1 validation samples, explained by XGBoost (not the PyTorch model).")
    key = choose(
        "Sample",
        list(examples),
        format_func=lambda k: f"{CLASS_NAMES[examples[k]['true_label']]}: {examples[k]['sampleID']}",
    )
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
        st.dataframe(features, hide_index=True)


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
                rows = rankings.head(25) # type: ignore
            st.dataframe(rows, hide_index=True)


def render_pathways() -> None:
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
            columns = ["Term", "Adjusted P-value", "Overlap", "gene_set_library",
                       "biomarker_source", "Genes"]
            st.dataframe(pathways[columns].head(25), hide_index=True)

    mapping = load_report("cpg_to_gene_mapping.csv")
    if mapping is not None:
        with st.expander("CpG to gene mapping (GPL16304)"):
            st.dataframe(mapping, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="OncoOmics XAI: TCGA-COAD", layout="centered")
    sns.set_theme(style="ticks")
    st.markdown(CSS, unsafe_allow_html=True)

    st.title("OncoOmics XAI")
    st.write(
        "Colon tumor versus normal tissue from RNA expression and DNA methylation. "
        "TCGA-COAD: 278 tumor and 19 normal samples, 5-fold patient-grouped cross-validation."
    )
    st.warning("Research prototype. Not a diagnostic tool; do not use it for medical decisions.")

    pages = {
        "Performance": render_performance,
        "Sample explanation": render_patient,
        "Biomarkers": render_biomarkers,
        "Pathways": render_pathways,
    }
    for tab, render in zip(st.tabs(list(pages)), pages.values()):
        with tab:
            render()


if __name__ == "__main__":
    main()
