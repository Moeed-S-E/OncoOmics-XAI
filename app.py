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
    render_liquid_biopsy_page,
)
from oncoomics.portal.prediction_page import render_prediction_lab
from oncoomics.portal.pages import (
    disclaimer,
    render_about,
    render_biomarker_intelligence,
    render_dataset_explorer,
    render_explainability_notice,
    render_findings_summary,
    render_model_primer,
    render_overview,
    render_plasma_explanation_status,
    render_reliability_primer,
    render_reproducibility,
    render_shap_stability_table,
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
            "Per-sample z-scored across the genes shared with TCGA; RF achieved 0.9999 AUC "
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
            "Per-sample z-scored across the genes shared with TCGA; RF hit 0.9996 AUC with 100% specificity."
        ),
        "figures": {
            "Metrics": "external_validation_gse39582_metrics.png",
            "ROC & PR": "external_validation_gse39582_roc_pr.png",
            "Confusion matrices": "external_validation_gse39582_confusion_matrices.png",
        },
    },
}

# Display-only names for model and data labels. Values are unchanged.
MODEL_NAMES = {
    "PyTorch_DualEncoder": "Neural network (PyTorch dual encoder)",
    "RandomForest": "Random forest",
    "XGBoost": "XGBoost",
    "LightGBM": "LightGBM",
}
MODALITY_NAMES = {
    "Multiomic_LateFusion": "both data types, late fusion",
    "Multiomic_Fusion": "both data types",
    "RNA_only": "gene activity only",
    "Meth_only": "DNA methylation only",
}
TASK_NAMES = {
    "Adenoma_vs_Normal": "adenoma vs. normal",
    "CRC_vs_Normal": "cancer vs. normal",
    "Tumor_vs_AdjacentNormal": "stage II vs. adjacent normal",
    "Tumor_vs_Healthy": "stage II vs. healthy",
    "Tumor_vs_AllNormal": "stage II vs. all normal",
    "Early_Stage_I_II_vs_Normal": "stage I–II vs. normal",
    "All_Tumors_vs_Normal": "all tumors vs. normal",
    "Early_Stage_vs_Normal": "early stage vs. normal",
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
    theme.empty_state("This result is not available yet.")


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
    theme.section(
        f"{tn} of {tn + fp} normal samples identified correctly",
        "Each circle is one normal tissue sample that the model had not seen during training.",
    )
    marks = '<span class="hit"></span>' * tn + "<span></span>" * fp
    st.markdown(
        f'<div class="ox-normals" role="img" aria-label="{tn} correct, {fp} missed">{marks}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Neural-network model, scored only on samples it had not seen. Filled navy: correctly called normal. Coral outline with ×: wrongly called tumor. "
        f"Tumor samples: {tp} of {tp + fn} identified."
    )


def plot_comparison(table: pd.DataFrame, metric: str) -> plt.Figure:  # type: ignore
    data = table.sort_values(metric, ascending=False)
    labels = (
        data["model"].map(MODEL_NAMES).fillna(data["model"])
        + " · "
        + data["modality"].map(MODALITY_NAMES).fillna(data["modality"].str.replace("_", " "))
    )
    colors = [ACCENT if m == "PyTorch_DualEncoder" else MUTED for m in data["model"]]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(data) + 1))
    sns.barplot(x=data[metric].to_numpy(), y=labels.to_numpy(), ax=ax)
    for bar, color in zip(ax.patches, colors):
        bar.set_color(color)
    ax.bar_label(ax.containers[0], labels=[f"{v:.3f}" for v in data[metric]], padding=4, fontsize=8)  # type: ignore
    if metric in ("mean_roc_auc",):
        ax.axvline(0.5, color=theme.MUTED, linestyle="--", linewidth=1)
        ax.text(0.5, -0.7, " chance (0.5)", color=theme.MUTED, fontsize=8, va="bottom")
    ax.set_xlim(0, 1.1)
    ax.set_xlabel(f"{METRICS[metric]}, mean of 5 data splits (1.0 = perfect)")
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
        theme.empty_state("The model comparison is not available yet.")
        return

    theme.section("How well each model performed",
                  "Internal testing on TCGA-COAD across 5 patient-grouped data splits. Not external validation.")
    metric = st.selectbox("Measure", list(METRICS), format_func=METRICS.get)  # type: ignore
    theme.chart_heading(
        f"{METRICS[metric]} for each model and data type",
        "Each bar is a score from 0 to 1 (1 = tumor and normal always told apart; 0.5 = a coin flip), averaged over 5 rounds of testing on samples the model had not seen.",
    )
    fig = plot_comparison(table, metric)  # type: ignore
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Navy: neural network fusion model. Grey: tree-based models.")
    theme.what_why(
        "Every model, trained on gene activity, DNA methylation or both, scored on samples it did not see.",
        "Almost every bar is at or near the maximum. The test is too easy to tell the models apart.",
        "With only 19 normal samples, a near-perfect score here is expected and is not proof of real-world accuracy.",
    )
    if metric == "mean_pr_auc":
        st.caption("About 94% of samples are tumors, so a random ranking already scores near 0.94.")

    with st.expander("Technical details: all metrics"):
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
        with st.expander("Technical details: PyTorch results by fold"):
            theme.show_table(folds)


# External validation

def external_rows() -> pd.DataFrame:
    """Stack the saved per-cohort CSVs for display. No value is recomputed."""
    frames = []
    for cfg in EXT_COHORTS.values():
        df = load_report(cfg["csv"])
        if df is None:
            continue
        df = df.copy()
        task = df["task"].map(TASK_NAMES).fillna(df["task"]) if "task" in df else "cancer vs. normal"
        if "task" not in df and df["cohort"].iloc[0] == "GSE193535":
            task = "cancer vs. adjacent normal"
        df["label"] = df["cohort"] + " · " + task
        frames.append(df[["label", "model", "roc_auc", "specificity"]])
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def plot_external(rows: pd.DataFrame) -> plt.Figure:  # type: ignore
    order = rows.groupby("label")["roc_auc"].min().sort_values().index.tolist()
    markers = {"RandomForest": "o", "XGBoost": "s", "LightGBM": "D"}
    colors = {"RandomForest": theme.NAVY, "XGBoost": theme.CORAL, "LightGBM": theme.PERIWINKLE}
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(order) + 1.2))
    for i, label in enumerate(order):
        part = rows[rows["label"] == label]
        ax.hlines(i, part["roc_auc"].min(), part["roc_auc"].max(), color=theme.BASELINE, linewidth=2, zorder=1)
    for model, part in rows.groupby("model"):
        ax.scatter(part["roc_auc"], [order.index(l) for l in part["label"]], marker=markers.get(model, "o"), # type: ignore
                   color=colors.get(model, theme.MUTED), s=42, zorder=2, # type: ignore
                   label=MODEL_NAMES.get(model, model)) # type: ignore
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel("Ability to distinguish the two groups (ROC-AUC, 1.0 = perfect)")
    ax.set_xlim(max(0.0, rows["roc_auc"].min() - 0.03), 1.005)
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="x", color=theme.BORDER)
    fig.tight_layout()
    return fig


def render_external_validation() -> None:
    theme.section(
        "Testing on new groups of samples",
        "Models trained on TCGA-COAD only, then tested on 5 external GEO cohorts (1,149 samples) without retraining.",
    )
    rows = external_rows()
    if not rows.empty:
        theme.chart_heading(
            "Results on each external group, for all three models",
            "Each marker is one model. The grey line spans the worst to the best model on that group.",
        )
        fig = plot_external(rows)
        st.pyplot(fig)
        plt.close(fig)
        theme.what_why(
            "How well models trained only on TCGA separate tumor from normal in other hospitals' data.",
            "Most groups stay near 1.0. The hardest comparison is GSE193535, where normal tissue comes from "
            "next to each patient's tumor.",
            "Holding up on new data is stronger evidence than internal testing, but these are still "
            "retrospective tissue samples.",
        )
    theme.notice(
        "The model shown as best per cohort is chosen by external ROC-AUC, so those figures carry selection "
        "optimism. The decision threshold is fixed at 0.5 with no tuning. Intervals are sample-level, and "
        "participant-level independence from TCGA cannot be proven from identifiers.",
        lead="Read with caution.", kind="caution",
    )
    theme.section("Look at one group in detail")
    cohort_name = st.selectbox("Cohort", list(EXT_COHORTS))
    cfg = EXT_COHORTS[cohort_name]
    theme.notice(cfg["note"], lead="Cohort.", kind="info")

    df = load_report(cfg["csv"])
    if df is None:
        missing(cfg["csv"], cfg["script"])
    else:
        with st.expander("Technical details: results table"):
            theme.show_table(df)

    if cfg["figures"]:
        show_figures(cfg["figures"], cfg["script"])


# Clinical stress test & audit

def render_stress_and_audit() -> None:
    theme.section("Harder questions: cancer stage", "Clinical stage stress test: can the model tell early cancers from normal, and late cancers from early ones?")
    theme.what_why(
        "Two harder tests: early-stage tumors vs. normal, and late-stage vs. early-stage tumors.",
        "Early-stage tumors are still told apart from normal tissue (ROC-AUC 1.0000 of 1). Late vs. early drops to 0.7226.",
        "Detecting a tumor is not the same as judging how advanced it is.",
    )
    show_figures(STRESS_FIGURES, "src/clinical_stress_test.py")
    stress_df = load_report("clinical_stress_test.csv")
    if stress_df is None:
        missing("clinical_stress_test.csv", "src/clinical_stress_test.py")
    else:
        with st.expander("Technical details: stress test table"):
            theme.show_table(stress_df)

    theme.section("Patient-grouped cross-validation audit",
                  "Checks that no person's samples were used for both training and testing.")
    st.caption(
        "297 samples across 281 unique patients (16 paired donors), "
        "0 patient overlap across all 5 folds."
    )
    show_figures(AUDIT_FIGURES, "src/scientific_audit.py")
    fold_df = load_report("fold_audit.csv")
    if fold_df is not None:
        with st.expander("Technical details: fold-by-fold audit table"):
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
    ax.set_xlabel("Push on the tumor score (SHAP contribution, log-odds units)")
    ax.set_ylabel("")
    ax.legend(title="Pushes toward", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    return fig


def render_patient() -> None:
    theme.section(
        "One sample at a time",
        "Redacted examples. Bars show how each signal moved this model's output, not why the tissue is diseased.",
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
    theme.chart_heading("Signals that moved this sample's tumor score",
                        "Navy bars push toward tumor, coral bars toward normal.")
    fig = plot_patient(features)
    st.pyplot(fig)
    plt.close(fig)
    theme.what_why(
        "The signals with the largest effect on the model's output for this one sample.",
        "The output is the sum of these pushes. Longer bars had more effect.",
        "It shows why the model scored this sample as it did. It does not show what is biologically wrong.",
    )

    with st.expander("Technical details: feature values"):
        theme.show_table(features)


# Biomarkers and pathways

def render_biomarkers() -> None:
    with st.expander("Technical details: original SHAP figures (top 20, by fold, stability)"):
        show_figures(SHAP_FIGURES, SHAP_SCRIPT)
        st.caption("Saved by the analysis pipeline. The chart above redraws the top 20 from the same ranking table.")


def render_pathways() -> None:
    theme.what_why(
        "Biological processes that appear more often than expected among the genes the models selected.",
        "In tissue, 3 processes passed the significance bar, led by neuroactive ligand-receptor interaction.",
        "It points to where to look next. It is an association with a gene list, not a mechanism or validation.",
    )
    theme.chart_heading("Biological processes associated with the selected genes",
                        "Pathways are known groups of genes that work together (pathway enrichment: GSEApy with KEGG 2021 and GO Biological Process 2023). Adjusted p below 0.05 means the overlap is unlikely to be chance.")
    show_figures(PATHWAY_FIGURES, PATHWAY_SCRIPT)

    pathways = load_report("gseapy_pathways.csv")
    if pathways is not None:
        with st.expander("Technical details: pathway table"):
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
        with st.expander("Technical details: CpG to gene mapping (GPL16304)"):
            theme.show_table(mapping)


METRIC_GLOSSARY = [
    ("ROC-AUC", "Probability that a random tumor sample is scored above a random normal one. 0.5 is chance."),
    ("PR-AUC", "Area under the precision-recall curve. Depends on class balance: about 94% of TCGA-COAD samples are tumors."),
    ("F1", "Harmonic mean of precision and recall for the tumor class at the fixed 0.5 cutoff."),
    ("Specificity", "Share of normal samples called normal. With 19 normals, one error moves it by 5.3 points."),
    ("Sensitivity at 95% specificity", "Share of tumors detected when the cutoff is set to keep 95% of normals correct."),
    ("Mean / pooled", "Mean: the average of the 5 test rounds. Pooled (out-of-fold): all test predictions scored together as one set."),
]


def render_sidebar() -> None:
    with st.sidebar:
        theme.html(
            '<p class="ox-side-brand">OncoOmics XAI</p>'
            '<p class="ox-side-sub">Colorectal cancer research portal. New here? Read the pages in order.</p>'
        )
        theme.html(
            f'<p class="ox-side-row">{theme.badge("Research prototype", "exploratory")} '
            f'{theme.badge("Not diagnostic", "critical")}</p>'
        )
        theme.html('<p class="ox-side-h">Evidence labels</p>')
        theme.evidence_legend()
        st.caption("Nothing is trained here. Results are saved reports, and the Prediction Lab runs saved research models on uploaded CSV data.")


def main() -> None:
    st.set_page_config(
        page_title="OncoOmics XAI", layout="wide", initial_sidebar_state="auto"
    )
    theme.apply_plot_theme()
    theme.inject_theme()

    def tissue_engine() -> None:
        theme.research_flow([
            ("Samples", "Tissue samples", "Tumor and normal colon tissue from TCGA-COAD."),
            ("Measurements", "Gene activity and DNA tags", "RNA expression and 450K DNA methylation."),
            ("Analysis", "Train and test models", "Tested on data splits and new cohorts they never saw."),
            ("Result", "Biological patterns", "Signals that separate tumor from normal."),
        ])
        internal, external, stress = st.tabs(
            ["Inside TCGA", "New groups", "Harder questions"]
        )
        with internal:
            with st.expander("New to these scores? Plain-language guide to the measures", expanded=True):
                theme.definitions(METRIC_GLOSSARY, ("Measure", "Meaning"))
            render_performance()
        with external:
            render_external_validation()
        with stress:
            render_stress_and_audit()

    def findings() -> None:
        summary, ranking, pathways, integration = st.tabs(
            ["Findings", "Candidates", "Processes", "Tissue vs. blood"]
        )
        with summary:
            render_findings_summary()
        with ranking:
            render_biomarker_intelligence()
        with pathways:
            render_pathways()
        with integration:
            render_cross_compartment_tab()

    def explainability() -> None:
        render_explainability_notice()
        global_tab, patient_tab, plasma_tab = st.tabs(
            ["What the model relied on", "One sample at a time", "Blood model"]
        )
        with global_tab:
            render_model_primer()
            render_shap_stability_table()
            render_biomarkers()
        with patient_tab:
            render_patient()
        with plasma_tab:
            render_plasma_explanation_status()

    def reliability() -> None:
        render_reliability_primer()
        render_reproducibility()

    spec = [
        ("Start Here", "", None, render_overview),
        ("Explore the Data", "datasets",
         "Which groups of samples the research uses, what was measured, and the limits of each.",
         render_dataset_explorer),
        ("Tissue Research", "tissue",
         "How gene activity and chemical tags on DNA separate tumor from normal tissue, tested internally and on new groups.",
         tissue_engine),
        ("Blood-Based Research", "liquid-biopsy",
         "Whether signals in blood plasma can tell colorectal cancer apart, and why current results are exploratory.",
         render_liquid_biopsy_page),
        ("What Have We Discovered?", "findings",
         "Each finding in plain words, with its data, evidence strength and what not to conclude.", findings),
        ("Understanding the AI", "explainability",
         "What the models learn and which biological signals influenced their output.", explainability),
        ("Prediction Lab", "prediction-lab",
         "Run saved research models on uploaded CSV data and see why they produced their output.",
         render_prediction_lab),
        ("How Reliable Are the Results?", "reliability",
         "How the results were tested, what could bias them, and what remains unverified.", reliability),
        ("About & Limitations", "about",
         "Scope, intended use, limitations and a plain-language glossary.", render_about),
    ]
    pages: list = []

    def make(index: int, title: str, lede: str | None, body):
        def run() -> None:
            if lede is not None:
                theme.page_header(title, lede, eyebrow=f"OncoOmics XAI · {index} of {len(spec) - 1}")
                if title != "About & Limitations":
                    disclaimer()
            body()
            if index + 1 < len(pages):
                theme.divider()
                st.page_link(pages[index + 1], label=f"Next: {spec[index + 1][0]} →")
        run.__name__ = f"page_{spec[index][1].replace('-', '_') or 'start'}"
        return run

    for index, (title, path, lede, body) in enumerate(spec):
        pages.append(st.Page(make(index, title, lede, body), title=title, url_path=path, default=index == 0))

    navigation = st.navigation(pages, position="sidebar")
    render_sidebar()
    navigation.run()


if __name__ == "__main__":
    main()
