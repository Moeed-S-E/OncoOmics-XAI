"""Prediction Lab: run saved research models on existing samples or uploaded CSV files.

The page only calls the prediction services (`oncoomics.prediction`). It trains nothing,
fills in no missing values and invents no data. Every result carries the research
disclaimer. Cross-checks of eligibility are repeated by the services, so the UI is not the
only guard.
"""

from __future__ import annotations

import inspect
from html import escape
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from oncoomics.portal import theme
from oncoomics.portal.privacy import redact_text
from oncoomics.portal.components import prediction_explanation, prediction_result, prediction_upload
from oncoomics.prediction.schemas import DISCLAIMER, BatchResult, Eligibility, ModelEntry

INTRO_TITLE = "Explore Research Predictions"
INTRO_TEXT = (
    "Investigate how trained machine-learning models interpret biological data and "
    "distinguish research groups. Choose a model, give it a sample, and see its score and why."
)
RESEARCH_LEAD = "Research tool, not a diagnostic one."
MODE_SAMPLE, MODE_UPLOAD = "Existing research sample", "Upload CSV"
RUN_LABEL = "Run research prediction"
PREVIEW_ACK_LABEL = (
    "I understand this is an unvalidated research preview and its output must not be relied on."
)
UNAVAILABLE_STATES = {
    Eligibility.BLOCKED.value,
    Eligibility.UNAVAILABLE.value,
    Eligibility.REQUIRES_RETRAINING.value,
}
RUNNABLE_STATES = {Eligibility.READY.value, Eligibility.REQUIRES_VALIDATION.value}
REGISTRY_GROUPS = [
    ("Ready", {Eligibility.READY.value}),
    ("Available for research preview (requires validation)", {Eligibility.REQUIRES_VALIDATION.value}),
    ("Needs retraining", {Eligibility.REQUIRES_RETRAINING.value}),
    ("Blocked", {Eligibility.BLOCKED.value}),
    ("Unavailable", {Eligibility.UNAVAILABLE.value}),
]


# Service access ------------------------------------------------------------

def _call(function: Callable, *args: Any, **kwargs: Any) -> Any:
    """Call a service function, passing only the keyword arguments it declares."""
    accepted = inspect.signature(function).parameters
    return function(*args, **{k: v for k, v in kwargs.items() if k in accepted})


@st.cache_resource(show_spinner="Loading model")
def cached_pipeline(_entry: ModelEntry, model_id: str, artifact_sha256: str, models_dir: str, preview: bool):
    """Load and integrity-check a pipeline once per artifact. Returns (pipeline, features)."""
    from oncoomics.prediction import model_loader

    return _call(
        model_loader.load_pipeline, _entry, models_dir or None, allow_research_preview=preview
    )


def load_model(entry: ModelEntry, models_dir: str | None, preview: bool):
    return cached_pipeline(
        entry, entry.model_id, str(entry.artifact.get("sha256")), str(models_dir or ""), preview
    )


@st.cache_data(show_spinner=False)
def cached_samples(_entry: ModelEntry, model_id: str, artifact_sha256: str) -> pd.DataFrame:
    from oncoomics.prediction import sample_sources

    return sample_sources.list_samples(_entry)


def _registry(models_dir: str | None) -> tuple[dict[str, ModelEntry], dict[str, list[str]]]:
    from oncoomics.prediction import registry

    return registry.load_registry_with_errors(models_dir)


def _preview_flag(entry: ModelEntry) -> bool:
    return entry.eligibility == Eligibility.REQUIRES_VALIDATION.value


def _predict(entry: ModelEntry, frame: pd.DataFrame, source: str, models_dir: str | None,
             id_column: str | None = None) -> BatchResult:
    from oncoomics.prediction import inference

    return _call(
        inference.predict_frame, entry, frame, source=source, sample_id_col=id_column,
        allow_research_preview=_preview_flag(entry),
        models_dir=Path(models_dir) if models_dir else None,
    )


def _explain(entry: ModelEntry, row: pd.DataFrame, models_dir: str | None):
    from oncoomics.prediction import explanation

    pipeline, features = load_model(entry, models_dir, _preview_flag(entry))
    return _call(explanation.explain_sample, entry, row, top_k=15, pipeline=pipeline, features=features)


def runnable_models(entries: dict[str, ModelEntry], models_dir: str | None) -> list[ModelEntry]:
    """Models that may run on this page: ``ready`` or research preview, with a saved pipeline on disk.

    Blocked, unavailable and needs-retraining models are never offered. The loader still verifies
    checksums and eligibility when a prediction is run.
    """
    from oncoomics.prediction import registry

    out = []
    for entry in entries.values():
        if entry.eligibility not in RUNNABLE_STATES:
            continue
        pipeline_file = entry.artifact.get("pipeline_file")
        if pipeline_file and (registry.model_dir(entry, models_dir) / pipeline_file).is_file():
            out.append(entry)
    # Order: ready first, then models with a recorded external evaluation, then the rest. This is
    # the evidence already in each entry; it changes no status.
    return sorted(out, key=lambda e: (e.eligibility != Eligibility.READY.value,
                                      (e.validation or {}).get("external_validation") != "performed", e.name))


# Layout --------------------------------------------------------------------

def _page_css() -> None:
    theme.html(
        f"""<style>
[data-testid="stMainBlockContainer"] {{ max-width: 1440px; padding-left: 2.5rem; padding-right: 2.5rem; }}
@media (max-width: 900px) {{ [data-testid="stMainBlockContainer"] {{ padding-left: 1rem; padding-right: 1rem; }} }}
.ox-step {{ display: flex; align-items: center; gap: 0.6rem; margin: 0.2rem 0 0.5rem; }}
.ox-step .n {{ flex: 0 0 auto; width: 1.7rem; height: 1.7rem; border-radius: 50%; background: {theme.NAVY};
  color: {theme.WHITE}; font-weight: 700; font-size: 0.9rem; display: flex; align-items: center; justify-content: center; }}
.ox-step .t {{ font-weight: 700; font-size: 1.05rem; color: {theme.NAVY}; }}
.ox-step .d {{ font-size: 0.86rem; color: {theme.MUTED_TEXT}; }}
.ox-lab-lede {{ font-size: 1.02rem; color: {theme.CHARCOAL}; margin: 0.2rem 0 0.8rem; max-width: 72rem; }}
</style>"""
    )


def step(number: int, title: str, detail: str = "") -> None:
    extra = f'<span class="d">{escape(detail)}</span>' if detail else ""
    theme.html(f'<div class="ox-step"><span class="n">{number}</span><span class="t">{escape(title)}</span>{extra}</div>')


def render_intro() -> None:
    """One line of orientation. The page header above already carries the platform disclaimer, and the
    full research-output disclaimer is shown on every result and at the end of the page."""
    theme.html(f'<p class="ox-lab-lede"><b>{escape(INTRO_TITLE)}.</b> {escape(INTRO_TEXT)} '
               f'<b>{escape(RESEARCH_LEAD)}</b></p>')


def input_requirements(entry: ModelEntry, features: list[str]) -> str:
    schema = entry.feature_schema or {}
    example = ", ".join(features[:5]) + (", …" if len(features) > 5 else "")
    return (
        f"This model needs **{len(features):,} numeric columns** "
        f"({schema.get('feature_type', 'features')}, {schema.get('value_scale', 'scale not recorded')}), "
        f"matched by exact column name, for example `{example}`. An optional sample ID column is allowed. "
        "Missing columns block the prediction; extra columns are listed and not used; missing values are not "
        "filled in by this page."
    )


def render_model_choice(models: list[ModelEntry]) -> ModelEntry:
    labels = {f"{e.name} ({e.model_id})": e for e in models}
    entry = labels[st.selectbox("Model", list(labels), key="prediction_lab_model",
                                help="Only models with a saved, runnable pipeline are listed.")]
    theme.html(f"{prediction_result.eligibility_badge(entry)} {theme.badge(entry.engine.replace('_', ' '), 'neutral')} "
               f"{theme.badge('v' + entry.model_version, 'neutral')}")
    st.caption(f"{prediction_result.plain_summary(entry)} Predicts {entry.target}.")
    return entry


def sample_availability(entry: ModelEntry):
    """Availability of existing-sample mode. Never raises: any failure means 'unavailable' with the reason."""
    from oncoomics.prediction import sample_sources

    try:
        return sample_sources.check_availability(entry, verify_remote=True)
    except Exception as error:   # a broken source definition must not take the page down
        return sample_sources.SampleAvailability(sample_sources.UNAVAILABLE,
                                                 f"The sample sources could not be checked: {error}")


def render_input_choice(entry: ModelEntry) -> str:
    """Input method. CSV upload is always offered; the existing-sample option is disabled, with the
    reason shown, when its data cannot be reached (it is never replaced by other data)."""
    from oncoomics.prediction import sample_sources

    key = f"mode_{entry.model_id}"
    if not entry.sample_sources:
        st.radio("Input method", [MODE_UPLOAD], horizontal=True, key=key)
        st.caption("No repository samples are configured for this model, so it takes uploaded CSV files only.")
        return MODE_UPLOAD
    availability = sample_availability(entry)
    if availability.status == sample_sources.UNAVAILABLE:
        st.session_state[key] = MODE_UPLOAD
        st.radio("Input method", [MODE_SAMPLE, MODE_UPLOAD], horizontal=True, key=key, disabled=True,
                 format_func=lambda m: f"{m} (unavailable)" if m == MODE_SAMPLE else m)
        st.warning("**Existing research samples are unavailable here.** " + availability.reason +
                   " CSV upload still works.")
        return MODE_UPLOAD
    return st.radio("Input method", [MODE_SAMPLE, MODE_UPLOAD], horizontal=True, key=key)


def render_run_control(entry: ModelEntry, ready_input: bool, key: str) -> bool:
    """Acknowledgement for previews, then the primary action. Returns True when clicked."""
    acknowledged = True
    if _preview_flag(entry):
        st.warning(prediction_result.PREVIEW_WARNING)
    ack_col, run_col = st.columns([3, 1], vertical_alignment="center")
    if _preview_flag(entry):
        with ack_col:
            acknowledged = st.checkbox(PREVIEW_ACK_LABEL, key=f"ack_{entry.model_id}")
    disabled = not (acknowledged and ready_input)
    with run_col:
        clicked = st.button(RUN_LABEL, key=key, type="primary", disabled=disabled, width="stretch")
    if not acknowledged:
        st.caption("Tick the acknowledgement above to enable the run button.")
    elif not ready_input:
        st.caption("Provide an input that passes the check to enable the run button.")
    return clicked and not disabled


# Existing sample -------------------------------------------------------------

def render_sample_picker(entry: ModelEntry) -> tuple[str, str, Any] | None:
    """Dataset and pseudonymised sample selectors. Returns (dataset, sample_id, row) or None."""
    from oncoomics.prediction import sample_sources

    availability = sample_availability(entry)
    if availability.status == sample_sources.DOWNLOADABLE:
        size = f" (about {availability.download_bytes / 1e6:.0f} MB)" if availability.download_bytes else ""
        st.info(availability.reason + size + " Nothing is downloaded until you press the button.")
        if not st.button("Download sample data", key=f"fetch_{entry.model_id}"):
            return None
        try:
            with st.spinner("Downloading and verifying sample data"):
                sample_sources.fetch_missing(entry)
            cached_samples.clear()
        except Exception as error:
            from oncoomics.data import remote

            remote.clear_probe_cache()      # the next run re-checks the release instead of trusting an old answer
            st.error(f"Sample data could not be downloaded: {error}. Use CSV upload instead.")
            return None
    elif availability.status == sample_sources.UNAVAILABLE:
        st.warning(availability.reason)
        return None
    try:
        samples = cached_samples(entry, entry.model_id, str(entry.artifact.get("sha256")))
    except FileNotFoundError as error:
        st.warning(f"The sample data for this model is not available: {error}. Use CSV upload instead.")
        return None
    except Exception as error:
        st.error(f"Existing samples could not be listed for this model: {error}")
        return None
    if availability.missing_datasets:
        st.caption("Not available in this deployment, so not listed: " + ", ".join(availability.missing_datasets) + ".")
    if samples.empty:
        st.info("This model has no existing research samples available here. Use CSV upload instead.")
        return None
    datasets = sorted(samples["dataset"].dropna().astype(str).unique())
    dataset = st.selectbox("Dataset", datasets, key=f"dataset_{entry.model_id}")
    pool = samples[samples["dataset"].astype(str) == dataset]
    sample_id = st.selectbox(
        "Sample ID", pool["sample_id"].tolist(), key=f"sample_{entry.model_id}_{dataset}",
        format_func=redact_text, help="Repository sample identifiers are shown as stable pseudonyms.",
    )
    return dataset, sample_id, pool[pool["sample_id"] == sample_id].iloc[0]


def render_sample_input(entry: ModelEntry, models_dir: str | None, picked: tuple[str, str, Any] | None) -> None:
    if picked is None:
        return
    dataset, sample_id, row_info = picked
    membership = row_info["in_training_data"]
    label = row_info["label"] if pd.notna(row_info["label"]) else "not recorded"
    if pd.isna(membership):
        st.warning("Training membership could not be confirmed for this sample, so treat the result as "
                   "possibly in-sample, not an independent test.")
    elif bool(membership):
        st.warning("This sample was part of training data; not an independent test.")
    else:
        st.info("This sample was not in the training data recorded for this model.")
    st.caption(f"Recorded research label: {label}. Shown for context only; the model sees feature values, never labels.")

    step(4, "Run", "The input is checked against the model's feature list before scoring.")
    state_key = f"single_{entry.model_id}"
    if render_run_control(entry, True, f"run_sample_{entry.model_id}"):
        from oncoomics.prediction import sample_sources

        try:
            _, features = load_model(entry, models_dir, _preview_flag(entry))
            with st.spinner("Scoring sample"):
                frame = _call(sample_sources.load_sample_frame, entry, [sample_id], dataset=dataset, features=features)
                batch = _predict(entry, frame, "existing_sample", models_dir)
                explanation = None
                if entry.explanation.get("supported") and batch.n_succeeded:
                    explanation = _explain(entry, frame.iloc[[0]], models_dir)
            st.session_state[state_key] = (batch, explanation, sample_id, dataset)
        except Exception as error:
            st.session_state.pop(state_key, None)
            st.error(f"Prediction could not be generated: {error}")

    saved = st.session_state.get(state_key)
    if saved and saved[2] == sample_id and saved[3] == dataset:
        batch, explanation, _, _ = saved
        render_single_result(entry, batch, explanation, redact_text(sample_id), id_formatter=redact_text)


# Upload ----------------------------------------------------------------------

def render_upload_input(entry: ModelEntry, models_dir: str | None) -> None:
    try:
        _, features = load_model(entry, models_dir, _preview_flag(entry))
    except Exception as error:
        st.error(f"The model could not be loaded: {error}")
        return
    st.markdown(input_requirements(entry, features))
    left, right = st.columns([3, 1])
    with left:
        uploaded = st.file_uploader("CSV file", type=["csv"], key=f"upload_{entry.model_id}")
    with right:
        st.download_button(
            "Download column template", prediction_upload.header_template(features),
            file_name=f"{entry.model_id}_template.csv", mime="text/csv", key=f"template_{entry.model_id}",
            help="A header row only: the exact column names and order the model expects. It holds no data.",
        )
    frame = prediction_upload.read_upload(uploaded)
    report = aligned = None
    id_column = None
    if frame is not None:
        id_column = prediction_upload.choose_id_column(frame, f"idcol_{entry.model_id}")
        from oncoomics.prediction import validation

        aligned, report = validation.validate_frame(frame, features, id_column)
        prediction_upload.render_validation_report(report)

    step(4, "Run", "Every row is scored separately; rejected rows are listed with the reason.")
    state_key = f"batch_{entry.model_id}"
    if render_run_control(entry, bool(report and report.ok), f"run_upload_{entry.model_id}"):
        try:
            with st.spinner("Scoring uploaded samples"):
                batch = _predict(entry, frame, "upload", models_dir, id_column)
            st.session_state[state_key] = (batch, aligned, uploaded.file_id if hasattr(uploaded, "file_id") else None)
        except Exception as error:
            st.session_state.pop(state_key, None)
            st.error(f"Prediction could not be generated: {error}")
    saved = st.session_state.get(state_key)
    if saved and frame is not None:
        render_batch(entry, saved[0], saved[1], state_key, models_dir)


# Results ---------------------------------------------------------------------

def _downloads(entry: ModelEntry, batch: BatchResult, explanation, sample_label: str, key: str,
               id_formatter: Callable[[str], str] | None) -> None:
    from oncoomics.prediction import batch as batch_io
    from oncoomics.prediction.explanation import explanation_to_csv

    left, right, _ = st.columns([1, 1, 2])
    left.download_button(
        "Download results (CSV)", batch_io.results_to_csv(batch, id_formatter),
        file_name=f"prediction_{entry.model_id}_{sample_label}.csv", mime="text/csv", key=f"dl_{key}",
        help="Begins with the research disclaimer; includes provenance, never feature values.",
    )
    if explanation is not None and explanation.supported and explanation.features:
        right.download_button(
            "Download explanation (CSV)", explanation_to_csv(explanation, entry, sample_label),
            file_name=f"explanation_{entry.model_id}_{sample_label}.csv", mime="text/csv", key=f"dlx_{key}",
            help="Begins with the research disclaimer and provenance. Feature values are not included.",
        )


def render_explanation_block(entry: ModelEntry, explanation) -> None:
    theme.section("Why the model gave this score", "Feature contributions to this single output.")
    if not entry.explanation.get("supported"):
        st.info("Explanations are not supported for this model. "
                + (entry.explanation.get("note") or "No reason was recorded."))
    elif explanation is None:
        st.info("No explanation was produced for this sample.")
    else:
        prediction_explanation.render_explanation(explanation, entry)


def render_limitations(entry: ModelEntry) -> None:
    with st.expander("Scientific limitations of this model"):
        prediction_result.render_limitation_list(entry)


def render_single_result(entry: ModelEntry, batch: BatchResult, explanation, sample_label: str,
                         id_formatter: Callable[[str], str] | None = None) -> None:
    theme.section("Result", f"{entry.name}, version {entry.model_version}.")
    result = batch.results[0]
    prediction_result.render_prediction(result, entry, batch.validation)
    if result.status == "ok":
        render_explanation_block(entry, explanation)
        render_limitations(entry)
    _downloads(entry, batch, explanation, sample_label, f"single_{entry.model_id}", id_formatter)


def render_batch(entry: ModelEntry, batch: BatchResult, aligned: pd.DataFrame, key: str, models_dir: str | None) -> None:
    from oncoomics.prediction import batch as batch_io

    theme.section("Results", f"{entry.name}, version {entry.model_version}. One row per submitted sample.")
    prediction_result.render_disclaimer()
    submitted, succeeded, rejected = st.columns(3)
    submitted.metric("Submitted", batch.n_submitted)
    succeeded.metric("Succeeded", batch.n_succeeded)
    rejected.metric("Rejected", batch.n_rejected)

    table = batch_io.results_to_frame(batch)
    failed = table[table["status"] != "ok"]
    if not failed.empty:
        theme.chart_heading("Rejected rows")
        theme.show_table(failed[["sample_id", "error"]], {"sample_id": "Sample", "error": "Reason"})
    done = table[table["status"] == "ok"].copy()
    if not done.empty:
        notes = done["class_note"].dropna().unique()
        if len(notes):
            st.info(" ".join(notes))
        if entry.score_type != "probability_calibrated":
            st.caption("Scores are model scores, not calibrated probabilities and not a chance of having cancer.")
        done["classification"] = done["predicted_label"].fillna("withheld")
        theme.show_table(
            done[["sample_id", "score", "classification", "in_training_data", "prediction_id"]],
            {"sample_id": "Sample", "score": prediction_result.score_label(entry),
             "classification": "Classification", "in_training_data": "In training data",
             "prediction_id": "Prediction ID"},
        )
    st.download_button(
        "Download results (CSV)", batch_io.results_to_csv(batch),
        file_name=f"predictions_{entry.model_id}.csv", mime="text/csv", key=f"dl_{key}",
        help="Begins with the research disclaimer; includes provenance, never feature values.",
    )
    if done.empty:
        return
    picked = st.selectbox("Explain one sample", done["sample_id"].tolist(), key=f"explain_pick_{key}")
    if picked not in aligned.index or not entry.explanation.get("supported"):
        render_explanation_block(entry, None)
        return
    cache = st.session_state.setdefault(f"explanations_{key}", {})
    if picked not in cache:
        try:
            cache[picked] = _explain(entry, aligned.loc[[picked]], models_dir)
        except Exception as error:
            st.error(f"The explanation could not be produced: {error}")
            return
    render_explanation_block(entry, cache[picked])
    render_limitations(entry)
    from oncoomics.prediction.explanation import explanation_to_csv

    exp = cache[picked]
    if exp.supported and exp.features:
        st.download_button(
            "Download explanation (CSV)", explanation_to_csv(exp, entry, str(picked)),
            file_name=f"explanation_{entry.model_id}_{picked}.csv", mime="text/csv", key=f"dlx_{key}_{picked}",
            help="Begins with the research disclaimer and provenance. Feature values are not included.",
        )


# Registry ----------------------------------------------------------------------

def render_registry(entries: dict[str, ModelEntry], errors: dict[str, list[str]], runnable_ids: set[str]) -> None:
    theme.section("All registered models",
                  "Every model in the registry, grouped by what it may be used for. Open a model for details.")
    for title, states in REGISTRY_GROUPS:
        group = [e for e in entries.values() if e.eligibility in states]
        if not group:
            continue
        theme.chart_heading(f"{title} ({len(group)})")
        for entry in group:
            label, _ = prediction_result.ELIGIBILITY_BADGE.get(entry.eligibility, (entry.eligibility, ""))
            runnable = " · can be run above" if entry.model_id in runnable_ids else ""
            with st.expander(f"{entry.name} · {label}{runnable}"):
                prediction_result.render_model_card(entry)
                if entry.eligibility in UNAVAILABLE_STATES:
                    st.error(f"Predictions are not available for this model. {entry.eligibility_reason}")
    if errors:
        with st.expander(f"{len(errors)} registry entr{'y' if len(errors) == 1 else 'ies'} could not be used"):
            for path, problems in errors.items():
                st.markdown(f"`{Path(path).parent.name}`: " + "; ".join(problems))


def render_empty_state(models_dir: str | None, errors: dict[str, list[str]]) -> None:
    st.info(
        "No prediction models are registered yet. A model appears here once its folder "
        "`models/<engine>/<model_id>/` contains a valid `entry.json` and artifacts "
        "(see docs/prediction_lab.md)."
    )
    theme.empty_state("Nothing to run.", "No saved model is available, so no prediction can be made on this page.")
    if models_dir:
        st.caption(f"Registry searched: {models_dir}")
    if errors:
        for path, problems in errors.items():
            st.error(f"{Path(path).parent.name}: " + "; ".join(problems))


# Entry point -----------------------------------------------------------------

def render_prediction_lab(models_dir: str | Path | None = None) -> None:
    """Workflow first (model, input, check, run, result), then the full registry.

    `models_dir` overrides the default models directory (used by tests).
    """
    models_dir = str(models_dir) if models_dir else None
    _page_css()
    render_intro()
    entries, errors = _registry(models_dir)
    if not entries:
        render_empty_state(models_dir, errors)
        return
    models = runnable_models(entries, models_dir)

    theme.section("Run a research prediction",
                  "Four steps: choose a model, choose an input method, provide the input, run. "
                  "Nothing is trained here and no input is stored.")
    with st.container(border=True):
        if not models:
            theme.empty_state("No runnable model.", "No registered model has a saved pipeline that may be run. "
                              "See the registry below for the reasons.")
        else:
            left, right = st.columns([3, 2], gap="large")
            with left:
                step(1, "Choose a model")
                entry = render_model_choice(models)
            with right:
                step(2, "Choose an input method")
                mode = render_input_choice(entry)
                picked = None
                if mode == MODE_SAMPLE:
                    step(3, "Pick a sample")
                    try:
                        picked = render_sample_picker(entry)
                    except Exception as error:
                        st.error(f"Existing samples are unavailable: {error}. Use CSV upload instead.")
            with st.expander("Model details and reliability: what was measured, on which data, and the limitations"):
                try:
                    prediction_result.render_reliability(entry)
                except Exception as error:   # a bad entry must not take the rest of the page down
                    st.error(f"Model details could not be displayed: {error}")
            if mode == MODE_SAMPLE:
                render_sample_input(entry, models_dir, picked)
            else:
                step(3, "Provide the input", "Upload a CSV file with the model's feature columns.")
                render_upload_input(entry, models_dir)

    render_registry(entries, errors, {e.model_id for e in models})
    theme.notice(DISCLAIMER, lead="Research output.", kind="caution")
    from oncoomics.portal.build_info import build_id

    st.caption(f"Build {build_id()}")
