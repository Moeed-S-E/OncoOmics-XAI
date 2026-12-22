"""Model cards, prediction results and reliability tables for the Prediction Lab."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from oncoomics.portal import theme
from oncoomics.portal.privacy import redact_text
from oncoomics.prediction.schemas import DISCLAIMER, Eligibility, ModelEntry, PredictionResult

ELIGIBILITY_BADGE = {
    Eligibility.READY.value: ("Ready", "evaluated"),
    Eligibility.REQUIRES_VALIDATION.value: ("Research preview", "exploratory"),
    Eligibility.REQUIRES_RETRAINING.value: ("Needs retraining", "unavailable"),
    Eligibility.BLOCKED.value: ("Blocked", "critical"),
    Eligibility.UNAVAILABLE.value: ("Unavailable", "unavailable"),
}

PREVIEW_WARNING = (
    "Research preview. This model has not passed the validation required for general use. "
    "Its output is exploratory and can be wrong or reflect study design rather than disease."
)


def plain_summary(entry: ModelEntry) -> str:
    """One plain-language sentence derived only from the entry's status and class labels."""
    positive = entry.class_labels.get(str(entry.positive_class), "the positive group")
    if entry.eligibility == Eligibility.READY.value:
        return ("In plain terms: this model has passed the validation this project requires. Its output is still "
                "a research classification, not a medical result.")
    if entry.eligibility == Eligibility.REQUIRES_VALIDATION.value:
        return (f"In plain terms: this model has not yet been confirmed on new, independent data, so the page shows "
                f"a score but no group call. A higher score means the model finds the sample more similar to the "
                f"{positive} samples it was trained on. It is not a chance of having cancer.")
    return "In plain terms: this model cannot be used on this page. The reason is given below."


def score_label(entry_or_result: Any) -> str:
    """'Probability' only for calibrated scores. Everything else is a 'model score'."""
    return "Calibrated probability" if entry_or_result.score_type == "probability_calibrated" else "Model score"


def eligibility_badge(entry: ModelEntry) -> str:
    label, kind = ELIGIBILITY_BADGE.get(entry.eligibility, (theme.status_label(entry.eligibility), "neutral"))
    return theme.badge(label, kind)


def render_model_card(entry: ModelEntry) -> None:
    """One registry entry: what it predicts, what it was trained on, and whether it may be used."""
    with st.container(border=True):
        theme.chart_heading(entry.name)
        theme.html(
            f"{eligibility_badge(entry)} {theme.badge(entry.engine.replace('_', ' '), 'neutral')} "
            f"{theme.badge(entry.model_version, 'neutral')}"
        )
        st.markdown(plain_summary(entry))
        classes = " vs ".join(entry.class_labels[k] for k in sorted(entry.class_labels))
        external = entry.validation.get("external_validation", "none")
        st.markdown(
            f"**Predicts:** {entry.target} ({classes})  \n"
            f"**Training dataset:** {entry.training_dataset}  \n"
            f"**Features:** {entry.feature_schema.get('n_features', 'unknown')} "
            f"({entry.feature_schema.get('feature_type', 'unspecified type')})  \n"
            f"**Validation:** {entry.validation.get('methodology', 'not recorded')}. "
            f"External validation: {external}.  \n"
            f"**Eligibility:** {entry.eligibility_reason}"
        )
        cv = (entry.metrics or {}).get("internal_cv") or {}
        auc = cv.get("roc_auc", cv.get("oof_roc_auc"))
        if isinstance(auc, (int, float)):
            st.caption(
                f"Internal cross-validation ROC-AUC {auc:.3f}. This describes retrospective research "
                "data only. It is not clinical validation."
            )


def render_disclaimer() -> None:
    theme.notice(DISCLAIMER, lead="Research output.")


def classification_status(result: PredictionResult) -> tuple[str, str]:
    """(value, note) for the classification figure. Never invents a class."""
    if result.predicted_label is not None:
        return str(result.predicted_label), f"Research classification at threshold {result.threshold:.3f}"
    if result.class_note and "research preview" in result.class_note:
        return "Withheld", "Research preview: no tumour/normal call is made"
    return "Withheld", "No validated decision threshold"


def render_prediction(result: PredictionResult, entry: ModelEntry, validation: Any = None) -> None:
    """One prediction: score, classification status, validation status, then context and provenance."""
    render_disclaimer()
    if result.status != "ok":
        st.error(f"Sample {redact_text(result.sample_id)} was rejected: {result.error or 'no reason recorded'}")
        return

    positive = entry.class_labels.get(str(entry.positive_class), "positive class")
    status_label, _ = ELIGIBILITY_BADGE.get(entry.eligibility, (entry.eligibility, ""))
    cls_value, cls_note = classification_status(result)
    theme.stat_row(
        [
            (score_label(result), "n/a" if result.score is None else f"{result.score:.4f}",
             f"Higher means more similar to the {positive} training samples"),
            ("Classification", cls_value, cls_note),
            ("Validation status", status_label, "See model details for the evidence"),
        ]
    )
    if result.class_note:
        st.info(result.class_note)
    if result.score_type != "probability_calibrated":
        st.caption(
            "This model score is not a calibrated probability. A score of 0.9 does not mean a 90% chance "
            "of anything, and it is not a personal cancer risk."
        )
    if result.in_training_data is True:
        st.warning(
            "This sample was part of training data; not an independent test. "
            "The result shows how the model fits data it has already seen."
        )
    elif result.in_training_data is None:
        st.info("Whether this sample was in the training data is unknown, because it was supplied by upload.")

    prov = result.provenance or {}
    checks = prov.get("validation") or {}
    if validation is not None:
        st.caption(
            f"Input check: {'passed' if validation.ok else 'failed'}; all {entry.feature_schema.get('n_features', '?')} "
            f"required features present and aligned by name; {validation.n_missing_values} missing value(s) "
            "left to the model's saved preprocessing."
        )
    with st.expander("Provenance"):
        theme.show_table(
            pd.DataFrame(
                {
                    "Field": ["Sample ID", "Prediction ID", "Timestamp (UTC)", "Model", "Model version",
                              "Validation status", "Artifact sha256", "Preprocessing version",
                              "Feature schema sha256", "Input sha256", "Input source", "Input check"],
                    "Value": [
                        redact_text(result.sample_id), result.prediction_id, result.timestamp_utc, result.model_id,
                        result.model_version, entry.eligibility.replace("_", " "), str(prov.get("artifact_sha256")),
                        str(prov.get("preprocessing_version")), str(prov.get("feature_schema_hash")),
                        str(prov.get("input_sha256")), str(prov.get("source")),
                        "passed" if checks.get("ok") else str(checks.get("ok")),
                    ],
                }
            )
        )
        st.caption("Input sha256 is a hash of the scored values; the values themselves are not stored.")


def render_reliability(entry: ModelEntry) -> None:
    """Internal CV, held-out and external results, kept apart, with limits and scope."""
    metrics = entry.metrics or {}
    render_disclaimer()
    st.warning(
        "Metrics such as ROC-AUC summarise agreement with research labels in retrospective cohorts. "
        "They are not clinical validation and say nothing about use in patients."
    )

    theme.chart_heading("Internal cross-validation")
    st.caption(f"Training data resampled within {entry.training_dataset}. Optimistic by construction.")
    _metric_block(metrics.get("internal_cv"), "No internal cross-validation was recorded.")

    theme.chart_heading("Held-out evaluation")
    st.caption("Data kept away from training within the same study.")
    _metric_block(metrics.get("held_out"), "No held-out evaluation was performed for this model.")

    theme.chart_heading("External validation")
    st.caption("Independent cohorts, never used in training.")
    external = metrics.get("external")
    if external:
        theme.show_table(_stringify_rows(external))
    else:
        st.info("No external validation was performed for this model.")

    theme.chart_heading("Calibration")
    calibration = metrics.get("calibration")
    if calibration:
        _metric_block(calibration, "")
    else:
        st.info("No calibration result was recorded. Treat the output as a model score, not a probability.")

    theme.chart_heading("Validation design")
    _metric_block(entry.validation, "No validation design was recorded.")

    theme.chart_heading("Limitations")
    for item in entry.limitations or ["No limitations were recorded for this model."]:
        st.markdown(f"- {item}")

    theme.chart_heading("Intended scope")
    st.markdown(
        f"Research exploration of **{entry.target}** using **{entry.engine.replace('_', ' ')}** data "
        f"resembling {entry.training_dataset}. Not for diagnosis, screening, risk estimation or any medical decision."
    )
    st.caption(f"Preprocessing: {entry.preprocessing.get('description', 'not recorded')}")


def _metric_block(block: Any, empty_message: str) -> None:
    if not block:
        if empty_message:
            st.info(empty_message)
        return
    if isinstance(block, dict):
        theme.show_table(_stringify_rows(_flatten(block)))
    else:
        theme.show_table(_stringify_rows(block))


def _flatten(block: dict, prefix: str = "") -> list[dict[str, str]]:
    rows = []
    for key, value in block.items():
        name = f"{prefix}{key}".replace("_", " ")
        if isinstance(value, dict):
            rows.extend(_flatten(value, f"{name}: "))
        else:
            rows.append({"Item": name, "Value": value})
    return rows


def _stringify_rows(rows: Any) -> pd.DataFrame:
    """Mixed numbers, text and lists in one column break Arrow, so show them as text."""
    frame = pd.DataFrame(rows)
    return frame.apply(
        lambda column: column.map(lambda v: f"{v:.4g}" if isinstance(v, float) else str(v))
    )
