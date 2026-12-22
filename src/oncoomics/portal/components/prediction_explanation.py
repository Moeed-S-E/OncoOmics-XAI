"""Feature-contribution display for one prediction."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from oncoomics.portal import theme
from oncoomics.prediction.schemas import DISCLAIMER, Explanation, ModelEntry


def class_names(entry: ModelEntry) -> tuple[str, str]:
    """(positive, negative) class labels from the registry entry."""
    labels = entry.class_labels
    positive = labels.get(str(entry.positive_class), "positive class")
    negative = next((v for k, v in labels.items() if k != str(entry.positive_class)), "other class")
    return positive, negative


def lead_sentence(explanation: Explanation, entry: ModelEntry) -> str:
    positive, negative = class_names(entry)
    features = explanation.features
    top_pos = [f["feature"] for f in features if f["direction"] == "toward_positive"][:3]
    top_neg = [f["feature"] for f in features if f["direction"] == "toward_negative"][:3]
    parts = []
    if top_pos:
        parts.append(f"{', '.join(top_pos)} moved the model most toward {positive}")
    if top_neg:
        parts.append(f"{', '.join(top_neg)} moved it toward {negative}")
    if not parts:
        return "No feature moved the model output in this explanation."
    return (
        "; ".join(parts).capitalize()
        + ". These bars describe how the model's output changed, not the biological cause of the sample's group."
    )


def explanation_frame(explanation: Explanation, entry: ModelEntry) -> pd.DataFrame:
    positive, negative = class_names(entry)
    names = {"toward_positive": f"Toward {positive}", "toward_negative": f"Toward {negative}"}
    return pd.DataFrame(
        {
            "Feature": [f["feature"] for f in explanation.features],
            "Value": [f.get("value") for f in explanation.features],
            "Contribution": [f["contribution"] for f in explanation.features],
            "Direction": [names.get(f["direction"], str(f["direction"])) for f in explanation.features],
        }
    )


def plot_contributions(frame: pd.DataFrame, entry: ModelEntry, output_space: str) -> plt.Figure:
    positive, negative = class_names(entry)
    palette = {f"Toward {positive}": theme.NAVY, f"Toward {negative}": theme.CORAL}
    data = frame.iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 0.38 * len(data) + 1.2))
    ax.barh(data["Feature"], data["Contribution"], color=[palette.get(d, theme.BASELINE) for d in data["Direction"]])
    ax.axvline(0, color=theme.CHARCOAL, linewidth=1)
    ax.set_xlabel(f"Contribution to model output ({output_space})")
    ax.set_ylabel("")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in palette.values()]
    ax.legend(handles, list(palette), title="Pushes toward", frameon=False, loc="best")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig


def render_explanation(explanation: Explanation, entry: ModelEntry, sample_label: str | None = None,
                       key: str = "explanation") -> None:
    """Explanation or the stated reason why none is available."""
    if not explanation.supported or not explanation.features:
        st.info(
            "An explanation is not available for this model or sample. "
            + (explanation.reason or "No reason was recorded.")
        )
        _limitations(explanation)
        return

    st.write(lead_sentence(explanation, entry))
    frame = explanation_frame(explanation, entry)
    fig = plot_contributions(frame, entry, explanation.output_space)
    st.pyplot(fig)
    plt.close(fig)
    theme.show_table(frame)
    st.caption(
        f"Method: {explanation.method}. Output space: {explanation.output_space}."
        + (f" Base value: {explanation.base_value:.4f}." if explanation.base_value is not None else "")
    )
    if explanation.reason:
        st.caption(f"Caveat: {explanation.reason}")
    if sample_label is not None:
        from oncoomics.prediction.explanation import explanation_to_csv

        st.download_button(
            "Download explanation (CSV)", explanation_to_csv(explanation, entry, sample_label),
            file_name=f"explanation_{entry.model_id}_{sample_label}.csv", mime="text/csv", key=f"dl_{key}",
            help="Begins with the research disclaimer and provenance. Feature values are not included.",
        )
    _limitations(explanation)


def _limitations(explanation: Explanation) -> None:
    with st.expander("Limitations of this explanation"):
        for item in explanation.limitations or ["No explanation-specific limitations were recorded."]:
            st.markdown(f"- {item}")
        st.caption(explanation.disclaimer or DISCLAIMER)
