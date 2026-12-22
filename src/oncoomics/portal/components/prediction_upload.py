"""CSV upload helpers for the Prediction Lab. Nothing here imputes or repairs input."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from oncoomics.portal import theme
from oncoomics.prediction.schemas import ValidationReport

MAX_UPLOAD_MB = 50
ROW_NUMBER_OPTION = "(none: use row numbers)"


def render_validation_report(report: ValidationReport) -> None:
    """Show every validation finding. Errors block prediction; warnings do not."""
    if report.ok:
        st.success(f"Input check passed for {report.n_rows} row(s).")
    else:
        st.error("The input cannot be used for prediction. Fix the issues below and upload again.")
    for message in report.errors:
        st.error(message)
    for message in report.warnings:
        st.warning(message)

    findings = {
        "Required features missing from the file": report.missing_features,
        "Columns the model does not use (ignored)": report.unexpected_features,
        "Duplicate column names": report.duplicate_columns,
        "Non-numeric feature columns": report.non_numeric_columns,
    }
    for label, names in findings.items():
        if names:
            shown = ", ".join(map(str, names[:20]))
            more = f" and {len(names) - 20} more" if len(names) > 20 else ""
            st.markdown(f"**{label}** ({len(names)}): {shown}{more}")
    if report.n_missing_values:
        st.info(
            f"{report.n_missing_values} missing value(s) were found. They are never filled in by this "
            "page. Only the model's own saved preprocessing handles them."
        )
    if report.rejected_rows:
        theme.chart_heading(f"Rejected rows ({len(report.rejected_rows)})")
        st.dataframe(
            pd.DataFrame(
                {"Sample": list(report.rejected_rows), "Reason": list(report.rejected_rows.values())}
            ),
            hide_index=True,
            width="stretch",
        )


def read_upload(uploaded) -> pd.DataFrame | None:
    """Parse an uploaded CSV with the shared safe reader. Shows the error and returns None on failure."""
    from oncoomics.prediction import validation

    if uploaded is None:
        return None
    try:
        return validation.read_csv_safe(uploaded.getvalue(), max_bytes=MAX_UPLOAD_MB * 1024 * 1024)
    except Exception as error:  # the reader raises specific, user-readable errors
        st.error(f"The file could not be read: {error}")
        return None


def choose_id_column(frame: pd.DataFrame, key: str) -> str | None:
    """Let the user name the column that identifies samples. Returns None for row numbers."""
    picked = st.selectbox(
        "Sample ID column",
        [ROW_NUMBER_OPTION, *map(str, frame.columns)],
        key=key,
        help="Rows are reported under the values in this column. The column is not used as a feature.",
    )
    return None if picked == ROW_NUMBER_OPTION else picked


def header_template(features: list[str], id_column: str = "sample_id") -> bytes:
    """A CSV containing only the header row the model expects. It holds no data."""
    return (",".join([id_column, *features]) + "\n").encode()
