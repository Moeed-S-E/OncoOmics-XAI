# Research portal guide

Start the portal from the repository root:

```bash
uv run streamlit run app.py
```

The portal contains report-exploration pages for:

- overview and research status,
- dataset registry and status filters,
- model evaluation and external-validation reports,
- biomarker intelligence,
- explainability and uncertainty,
- reproducibility,
- limitations.

The liquid-biopsy example selector and tissue SHAP example use stable redacted
labels. Their prediction values, labels and feature contributions remain
available, but raw sample identifiers are not used in Streamlit labels,
tooltips, tables, downloads or logs. The corresponding presentation JSON/CSV
artifacts are also redacted; hiding an identifier in the UI alone would not
sanitize those files.

The portal does not expose a prediction interface or accept arbitrary patient
data. No verified serializable model plus complete preprocessing contract is
available. It also omits clinical decision support, patient-upload workflows,
and any claim of independent clinical validation. The audit checks the
presence, structure and checksums of required reports; it does not reproduce
the underlying analyses, independently validate the models, or OCR binary
reports. See [`reproducibility.md`](reproducibility.md) for scan coverage and
audit limitations.
