# Research portal guide

Start the portal from the repository root:

```bash
uv run streamlit run app.py
```

The portal reads the latest files under `reports/final_audit/` and never runs
or rewrites the audit on startup, tab changes, or widget interaction. Generate
or refresh those reports explicitly with:

```bash
uv run python -m oncoomics.portal.audit
```

The Reproducibility page displays the stored audit status and generation
timestamp. If the audit has not been generated, the page reports it as
unavailable rather than generating one.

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

The Prediction Lab page runs saved research models on uploaded CSV files that
match a model's feature list; it does not offer existing research samples.
Nothing is trained. Models
that are blocked or unavailable show the reason and cannot be run, and research
preview models need an explicit acknowledgement. Output is an experimental
research classification, not a diagnosis (see [`prediction_lab.md`](prediction_lab.md)).
The portal otherwise displays saved reports. It also omits clinical decision support, patient-data handling,
and any claim of independent clinical or plasma validation. The audit checks
the presence, structure and checksums of required reports; it does not
reproduce the underlying analyses, independently validate models, or OCR
binary reports. See [`reproducibility.md`](reproducibility.md) for scan
coverage and audit limitations.
