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

The portal does not expose a prediction interface. No verified serializable model plus complete preprocessing contract is assumed to exist. It does not accept arbitrary patient data or raw identifiers.
