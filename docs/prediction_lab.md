# Prediction Lab

The Prediction Lab is the "Prediction Lab" page (`/prediction-lab`) of the Streamlit portal (`app.py`). It runs saved research models on existing research samples or on an uploaded CSV, and shows the output with its limits. It is a research tool. It is not a diagnostic, screening or risk-estimation tool.

> This output is an experimental machine-learning research classification. It is not a medical diagnosis, screening result, or clinical risk estimate and must not be used for medical decisions.

This text is the `DISCLAIMER` constant in `src/oncoomics/prediction/schemas.py`. The page shows it above every result and reliability section, and every downloaded CSV begins with it.

## Using the page

1. **Model cards.** Every model in the registry is listed with what it predicts, its training dataset, validation summary and eligibility.
   - `ready`: predictions are enabled.
   - `requires_validation`: shown with a research-preview warning. Predictions are enabled only after ticking an acknowledgement checkbox, and the services are then called with `allow_research_preview=True`.
   - `blocked`, `unavailable`, `requires_retraining`: the card shows the reason from `entry.json`. No predict button is rendered.
2. **Select a model**, then choose an input.
   - **Existing research sample.** Choose a dataset and sample ID. A banner states whether the sample was part of the training data ("This sample was part of training data; not an independent test"). Results for such samples show how the model fits data it has seen. Then press *Generate research prediction*.
   - **Upload CSV.** One numeric column per model feature, matched by name, plus an optional sample ID column. A header-only template can be downloaded. Validation findings (missing features, duplicate columns, non-numeric values, rejected rows) are shown in full. Missing values are never filled in by the page.
3. **Result.** Predicted class, model score, threshold, model version, validation status, UTC timestamp, sample ID and prediction ID. The score is called a *model score* unless the registry marks it `probability_calibrated`. A predicted class is given only by `ready` models. Every current model is a research preview (`requires_validation`), so the class is withheld and the result shows the score with a `class_note`. The reason is that the shipped 0.5 threshold does not transfer outside TCGA: on GSE44076 it called 1 of 98 tumours positive even though ROC-AUC was 1.0. The CSV download repeats the disclaimer and carries `research_preview` and `class_note` on every row. Provenance includes `input_sha256`, a hash of the aligned input that was scored. The input values themselves are not stored. Repository sample identifiers (TCGA barcodes, GEO accessions) are shown and exported as stable `REDACTED-…` pseudonyms from `oncoomics.portal.privacy`; identifiers in a user's own upload are kept so rows can be matched. Each explanation can be downloaded as CSV with the disclaimer, provenance (model, version, artifact sha256, method, base value, model output) and limitations, but without feature values. Each model card opens with a one-sentence plain-language summary derived from its eligibility status.
4. **Explanation.** *Explain this prediction* calls `explanation.explain_sample` and shows a plain-language lead sentence, a contribution chart, a table with feature values and direction, the method, and a limitations expander. If the model does not support explanations, the reason is displayed.
5. **Batch.** Uploads are scored as a batch. The page reports counts submitted, succeeded and rejected, lists rejected rows with reasons, tabulates predicted classes, and offers a CSV download from `batch.results_to_csv`. One succeeded sample at a time can be explained.
6. **Model reliability.** Internal cross-validation, held-out evaluation, external validation and calibration are shown in separate blocks, followed by the validation design (including any discrepancy notes recorded in the entry), limitations and intended scope. AUC values describe agreement with research labels in retrospective cohorts. They are not clinical validation.

## Architecture

```text
app.py                                   "Prediction Lab" page calls render_prediction_lab()
src/oncoomics/portal/prediction_page.py  page flow, session state, service calls
src/oncoomics/portal/components/
    prediction_result.py                 model cards, result display, reliability tables
    prediction_explanation.py            explanation text, table and chart
    prediction_upload.py                 upload reading, validation display, header template
src/oncoomics/prediction/                services (registry, model_loader, validation, inference,
                                         batch, explanation, sample_sources, provenance, schemas)
```

The page holds no model logic. It reads `ModelEntry` objects from `registry.load_registry_with_errors`, validates uploads with `validation.validate_frame`, predicts with `inference.predict_frame`, explains with `explanation.explain_sample` and exports with `batch.results_to_csv`. Pipelines are loaded through `model_loader.load_pipeline` (SHA-256 verified before unpickling) and held in `st.cache_resource`. Existing-sample lists are cached with `st.cache_data`.

`render_prediction_lab(models_dir=None)` accepts a models directory override. Tests use it to point the page at synthetic registries.

## Safety rules enforced by the page

- Eligibility comes only from `entry.json`. The page never upgrades a model.
- The eligibility checks are repeated in `inference.predict_frame` and `model_loader.load_pipeline`, so the UI is not the only guard.
- No imputation, defaults or sample data are created by the page. An empty or invalid registry gives an informative empty state, and invalid entries are listed with their errors.
- Labels are display-only and never reach the model.
- Uploaded data is not stored. Downloads contain results and provenance, not raw feature values.
- Existing-sample mode shows real sample IDs, because the model needs them to select a row. These can be public-cohort identifiers. Do not share screenshots or downloads outside your data-use terms.

## Tests

`tests/test_prediction_ui.py` uses `streamlit.testing.v1.AppTest` with synthetic registries containing small real scikit-learn pipelines. It covers the intro and cards, the empty registry, absence of predict buttons for blocked and unavailable models, the research-preview acknowledgement, an existing-sample prediction with explanation, the in-training banner, batch counts with a rejected row, and the separation of evidence types. One test renders the real registry in `models/`.

```bash
uv run pytest tests/test_prediction_ui.py
```
