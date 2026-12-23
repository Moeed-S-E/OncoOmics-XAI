"""Prediction Lab page tests. Synthetic registries hold small real sklearn models, no mock outputs."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from streamlit.testing.v1 import AppTest

from oncoomics.portal.components import prediction_result, prediction_upload
from oncoomics.prediction.schemas import DISCLAIMER, SCHEMA_VERSION

FEATURES = ["g1", "g2", "g3", "g4"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _entry(model_id, engine, eligibility, directory, **overrides):
    entry = {
        "model_id": model_id,
        "name": f"Test model {model_id}",
        "engine": engine,
        "target": "Group B vs Group A",
        "class_labels": {"0": "Group A", "1": "Group B"},
        "positive_class": 1,
        "training_dataset": "Synthetic unit-test cohort",
        "feature_schema": {"n_features": 4, "features_file": "features.json", "features_sha256": "",
                           "feature_type": "expression", "value_scale": "z-score"},
        "preprocessing": {"version": "1", "description": "scaler", "steps": ["scale"]},
        "artifact": {"pipeline_file": "pipeline.joblib", "sha256": "", "format": "joblib", "library_versions": {}},
        "model_version": "1.0.0",
        "eligibility": eligibility,
        "eligibility_reason": f"Reason for {eligibility}.",
        "score_type": "model_score",
        "threshold": 0.5,
        "metrics": {
            "internal_cv": {"roc_auc": 0.97},
            "held_out": None,
            "external": [],
            "calibration": {},
        },
        "validation": {"methodology": "5-fold CV", "grouping": "patient", "external_validation": "none",
                       "reproduced": True},
        "limitations": ["Small synthetic cohort."],
        "explanation": {"supported": True, "method": "linear", "note": ""},
        "sample_sources": [],
        "schema_version": SCHEMA_VERSION,
    }
    entry.update(overrides)
    directory.mkdir(parents=True)
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(40, 4)), columns=FEATURES)
    y = (X["g1"] + 0.5 * X["g2"] > 0).astype(int)
    pipe = Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression())]).fit(X, y)
    joblib.dump(pipe, directory / "pipeline.joblib")
    (directory / "features.json").write_text(json.dumps(FEATURES))
    entry["feature_schema"]["features_sha256"] = _sha(directory / "features.json")
    entry["artifact"]["sha256"] = _sha(directory / "pipeline.joblib")
    (directory / "entry.json").write_text(json.dumps(entry))
    return X


def _add_sample_source(root: Path, tmp_path: Path, directory: Path, X: pd.DataFrame) -> None:
    """Give a model real existing-sample data (a parquet matrix and label manifest)."""
    X = X.copy()
    X.index = [f"S{i}" for i in range(len(X))]
    matrix_file = tmp_path / f"{directory.name}_matrix.parquet"
    X.rename_axis("sampleID").to_parquet(matrix_file)
    manifest_file = tmp_path / f"{directory.name}_manifest.parquet"
    pd.DataFrame({"sampleID": X.index, "label": [i % 2 for i in range(len(X))]}).to_parquet(manifest_file)
    ids_file = tmp_path / f"{directory.name}_train_ids.json"
    ids_file.write_text(json.dumps(["S0", "S1"]))
    path = directory / "entry.json"
    data = json.loads(path.read_text())
    data["sample_sources"] = [{"dataset": "Synthetic cohort", "matrix_file": str(matrix_file),
                               "manifest_file": str(manifest_file), "id_column": "sampleID"}]
    data["training_sample_ids_file"] = str(ids_file)
    path.write_text(json.dumps(data))


@pytest.fixture
def models_dir(tmp_path):
    root = tmp_path / "models"
    ready_dir = root / "tissue" / "ready_model"
    preview_dir = root / "tissue" / "preview_model"
    _add_sample_source(root, tmp_path, ready_dir, _entry("ready_model", "tissue", "ready", ready_dir))
    _add_sample_source(
        root, tmp_path, preview_dir,
        _entry("preview_model", "tissue", "requires_validation", preview_dir),
    )
    _entry("blocked_model", "liquid_biopsy", "blocked", root / "liquid_biopsy" / "blocked_model")
    _entry("missing_model", "liquid_biopsy", "unavailable", root / "liquid_biopsy" / "missing_model")
    return root


def _page(models_dir: str) -> None:
    from oncoomics.portal import theme
    from oncoomics.portal.prediction_page import render_prediction_lab

    theme.inject_theme()
    render_prediction_lab(models_dir=models_dir)


def _app(models_dir) -> AppTest:
    return AppTest.from_function(_page, kwargs={"models_dir": str(models_dir)}, default_timeout=120).run()


def _select_model(app: AppTest, model_id: str) -> AppTest:
    box = next(s for s in app.selectbox if s.label == "Model")
    option = next(o for o in box.options if f"({model_id})" in o)
    box.select(option)
    return app.run()


RUN = "Run research prediction"


def _buttons(app: AppTest) -> set[str]:
    return {b.label for b in app.button}


def _enabled_buttons(app: AppTest) -> set[str]:
    return {b.label for b in app.button if not b.disabled}


def _run(app: AppTest) -> AppTest:
    next(b for b in app.button if b.label == RUN).click()
    return app.run()


def test_intro_and_cards_render(models_dir):
    app = _app(models_dir)
    assert not app.exception
    page_text = " ".join(m.value for m in app.markdown)
    assert "Explore Research Predictions" in page_text
    assert DISCLAIMER in page_text
    assert "Investigate how trained machine-learning models interpret biological data" in page_text
    assert "not a diagnostic one" in page_text
    # Workflow first: the model selector and run button come before the registry.
    assert [s.label for s in app.selectbox][0] == "Model"
    assert RUN in _buttons(app)
    for model_id in ("ready_model", "preview_model", "blocked_model", "missing_model"):
        assert f"Test model {model_id}" in page_text


def test_empty_registry_shows_informative_state(tmp_path):
    app = _app(tmp_path / "nothing")
    assert not app.exception
    assert any("No prediction models are registered" in i.value for i in app.info)
    assert not app.button


def test_only_runnable_models_are_selectable(models_dir):
    app = _app(models_dir)
    options = next(s for s in app.selectbox if s.label == "Model").options
    assert any("(ready_model)" in o for o in options) and any("(preview_model)" in o for o in options)
    assert not any("(blocked_model)" in o or "(missing_model)" in o for o in options)


@pytest.mark.parametrize("model_id", ["blocked_model", "missing_model"])
def test_unavailable_models_listed_in_registry_with_reason(models_dir, model_id):
    app = _app(models_dir)
    assert not app.exception
    assert any(f"Test model {model_id}" in e.label for e in app.expander)
    assert any("Predictions are not available" in e.value and "Reason for" in e.value for e in app.error)


def test_preview_model_requires_acknowledgement(models_dir):
    app = _select_model(_app(models_dir), "preview_model")
    assert any("Research preview" in w.value for w in app.warning)
    assert RUN in _buttons(app) and RUN not in _enabled_buttons(app)
    ack = next(c for c in app.checkbox if "unvalidated research preview" in c.label)
    ack.check()
    app.run()
    assert RUN in _enabled_buttons(app)


def test_preview_prediction_withholds_class_and_shows_score(models_dir):
    app = _select_model(_app(models_dir), "preview_model")
    next(c for c in app.checkbox if "unvalidated research preview" in c.label).check()
    app = _run(app.run())
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "Withheld" in text and "Model score" in text and "Group B</div>" not in text
    assert any("Class call withheld" in i.value for i in app.info)


def test_existing_sample_prediction_and_in_training_banner(models_dir):
    app = _select_model(_app(models_dir), "ready_model")
    assert RUN in _enabled_buttons(app)
    next(s for s in app.selectbox if s.label == "Sample ID").select("S0")
    app.run()
    assert any("part of training data; not an independent test" in w.value for w in app.warning)
    app = _run(app)
    assert not app.exception
    assert not [e.value for e in app.error if "could not" in e.value]
    page_text = " ".join(m.value for m in app.markdown)
    assert DISCLAIMER in page_text
    assert "Model score" in page_text and "Validation status" in page_text
    assert "Prediction ID" in " ".join(str(df.value) for df in app.dataframe)
    # The explanation is produced with the result, without a second click.
    assert any("Method: " in c.value for c in app.caption)
    labels = {d.proto.label for d in app.get("download_button")}
    assert {"Download results (CSV)", "Download explanation (CSV)"} <= labels


def test_sample_outside_training_is_not_flagged(models_dir):
    app = _select_model(_app(models_dir), "ready_model")
    next(s for s in app.selectbox if s.label == "Sample ID").select("S5")
    app.run()
    assert not any("part of training data" in w.value for w in app.warning)
    assert any("not in the training data" in i.value for i in app.info)


def test_reliability_separates_evidence_types(models_dir):
    app = _app(models_dir)
    text = " ".join(m.value for m in app.markdown)
    for heading in ("Internal cross-validation", "Held-out evaluation", "External validation", "Calibration", "Limitations"):
        assert heading in text
    assert any("No external validation was performed" in i.value for i in app.info)
    assert any("not clinical validation" in w.value for w in app.warning)


def test_registry_with_invalid_entry_is_reported(models_dir):
    bad = models_dir / "tissue" / "bad_model"
    bad.mkdir()
    (bad / "entry.json").write_text("{}")
    app = _app(models_dir)
    assert not app.exception
    assert any("could not be used" in e.label for e in app.expander)


def test_validation_report_shows_missing_features_clearly():
    def render():
        from oncoomics.portal.components.prediction_upload import render_validation_report
        from oncoomics.prediction.schemas import ValidationReport

        render_validation_report(ValidationReport(
            ok=False, errors=["2 required feature(s) missing"], n_rows=3, missing_features=["g1", "g2"],
            rejected_rows={"row_1": "non-numeric"},
        ))

    app = AppTest.from_function(render).run()
    assert any("cannot be used" in e.value for e in app.error)
    assert any("g1, g2" in m.value for m in app.markdown)


def test_header_template_has_only_header():
    assert prediction_upload.header_template(["a", "b"]) == b"sample_id,a,b\n"


def test_unsupported_explanation_shows_reason(models_dir):
    def render(models_dir):
        from oncoomics.portal.components.prediction_explanation import render_explanation
        from oncoomics.prediction import registry
        from oncoomics.prediction.schemas import Explanation

        entry = registry.load_registry(models_dir)["ready_model"]
        render_explanation(
            Explanation(supported=False, method=None, reason="Pipeline structure unsupported.",
                        base_value=None, features=[], output_space="none", limitations=["Associative only."]),
            entry,
        )

    app = AppTest.from_function(render, kwargs={"models_dir": str(models_dir)}).run()
    assert not app.exception
    assert any("Pipeline structure unsupported." in i.value for i in app.info)


def test_score_label_wording():
    class Item:
        score_type = "model_score"

    assert prediction_result.score_label(Item()) == "Model score"
    Item.score_type = "probability_calibrated"
    assert prediction_result.score_label(Item()) == "Calibrated probability"


def _main_app() -> AppTest:
    return AppTest.from_file(Path(__file__).parent.parent / "app.py", default_timeout=180).run()


def _open_lab(app: AppTest) -> AppTest:
    # st.navigation callable pages are selected through AppTest's page registry.
    page = next(h for h, info in app._registered_pages.items() if info.get("url_pathname") == "prediction-lab")
    app._page_hash = page
    return app.run()


def test_app_has_prediction_lab_page():
    app = _main_app()
    assert not app.exception
    urls = [info.get("url_pathname") for info in app._registered_pages.values()]
    assert "prediction-lab" in urls
    app = _open_lab(app)
    assert not app.exception
    text = " ".join(m.value for m in app.markdown)
    assert "Prediction Lab" in text
    assert "Run saved research models on selected or uploaded data" in text
    # The app-level disclaimer and the prediction disclaimer are both visible.
    assert "This platform is a research prototype" in text
    assert DISCLAIMER in text


def test_no_contradictory_no_prediction_text_in_app():
    app = _open_lab(_main_app())
    text = " ".join([m.value for m in app.markdown] + [c.value for c in app.caption]).lower()
    assert "does not train models or make predictions" not in text
    assert "no prediction tool" not in text


def test_real_lab_existing_sample_prediction_end_to_end():
    from oncoomics.prediction import registry

    entries = registry.load_registry()
    preview = [e for e in entries.values() if e.engine == "tissue" and e.eligibility in {"ready", "requires_validation"}]
    if not preview:
        pytest.skip("no usable tissue model in the real registry")
    entry = preview[0]
    from oncoomics.prediction import sample_sources

    if sample_sources.check_availability(entry).status != sample_sources.AVAILABLE:
        pytest.skip("existing-sample data is not present in this environment")
    app = _open_lab(_main_app())
    app = _select_model(app, entry.model_id)
    if entry.eligibility == "requires_validation":
        next(c for c in app.checkbox if "unvalidated research preview" in c.label).check()
        app.run()
    app = _run(app)
    assert not app.exception
    assert not [e.value for e in app.error if "could not" in e.value]
    text = " ".join(m.value for m in app.markdown)
    assert DISCLAIMER in text and "Model score" in text
    if entry.eligibility != "ready":
        assert "Withheld" in text
    assert "Prediction ID" in " ".join(str(df.value) for df in app.dataframe)


def test_real_registry_page_renders():
    from oncoomics.prediction import registry

    entries = registry.load_registry()
    app = AppTest.from_function(_page, kwargs={"models_dir": str(registry.default_models_dir())},
                                default_timeout=180).run()
    assert not app.exception
    if not entries:
        assert any("No prediction models are registered" in i.value for i in app.info)
    else:
        text = " ".join(m.value for m in app.markdown)
        assert all(e.name in text for e in entries.values())
        options = next(s for s in app.selectbox if s.label == "Model").options
        for entry in entries.values():
            if entry.eligibility in {"blocked", "unavailable", "requires_retraining"}:
                assert not any(f"({entry.model_id})" in o for o in options)


def test_batch_results_show_counts_rejections_and_download(models_dir):
    def render(models_dir):
        import pandas as pd

        from oncoomics.portal.prediction_page import render_batch
        from oncoomics.prediction import inference, registry, validation

        entry = registry.load_registry(models_dir)["ready_model"]
        frame = pd.DataFrame(
            {"sample_id": ["a", "b", "c"], "g1": [1.0, 2.0, "x"], "g2": [0.0, -1.0, 1.0],
             "g3": [0.1, 0.2, 0.3], "g4": [1.0, 1.0, 1.0]}
        )
        features = ["g1", "g2", "g3", "g4"]
        aligned, _ = validation.validate_frame(frame, features, "sample_id")
        batch = inference.predict_frame(entry, frame, source="upload", sample_id_col="sample_id",
                                        models_dir=models_dir)
        render_batch(entry, batch, aligned, "k", models_dir)

    app = AppTest.from_function(render, kwargs={"models_dir": str(models_dir)}).run()
    assert not app.exception
    counts = {m.label: m.value for m in app.metric}
    assert counts == {"Submitted": "3", "Succeeded": "2", "Rejected": "1"}
    assert any("non-numeric" in str(df.value) for df in app.dataframe)
    assert any(DISCLAIMER in m.value for m in app.markdown)
